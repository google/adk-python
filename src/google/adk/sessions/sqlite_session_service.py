# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from collections.abc import Iterable
from collections.abc import Sequence
from contextlib import asynccontextmanager
import copy
import json
import logging
import math
import os
import sqlite3
from typing import Any
from typing import cast
from urllib.parse import unquote
from urllib.parse import urlparse

import aiosqlite
from google.adk.platform import time as platform_time
from google.adk.platform import uuid as platform_uuid
from google.adk.utils import _json_utils
from typing_extensions import override

from . import _pagination
from . import _session_util
from ..errors._stale_session_error import StaleSessionError
from ..errors.already_exists_error import AlreadyExistsError
from ..errors.session_not_found_error import SessionNotFoundError
from ..events.event import Event
from .base_session_service import BaseSessionService
from .base_session_service import GetSessionConfig
from .base_session_service import ListSessionsResponse
from .session import Session
from .state import State

logger = logging.getLogger("google_adk." + __name__)

PRAGMA_FOREIGN_KEYS = "PRAGMA foreign_keys = ON"

_BUSY_TIMEOUT_SECONDS = 30.0

# The most user IDs a paged list_sessions filters user state by; a page with
# more falls back to loading the app's user state.
_MAX_USER_ID_FILTER = 500

# Merges {delta} into {state} with dict.update() semantics: keys in the delta
# always win with their delta value (including SQL NULL / JSON null), unlike
# json_patch() which deep-merges dict values and treats null as "delete key".
#
# json_group_object writes a REAL with 15 significant digits, which rounds
# floats such as 0.1 + 0.2 for every key in the row. A REAL is written with 17
# digits when 15 do not read back as the same value, so floats round-trip.
#
# SQLite parses an integer outside the signed 64-bit range as a REAL, so its
# json_each value has already lost digits. The `->` operator (SQLite 3.38+)
# returns the element's JSON text as stored, which keeps such an integer exact.
# Each `->` lookup searches the whole object, so it runs only for those values;
# running it for every key would make the merge quadratic in the key count.
# Older SQLite has no `->`, and there such an integer still reads back rounded.
_JSON_TEXT_SQL = (
    "CASE WHEN type = 'integer' AND typeof(value) = 'real'"
    " THEN {source} -> fullkey END"
    if sqlite3.sqlite_version_info >= (3, 38)
    else "NULL"
)
_MERGE_STATE_SQL = """
        SELECT json_group_object(
                 key,
                 CASE
                   WHEN type IN ('object','array') THEN json(value)
                   WHEN type IN ('true','false') THEN json(type)
                   WHEN type = 'real' THEN json(
                     CASE
                       WHEN CAST(printf('%!.15g', value) AS REAL) = value
                         THEN printf('%!.15g', value)
                       ELSE printf('%!.17g', value)
                     END)
                   WHEN type = 'integer' AND typeof(value) = 'real'
                     AND raw_json IS NOT NULL THEN json(raw_json)
                   ELSE value
                 END)
        FROM (
          SELECT key, value, type, {delta_json} AS raw_json
            FROM json_each({delta})
          UNION ALL
          SELECT key, value, type, {state_json} FROM json_each({state})
           WHERE key NOT IN (SELECT key FROM json_each({delta}))
        )
      """.replace(
    "{delta_json}", _JSON_TEXT_SQL.format(source="{delta}")
).replace("{state_json}", _JSON_TEXT_SQL.format(source="{state}"))

APP_STATES_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS app_states (
    app_name TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    update_time REAL NOT NULL
);
"""

USER_STATES_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_states (
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    state TEXT NOT NULL,
    update_time REAL NOT NULL,
    PRIMARY KEY (app_name, user_id)
);
"""

SESSIONS_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    id TEXT NOT NULL,
    state TEXT NOT NULL,
    create_time REAL NOT NULL,
    update_time REAL NOT NULL,
    PRIMARY KEY (app_name, user_id, id)
);
CREATE INDEX IF NOT EXISTS idx_sessions_app_user_update_time_id
    ON sessions (app_name, user_id, update_time, id);
"""

EVENTS_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    invocation_id TEXT NOT NULL,
    timestamp REAL NOT NULL,
    event_data TEXT NOT NULL,
    PRIMARY KEY (app_name, user_id, session_id, id),
    FOREIGN KEY (app_name, user_id, session_id) REFERENCES sessions(app_name, user_id, id) ON DELETE CASCADE
);
"""
CREATE_SCHEMA_SQL = "\n".join([
    APP_STATES_TABLE_SCHEMA,
    USER_STATES_TABLE_SCHEMA,
    SESSIONS_TABLE_SCHEMA,
    EVENTS_TABLE_SCHEMA,
])


def _parse_db_path(db_path: str) -> tuple[str, str, bool]:
  """Normalizes a SQLite db path from a URL or filesystem path.

  Returns:
    A tuple of:
      - filesystem path (for `os.path.exists` and user-facing messages)
      - value to pass to sqlite/aiosqlite connect
      - whether to pass `uri=True` to sqlite/aiosqlite connect

  Notes:
    When a SQLAlchemy-style SQLite URL is provided, this follows SQLAlchemy's
    conventions:
      - `sqlite:///relative.db` is a path relative to the current working dir.
      - `sqlite:////absolute.db` is an absolute filesystem path.
  """
  if not db_path.startswith(("sqlite:", "sqlite+aiosqlite:")):
    return db_path, db_path, False

  parsed = urlparse(db_path)
  raw_path = unquote(parsed.path)
  if not raw_path:
    return db_path, db_path, False

  normalized_path = raw_path
  if normalized_path.startswith("/"):
    normalized_path = normalized_path[1:]

  if parsed.query:
    # sqlite3 only treats the filename as a URI when it starts with `file:`.
    return normalized_path, f"file:{normalized_path}?{parsed.query}", True

  return normalized_path, normalized_path, False


def _decode_state(
    value: object, context: str = "persisted state"
) -> dict[str, Any]:
  """Decode a persisted state object and require string JSON keys."""
  decoded: object = _json_utils.safe_json_loads(
      cast("str | bytes | bytearray", value), context=context
  )
  if not isinstance(decoded, dict):
    raise ValueError("Persisted session state must be a JSON object.")

  state: dict[str, Any] = {}
  for key, item in decoded.items():
    if not isinstance(key, str):
      raise ValueError("Persisted session state keys must be strings.")
    state[key] = item
  return state


class SqliteSessionService(BaseSessionService):
  """A session service that uses an SQLite database for storage via aiosqlite.

  Event data is stored as JSON to allow for schema flexibility as event
  fields evolve.
  """

  def __init__(self, db_path: str):
    """Initializes the SQLite session service with a database path."""
    self._db_path, self._db_connect_path, self._db_connect_uri = _parse_db_path(
        db_path
    )
    self._schema_ready = False
    self._schema_lock = asyncio.Lock()
    self._memory_conn: aiosqlite.Connection | None = None

    if self._is_migration_needed():
      raise RuntimeError(
          f"Database {self._db_path} seems to use an old schema."
          " Please run the migration command to"
          " migrate it to the new schema. Example: `python -m"
          " google.adk.sessions.migration.migrate_from_sqlalchemy_sqlite"
          f" --source_db_path {self._db_path} --dest_db_path"
          f" {self._db_path}.new` then backup {self._db_path} and rename"
          f" {self._db_path}.new to {self._db_path}."
      )

  def __init_subclass__(cls, **kwargs: Any) -> None:
    super().__init_subclass__(**kwargs)
    # A batch would bypass this subclass's append_event, so it appends singly.
    if (
        cls.append_event is not SqliteSessionService.append_event
        and cls.append_events is SqliteSessionService.append_events
    ):
      setattr(cls, "append_events", BaseSessionService.append_events)

  @override
  async def create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
  ) -> Session:
    now = platform_time.get_time()

    async with self._get_db_connection() as db:
      if session_id:
        session_id = await self._resolve_session_id(
            db, app_name, user_id, session_id
        )
      if not session_id:
        session_id = platform_uuid.new_uuid()
      # Check if session_id already exists
      async with db.execute(
          "SELECT 1 FROM sessions WHERE app_name=? AND user_id=? AND id=?",
          (app_name, user_id, session_id),
      ) as cursor:
        if await cursor.fetchone():
          raise AlreadyExistsError(
              f"Session with id {session_id} already exists."
          )

      # Extract state deltas
      state_deltas = _session_util.extract_json_safe_state_delta(state or {})
      app_state_delta = state_deltas["app"]
      user_state_delta = state_deltas["user"]
      session_state = state_deltas["session"]

      # Apply state delta and update/insert states atomically
      if app_state_delta:
        await self._upsert_app_state(db, app_name, app_state_delta, now)
      if user_state_delta:
        await self._upsert_user_state(
            db, app_name, user_id, user_state_delta, now
        )

      # Fetch current state after upserts
      storage_app_state = await self._get_app_state(db, app_name)
      storage_user_state = await self._get_user_state(db, app_name, user_id)

      # Store the session
      try:
        await db.execute(
            """
            INSERT INTO sessions (app_name, user_id, id, state, create_time, update_time)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                app_name,
                user_id,
                session_id,
                json.dumps(session_state),
                now,
                now,
            ),
        )
        await db.commit()
      except (sqlite3.IntegrityError, aiosqlite.IntegrityError):
        raise AlreadyExistsError(
            f"Session with id {session_id} already exists."
        )

      # Merge states for response
      merged_state = _merge_state(
          storage_app_state, storage_user_state, session_state
      )
      return Session(
          app_name=app_name,
          user_id=user_id,
          id=session_id,
          state=merged_state,
          events=[],
          last_update_time=now,
      )

  @override
  async def get_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    async with self._read_transaction() as db:
      session_id = await self._resolve_session_id(
          db, app_name, user_id, session_id
      )
      async with db.execute(
          "SELECT state, update_time FROM sessions WHERE app_name=? AND"
          " user_id=? AND id=?",
          (app_name, user_id, session_id),
      ) as cursor:
        session_row = await cursor.fetchone()
        if session_row is None:
          return None
        session_state = _decode_state(
            session_row["state"], context="session state"
        )
        last_update_time = session_row["update_time"]

      # Build events query
      query_parts = [
          "SELECT event_data FROM events",
          "WHERE app_name=? AND user_id=? AND session_id=?",
      ]
      params: list[Any] = [app_name, user_id, session_id]

      if config and config.after_timestamp is not None:
        query_parts.append("AND timestamp >= ?")
        params.append(config.after_timestamp)

      # Break timestamp ties on rowid so tied events reload in append order.
      query_parts.append("ORDER BY timestamp DESC, rowid DESC")

      if config and config.num_recent_events is not None:
        query_parts.append("LIMIT ?")
        params.append(config.num_recent_events)

      if config and config.num_recent_events == 0:
        event_rows: Iterable[sqlite3.Row] = []
      else:
        event_rows = await db.execute_fetchall(" ".join(query_parts), params)
      storage_events_data = [row["event_data"] for row in event_rows]

      # Fetch states from storage
      app_state = await self._get_app_state(db, app_name)
      user_state = await self._get_user_state(db, app_name, user_id)

    # Merge states
    merged_state = _merge_state(app_state, user_state, session_state)

    # Deserialize events and reverse to chronological order
    events = [
        Event.model_validate_json(event_data)
        for event_data in reversed(storage_events_data)
    ]

    return Session(
        app_name=app_name,
        user_id=user_id,
        id=session_id,
        state=merged_state,
        events=events,
        last_update_time=last_update_time,
    )

  @override
  async def list_sessions(
      self,
      *,
      app_name: str,
      user_id: str | None = None,
      page_size: int | None = None,
      page_token: str | None = None,
      descending: bool = False,
      include_state_keys: Sequence[str] | None = None,
  ) -> ListSessionsResponse:
    cursor = _pagination.validate_list_arguments(
        app_name=app_name,
        user_id=user_id,
        page_size=page_size,
        page_token=page_token,
        descending=descending,
        include_state_keys=include_state_keys,
    )
    load_session_state = _pagination.wants_state_scope(include_state_keys, None)
    load_app_state = _pagination.wants_state_scope(
        include_state_keys, State.APP_PREFIX
    )
    load_user_state = _pagination.wants_state_scope(
        include_state_keys, State.USER_PREFIX
    )

    sessions_list = []
    next_page_token = None
    async with self._read_transaction() as db:
      # Fetch sessions
      columns = "id, user_id, update_time"
      if load_session_state:
        columns += ", state"

      query = f"SELECT {columns} FROM sessions WHERE app_name=?"
      params: list[Any] = [app_name]
      if user_id is not None:
        query += " AND user_id=?"
        params.append(user_id)

      # Fixed SQL fragments only; every value is a bound parameter.
      after, direction = ("<", "DESC") if descending else (">", "ASC")
      if cursor is not None:
        # Keyset condition for "comes after the cursor" in this direction.
        # The first bound is redundant, but lets the index seek to the cursor.
        query += (
            f" AND update_time {after}= ? AND (update_time {after} ? OR"
            f" (update_time = ? AND (user_id {after} ? OR (user_id = ? AND id"
            f" {after} ?))))"
        )
        params += [
            cursor.last_update_time,
            cursor.last_update_time,
            cursor.last_update_time,
            cursor.user_id,
            cursor.user_id,
            cursor.session_id,
        ]

      query += (
          f" ORDER BY update_time {direction}, user_id {direction}, id"
          f" {direction}"
      )

      if page_size is not None:
        # One extra row tells whether another page follows.
        query += " LIMIT ?"
        params.append(page_size + 1)

      session_rows = list(await db.execute_fetchall(query, params))
      if page_size is not None and len(session_rows) > page_size:
        session_rows = session_rows[:page_size]
        last_row = session_rows[-1]
        next_page_token = _pagination.encode_page_token(
            app_name=app_name,
            user_id=user_id,
            last_session=Session(
                app_name=app_name,
                user_id=last_row["user_id"],
                id=last_row["id"],
                last_update_time=last_row["update_time"],
            ),
            descending=descending,
        )

      # Fetch app state
      app_state = (
          await self._get_app_state(db, app_name) if load_app_state else {}
      )

      # Fetch user states
      user_states_map: dict[str, dict[str, Any]] = {}
      if not load_user_state:
        pass
      elif user_id is not None:
        user_state = await self._get_user_state(db, app_name, user_id)
        if user_state:
          user_states_map[user_id] = user_state
      elif session_rows:
        user_state_query = (
            "SELECT user_id, state FROM user_states WHERE app_name=?"
        )
        user_state_params: list[Any] = [app_name]
        page_user_ids = sorted({row["user_id"] for row in session_rows})
        if page_size is not None and len(page_user_ids) <= _MAX_USER_ID_FILTER:
          # Only the users on this page need their state.
          user_state_query += (
              f" AND user_id IN ({','.join('?' * len(page_user_ids))})"
          )
          user_state_params += page_user_ids

        async with db.execute(
            user_state_query, user_state_params
        ) as user_state_cursor:
          async for row in user_state_cursor:
            user_states_map[row["user_id"]] = _decode_state(
                row["state"], context="user state"
            )

    # Build session list
    for row in session_rows:
      session_user_id = row["user_id"]
      session_state = (
          _decode_state(row["state"], context="session state")
          if load_session_state
          else {}
      )
      user_state = user_states_map.get(session_user_id, {})
      merged_state = _pagination.project_state(
          _merge_state(app_state, user_state, session_state),
          include_state_keys,
      )
      sessions_list.append(
          Session(
              app_name=app_name,
              user_id=session_user_id,
              id=row["id"],
              state=merged_state,
              events=[],
              last_update_time=row["update_time"],
          )
      )
    return ListSessionsResponse(
        sessions=sessions_list, next_page_token=next_page_token
    )

  @override
  async def delete_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    async with self._get_db_connection() as db:
      session_id = await self._resolve_session_id(
          db, app_name, user_id, session_id
      )
      await db.execute(
          "DELETE FROM sessions WHERE app_name=? AND user_id=? AND id=?",
          (app_name, user_id, session_id),
      )
      await db.commit()

  @override
  async def get_user_state(
      self, *, app_name: str, user_id: str
  ) -> dict[str, Any]:
    async with self._get_db_connection() as db:
      return await self._get_user_state(db, app_name, user_id)

  @override
  async def append_event(self, session: Session, event: Event) -> Event:
    return (await self._append_events(session, [event]))[0]

  @override
  async def append_events(
      self, session: Session, events: list[Event]
  ) -> list[Event]:
    return await self._append_events(session, events)

  async def _append_events(
      self, session: Session, events: list[Event]
  ) -> list[Event]:
    """Stores the non-partial events in one transaction."""
    stored = [event for event in events if not event.partial]
    if not stored:
      return list(events)

    app_state_delta: dict[str, Any] = {}
    app_update_time = 0.0
    user_state_delta: dict[str, Any] = {}
    user_update_time = 0.0
    session_state_delta: dict[str, Any] = {}
    event_rows: list[tuple[str, str, str, str, str, float, str]] = []
    for event in stored:
      if event.actions and event.actions.state_delta:
        state_deltas = _session_util.extract_json_safe_state_delta(
            event.actions.state_delta
        )
        if state_deltas["app"]:
          app_state_delta.update(state_deltas["app"])
          app_update_time = event.timestamp
        if state_deltas["user"]:
          user_state_delta.update(state_deltas["user"])
          user_update_time = event.timestamp
        if state_deltas["session"]:
          session_state_delta.update(state_deltas["session"])
      event_rows.append((
          event.id,
          session.app_name,
          session.user_id,
          session.id,
          event.invocation_id,
          event.timestamp,
          _without_temp_delta_state(event).model_dump_json(exclude_none=True),
      ))

    async with self._get_db_connection() as db:
      try:
        # Holds the write lock from the stale check through the commit.
        await db.execute("BEGIN IMMEDIATE")
        async with db.execute(
            "SELECT update_time FROM sessions WHERE app_name=? AND"
            " user_id=? AND id=?",
            (session.app_name, session.user_id, session.id),
        ) as cursor:
          row = await cursor.fetchone()
          if row is None:
            raise SessionNotFoundError(f"Session {session.id} not found.")
          storage_update_time = row["update_time"]
          if storage_update_time > session.last_update_time:
            raise StaleSessionError(
                "The last_update_time provided in the session object is"
                " earlier than the update_time in storage."
                " Please check if it is a stale session."
            )

        # Event timestamps may repeat or arrive out of order, so the stored
        # revision advances past the previous one for every event.
        update_time = storage_update_time
        for event in stored:
          update_time = max(
              math.nextafter(update_time, math.inf), event.timestamp
          )
          if not math.isfinite(update_time):
            raise ValueError("Session update time would overflow to infinity.")

        if app_state_delta:
          await self._upsert_app_state(
              db, session.app_name, app_state_delta, app_update_time
          )
        if user_state_delta:
          await self._upsert_user_state(
              db,
              session.app_name,
              session.user_id,
              user_state_delta,
              user_update_time,
          )
        if session_state_delta:
          await self._update_session_state_in_db(
              db,
              session.app_name,
              session.user_id,
              session.id,
              session_state_delta,
              update_time,
          )
        else:
          await db.execute(
              "UPDATE sessions SET update_time=? WHERE app_name=? AND"
              " user_id=? AND id=?",
              (
                  update_time,
                  session.app_name,
                  session.user_id,
                  session.id,
              ),
          )
        await db.executemany(
            """
            INSERT INTO events (id, app_name, user_id, session_id, invocation_id, timestamp, event_data)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            event_rows,
        )
        await db.commit()
      except BaseException:
        await db.rollback()
        raise

    session.last_update_time = update_time
    processed: list[Event] = []
    for event in events:
      if not event.partial:
        self._apply_temp_state(session, event)
        event = self._trim_temp_delta_state(event)
        event = self._commit_event_to_session(session, event)
      processed.append(event)
    return processed

  async def close(self) -> None:
    """Closes any persistent resources."""
    async with self._schema_lock:
      if self._memory_conn is not None:
        await self._memory_conn.close()
        self._memory_conn = None
        self._schema_ready = False

  @asynccontextmanager
  async def _read_transaction(self) -> AsyncIterator[aiosqlite.Connection]:
    """Reads session rows, events, and scoped state from one SQLite snapshot.

    The service leaves SQLite in its default rollback journal mode. In that
    mode an append on another connection waits, up to the busy timeout, for
    this transaction to end before it commits. With WAL enabled, the append
    commits right away and this snapshot does not see it.
    """
    async with self._get_db_connection() as db:
      await db.execute("BEGIN")
      try:
        yield db
      finally:
        await db.rollback()

  @asynccontextmanager
  async def _get_db_connection(self) -> AsyncIterator[aiosqlite.Connection]:
    """Connects to the db and performs initial setup."""
    if self._db_path in ("", ":memory:"):
      async with self._schema_lock:
        if self._memory_conn is None:
          conn = aiosqlite.connect(
              self._db_connect_path, uri=self._db_connect_uri
          )
          setattr(getattr(conn, "_thread", conn), "daemon", True)
          await conn
          try:
            conn.row_factory = aiosqlite.Row
            await conn.execute(PRAGMA_FOREIGN_KEYS)
            await conn.executescript(CREATE_SCHEMA_SQL)
          except BaseException:
            await conn.close()
            raise
          self._memory_conn = conn
          self._schema_ready = True
        try:
          yield self._memory_conn
        except BaseException:
          await self._memory_conn.rollback()
          raise
    else:
      async with aiosqlite.connect(
          self._db_connect_path,
          uri=self._db_connect_uri,
          timeout=_BUSY_TIMEOUT_SECONDS,
      ) as db:
        db.row_factory = aiosqlite.Row
        await db.execute(PRAGMA_FOREIGN_KEYS)
        if not self._schema_ready:
          async with self._schema_lock:
            if not self._schema_ready:
              await db.executescript(CREATE_SCHEMA_SQL)
              self._schema_ready = True
        yield db

  async def _get_state(
      self,
      db: aiosqlite.Connection,
      query: str,
      params: tuple[object, ...],
  ) -> dict[str, Any]:
    """Fetches and deserializes a JSON state column from a single row."""
    async with db.execute(query, params) as cursor:
      row = await cursor.fetchone()
      return _decode_state(row["state"]) if row else {}

  async def _get_app_state(
      self, db: aiosqlite.Connection, app_name: str
  ) -> dict[str, Any]:
    return await self._get_state(
        db, "SELECT state FROM app_states WHERE app_name=?", (app_name,)
    )

  async def _get_user_state(
      self, db: aiosqlite.Connection, app_name: str, user_id: str
  ) -> dict[str, Any]:
    return await self._get_state(
        db,
        "SELECT state FROM user_states WHERE app_name=? AND user_id=?",
        (app_name, user_id),
    )

  async def _resolve_session_id(
      self,
      db: aiosqlite.Connection,
      app_name: str,
      user_id: str,
      session_id: str,
  ) -> str:
    """Returns session_id if a row is stored under it, else its stripped form."""
    if not session_id or session_id == session_id.strip():
      return session_id
    # Databases migrated from DatabaseSessionService keep padded ids verbatim.
    async with db.execute(
        "SELECT 1 FROM sessions WHERE app_name=? AND user_id=? AND id=?",
        (app_name, user_id, session_id),
    ) as cursor:
      if await cursor.fetchone():
        return session_id
    return session_id.strip()

  async def _upsert_app_state(
      self,
      db: aiosqlite.Connection,
      app_name: str,
      delta: dict[str, Any],
      now: float,
  ) -> None:
    """Atomically inserts or updates app state with dict.update() semantics."""
    await db.execute(
        f"""
        INSERT INTO app_states (app_name, state, update_time) VALUES (?, ?, ?)
        ON CONFLICT(app_name) DO UPDATE SET state=({_MERGE_STATE_SQL.format(delta='excluded.state', state='state')}), update_time=excluded.update_time
        """,
        (app_name, json.dumps(delta), now),
    )

  async def _upsert_user_state(
      self,
      db: aiosqlite.Connection,
      app_name: str,
      user_id: str,
      delta: dict[str, Any],
      now: float,
  ) -> None:
    """Atomically inserts or updates user state with dict.update() semantics."""
    await db.execute(
        f"""
        INSERT INTO user_states (app_name, user_id, state, update_time) VALUES (?, ?, ?, ?)
        ON CONFLICT(app_name, user_id) DO UPDATE SET state=({_MERGE_STATE_SQL.format(delta='excluded.state', state='state')}), update_time=excluded.update_time
        """,
        (app_name, user_id, json.dumps(delta), now),
    )

  async def _update_session_state_in_db(
      self,
      db: aiosqlite.Connection,
      app_name: str,
      user_id: str,
      session_id: str,
      delta: dict[str, Any],
      now: float,
  ) -> None:
    """Atomically updates session state with dict.update() semantics."""
    # ?1 binds the delta everywhere the merge reads it; the plain ? that
    # follow it are numbered 2 onwards.
    await db.execute(
        "UPDATE sessions SET"
        f" state=({_MERGE_STATE_SQL.format(delta='?1', state='state')}),"
        " update_time=? WHERE app_name=? AND user_id=? AND id=?",
        (
            json.dumps(delta),
            now,
            app_name,
            user_id,
            session_id,
        ),
    )

  def _is_migration_needed(self) -> bool:
    """Checks if migration to new schema is needed."""
    if not os.path.exists(self._db_path):
      return False
    try:
      with sqlite3.connect(
          self._db_connect_path, uri=self._db_connect_uri
      ) as conn:
        cursor = conn.cursor()
        # Check if events table exists
        cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' and name='events'"
        )
        if not cursor.fetchone():
          return False  # No events table, so no migration needed.

        # If events table exists, check for event_data column
        cursor.execute("PRAGMA table_info(events)")
        columns = [row[1] for row in cursor.fetchall()]
        if "event_data" in columns:
          return False  # New schema: event_data column exists.
        else:
          return (
              True  # Old schema: events table exists, but no event_data column.
          )
    except sqlite3.Error as e:
      raise RuntimeError(
          f"Error accessing database {self._db_path}: {e}"
      ) from e


def _without_temp_delta_state(event: Event) -> Event:
  """Returns an event without `temp:` keys in `state_delta`."""
  delta = event.actions.state_delta if event.actions else None
  if not delta or not any(key.startswith(State.TEMP_PREFIX) for key in delta):
    return event
  actions = event.actions.model_copy(
      update={
          "state_delta": {
              key: value
              for key, value in delta.items()
              if not key.startswith(State.TEMP_PREFIX)
          }
      }
  )
  return event.model_copy(update={"actions": actions})


def _merge_state(
    app_state: dict[str, Any],
    user_state: dict[str, Any],
    session_state: dict[str, Any],
) -> dict[str, Any]:
  """Merges app, user, and session states into a single dictionary."""
  merged_state = copy.deepcopy(session_state)
  for key, value in app_state.items():
    merged_state[State.APP_PREFIX + key] = value
  for key, value in user_state.items():
    merged_state[State.USER_PREFIX + key] = value
  return merged_state
