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

"""Native Spanner storage for v1 JSON sessions on GoogleSQL databases."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from collections.abc import Sequence
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Any

from google.api_core.exceptions import AlreadyExists
from google.cloud.spanner_v1 import JsonObject
from google.cloud.spanner_v1 import KeySet
from google.cloud.spanner_v1 import param_types
from google.cloud.spanner_v1.database import Database
from google.cloud.spanner_v1.snapshot import Snapshot
from google.cloud.spanner_v1.transaction import Transaction
from typing_extensions import override

from ...errors._stale_session_error import StaleSessionError
from ...errors.already_exists_error import AlreadyExistsError
from ...errors.session_not_found_error import SessionNotFoundError
from ...events.event import Event
from ...platform import time as platform_time
from ...platform import uuid as platform_uuid
from ...sessions import _session_util
from ...sessions.base_session_service import BaseSessionService
from ...sessions.base_session_service import GetSessionConfig
from ...sessions.base_session_service import ListSessionsResponse
from ...sessions.session import Session
from ...sessions.state import State

_SESSIONS = """
    SELECT s.app_name, s.user_id, s.id, s.state, s.update_time, a.state, u.state
    FROM sessions AS s
    LEFT JOIN app_states AS a ON s.app_name = a.app_name
    LEFT JOIN user_states AS u
      ON s.app_name = u.app_name AND s.user_id = u.user_id
    WHERE s.app_name = @app
"""


def _now() -> datetime:
  return datetime.fromtimestamp(platform_time.get_time(), tz=timezone.utc)


def _session(
    app: str,
    user: str,
    sid: str,
    state: dict[str, Any],
    updated: datetime,
    app_state: dict[str, Any] | None,
    user_state: dict[str, Any] | None,
) -> Session:
  merged = dict(state)
  for prefix, shared in (
      (State.APP_PREFIX, app_state),
      (State.USER_PREFIX, user_state),
  ):
    merged.update({prefix + k: v for k, v in (shared or {}).items()})
  session = Session(
      app_name=app,
      user_id=user,
      id=sid,
      state=merged,
      last_update_time=updated.timestamp(),
  )
  session._storage_update_marker = updated.isoformat()
  return session


def _state(rows: Iterable[Sequence[Any]]) -> dict[str, Any]:
  return next((dict(row[0]) for row in rows), {})


def _shared_state(
    tx: Transaction,
    app: str,
    user: str,
    delta: dict[str, dict[str, Any]],
    updated: datetime,
    *,
    creating: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
  shared = []
  for scope, columns, key in (
      ("app", ("app_name",), (app,)),
      ("user", ("app_name", "user_id"), (app, user)),
  ):
    table = scope + "_states"
    values = {}
    if creating or delta[scope]:
      values = _state(tx.read(table, ["state"], KeySet(keys=[key])))
    if delta[scope]:
      values.update(delta[scope])
      tx.insert_or_update(
          table,
          (*columns, "state", "update_time"),
          [(*key, JsonObject(values), updated)],
      )
    shared.append(values)
  return shared[0], shared[1]


def _events(
    snapshot: Snapshot, params: dict[str, Any], config: GetSessionConfig | None
) -> list[Event]:
  if config and config.num_recent_events == 0:
    return []
  sql = """
      SELECT id, invocation_id, timestamp, event_data FROM events
      WHERE app_name = @app AND user_id = @user AND session_id = @sid
  """
  types = {key: param_types.STRING for key in params}
  if config and config.after_timestamp is not None:
    sql += " AND timestamp >= @since"
    params["since"] = datetime.fromtimestamp(
        config.after_timestamp, tz=timezone.utc
    )
    types["since"] = param_types.TIMESTAMP
  sql += " ORDER BY timestamp DESC, id DESC"
  if config and config.num_recent_events is not None:
    sql += " LIMIT @count"
    params["count"] = config.num_recent_events
    types["count"] = param_types.INT64
  events = []
  for eid, invocation, timestamp, data in snapshot.execute_sql(
      sql, params=params, param_types=types
  ):
    payload = dict(data or {})
    payload.setdefault("timestamp", timestamp.timestamp())
    events.append(
        Event.model_validate(dict(payload, id=eid, invocation_id=invocation))
    )
  events.reverse()
  return events


class SpannerSessionService(BaseSessionService):
  """Stores ADK sessions in a pre-provisioned GoogleSQL Spanner database.

  Supply a database handle from google-cloud-spanner. The caller owns the
  client and provisions the v1 JSON tables before starting the runner.
  """

  def __init__(self, *, database: Database) -> None:
    self._database = database

  @override
  async def create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
  ) -> Session:
    sid = session_id or platform_uuid.new_uuid()
    delta = _session_util.extract_json_safe_state_delta(state or {})

    def create(tx: Transaction) -> Session:
      now = _now()
      app, user = _shared_state(
          tx, app_name, user_id, delta, now, creating=True
      )
      tx.insert(
          "sessions",
          ("app_name", "user_id", "id", "state", "create_time", "update_time"),
          [(app_name, user_id, sid, JsonObject(delta["session"]), now, now)],
      )
      return _session(app_name, user_id, sid, delta["session"], now, app, user)

    try:
      return await asyncio.to_thread(self._database.run_in_transaction, create)
    except AlreadyExists as exc:
      raise AlreadyExistsError(f"Session {sid} already exists.") from exc

  @override
  async def get_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    def read() -> Session | None:
      with self._database.snapshot(multi_use=True) as snapshot:
        params = {"app": app_name, "user": user_id, "sid": session_id}
        rows = snapshot.execute_sql(
            _SESSIONS + " AND s.user_id = @user AND s.id = @sid",
            params=params,
            param_types={k: param_types.STRING for k in params},
        )
        row = next(iter(rows), None)
        if row is None:
          return None
        session = _session(*row)
        session.events = _events(snapshot, params.copy(), config)
        return session

    return await asyncio.to_thread(read)

  @override
  async def list_sessions(
      self,
      *,
      app_name: str,
      user_id: str | None = None,
  ) -> ListSessionsResponse:
    def read() -> ListSessionsResponse:
      sql = _SESSIONS
      params = {"app": app_name}
      if user_id is not None:
        sql += " AND s.user_id = @user"
        params["user"] = user_id
      with self._database.snapshot() as snapshot:
        rows = snapshot.execute_sql(
            sql + " ORDER BY s.update_time, s.user_id, s.id",
            params=params,
            param_types={k: param_types.STRING for k in params},
        )
        return ListSessionsResponse(sessions=[_session(*row) for row in rows])

    return await asyncio.to_thread(read)

  @override
  async def get_user_state(
      self, *, app_name: str, user_id: str
  ) -> dict[str, Any]:
    def read() -> dict[str, Any]:
      with self._database.snapshot() as snapshot:
        keys = KeySet(keys=[(app_name, user_id)])
        return _state(snapshot.read("user_states", ["state"], keys))

    return await asyncio.to_thread(read)

  @override
  async def delete_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    def delete(tx: Transaction) -> None:
      # The v1 foreign key cascades to this session's events.
      tx.delete("sessions", KeySet(keys=[(app_name, user_id, session_id)]))

    await asyncio.to_thread(self._database.run_in_transaction, delete)

  @override
  async def append_event(self, session: Session, event: Event) -> Event:
    if event.partial:
      return event
    key = (session.app_name, session.user_id, session.id)
    # A transaction may run more than once. Only mutate the caller's
    # objects after the SDK confirms the commit.
    stored = self._trim_temp_delta_state(event.model_copy(deep=True))
    delta = _session_util.extract_json_safe_state_delta(
        stored.actions.state_delta
    )
    data = JsonObject(stored.model_dump(mode="json", exclude_none=True))
    timestamp = datetime.fromtimestamp(stored.timestamp, tz=timezone.utc)

    def append(tx: Transaction) -> datetime:
      rows = tx.read("sessions", ["state", "update_time"], KeySet(keys=[key]))
      row = next(iter(rows), None)
      if row is None:
        raise SessionNotFoundError(f"Session {session.id} not found.")
      state = row[0]
      previous: datetime = row[1]
      marker = session._storage_update_marker
      if (marker is not None and previous.isoformat() != marker) or (
          marker is None and previous.timestamp() > session.last_update_time
      ):
        raise StaleSessionError("Session changed. Reload it before appending.")
      updated = max(_now(), previous + timedelta(microseconds=1))
      _shared_state(
          tx, session.app_name, session.user_id, delta, updated, creating=False
      )
      tx.update(
          "sessions",
          ("app_name", "user_id", "id", "state", "update_time"),
          [(*key, JsonObject({**state, **delta["session"]}), updated)],
      )
      tx.insert(
          "events",
          (
              "id",
              "app_name",
              "user_id",
              "session_id",
              "invocation_id",
              "timestamp",
              "event_data",
          ),
          [(stored.id, *key, stored.invocation_id, timestamp, data)],
      )
      return updated

    updated = await asyncio.to_thread(self._database.run_in_transaction, append)
    session.last_update_time = updated.timestamp()
    session._storage_update_marker = updated.isoformat()
    return await super().append_event(session, event)
