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
from collections.abc import Callable
from collections.abc import Sequence
from contextlib import asynccontextmanager
from contextlib import AsyncExitStack
import copy
from datetime import datetime
from datetime import timezone
import logging
import operator
from types import TracebackType
from typing import Any
from typing import AsyncIterator
from typing import cast
from typing import overload
from typing import Protocol
from typing import TypeAlias
from typing import TypeVar

from google.adk.platform import time as platform_time
from google.adk.platform import uuid as platform_uuid

_sqlalchemy_import_error: ImportError | None = None
try:
  from sqlalchemy import and_
  from sqlalchemy import delete
  from sqlalchemy import event
  from sqlalchemy import inspect
  from sqlalchemy import MetaData
  from sqlalchemy import or_
  from sqlalchemy import select
  from sqlalchemy.engine import Connection
  from sqlalchemy.engine import make_url
  from sqlalchemy.exc import ArgumentError
  from sqlalchemy.exc import IntegrityError
  from sqlalchemy.exc import InvalidRequestError
  from sqlalchemy.exc import OperationalError
  from sqlalchemy.exc import ProgrammingError
  from sqlalchemy.ext.asyncio import async_sessionmaker
  from sqlalchemy.ext.asyncio import AsyncEngine
  from sqlalchemy.ext.asyncio import AsyncSession as DatabaseSessionFactory
  from sqlalchemy.ext.asyncio import create_async_engine
  from sqlalchemy.orm import defer
  from sqlalchemy.pool import StaticPool
except ImportError as e:
  # Re-raised by __init__, so the module still imports without the db extra.
  _sqlalchemy_import_error = e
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
from .migration import _schema_check_utils
from .schemas.v0 import Base as BaseV0
from .schemas.v0 import StorageAppState as StorageAppStateV0
from .schemas.v0 import StorageEvent as StorageEventV0
from .schemas.v0 import StorageSession as StorageSessionV0
from .schemas.v0 import StorageUserState as StorageUserStateV0
from .schemas.v1 import Base as BaseV1
from .schemas.v1 import StorageAppState as StorageAppStateV1
from .schemas.v1 import StorageEvent as StorageEventV1
from .schemas.v1 import StorageMetadata
from .schemas.v1 import StorageSession as StorageSessionV1
from .schemas.v1 import StorageUserState as StorageUserStateV1
from .session import Session
from .state import State

logger = logging.getLogger("google_adk." + __name__)

_STALE_SESSION_ERROR_MESSAGE = (
    "The session has been modified in storage since it was loaded. "
    "Please reload the session before appending more events."
)

_SQLITE_DIALECT = "sqlite"
_MARIADB_DIALECT = "mariadb"
_MYSQL_DIALECT = "mysql"
_POSTGRESQL_DIALECT = "postgresql"
_MSSQL_DIALECT = "mssql"
# Dialects whose DATETIME/TIMESTAMP columns do not retain timezone info, so
# timezone-aware datetimes must have their tzinfo stripped before storage. This
# keeps the value written by create_session consistent with the value read back
# from storage; otherwise the stale-writer marker comparison in append_event
# raises a false positive on the first append after create_session. Cloud
# Spanner is intentionally excluded because its TIMESTAMP is timezone-aware.
_NAIVE_DATETIME_DIALECTS = (
    _SQLITE_DIALECT,
    _POSTGRESQL_DIALECT,
    _MYSQL_DIALECT,
    _MARIADB_DIALECT,
    _MSSQL_DIALECT,
)
# The most user IDs a paged list_sessions filters user state by; a page with
# more falls back to loading the app's user state, which has no bind-parameter
# limit to hit.
_MAX_USER_ID_FILTER = 500
# The driver a URL falls back to when it names none is synchronous for each of
# these backends, and the asyncio extension of SQLAlchemy refuses a synchronous
# driver, so such a URL cannot be used here.
_ASYNC_DRIVER_BY_BACKEND = {
    _SQLITE_DIALECT: "aiosqlite",
    _POSTGRESQL_DIALECT: "asyncpg",
    _MYSQL_DIALECT: "aiomysql",
    _MARIADB_DIALECT: "asyncmy",
}
# In-process lock keys: ("session", app_name, user_id, session_id),
# ("user", app_name, user_id) or ("app", app_name).
_LockKey: TypeAlias = tuple[str, ...]
_StorageState: TypeAlias = (
    StorageAppStateV0
    | StorageAppStateV1
    | StorageUserStateV0
    | StorageUserStateV1
)
_StorageStateT = TypeVar("_StorageStateT", bound=_StorageState)
_StorageSession: TypeAlias = StorageSessionV0 | StorageSessionV1
_StorageEvent: TypeAlias = StorageEventV0 | StorageEventV1
_StorageAppState: TypeAlias = StorageAppStateV0 | StorageAppStateV1
_StorageUserState: TypeAlias = StorageUserStateV0 | StorageUserStateV1


class _DbapiCursor(Protocol):

  def execute(self, statement: str) -> object:
    ...

  def close(self) -> None:
    ...


class _DbapiConnection(Protocol):

  def cursor(self) -> _DbapiCursor:
    ...


def _require_storage_session(value: object) -> _StorageSession:
  """Narrows a row returned through a runtime-selected ORM model."""
  return cast(_StorageSession, value)


def _require_storage_event(value: object) -> _StorageEvent:
  """Narrows an event returned through a runtime-selected ORM model."""
  return cast(_StorageEvent, value)


def _optional_storage_app_state(
    value: object | None,
) -> _StorageAppState | None:
  """Narrows an optional app-state row selected through the schema bundle."""
  if value is None:
    return None
  return _require_storage_app_state(value)


def _require_storage_app_state(value: object) -> _StorageAppState:
  """Narrows an app-state row selected through the schema bundle."""
  return cast(_StorageAppState, value)


def _optional_storage_user_state(
    value: object | None,
) -> _StorageUserState | None:
  """Narrows an optional user-state row selected through the schema bundle."""
  if value is None:
    return None
  return _require_storage_user_state(value)


def _require_storage_user_state(value: object) -> _StorageUserState:
  """Narrows a user-state row selected through the schema bundle."""
  return cast(_StorageUserState, value)


async def _select_required_state(
    *,
    sql_session: DatabaseSessionFactory,
    state_model: type[_StorageStateT],
    predicates: tuple[Any, ...],
    use_row_level_locking: bool,
    missing_message: str,
) -> _StorageStateT:
  """Returns a state row, raising if the row is missing."""
  stmt = select(state_model).filter(*predicates)
  if use_row_level_locking:
    stmt = stmt.with_for_update()
  result = await sql_session.execute(stmt)
  state_row: _StorageStateT | None = result.scalars().one_or_none()
  if state_row is None:
    raise ValueError(missing_message)
  return state_row


async def _get_or_create_state(
    *,
    sql_session: DatabaseSessionFactory,
    state_model: type[_StorageStateT],
    primary_key: Any,
    defaults: dict[str, Any],
    use_row_level_locking: bool = False,
) -> _StorageStateT:
  """Returns an existing state row or creates one, handling concurrent inserts.

  Uses a SAVEPOINT so that an IntegrityError from a racing INSERT does not
  invalidate the outer transaction. With `use_row_level_locking`, the returned
  row is locked `FOR UPDATE`.
  """
  row: _StorageStateT | None = await sql_session.get(state_model, primary_key)
  if row is not None:
    if use_row_level_locking:
      # Lock only an existing row: on MySQL a locking read of a missing key
      # takes a gap lock, and two such inserts of the same key deadlock.
      await sql_session.refresh(row, with_for_update=True)
    return row
  try:
    async with sql_session.begin_nested():
      new_state: Callable[..., _StorageStateT] = state_model
      row = new_state(**defaults)
      sql_session.add(row)
    return row
  except IntegrityError:
    # Another concurrent caller inserted the row first.
    # The savepoint was rolled back, so re-fetch the winner's row.
    row = await sql_session.get(
        state_model,
        primary_key,
        with_for_update=True if use_row_level_locking else None,
    )
    if row is None:
      raise
    return row


def _set_sqlite_pragma(
    dbapi_connection: _DbapiConnection, connection_record: object
) -> None:
  cursor = dbapi_connection.cursor()
  cursor.execute("PRAGMA foreign_keys=ON")
  cursor.close()


def _begin_sqlite_write_transaction(connection: Connection) -> None:
  """Takes the SQLite write lock before a read-write transaction reads."""
  if not connection.get_execution_options().get("read_only"):
    connection.exec_driver_sql("BEGIN IMMEDIATE")


def _ensure_schema_indexes_exist(
    connection: Connection, metadata: MetaData
) -> None:
  """Ensures indexes declared in metadata exist for existing tables.

  Note:
    Superseded indexes (such as ``idx_events_app_user_session_ts``) are
    intentionally not dropped at runtime. Dropping an index requires an
    ``ACCESS EXCLUSIVE`` table lock in PostgreSQL, can race across multiple
    service instances starting concurrently, and breaks zero-downtime rolling
    updates. Operators of large existing deployments may pre-create new indexes
    (e.g. via ``CREATE INDEX CONCURRENTLY``) and drop obsolete indexes
    out-of-band during a maintenance window.
  """
  logger.debug("Ensuring schema indexes exist for metadata tables.")
  for table in metadata.sorted_tables:
    for index in sorted(table.indexes, key=lambda item: item.name or ""):
      try:
        with connection.begin_nested():
          index.create(bind=connection, checkfirst=True)
      except (OperationalError, ProgrammingError):
        # Another container instance may have created the index concurrently
        # between the `checkfirst` inspection and the DDL execution.
        existing_indexes = {
            idx["name"] for idx in inspect(connection).get_indexes(table.name)
        }
        if index.name not in existing_indexes:
          raise


def _setup_database_schema(connection: Connection, metadata: MetaData) -> None:
  """Ensures tables and indexes declared in metadata exist."""
  metadata.create_all(bind=connection)
  _ensure_schema_indexes_exist(connection, metadata)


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
  """Merge app, user, and session states into a single state dictionary."""
  merged_state = copy.deepcopy(session_state)
  for key in app_state.keys():
    merged_state[State.APP_PREFIX + key] = app_state[key]
  for key in user_state.keys():
    merged_state[State.USER_PREFIX + key] = user_state[key]
  return merged_state


class _SchemaClasses:
  """A helper class to hold schema classes based on version."""

  def __init__(self, version: str | None):
    self.StorageSession: type[_StorageSession]
    self.StorageAppState: type[StorageAppStateV0 | StorageAppStateV1]
    self.StorageUserState: type[StorageUserStateV0 | StorageUserStateV1]
    self.StorageEvent: type[_StorageEvent]
    if version == _schema_check_utils.LATEST_SCHEMA_VERSION:
      self.StorageSession = StorageSessionV1
      self.StorageAppState = StorageAppStateV1
      self.StorageUserState = StorageUserStateV1
      self.StorageEvent = StorageEventV1
    else:
      self.StorageSession = StorageSessionV0
      self.StorageAppState = StorageAppStateV0
      self.StorageUserState = StorageUserStateV0
      self.StorageEvent = StorageEventV0


class DatabaseSessionService(BaseSessionService):
  """A session service that uses a database for storage."""

  @overload
  def __init__(
      self,
      db_url: str,
      **kwargs: Any,
  ) -> None:
    """Initializes the database session service with a database URL.

    Args:
      db_url: Database URL string for creating a new engine.
      **kwargs: Additional keyword arguments passed to create_async_engine.
    """

  @overload
  def __init__(
      self,
      *,
      db_engine: AsyncEngine,
  ) -> None:
    """Initializes the database session service with an existing SQLAlchemy AsyncEngine.

    Args:
      db_engine: Existing SQLAlchemy AsyncEngine instance to use.
    """

  def __init__(
      self,
      db_url: str | None = None,
      db_engine: AsyncEngine | None = None,
      **kwargs: Any,
  ) -> None:
    """Initializes the database session service.

    Args:
      db_url: Database URL string for creating a new engine. Mutually exclusive
        with db_engine.
      db_engine: Existing AsyncEngine instance. Mutually exclusive with db_url.
      **kwargs: Additional keyword arguments passed to create_async_engine when
        db_url is provided. Ignored when db_engine is provided.

    Raises:
      ValueError: If neither or both db_url and db_engine are provided, or if
        engine creation fails.
    """
    # Re-importing cannot tell whether the imports above failed: without
    # greenlet, SQLAlchemy 2.1 raises on the first import of its asyncio
    # extension and lets later ones succeed.
    if _sqlalchemy_import_error is not None:
      from ..utils._dependency import missing_extra

      raise missing_extra(
          "sqlalchemy[asyncio]", "db"
      ) from _sqlalchemy_import_error

    if (db_url is None) == (db_engine is None):
      raise ValueError(
          "Exactly one of 'db_url' or 'db_engine' must be provided."
      )

    if db_engine is None:
      self._owns_db_engine = True
      if db_url is None:
        raise ValueError("A database URL is required when no engine is given.")
      try:
        engine_kwargs = dict(kwargs)
        url = make_url(db_url)
        if (
            url.get_backend_name() == _SQLITE_DIALECT
            and url.database == ":memory:"
        ):
          engine_kwargs.setdefault("poolclass", StaticPool)
          connect_args = dict(engine_kwargs.get("connect_args", {}))
          connect_args.setdefault("check_same_thread", False)
          engine_kwargs["connect_args"] = connect_args
        elif url.get_backend_name() != _SQLITE_DIALECT:
          engine_kwargs.setdefault("pool_pre_ping", True)

        poolclass = engine_kwargs.get("poolclass")
        if isinstance(poolclass, type) and issubclass(poolclass, StaticPool):
          # When using StaticPool, exactly one underlying DBAPI connection is
          # shared across all sessions. Disabling automatic rollback on return
          # prevents closing a completed session from rolling back uncommitted
          # transactions concurrently in flight on the same shared connection.
          engine_kwargs.setdefault("pool_reset_on_return", None)

        db_engine = create_async_engine(db_url, **engine_kwargs)
        if db_engine.dialect.name == _SQLITE_DIALECT:
          # Set sqlite pragma to enable foreign keys constraints
          event.listen(db_engine.sync_engine, "connect", _set_sqlite_pragma)
          # A StaticPool shares one connection, which cannot nest transactions.
          if not isinstance(db_engine.pool, StaticPool):
            event.listen(
                db_engine.sync_engine, "begin", _begin_sqlite_write_transaction
            )

      except Exception as e:
        redacted_url = _schema_check_utils._redact_db_url(db_url)
        if isinstance(e, ArgumentError):
          raise ValueError(
              f"Invalid database URL format or argument '{redacted_url}'."
          ) from e
        if isinstance(e, InvalidRequestError):
          backend = make_url(db_url).get_backend_name()
          async_driver = _ASYNC_DRIVER_BY_BACKEND.get(backend)
          message = (
              f"Database URL '{redacted_url}' resolves to a synchronous"
              " driver, but this service requires an asynchronous one."
          )
          if async_driver:
            message += f" Use a '{backend}+{async_driver}://' URL instead."
          raise ValueError(message) from e
        if isinstance(e, ImportError):
          raise ValueError(
              f"Database related module not found for URL '{redacted_url}'."
          ) from e
        raise ValueError(
            f"Failed to create database engine for URL '{redacted_url}'"
        ) from e
    else:
      self._owns_db_engine = False

    self.db_engine: AsyncEngine = db_engine

    # DB session factory method
    self.database_session_factory: async_sessionmaker[
        DatabaseSessionFactory
    ] = async_sessionmaker(bind=self.db_engine, expire_on_commit=False)
    read_only_engine = self.db_engine.execution_options(read_only=True)
    self._read_only_database_session_factory: async_sessionmaker[
        DatabaseSessionFactory
    ] = async_sessionmaker(bind=read_only_engine, expire_on_commit=False)

    # Flag to indicate if tables are created
    self._tables_created = False

    # Lock to ensure thread-safe table creation
    self._table_creation_lock = asyncio.Lock()

    # The current database schema version in use, "None" if not yet checked
    self._db_schema_version: str | None = None

    # In-process locks for appends to one session and for writes to the
    # shared app- and user-state rows.
    self._locks: dict[_LockKey, asyncio.Lock] = {}
    self._lock_ref_count: dict[_LockKey, int] = {}
    self._locks_guard = asyncio.Lock()

  def __init_subclass__(cls, **kwargs: Any) -> None:
    super().__init_subclass__(**kwargs)
    # A batch would bypass this subclass's append_event, so it appends singly.
    if (
        cls.append_event is not DatabaseSessionService.append_event
        and cls.append_events is DatabaseSessionService.append_events
    ):
      setattr(cls, "append_events", BaseSessionService.append_events)

  def _get_schema_classes(self) -> _SchemaClasses:
    return _SchemaClasses(self._db_schema_version)

  def _get_database_session_factory(
      self, *, read_only: bool = False
  ) -> async_sessionmaker[DatabaseSessionFactory]:
    if read_only:
      return self._read_only_database_session_factory
    return self.database_session_factory

  @asynccontextmanager
  async def _rollback_on_exception_session(
      self,
      *,
      read_only: bool = False,
  ) -> AsyncIterator[DatabaseSessionFactory]:
    """Yields a database session with guaranteed rollback on errors.

    On normal exit the caller is responsible for committing; on any exception
    the transaction is explicitly rolled back before the error propagates,
    preventing connection-pool exhaustion from lingering invalid transactions.
    """
    session_factory = self._get_database_session_factory(read_only=read_only)
    async with session_factory() as sql_session:
      try:
        yield sql_session
      except BaseException:
        await sql_session.rollback()
        raise

  def _supports_row_level_locking(self) -> bool:
    return self.db_engine.dialect.name in (
        _MARIADB_DIALECT,
        _MYSQL_DIALECT,
        _POSTGRESQL_DIALECT,
    )

  def _uses_naive_datetime(self) -> bool:
    """Returns whether the active dialect stores datetimes without timezone info.

    These dialects persist timezone-naive DATETIME/TIMESTAMP values, so
    timezone-aware datetimes must have their tzinfo stripped before storage.
    """
    return self.db_engine.dialect.name in _NAIVE_DATETIME_DIALECTS

  @asynccontextmanager
  async def _with_lock(self, lock_key: _LockKey) -> AsyncIterator[None]:
    """Holds the in-process lock for `lock_key`, creating it on first use."""
    async with self._locks_guard:
      lock = self._locks.get(lock_key)
      if lock is None:
        lock = asyncio.Lock()
        self._locks[lock_key] = lock
      # Reference counting keeps lock objects alive while they are in use by
      # concurrent tasks and allows cleanup once all waiters complete.
      self._lock_ref_count[lock_key] = self._lock_ref_count.get(lock_key, 0) + 1

    try:
      async with lock:
        yield
    finally:
      async with self._locks_guard:
        remaining = self._lock_ref_count.get(lock_key, 0) - 1
        # Remove lock bookkeeping after the last waiter exits.
        if remaining <= 0 and not lock.locked():
          self._lock_ref_count.pop(lock_key, None)
          self._locks.pop(lock_key, None)
        else:
          self._lock_ref_count[lock_key] = remaining

  @asynccontextmanager
  async def _with_session_lock(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> AsyncIterator[None]:
    """Serializes event appends for the same session within this process."""
    # Use one lock per logical ADK session to prevent concurrent append_event
    # writes from racing in the same process.
    async with self._with_lock(("session", app_name, user_id, session_id)):
      yield

  @asynccontextmanager
  async def _with_shared_state_locks(
      self,
      *,
      app_name: str,
      user_id: str,
      app_state: bool,
      user_state: bool,
  ) -> AsyncIterator[None]:
    """Serializes writes to the shared app- and user-state rows in this process.

    Writers merge their delta into the stored JSON and write it back, so
    unordered writers drop each other's keys. Dialects without row-level
    locking (SQLite) have only this lock to order them. Take it after any
    session lock; the app lock always precedes the user lock to avoid cycles.
    """
    async with AsyncExitStack() as stack:
      if app_state:
        await stack.enter_async_context(self._with_lock(("app", app_name)))
      if user_state:
        await stack.enter_async_context(
            self._with_lock(("user", app_name, user_id))
        )
      yield

  async def prepare_tables(self) -> None:
    """Ensure database tables are ready for use.

    This method is called lazily before each database operation. It checks the
    DB schema version to use and creates the tables (including setting the
    schema version metadata) if needed.

    It can also be called eagerly right after construction to pay the
    table-creation cost upfront (e.g. during application startup) instead of
    on the first database operation.  It is safe to call more than once and
    is recommended for latency-sensitive applications.

    For existing deployments with large ``events`` tables, operators are
    encouraged to pre-create new schema indexes out-of-band (for example,
    ``CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_events_app_user_session_ts_id
    ON events (app_name, user_id, session_id, timestamp DESC, id DESC)``)
    before rolling out a new version so that index verification during
    ``prepare_tables()`` is a fast no-op.
    """
    # Early return if tables are already created
    if self._tables_created:
      return

    async with self._table_creation_lock:
      # Double-check after acquiring the lock
      if self._tables_created:
        return

      # Check the database schema version and set the _db_schema_version
      if self._db_schema_version is None:
        try:
          async with self.db_engine.connect() as conn:
            self._db_schema_version = await conn.run_sync(
                _schema_check_utils.get_db_schema_version_from_connection
            )
        except Exception as e:
          logger.error("Failed to inspect database tables: %s", e)
          raise

      async with self.db_engine.begin() as conn:
        if self._db_schema_version == _schema_check_utils.LATEST_SCHEMA_VERSION:
          # Uncomment to recreate DB every time
          # await conn.run_sync(BaseV1.metadata.drop_all)
          logger.debug("Using V1 schema tables...")
          await conn.run_sync(_setup_database_schema, BaseV1.metadata)
        else:
          # await conn.run_sync(BaseV0.metadata.drop_all)
          logger.debug("Using V0 schema tables...")
          _session_util.warn_event_fields_not_stored(
              StorageEventV0.stored_event_fields(),
              cause=(
                  "This database uses the legacy schema, which stores an event"
                  " as one column per field"
              ),
              remedy="Migrate the database to the current schema to keep them.",
          )
          await conn.run_sync(_setup_database_schema, BaseV0.metadata)

      if self._db_schema_version == _schema_check_utils.LATEST_SCHEMA_VERSION:
        async with self._rollback_on_exception_session() as sql_session:
          # Check if schema version is set, if not, set it to the latest
          # version
          stmt = select(StorageMetadata).where(
              StorageMetadata.key == _schema_check_utils.SCHEMA_VERSION_KEY
          )
          result = await sql_session.execute(stmt)
          metadata = result.scalars().first()
          if not metadata:
            metadata = StorageMetadata(
                key=_schema_check_utils.SCHEMA_VERSION_KEY,
                value=_schema_check_utils.LATEST_SCHEMA_VERSION,
            )
            sql_session.add(metadata)
            await sql_session.commit()

      self._tables_created = True

  async def _session_matches_storage_revision(
      self,
      *,
      sql_session: DatabaseSessionFactory,
      schema: _SchemaClasses,
      session: Session,
  ) -> bool:
    """Returns whether a marker-less session still matches stored events."""
    if not session.events:
      stmt = (
          select(schema.StorageEvent.id)
          .filter(schema.StorageEvent.app_name == session.app_name)
          .filter(schema.StorageEvent.session_id == session.id)
          .filter(schema.StorageEvent.user_id == session.user_id)
          .limit(1)
      )
      result = await sql_session.execute(stmt)
      return result.scalar_one_or_none() is None

    stmt = (
        select(schema.StorageEvent.id)
        .filter(schema.StorageEvent.app_name == session.app_name)
        .filter(schema.StorageEvent.session_id == session.id)
        .filter(schema.StorageEvent.user_id == session.user_id)
        .order_by(
            schema.StorageEvent.timestamp.desc(), schema.StorageEvent.id.desc()
        )
        .limit(1)
    )
    result = await sql_session.execute(stmt)
    latest_storage_event_id = result.scalar_one_or_none()
    return latest_storage_event_id == session.events[-1].id

  @override
  async def create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
  ) -> Session:
    # 1. Populate states.
    # 2. Build storage session object
    # 3. Add the object to the table
    # 4. Build the session object with generated id
    # 5. Return the session
    await self.prepare_tables()
    has_user_provided_id = bool(session_id)
    if not session_id:
      session_id = platform_uuid.new_uuid()
    schema = self._get_schema_classes()
    use_row_level_locking = self._supports_row_level_locking()

    # Extract state deltas
    state_deltas = _session_util.extract_json_safe_state_delta(state or {})
    app_state_delta = state_deltas["app"]
    user_state_delta = state_deltas["user"]
    session_state = state_deltas["session"]
    has_app_delta = bool(app_state_delta)
    has_user_delta = bool(user_state_delta)

    async with (
        self._with_shared_state_locks(
            app_name=app_name,
            user_id=user_id,
            app_state=has_app_delta,
            user_state=has_user_delta,
        ),
        self._rollback_on_exception_session() as sql_session,
    ):
      if has_user_provided_id:
        existing_session = await sql_session.get(
            schema.StorageSession, (app_name, user_id, session_id)
        )
        if existing_session:
          raise AlreadyExistsError(
              f"Session with id {session_id} already exists."
          )
      # Get or create state rows, handling concurrent insert races. Rows the
      # initial state merges into are locked, as in append_event.
      storage_app_state = await _get_or_create_state(
          sql_session=sql_session,
          state_model=schema.StorageAppState,
          primary_key=app_name,
          defaults={"app_name": app_name, "state": {}},
          use_row_level_locking=use_row_level_locking and has_app_delta,
      )
      storage_user_state = await _get_or_create_state(
          sql_session=sql_session,
          state_model=schema.StorageUserState,
          primary_key=(app_name, user_id),
          defaults={"app_name": app_name, "user_id": user_id, "state": {}},
          use_row_level_locking=use_row_level_locking and has_user_delta,
      )

      # Apply state delta
      if has_app_delta:
        storage_app_state.state.update(app_state_delta)
      if has_user_delta:
        storage_user_state.state.update(user_state_delta)

      # Store the session
      now = datetime.fromtimestamp(platform_time.get_time(), tz=timezone.utc)
      if self._uses_naive_datetime():
        now = now.replace(tzinfo=None)

      storage_session = schema.StorageSession(
          app_name=app_name,
          user_id=user_id,
          id=session_id,
          state=session_state,
          create_time=now,
          update_time=now,
      )
      sql_session.add(storage_session)

      # Merge states for response
      merged_state = _merge_state(
          storage_app_state.state, storage_user_state.state, session_state
      )
      # Call to_session before commit to avoid post-commit lazy-load.
      try:
        await sql_session.flush()
      except IntegrityError:
        # A concurrent caller won the race on this (app_name, user_id,
        # session_id) primary key: the has_user_provided_id check above is
        # not atomic with this insert, so two callers can both pass it and
        # then race the same insert. Same failure mode _get_or_create_state
        # guards against for app_state/user_state; surface the same clean
        # error here instead of letting the raw IntegrityError propagate.
        raise AlreadyExistsError(
            f"Session with id {session_id} already exists."
        )
      session = storage_session.to_session(state=merged_state)
      await sql_session.commit()
    return session

  @override
  async def get_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    await self.prepare_tables()
    # 1. Get the storage session entry from session table
    # 2. Get all the events based on session id and filtering config
    # 3. Convert and return the session
    schema = self._get_schema_classes()
    async with self._rollback_on_exception_session(
        read_only=True
    ) as sql_session:
      storage_session_row = await sql_session.get(
          schema.StorageSession, (app_name, user_id, session_id)
      )
      if storage_session_row is None:
        return None
      storage_session = _require_storage_session(storage_session_row)

      if config and config.num_recent_events == 0:
        # Existence/metadata-only read; skip the events query entirely.
        storage_events: list[_StorageEvent] = []
      else:
        stmt = (
            select(schema.StorageEvent)
            .filter(schema.StorageEvent.app_name == app_name)
            .filter(schema.StorageEvent.session_id == storage_session.id)
            .filter(schema.StorageEvent.user_id == user_id)
        )

        if config and config.after_timestamp is not None:
          after_dt = datetime.fromtimestamp(
              config.after_timestamp, tz=timezone.utc
          )
          if self._uses_naive_datetime():
            after_dt = after_dt.replace(tzinfo=None)
          stmt = stmt.filter(schema.StorageEvent.timestamp >= after_dt)

        # Break timestamp ties on id, matching the ordering the stale-session
        # check uses. Without it the database is free to return tied events in
        # a different order on every read, so a replayed conversation shuffles
        # and `num_recent_events` truncates at an arbitrary point in the tie.
        stmt = stmt.order_by(
            schema.StorageEvent.timestamp.desc(), schema.StorageEvent.id.desc()
        )

        if config and config.num_recent_events is not None:
          stmt = stmt.limit(config.num_recent_events)

        result = await sql_session.execute(stmt)
        storage_events = [
            _require_storage_event(row) for row in result.scalars().all()
        ]

      # Fetch states from storage
      storage_app_state = _optional_storage_app_state(
          await sql_session.get(schema.StorageAppState, app_name)
      )
      storage_user_state = _optional_storage_user_state(
          await sql_session.get(schema.StorageUserState, (app_name, user_id))
      )

      app_state = storage_app_state.state if storage_app_state else {}
      user_state = storage_user_state.state if storage_user_state else {}
      session_state = storage_session.state

      # Merge states
      merged_state = _merge_state(app_state, user_state, session_state)

      # Convert storage session to session
      events = [e.to_event() for e in reversed(storage_events)]
      session = storage_session.to_session(
          state=merged_state,
          events=events,
      )
    return session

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
    await self.prepare_tables()
    schema = self._get_schema_classes()
    async with self._rollback_on_exception_session(
        read_only=True
    ) as sql_session:
      storage_session_cls = schema.StorageSession
      stmt = select(storage_session_cls)
      if not load_session_state:
        stmt = stmt.options(defer(storage_session_cls.state))
      stmt = stmt.filter(storage_session_cls.app_name == app_name)
      if user_id is not None:
        stmt = stmt.filter(storage_session_cls.user_id == user_id)
      update_time = storage_session_cls.update_time

      if cursor is not None:
        # Keyset condition for "comes after the cursor" in this direction.
        # Spelled out instead of a row-value comparison, which not every
        # supported dialect implements.
        cursor_time = datetime.fromtimestamp(
            cursor.last_update_time, tz=timezone.utc
        )
        if self._uses_naive_datetime():
          cursor_time = cursor_time.replace(tzinfo=None)

        after = operator.lt if descending else operator.gt
        at_or_after = operator.le if descending else operator.ge

        stmt = stmt.filter(
            # Redundant with the OR below, but lets the index seek to the
            # cursor instead of scanning every earlier row.
            at_or_after(update_time, cursor_time),
            or_(
                after(update_time, cursor_time),
                and_(
                    update_time == cursor_time,
                    after(storage_session_cls.user_id, cursor.user_id),
                ),
                and_(
                    update_time == cursor_time,
                    storage_session_cls.user_id == cursor.user_id,
                    after(storage_session_cls.id, cursor.session_id),
                ),
            ),
        )

      order_columns = (
          update_time,
          storage_session_cls.user_id,
          storage_session_cls.id,
      )
      stmt = stmt.order_by(*(
          column.desc() if descending else column.asc()
          for column in order_columns
      ))
      if page_size is not None:
        # One extra row tells whether another page follows.
        stmt = stmt.limit(page_size + 1)

      result = await sql_session.execute(stmt)
      rows = [_require_storage_session(row) for row in result.scalars().all()]
      next_page_token = None
      if page_size is not None and len(rows) > page_size:
        rows = rows[:page_size]
        next_page_token = _pagination.encode_page_token(
            app_name=app_name,
            user_id=user_id,
            last_session=rows[-1].to_session(),
            descending=descending,
        )

      # Fetch app state from storage
      app_state: dict[str, Any] = {}
      if load_app_state:
        storage_app_state = _optional_storage_app_state(
            await sql_session.get(schema.StorageAppState, app_name)
        )
        app_state = storage_app_state.state if storage_app_state else {}

      # Fetch user state(s) from storage
      user_states_map: dict[str, dict[str, Any]] = {}
      if not load_user_state:
        pass
      elif user_id is not None:
        storage_user_state = _optional_storage_user_state(
            await sql_session.get(schema.StorageUserState, (app_name, user_id))
        )
        if storage_user_state:
          user_states_map[user_id] = storage_user_state.state
      else:
        user_state_stmt = select(schema.StorageUserState).filter(
            schema.StorageUserState.app_name == app_name
        )
        page_user_ids = {storage_session.user_id for storage_session in rows}
        if (
            page_size is not None
            and 0 < len(page_user_ids) <= _MAX_USER_ID_FILTER
        ):
          # Only the users on this page need their state.
          user_state_stmt = user_state_stmt.filter(
              schema.StorageUserState.user_id.in_(page_user_ids)
          )

        user_state_result = await sql_session.execute(user_state_stmt)
        for storage_user_state_row in user_state_result.scalars().all():
          storage_user_state = _require_storage_user_state(
              storage_user_state_row
          )
          user_states_map[storage_user_state.user_id] = storage_user_state.state

      sessions = []
      for storage_session in rows:
        session_state = storage_session.state if load_session_state else {}
        user_state = user_states_map.get(storage_session.user_id, {})
        merged_state = _pagination.project_state(
            _merge_state(app_state, user_state, session_state),
            include_state_keys,
        )
        sessions.append(storage_session.to_session(state=merged_state))
      return ListSessionsResponse(
          sessions=sessions, next_page_token=next_page_token
      )

  @override
  async def delete_session(
      self, app_name: str, user_id: str, session_id: str
  ) -> None:
    await self.prepare_tables()
    schema = self._get_schema_classes()
    async with self._rollback_on_exception_session() as sql_session:
      delete_events_stmt = delete(schema.StorageEvent).where(
          schema.StorageEvent.app_name == app_name,
          schema.StorageEvent.user_id == user_id,
          schema.StorageEvent.session_id == session_id,
      )
      await sql_session.execute(delete_events_stmt)
      stmt = delete(schema.StorageSession).where(
          schema.StorageSession.app_name == app_name,
          schema.StorageSession.user_id == user_id,
          schema.StorageSession.id == session_id,
      )
      await sql_session.execute(stmt)
      await sql_session.commit()

  @override
  async def get_user_state(
      self, *, app_name: str, user_id: str
  ) -> dict[str, Any]:
    await self.prepare_tables()
    schema = self._get_schema_classes()
    async with self._rollback_on_exception_session(
        read_only=True
    ) as sql_session:
      storage_user_state = _optional_storage_user_state(
          await sql_session.get(schema.StorageUserState, (app_name, user_id))
      )
      if storage_user_state is None:
        return {}
      return dict(storage_user_state.state or {})

  @override
  async def append_event(self, session: Session, event: Event) -> Event:
    if event.partial:
      return event
    return (await self._append_events(session, [event]))[0]

  @override
  async def append_events(
      self, session: Session, events: list[Event]
  ) -> list[Event]:
    """Appends events to a session in one transaction.

    Has the same effect on `session` and the store as calling `append_event`
    for each event, but checks for a stale session once and commits once, so
    the events are stored all or none. Partial events are returned unchanged
    and not stored, as `append_event` does.

    If the events are not stored, `session` and the events are left as they
    were, `temp:` state included, so the same events can be sent again.

    Args:
      session: The session to append events to.
      events: The events to append, in order.

    Returns:
      The processed events in order, matching what `append_event` returns for
      each event.

    Raises:
      StaleSessionError: The session was modified in storage since it was
        loaded. No event is stored.
      SessionNotFoundError: The session is not in storage. No event is stored.
      ValueError: The app or user state row for the session is missing. No
        event is stored.
    """
    return await self._append_events(session, events)

  async def _append_events(
      self, session: Session, events: list[Event]
  ) -> list[Event]:
    """Stores the non-partial events in one transaction, then applies them."""
    # Stored copies drop temp: keys; `session` and the events change only
    # once the store succeeds.
    to_store = [
        _without_temp_delta_state(event)
        for event in events
        if not event.partial
    ]
    if not to_store:
      return list(events)
    await self.prepare_tables()
    await self._store_events(session, to_store)

    processed: list[Event] = []
    for event in events:
      if not event.partial:
        # Apply temp state to in-memory session before trimming, so that
        # subsequent agents within the same invocation can read temp values.
        self._apply_temp_state(session, event)
        event = self._trim_temp_delta_state(event)
        # Also update the in-memory session
        self._commit_event_to_session(session, event)
      processed.append(event)
    return processed

  async def _store_events(
      self, session: Session, to_store: list[Event]
  ) -> None:
    """Stores the events in one transaction, after checking for staleness.

    Raises:
      StaleSessionError: The session was modified in storage since it was
        loaded. No event is stored.
    """

    # 1. Validate the session has not gone stale.
    # 2. Update session attributes based on the events.
    # 3. Store the new events.
    schema = self._get_schema_classes()
    use_row_level_locking = self._supports_row_level_locking()

    # Merged in order, as one append per event would.
    state_deltas: dict[str, dict[str, Any]] = {
        "app": {},
        "user": {},
        "session": {},
    }
    for event in to_store:
      event_deltas = _session_util.extract_json_safe_state_delta(
          event.actions.state_delta if event.actions.state_delta else {}
      )
      for scope, delta in event_deltas.items():
        state_deltas[scope].update(delta)
    has_app_delta = bool(state_deltas["app"])
    has_user_delta = bool(state_deltas["user"])

    async with (
        self._with_session_lock(
            app_name=session.app_name,
            user_id=session.user_id,
            session_id=session.id,
        ),
        self._with_shared_state_locks(
            app_name=session.app_name,
            user_id=session.user_id,
            app_state=has_app_delta,
            user_state=has_user_delta,
        ),
    ):
      async with self._rollback_on_exception_session() as sql_session:
        storage_session_stmt = (
            select(schema.StorageSession)
            .filter(schema.StorageSession.app_name == session.app_name)
            .filter(schema.StorageSession.user_id == session.user_id)
            .filter(schema.StorageSession.id == session.id)
        )
        if use_row_level_locking:
          storage_session_stmt = storage_session_stmt.with_for_update()
        storage_session_result = await sql_session.execute(storage_session_stmt)
        storage_session_row = storage_session_result.scalars().one_or_none()
        if storage_session_row is None:
          raise SessionNotFoundError(f"Session {session.id} not found.")
        storage_session = _require_storage_session(storage_session_row)
        storage_update_time = storage_session.get_update_timestamp()
        storage_update_marker = storage_session.get_update_marker()

        storage_app_state = await _select_required_state(
            sql_session=sql_session,
            state_model=schema.StorageAppState,
            predicates=(schema.StorageAppState.app_name == session.app_name,),
            use_row_level_locking=use_row_level_locking and has_app_delta,
            missing_message=(
                "App state missing for app_name="
                f"{session.app_name!r}. Session state tables should be "
                "initialized by create_session."
            ),
        )
        storage_user_state = await _select_required_state(
            sql_session=sql_session,
            state_model=schema.StorageUserState,
            predicates=(
                schema.StorageUserState.app_name == session.app_name,
                schema.StorageUserState.user_id == session.user_id,
            ),
            use_row_level_locking=use_row_level_locking and has_user_delta,
            missing_message=(
                "User state missing for app_name="
                f"{session.app_name!r}, user_id={session.user_id!r}. "
                "Session state tables should be initialized by "
                "create_session."
            ),
        )

        if session._storage_update_marker is not None:
          # Sessions loaded by DatabaseSessionService carry an exact storage
          # revision marker, so stale-writer detection can use that marker
          # instead of relying on rounded timestamps.
          if session._storage_update_marker != storage_update_marker:
            raise StaleSessionError(_STALE_SESSION_ERROR_MESSAGE)
        elif storage_update_time > session.last_update_time:
          # Backward-compatible fallback for marker-less session objects, such
          # as older in-memory sessions or manually constructed Session values.
          # Only reject when storage has actually advanced beyond the in-memory
          # revision represented by session.events.
          if not await self._session_matches_storage_revision(
              sql_session=sql_session, schema=schema, session=session
          ):
            raise StaleSessionError(_STALE_SESSION_ERROR_MESSAGE)

        # Merge pre-extracted state deltas into storage.
        if has_app_delta:
          storage_app_state.state.update(state_deltas["app"])
        if has_user_delta:
          storage_user_state.state.update(state_deltas["user"])
        if state_deltas["session"]:
          storage_session.state.update(state_deltas["session"])

        # The session's update time is that of its last appended event.
        update_time = datetime.fromtimestamp(
            to_store[-1].timestamp, timezone.utc
        )
        if self._uses_naive_datetime():
          update_time = update_time.replace(tzinfo=None)
        storage_session.update_time = update_time
        for event in to_store:
          sql_session.add(schema.StorageEvent.from_event(session, event))

        # Read revision fields before commit. Post-commit ORM attribute access
        # can lazy-load expired columns and trigger MissingGreenlet with asyncpg
        # when pool_pre_ping is enabled.
        last_update_time = storage_session.get_update_timestamp()
        storage_update_marker = storage_session.get_update_marker()
        await sql_session.commit()

        session.last_update_time = last_update_time
        session._storage_update_marker = storage_update_marker

  async def close(self) -> None:
    """Disposes the SQLAlchemy engine and closes pooled connections."""
    if self._owns_db_engine:
      await self.db_engine.dispose()

  async def __aenter__(self) -> DatabaseSessionService:
    """Enters the async context manager and returns this service."""
    return self

  async def __aexit__(
      self,
      exc_type: type[BaseException] | None,
      exc_val: BaseException | None,
      exc_tb: TracebackType | None,
  ) -> None:
    """Exits the async context manager and closes the service."""
    await self.close()
