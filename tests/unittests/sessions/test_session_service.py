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

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from datetime import timezone
import enum
import gc
import importlib
import inspect
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import threading
import time
from typing import Any
from unittest import mock
import warnings
import weakref

from google.adk.errors import StaleSessionError
from google.adk.errors.already_exists_error import AlreadyExistsError
from google.adk.errors.session_not_found_error import SessionNotFoundError
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.features import FeatureName
from google.adk.features import override_feature_enabled
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.sessions import database_session_service
from google.adk.sessions import in_memory_session_service
from google.adk.sessions._session_util import StoredEventIds
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.schemas import v0
from google.adk.sessions.schemas import v1
from google.adk.sessions.schemas.shared import DynamicJSON
from google.adk.sessions.schemas.v0 import DynamicPickleType
from google.adk.sessions.schemas.v1 import StorageSession
from google.adk.sessions.session import Session
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types
import pytest
from sqlalchemy import delete
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy import select
from sqlalchemy import text
from sqlalchemy import update
from sqlalchemy.exc import ArgumentError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import InvalidRequestError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool

# Tests below that take `session_service` run once per backend registered in
# _conformance; each states a behavior every backend owes its callers.
from . import _conformance
from ._conformance import session_service  # noqa: F401


def test_get_session_config_rejects_negative_num_recent_events():
  """A negative recent-event limit is rejected at configuration time."""
  with pytest.raises(ValueError, match='greater than or equal to 0'):
    GetSessionConfig(num_recent_events=-1)
  assert GetSessionConfig(num_recent_events=None).num_recent_events is None


class SessionServiceType(enum.Enum):
  IN_MEMORY = 'IN_MEMORY'
  DATABASE = 'DATABASE'
  SQLITE = 'SQLITE'


def get_session_service(
    service_type: SessionServiceType = SessionServiceType.IN_MEMORY,
    tmp_path=None,
):
  """Creates a session service for testing."""
  if service_type == SessionServiceType.DATABASE:
    return DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  if service_type == SessionServiceType.SQLITE:
    return SqliteSessionService(str(tmp_path / 'sqlite.db'))
  return InMemorySessionService()


def test_recorded_divergences_name_a_contract_test():
  """A divergence keyed on anything else silently excuses no backend."""
  contract_tests = {}
  for module_name in _conformance.CONTRACT_TEST_MODULES:
    module = importlib.import_module(f'.{module_name}', __package__)
    contract_tests.update(vars(module))
  for backend in _conformance.BACKENDS:
    for test_name in backend.divergences:
      test_function = contract_tests.get(test_name)
      assert test_function is not None, (
          f'{backend.name} records a divergence for {test_name}, which is not'
          ' a contract test'
      )
      parameters = inspect.signature(test_function).parameters
      assert 'session_service' in parameters, (
          f'{backend.name} records a divergence for {test_name}, which does'
          ' not take the shared contract fixture'
      )


def test_database_session_service_enables_pool_pre_ping_by_default():
  captured_kwargs = {}

  def fake_create_async_engine(_db_url: str, **kwargs):
    captured_kwargs.update(kwargs)
    fake_engine = mock.Mock()
    fake_engine.dialect.name = 'postgresql'
    fake_engine.sync_engine = mock.Mock()
    return fake_engine

  with mock.patch.object(
      database_session_service,
      'create_async_engine',
      side_effect=fake_create_async_engine,
  ):
    database_session_service.DatabaseSessionService(
        'postgresql+psycopg2://user:pass@localhost:5432/db'
    )

  assert captured_kwargs.get('pool_pre_ping') is True


def test_database_session_service_disables_pool_reset_on_return_for_static_pool():
  """StaticPool shares a single connection, so reset_on_return must be disabled."""
  captured_kwargs = {}

  def fake_create_async_engine(_db_url: str, **kwargs):
    captured_kwargs.update(kwargs)
    fake_engine = mock.Mock()
    fake_engine.dialect.name = 'sqlite'
    fake_engine.sync_engine = mock.Mock()
    return fake_engine

  with (
      mock.patch.object(
          database_session_service,
          'create_async_engine',
          side_effect=fake_create_async_engine,
      ),
      mock.patch.object(database_session_service.event, 'listen'),
  ):
    database_session_service.DatabaseSessionService(
        'sqlite+aiosqlite:///:memory:'
    )

  assert captured_kwargs.get('poolclass') is StaticPool
  assert captured_kwargs.get('pool_reset_on_return') is None


def test_database_session_service_respects_custom_pool_reset_on_return_for_static_pool():
  """Explicit pool_reset_on_return is respected even when StaticPool is used."""
  captured_kwargs = {}

  def fake_create_async_engine(_db_url: str, **kwargs):
    captured_kwargs.update(kwargs)
    fake_engine = mock.Mock()
    fake_engine.dialect.name = 'sqlite'
    fake_engine.sync_engine = mock.Mock()
    return fake_engine

  with (
      mock.patch.object(
          database_session_service,
          'create_async_engine',
          side_effect=fake_create_async_engine,
      ),
      mock.patch.object(database_session_service.event, 'listen'),
  ):
    database_session_service.DatabaseSessionService(
        'sqlite+aiosqlite:///:memory:',
        pool_reset_on_return='commit',
    )

  assert captured_kwargs.get('pool_reset_on_return') == 'commit'


@pytest.mark.parametrize('decorator', [DynamicJSON, DynamicPickleType])
def test_session_type_decorators_opt_into_statement_cache(decorator):
  """Session TypeDecorators must declare cache_ok to stay cacheable.

  SQLAlchemy discards the cache key of any statement whose traversal reaches a
  TypeDecorator that has not set cache_ok, and warns while doing so. Both types
  qualify: neither defines __init__, so the key is the bare class, and every
  method branches only on the dialect, which the compiled cache already keys on.
  """
  assert decorator.__dict__.get('cache_ok') is True
  assert decorator()._static_cache_key == (decorator,)


def test_dynamic_json_column_statement_is_cacheable():
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    cache_key = select(StorageSession.state)._generate_cache_key()

  assert cache_key is not None
  assert not [w for w in caught if 'cache_ok' in str(w.message)]


@pytest.mark.parametrize(
    'dialect_name', ['sqlite', 'postgresql', 'mysql', 'mariadb', 'mssql']
)
def test_database_session_service_uses_naive_datetime_for_dialect(dialect_name):
  """Verifies dialects that store DATETIME WITHOUT TIME ZONE are treated as naive.

  SQLite, PostgreSQL, MySQL, MariaDB, and MSSQL all store DATETIME/TIMESTAMP
  WITHOUT TIME ZONE, so create_session must strip tzinfo before storing.
  Otherwise the marker produced by create_session (with +00:00) mismatches the
  marker read back from storage (without +00:00), triggering a false stale-writer
  error on the first append_event after create_session.

  This exercises the production decision (_uses_naive_datetime) directly rather
  than re-implementing the strip logic, so it actually guards create_session.
  """
  fake_engine = mock.Mock()
  fake_engine.dialect.name = dialect_name
  fake_engine.sync_engine = mock.Mock()

  service = DatabaseSessionService(db_engine=fake_engine)

  assert service._uses_naive_datetime() is True


def test_database_session_service_keeps_timezone_for_spanner():
  """Spanner's TIMESTAMP is timezone-aware, so tzinfo must be preserved."""
  fake_engine = mock.Mock()
  fake_engine.dialect.name = 'spanner+spanner'
  fake_engine.sync_engine = mock.Mock()

  service = DatabaseSessionService(db_engine=fake_engine)

  assert service._uses_naive_datetime() is False


def test_database_session_service_respects_pool_pre_ping_override():
  captured_kwargs = {}

  def fake_create_async_engine(_db_url: str, **kwargs):
    captured_kwargs.update(kwargs)
    fake_engine = mock.Mock()
    fake_engine.dialect.name = 'postgresql'
    fake_engine.sync_engine = mock.Mock()
    return fake_engine

  with mock.patch.object(
      database_session_service,
      'create_async_engine',
      side_effect=fake_create_async_engine,
  ):
    database_session_service.DatabaseSessionService(
        'postgresql+psycopg2://user:pass@localhost:5432/db',
        pool_pre_ping=False,
    )

  assert captured_kwargs.get('pool_pre_ping') is False


def test_database_session_service_creates_read_only_engine_for_spanner():
  captured_binds = []
  fake_engine = mock.Mock()
  fake_engine.dialect.name = 'spanner+spanner'
  fake_engine.sync_engine = mock.Mock()
  read_only_engine = mock.Mock()
  fake_engine.execution_options.return_value = read_only_engine

  def fake_async_sessionmaker(*, bind, expire_on_commit, **kwargs):
    del expire_on_commit
    del kwargs
    captured_binds.append(bind)
    return mock.Mock()

  with (
      mock.patch.object(
          database_session_service,
          'create_async_engine',
          return_value=fake_engine,
      ),
      mock.patch.object(
          database_session_service,
          'async_sessionmaker',
          side_effect=fake_async_sessionmaker,
      ),
  ):
    database_session_service.DatabaseSessionService(
        'spanner+spanner:///projects/test/instances/test/databases/test'
    )

  assert captured_binds == [fake_engine, read_only_engine]
  fake_engine.execution_options.assert_called_once_with(read_only=True)


def test_database_session_service_creates_read_only_engine_for_other_dialects():
  captured_binds = []
  fake_engine = mock.Mock()
  fake_engine.dialect.name = 'postgresql'
  fake_engine.sync_engine = mock.Mock()
  read_only_engine = mock.Mock()
  fake_engine.execution_options.return_value = read_only_engine

  def fake_async_sessionmaker(*, bind, expire_on_commit, **kwargs):
    del expire_on_commit
    del kwargs
    captured_binds.append(bind)
    return mock.Mock()

  with (
      mock.patch.object(
          database_session_service,
          'create_async_engine',
          return_value=fake_engine,
      ),
      mock.patch.object(
          database_session_service,
          'async_sessionmaker',
          side_effect=fake_async_sessionmaker,
      ),
  ):
    database_session_service.DatabaseSessionService(
        'postgresql+psycopg2://user:pass@localhost:5432/db'
    )

  assert captured_binds == [fake_engine, read_only_engine]
  fake_engine.execution_options.assert_called_once_with(read_only=True)


@pytest.mark.asyncio
async def test_sqlite_session_service_accepts_sqlite_urls(
    tmp_path, monkeypatch
):
  monkeypatch.chdir(tmp_path)

  service = SqliteSessionService('sqlite+aiosqlite:///./sessions.db')
  await service.create_session(app_name='app', user_id='user')
  assert (tmp_path / 'sessions.db').exists()

  service = SqliteSessionService('sqlite:///./sessions2.db')
  await service.create_session(app_name='app', user_id='user')
  assert (tmp_path / 'sessions2.db').exists()


@pytest.mark.asyncio
async def test_sqlite_session_service_preserves_uri_query_parameters(
    tmp_path, monkeypatch
):
  monkeypatch.chdir(tmp_path)
  db_path = tmp_path / 'readonly.db'
  with sqlite3.connect(db_path) as conn:
    conn.execute('CREATE TABLE IF NOT EXISTS t (id INTEGER)')
    conn.commit()

  service = SqliteSessionService(f'sqlite+aiosqlite:///{db_path}?mode=ro')
  # `mode=ro` opens the DB read-only; schema creation should fail.
  with pytest.raises(sqlite3.OperationalError, match=r'readonly'):
    await service.create_session(app_name='app', user_id='user')


@pytest.mark.asyncio
async def test_sqlite_session_service_accepts_absolute_sqlite_urls(tmp_path):
  abs_db_path = tmp_path / 'absolute.db'
  abs_url = 'sqlite+aiosqlite:////' + str(abs_db_path).lstrip('/')
  service = SqliteSessionService(abs_url)
  await service.create_session(app_name='app', user_id='user')
  assert abs_db_path.exists()


@pytest.mark.parametrize(
    'db_path', [':memory:', '', 'sqlite:///', 'sqlite:///:memory:']
)
async def test_sqlite_session_service_memory_db_path_keeps_sessions_and_events(
    db_path: str,
) -> None:
  """SqliteSessionService retains in-memory and empty-path databases across operations."""
  threads_before = set(threading.enumerate())
  session_service = SqliteSessionService(db_path=db_path)
  try:
    session = await session_service.create_session(
        app_name='app', user_id='user', session_id='session', state={'count': 0}
    )
    event = Event(
        author='agent',
        invocation_id='invocation',
        actions=EventActions(state_delta={'count': 1}),
    )
    await session_service.append_event(session, event)

    stored_session = await session_service.get_session(
        app_name='app', user_id='user', session_id=session.id
    )

    new_threads = set(threading.enumerate()) - threads_before
    assert new_threads
    assert all(thread.daemon for thread in new_threads)
    assert stored_session is not None
    assert stored_session.state == {'count': 1}
    assert [stored_event.id for stored_event in stored_session.events] == [
        event.id
    ]

    await session_service.close()
    assert (
        await session_service.get_session(
            app_name='app', user_id='user', session_id=session.id
        )
        is None
    )
  finally:
    await session_service.close()


async def test_sqlite_session_service_memory_rolls_back_failed_operation() -> (
    None
):
  """Failed operations on a shared in-memory connection roll back partial state writes."""
  session_service = SqliteSessionService(db_path=':memory:')
  try:
    session = await session_service.create_session(
        app_name='app',
        user_id='user',
        session_id='session',
        state={'app:a': 1, 'user:u': 1, 's': 1},
    )
    event = Event(id='event-1', author='agent', invocation_id='inv-1')
    await session_service.append_event(session, event)

    duplicate_event = Event(
        id='event-1',
        author='agent',
        invocation_id='inv-2',
        actions=EventActions(state_delta={'app:a': 99, 'user:u': 99, 's': 99}),
    )
    with pytest.raises(sqlite3.IntegrityError):
      await session_service.append_event(session, duplicate_event)

    await session_service.create_session(
        app_name='app', user_id='user', session_id='other'
    )
    stored_session = await session_service.get_session(
        app_name='app', user_id='user', session_id='session'
    )

    assert stored_session is not None
    assert stored_session.state == {'app:a': 1, 'user:u': 1, 's': 1}
  finally:
    await session_service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('list_only', [False, True], ids=['get', 'list'])
async def test_sqlite_session_reads_one_revision(
    tmp_path: Path, list_only: bool
) -> None:
  db_path = tmp_path / 'sessions.db'
  service = SqliteSessionService(str(db_path))
  initial = {'step': 0, 'app:step': 0, 'user:step': 0}
  updated = dict.fromkeys(initial, 1)
  session = await service.create_session(
      app_name='app', user_id='user', state=initial
  )
  # WAL lets a second connection commit while the read transaction stays open.
  conn = sqlite3.connect(db_path)
  try:
    conn.execute('PRAGMA journal_mode=WAL')
  finally:
    conn.close()

  event = Event(
      author='agent',
      invocation_id='inv',
      actions=EventActions(state_delta=updated),
  )
  get_app_state = service._get_app_state

  async def append_then_read_app_state(db, app_name):
    await service.append_event(session, event)
    return await get_app_state(db, app_name)

  with mock.patch.object(service, '_get_app_state', append_then_read_app_state):
    if list_only:
      [snapshot] = (
          await service.list_sessions(app_name='app', user_id='user')
      ).sessions
    else:
      snapshot = await service.get_session(
          app_name='app', user_id='user', session_id=session.id
      )

  assert snapshot is not None
  assert snapshot.state == initial
  assert snapshot.events == []
  latest = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  assert latest is not None
  assert latest.state == updated
  assert latest.events == [event]


@pytest.mark.asyncio
@pytest.mark.parametrize('list_only', [False, True], ids=['get', 'list'])
async def test_sqlite_append_waits_for_read_in_default_journal_mode(
    tmp_path: Path, list_only: bool
) -> None:
  """In rollback journal mode an append commits once the read has finished."""
  db_path = tmp_path / 'sessions.db'
  service = SqliteSessionService(str(db_path))
  initial = {'step': 0, 'app:step': 0, 'user:step': 0}
  updated = dict.fromkeys(initial, 1)
  session = await service.create_session(
      app_name='app', user_id='user', state=initial
  )
  conn = sqlite3.connect(db_path)
  try:
    assert conn.execute('PRAGMA journal_mode').fetchone() == ('delete',)
  finally:
    conn.close()

  event = Event(
      author='agent',
      invocation_id='inv',
      actions=EventActions(state_delta=updated),
  )
  get_app_state = service._get_app_state
  appends = []

  async def start_append_then_read_app_state(db, app_name):
    appends.append(asyncio.create_task(service.append_event(session, event)))
    await asyncio.wait(appends, timeout=0.2)
    # The append cannot commit while this read holds its shared lock.
    assert not appends[0].done()
    return await get_app_state(db, app_name)

  with mock.patch.object(
      service, '_get_app_state', start_append_then_read_app_state
  ):
    if list_only:
      [snapshot] = (
          await service.list_sessions(app_name='app', user_id='user')
      ).sessions
    else:
      snapshot = await service.get_session(
          app_name='app', user_id='user', session_id=session.id
      )

  assert snapshot is not None
  assert snapshot.state == initial
  assert snapshot.events == []
  [append] = appends
  assert await append == event
  latest = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  assert latest is not None
  assert latest.state == updated
  assert latest.events == [event]


@pytest.mark.asyncio
async def test_sqlite_session_service_rejects_concurrent_stale_writer(
    tmp_path: Path,
) -> None:
  """Only one of two concurrent appends from copies of a session commits."""
  service = SqliteSessionService(str(tmp_path / 'sessions.db'))
  session = await service.create_session(app_name='app', user_id='user')
  session_1 = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  session_2 = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )

  results = await asyncio.gather(
      service.append_event(
          session_1, Event(invocation_id='inv1', author='user')
      ),
      service.append_event(
          session_2, Event(invocation_id='inv2', author='user')
      ),
      return_exceptions=True,
  )

  errors = [result for result in results if isinstance(result, Exception)]
  assert len(errors) == 1
  assert isinstance(errors[0], StaleSessionError)


@pytest.mark.asyncio
async def test_sqlite_append_event_waits_for_write_lock_held_past_5_seconds(
    tmp_path: Path,
) -> None:
  """An append waits for another writer instead of failing as locked."""
  db_path = tmp_path / 'sessions.db'
  service = SqliteSessionService(str(db_path))
  session = await service.create_session(app_name='app', user_id='user')
  writer = sqlite3.connect(db_path, isolation_level=None)
  try:
    writer.execute('BEGIN IMMEDIATE')

    async def release_lock() -> None:
      await asyncio.sleep(5.5)
      writer.rollback()

    await asyncio.gather(
        service.append_event(
            session, Event(invocation_id='inv', author='user')
        ),
        release_lock(),
    )
  finally:
    writer.close()

  stored = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  assert [event.invocation_id for event in stored.events] == ['inv']


@pytest.mark.asyncio
async def test_sqlite_stale_append_releases_reused_connection() -> None:
  """A rejected append leaves no open transaction on a reused connection."""

  class _ReusedConnectionService(SqliteSessionService):

    @asynccontextmanager
    async def _get_db_connection(self):
      if self._memory_conn is None:
        async with super()._get_db_connection():
          pass
      yield self._memory_conn

  service = _ReusedConnectionService(db_path=':memory:')
  try:
    session = await service.create_session(app_name='app', user_id='user')
    stale_session = await service.get_session(
        app_name='app', user_id='user', session_id=session.id
    )
    await service.append_event(
        session, Event(invocation_id='inv1', author='user')
    )

    with pytest.raises(StaleSessionError):
      await service.append_event(
          stale_session, Event(invocation_id='inv2', author='user')
      )
    assert not service._memory_conn.in_transaction

    duplicate = Event(id='dup', invocation_id='inv3', author='user')
    await service.append_event(session, duplicate)
    with pytest.raises(sqlite3.IntegrityError):
      await service.append_event(session, duplicate)
    assert not service._memory_conn.in_transaction

    await service.append_event(
        session, Event(invocation_id='inv4', author='user')
    )
  finally:
    await service.close()


async def test_sqlite_append_events_stores_nothing_when_one_event_fails(
    tmp_path: Path,
) -> None:
  """A batch with an event that cannot be stored changes nothing."""
  service = SqliteSessionService(str(tmp_path / 'sessions.db'))
  session = await service.create_session(app_name='app', user_id='user')
  stored_before = Event(
      id='dup',
      invocation_id='inv',
      author='user',
      actions=EventActions(state_delta={'s': 1, 'temp:t': 1}),
  )
  same_id = Event(id='dup', invocation_id='inv', author='user')

  with pytest.raises(sqlite3.IntegrityError):
    await service.append_events(session, [stored_before, same_id])

  stored = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  assert not stored.events
  assert not stored.state
  assert not session.events
  assert not session.state
  assert stored_before.actions.state_delta == {'s': 1, 'temp:t': 1}
  assert session.last_update_time == stored.last_update_time


async def test_sqlite_append_event_leaves_session_and_event_unchanged_on_failure(
    tmp_path: Path,
) -> None:
  """A failed single append leaves session state and event delta untouched."""
  service = SqliteSessionService(str(tmp_path / 'sessions.db'))
  session = await service.create_session(app_name='app', user_id='user')
  await service.append_event(
      session, Event(id='dup', invocation_id='inv', author='user')
  )
  last_update_time = session.last_update_time
  failed = Event(
      id='dup',
      invocation_id='inv',
      author='user',
      timestamp=last_update_time + 1.0,
      actions=EventActions(state_delta={'s': 1, 'temp:t': 1}),
  )

  with pytest.raises(sqlite3.IntegrityError):
    await service.append_event(session, failed)

  assert not session.state
  assert [event.id for event in session.events] == ['dup']
  assert session.last_update_time == last_update_time
  assert failed.actions.state_delta == {'s': 1, 'temp:t': 1}


async def test_sqlite_append_events_matches_appending_each_event(
    tmp_path: Path,
) -> None:
  """A batch stores the same events, state and update time as single appends."""

  def batch(base: float) -> list[Event]:
    return [
        Event(
            id='e1',
            invocation_id='inv',
            author='user',
            timestamp=base + 1.0,
            actions=EventActions(
                state_delta={
                    'app:a': 1,
                    'app:over': 1,
                    'user:u': 1,
                    'user:over': 1,
                    's': 1,
                    'over': 1,
                    'temp:t': 1,
                    'temp:over': 1,
                }
            ),
        ),
        Event(
            id='e2',
            invocation_id='inv',
            author='agent',
            timestamp=base + 2.0,
            partial=True,
            actions=EventActions(
                state_delta={
                    'app:over': 99,
                    'user:over': 99,
                    'over': 99,
                    'temp:over': 99,
                }
            ),
        ),
        Event(
            id='e3',
            invocation_id='inv',
            author='agent',
            timestamp=base + 3.0,
            actions=EventActions(
                state_delta={
                    'app:over': 2,
                    'user:over': None,
                    'over': 2,
                    'temp:over': 2,
                }
            ),
        ),
        Event(
            id='e4', invocation_id='inv', author='agent', timestamp=base + 4.0
        ),
    ]

  db_path = tmp_path / 'sessions.db'
  service = SqliteSessionService(str(db_path))
  single = await service.create_session(app_name='single_app', user_id='single')
  batched = await service.create_session(
      app_name='batched_app', user_id='batched'
  )
  base = max(single.last_update_time, batched.last_update_time)

  await BaseSessionService.append_events(service, single, batch(base))
  returned = await service.append_events(batched, batch(base))

  stored_single = await service.get_session(
      app_name='single_app', user_id='single', session_id=single.id
  )
  stored_batched = await service.get_session(
      app_name='batched_app', user_id='batched', session_id=batched.id
  )
  assert [event.id for event in returned] == ['e1', 'e2', 'e3', 'e4']
  assert [event.id for event in stored_batched.events] == ['e1', 'e3', 'e4']
  assert stored_batched.events[0].actions.state_delta == {
      'app:a': 1,
      'app:over': 1,
      'user:u': 1,
      'user:over': 1,
      's': 1,
      'over': 1,
  }
  assert stored_batched.events[1].actions.state_delta == {
      'app:over': 2,
      'user:over': None,
      'over': 2,
  }
  assert stored_batched.events == stored_single.events
  assert stored_batched.state == {
      'app:a': 1,
      'app:over': 2,
      'user:u': 1,
      'user:over': None,
      's': 1,
      'over': 2,
  }
  assert stored_single.state == stored_batched.state
  assert stored_batched.last_update_time == base + 4.0
  assert stored_single.last_update_time == base + 4.0
  assert batched.events == single.events
  assert batched.state == {
      'app:a': 1,
      'app:over': 2,
      'user:u': 1,
      'user:over': None,
      's': 1,
      'over': 2,
      'temp:t': 1,
      'temp:over': 2,
  }
  assert single.state == batched.state
  assert batched.last_update_time == base + 4.0
  with sqlite3.connect(db_path) as conn:
    assert conn.execute(
        'SELECT app_name, update_time FROM app_states ORDER BY app_name'
    ).fetchall() == [('batched_app', base + 3.0), ('single_app', base + 3.0)]
    assert conn.execute(
        'SELECT app_name, update_time FROM user_states ORDER BY app_name'
    ).fetchall() == [('batched_app', base + 3.0), ('single_app', base + 3.0)]


class _RecordingAppendEventMixin:
  """Adds an append_event that records each event id."""

  def __init__(self, db_path: str) -> None:
    super().__init__(db_path)
    self.appended_ids: list[str] = []

  async def append_event(self, session: Session, event: Event) -> Event:
    self.appended_ids.append(event.id)
    return await super().append_event(session, event)


class _MixinAppendEventService(
    _RecordingAppendEventMixin, SqliteSessionService
):
  """Gets its append_event from a mixin."""


async def test_sqlite_append_events_calls_subclass_append_event_per_event(
    tmp_path: Path,
) -> None:
  """A subclass's append_event, here from a mixin, sees every batched event."""
  service = _MixinAppendEventService(str(tmp_path / 'sessions.db'))
  session = await service.create_session(app_name='app', user_id='user')

  await service.append_events(
      session,
      [
          Event(id='e1', invocation_id='inv', author='user'),
          Event(id='e2', invocation_id='inv', author='user'),
      ],
  )

  assert service.appended_ids == ['e1', 'e2']


@pytest.mark.parametrize(
    ('store', 'url_prefix'),
    [
        (SqliteSessionService, ''),
        (DatabaseSessionService, 'sqlite+aiosqlite:///'),
    ],
    ids=['sqlite', 'database'],
)
async def test_subclass_overriding_append_events_keeps_its_own(
    store: type[BaseSessionService], url_prefix: str, tmp_path: Path
) -> None:
  """A subclass overriding both methods keeps its append_events and batches."""

  class _BatchingService(_RecordingAppendEventMixin, store):

    async def append_events(
        self, session: Session, events: list[Event]
    ) -> list[Event]:
      self.appended_ids.append('batch')
      return await super().append_events(session, events)

  service = _BatchingService(f"{url_prefix}{tmp_path / 'sessions.db'}")
  session = await service.create_session(app_name='app', user_id='user')

  await service.append_events(
      session,
      [
          Event(id='e1', invocation_id='inv', author='user'),
          Event(id='e2', invocation_id='inv', author='user'),
      ],
  )

  assert service.appended_ids == ['batch']
  await service.close()


@pytest.mark.asyncio
async def test_get_empty_session(session_service):
  assert not await session_service.get_session(
      app_name='my_app', user_id='test_user', session_id='123'
  )


@pytest.mark.asyncio
async def test_database_session_service_get_session_uses_read_only_factory():
  async with DatabaseSessionService('sqlite+aiosqlite:///:memory:') as service:
    service.prepare_tables = mock.AsyncMock()

    read_only_session = mock.AsyncMock()
    read_only_session.get = mock.AsyncMock(return_value=None)

    @asynccontextmanager
    async def fake_read_only_session():
      yield read_only_session

    service.database_session_factory = mock.Mock(
        side_effect=AssertionError('write session factory should not be used')
    )
    service._read_only_database_session_factory = mock.Mock(
        return_value=fake_read_only_session()
    )

    session = await service.get_session(
        app_name='my_app', user_id='test_user', session_id='123'
    )

    assert session is None
    service._read_only_database_session_factory.assert_called_once_with()
  service.database_session_factory.assert_not_called()

  await service.close()


@pytest.mark.asyncio
async def test_database_session_service_list_sessions_uses_read_only_factory():
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  service.prepare_tables = mock.AsyncMock()

  read_only_session = mock.AsyncMock()
  empty_result = mock.Mock()
  empty_result.scalars.return_value.all.return_value = []
  read_only_session.execute = mock.AsyncMock(return_value=empty_result)
  read_only_session.get = mock.AsyncMock(return_value=None)

  @asynccontextmanager
  async def fake_read_only_session():
    yield read_only_session

  service.database_session_factory = mock.Mock(
      side_effect=AssertionError('write session factory should not be used')
  )
  service._read_only_database_session_factory = mock.Mock(
      return_value=fake_read_only_session()
  )

  response = await service.list_sessions(app_name='my_app', user_id='test_user')

  assert response.sessions == []
  service._read_only_database_session_factory.assert_called_once_with()
  service.database_session_factory.assert_not_called()

  await service.close()


@pytest.mark.asyncio
async def test_create_get_session(session_service):
  app_name = 'my_app'
  user_id = 'test_user'
  state = {'key': 'value'}

  session = await session_service.create_session(
      app_name=app_name, user_id=user_id, state=state
  )
  assert session.app_name == app_name
  assert session.user_id == user_id
  assert session.id
  assert session.state == state
  assert session.last_update_time <= time.time()

  got_session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert got_session == session
  assert got_session.last_update_time <= time.time()

  session_id = session.id
  await session_service.delete_session(
      app_name=app_name, user_id=user_id, session_id=session_id
  )

  assert (
      await session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session.id
      )
      is None
  )


@pytest.mark.asyncio
async def test_create_and_list_sessions(session_service):
  app_name = 'my_app'
  user_id = 'test_user'

  session_ids = ['session' + str(i) for i in range(5)]
  for session_id in session_ids:
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state={'key': 'value' + session_id},
    )

  list_sessions_response = await session_service.list_sessions(
      app_name=app_name, user_id=user_id
  )
  sessions = list_sessions_response.sessions
  assert len(sessions) == len(session_ids)
  assert {s.id for s in sessions} == set(session_ids)
  for session in sessions:
    assert session.state == {'key': 'value' + session.id}


@pytest.mark.asyncio
async def test_database_session_service_list_sessions_orders_by_update_time_then_id():
  """Database list_sessions returns least-active sessions first, with stable ties."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    app_name = 'my_app'
    user_id = 'test_user'
    session_ids = ['orphan', 'active_b', 'middle', 'active_a']
    for session_id in session_ids:
      await service.create_session(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
      )

    schema = service._get_schema_classes()
    create_times = {
        'active_b': datetime(2026, 1, 1, tzinfo=timezone.utc),
        'middle': datetime(2026, 1, 2, tzinfo=timezone.utc),
        'active_a': datetime(2026, 1, 3, tzinfo=timezone.utc),
        'orphan': datetime(2026, 1, 4, tzinfo=timezone.utc),
    }
    update_times = {
        'orphan': datetime(2026, 1, 1, tzinfo=timezone.utc),
        'middle': datetime(2026, 1, 2, tzinfo=timezone.utc),
        'active_a': datetime(2026, 1, 3, tzinfo=timezone.utc),
        'active_b': datetime(2026, 1, 3, tzinfo=timezone.utc),
    }
    async with service.database_session_factory() as sql_session:
      for session_id, create_time in create_times.items():
        await sql_session.execute(
            update(schema.StorageSession)
            .where(schema.StorageSession.app_name == app_name)
            .where(schema.StorageSession.user_id == user_id)
            .where(schema.StorageSession.id == session_id)
            .values(
                create_time=create_time,
                update_time=update_times[session_id],
            )
        )
      await sql_session.commit()

    response = await service.list_sessions(app_name=app_name, user_id=user_id)

    assert [session.id for session in response.sessions] == [
        'orphan',
        'middle',
        'active_a',
        'active_b',
    ]
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_list_sessions_ordered_by_last_update_time(session_service):
  app_name = 'my_app'
  user_id = 'test_user'

  for session_id in ('a', 'b', 'c'):
    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

  # Make the oldest session the most recently active one.
  session_a = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id='a'
  )
  await asyncio.sleep(0.01)
  await session_service.append_event(
      session=session_a,
      event=Event(invocation_id='invocation', author='user'),
  )

  list_sessions_response = await session_service.list_sessions(
      app_name=app_name, user_id=user_id
  )
  assert [s.id for s in list_sessions_response.sessions] == ['b', 'c', 'a']


@pytest.mark.asyncio
async def test_list_sessions_all_users(session_service):
  app_name = 'my_app'
  user_id_1 = 'user1'
  user_id_2 = 'user2'

  await session_service.create_session(
      app_name=app_name,
      user_id=user_id_1,
      session_id='session1a',
      state={'key': 'value1a'},
  )
  await session_service.create_session(
      app_name=app_name,
      user_id=user_id_1,
      session_id='session1b',
      state={'key': 'value1b'},
  )
  await session_service.create_session(
      app_name=app_name,
      user_id=user_id_2,
      session_id='session2a',
      state={'key': 'value2a'},
  )

  # List sessions for user1 - should contain merged state
  list_sessions_response_1 = await session_service.list_sessions(
      app_name=app_name, user_id=user_id_1
  )
  sessions_1 = list_sessions_response_1.sessions
  assert len(sessions_1) == 2
  sessions_1_map = {s.id: s for s in sessions_1}
  assert sessions_1_map['session1a'].state == {'key': 'value1a'}
  assert sessions_1_map['session1b'].state == {'key': 'value1b'}

  # List sessions for user2 - should contain merged state
  list_sessions_response_2 = await session_service.list_sessions(
      app_name=app_name, user_id=user_id_2
  )
  sessions_2 = list_sessions_response_2.sessions
  assert len(sessions_2) == 1
  assert sessions_2[0].id == 'session2a'
  assert sessions_2[0].state == {'key': 'value2a'}

  # List sessions for all users - should contain merged state
  list_sessions_response_all = await session_service.list_sessions(
      app_name=app_name, user_id=None
  )
  sessions_all = list_sessions_response_all.sessions
  assert len(sessions_all) == 3
  sessions_all_map = {s.id: s for s in sessions_all}
  assert sessions_all_map['session1a'].state == {'key': 'value1a'}
  assert sessions_all_map['session1b'].state == {'key': 'value1b'}
  assert sessions_all_map['session2a'].state == {'key': 'value2a'}


@pytest.mark.asyncio
async def test_list_sessions_with_empty_user_id_lists_only_that_user(
    session_service,
):
  """An empty user id is a user id, not a request for every user."""
  app_name = 'my_app'
  await session_service.create_session(
      app_name=app_name, user_id='', session_id='empty_user_session'
  )
  await session_service.create_session(
      app_name=app_name,
      user_id='other_user',
      session_id='other_user_session',
      state={'user:name': 'other'},
  )

  list_sessions_response = await session_service.list_sessions(
      app_name=app_name, user_id=''
  )

  assert [s.id for s in list_sessions_response.sessions] == [
      'empty_user_session'
  ]
  assert list_sessions_response.sessions[0].state == {}


@pytest.mark.asyncio
async def test_app_state_is_shared_by_all_users_of_app(session_service):
  app_name = 'my_app'
  # User 1 creates a session, establishing app:k1
  session1 = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'app:k1': 'v1'}
  )
  # User 1 appends an event to session1, establishing app:k2
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'app:k2': 'v2'}),
  )
  await session_service.append_event(session=session1, event=event)

  # User 2 creates a new session session2, it should see app:k1 and app:k2
  session2 = await session_service.create_session(
      app_name=app_name, user_id='u2', session_id='s2'
  )
  assert session2.state == {'app:k1': 'v1', 'app:k2': 'v2'}

  # If we get session session1 again, it should also see both
  session1_got = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert session1_got.state.get('app:k1') == 'v1'
  assert session1_got.state.get('app:k2') == 'v2'


@pytest.mark.asyncio
async def test_user_state_is_shared_only_by_user_sessions(session_service):
  app_name = 'my_app'
  # User 1 creates a session, establishing user:k1 for user 1
  session1 = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'user:k1': 'v1'}
  )
  # User 1 appends an event to session1, establishing user:k2 for user 1
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'user:k2': 'v2'}),
  )
  await session_service.append_event(session=session1, event=event)

  # Another session for User 1 should see user:k1 and user:k2
  session1b = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1b'
  )
  assert session1b.state == {'user:k1': 'v1', 'user:k2': 'v2'}

  # A session for User 2 should NOT see user:k1 or user:k2
  session2 = await session_service.create_session(
      app_name=app_name, user_id='u2', session_id='s2'
  )
  assert session2.state == {}


@pytest.mark.asyncio
async def test_session_state_is_not_shared(session_service):
  app_name = 'my_app'
  # User 1 creates a session session1, establishing sk1 only for session1
  session1 = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'sk1': 'v1'}
  )
  # User 1 appends an event to session1, establishing sk2 only for session1
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'sk2': 'v2'}),
  )
  await session_service.append_event(session=session1, event=event)

  # Getting session1 should show sk1 and sk2
  session1_got = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert session1_got.state.get('sk1') == 'v1'
  assert session1_got.state.get('sk2') == 'v2'

  # Creating another session session1b for User 1 should NOT see sk1 or sk2
  session1b = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1b'
  )
  assert session1b.state == {}


@pytest.mark.asyncio
async def test_dict_valued_state_delta_replaces_stored_value(session_service):
  """A dict-valued delta replaces the stored value, it is not deep-merged."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'profile': {'name': 'ada', 'role': 'admin'}},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'profile': {'name': 'bob'}}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('profile') == {'name': 'bob'}
  assert session.state.get('profile') == {'name': 'bob'}


@pytest.mark.asyncio
async def test_none_valued_state_delta_is_stored_not_dropped(session_service):
  """A None-valued delta stores null, it does not delete the key."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': True}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'flag': None}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert 'flag' in reloaded.state
  assert reloaded.state.get('flag') is None
  assert 'flag' in session.state
  assert session.state.get('flag') is None


@pytest.mark.asyncio
async def test_boolean_state_survives_unrelated_state_delta(session_service):
  """An unrelated state_delta must not corrupt a stored boolean's type."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': False}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'new_flag': True}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('new_flag') is True
  assert reloaded.state.get('flag') is False
  assert session.state.get('new_flag') is True
  assert session.state.get('flag') is False


@pytest.mark.asyncio
async def test_dict_valued_state_delta_replaces_stored_value(session_service):
  """A dict-valued delta replaces the stored value, it is not deep-merged."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'profile': {'name': 'ada', 'role': 'admin'}},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'profile': {'name': 'bob'}}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('profile') == {'name': 'bob'}
  assert session.state.get('profile') == {'name': 'bob'}


@pytest.mark.asyncio
async def test_none_valued_state_delta_is_stored_not_dropped(session_service):
  """A None-valued delta stores null, it does not delete the key."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': True}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'flag': None}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert 'flag' in reloaded.state
  assert reloaded.state.get('flag') is None
  assert 'flag' in session.state
  assert session.state.get('flag') is None


@pytest.mark.asyncio
async def test_boolean_state_survives_unrelated_state_delta(session_service):
  """An unrelated state_delta must not corrupt a stored boolean's type."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': False}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'new_flag': True}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('new_flag') is True
  assert reloaded.state.get('flag') is False
  assert session.state.get('new_flag') is True
  assert session.state.get('flag') is False


@pytest.mark.asyncio
async def test_app_state_dict_valued_delta_replaces_stored_value(
    session_service,
):
  """A dict-valued delta to app: state replaces it, it is not deep-merged."""
  app_name = 'my_app'
  session1 = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'app:cfg': {'name': 'ada', 'role': 'admin'}},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'app:cfg': {'name': 'bob'}}),
  )
  await session_service.append_event(session=session1, event=event)

  # A different user's session should see the replaced, not merged, value.
  session2 = await session_service.create_session(
      app_name=app_name, user_id='u2', session_id='s2'
  )
  assert session2.state.get('app:cfg') == {'name': 'bob'}
  assert session1.state.get('app:cfg') == {'name': 'bob'}


@pytest.mark.asyncio
async def test_user_state_none_valued_delta_is_stored_not_dropped(
    session_service,
):
  """A None-valued delta to user: state stores null, it does not delete it."""
  app_name = 'my_app'
  session1 = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'user:pref': 'dark_mode'},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'user:pref': None}),
  )
  await session_service.append_event(session=session1, event=event)

  # Another session for the same user should see the null, not a dropped key.
  session1b = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1b'
  )
  assert 'user:pref' in session1b.state
  assert session1b.state.get('user:pref') is None
  assert 'user:pref' in session1.state
  assert session1.state.get('user:pref') is None


@pytest.mark.asyncio
async def test_dict_valued_state_delta_replaces_stored_value(session_service):
  """A dict-valued delta replaces the stored value, it is not deep-merged."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'profile': {'name': 'ada', 'role': 'admin'}},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'profile': {'name': 'bob'}}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('profile') == {'name': 'bob'}
  assert session.state.get('profile') == {'name': 'bob'}


@pytest.mark.asyncio
async def test_none_valued_state_delta_is_stored_not_dropped(session_service):
  """A None-valued delta stores null, it does not delete the key."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': True}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'flag': None}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert 'flag' in reloaded.state
  assert reloaded.state.get('flag') is None
  assert 'flag' in session.state
  assert session.state.get('flag') is None


@pytest.mark.asyncio
async def test_boolean_state_survives_unrelated_state_delta(session_service):
  """An unrelated state_delta must not corrupt a stored boolean's type."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': False}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'new_flag': True}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('new_flag') is True
  assert reloaded.state.get('flag') is False
  assert session.state.get('new_flag') is True
  assert session.state.get('flag') is False


@pytest.mark.asyncio
async def test_app_state_dict_valued_delta_replaces_stored_value(
    session_service,
):
  """A dict-valued delta to app: state replaces it, it is not deep-merged."""
  app_name = 'my_app'
  session1 = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'app:cfg': {'name': 'ada', 'role': 'admin'}},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'app:cfg': {'name': 'bob'}}),
  )
  await session_service.append_event(session=session1, event=event)

  # A different user's session should see the replaced, not merged, value.
  session2 = await session_service.create_session(
      app_name=app_name, user_id='u2', session_id='s2'
  )
  assert session2.state.get('app:cfg') == {'name': 'bob'}
  assert session1.state.get('app:cfg') == {'name': 'bob'}


@pytest.mark.asyncio
async def test_user_state_none_valued_delta_is_stored_not_dropped(
    session_service,
):
  """A None-valued delta to user: state stores null, it does not delete it."""
  app_name = 'my_app'
  session1 = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'user:pref': 'dark_mode'},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'user:pref': None}),
  )
  await session_service.append_event(session=session1, event=event)

  # Another session for the same user should see the null, not a dropped key.
  session1b = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1b'
  )
  assert 'user:pref' in session1b.state
  assert session1b.state.get('user:pref') is None
  assert 'user:pref' in session1.state
  assert session1.state.get('user:pref') is None


@pytest.mark.asyncio
async def test_dict_valued_state_delta_replaces_stored_value(session_service):
  """A dict-valued delta replaces the stored value, it is not deep-merged."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'profile': {'name': 'ada', 'role': 'admin'}},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'profile': {'name': 'bob'}}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('profile') == {'name': 'bob'}
  assert session.state.get('profile') == {'name': 'bob'}


@pytest.mark.asyncio
async def test_none_valued_state_delta_is_stored_not_dropped(session_service):
  """A None-valued delta stores null, it does not delete the key."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': True}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'flag': None}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert 'flag' in reloaded.state
  assert reloaded.state.get('flag') is None
  assert 'flag' in session.state
  assert session.state.get('flag') is None


@pytest.mark.asyncio
async def test_boolean_state_survives_unrelated_state_delta(session_service):
  """An unrelated state_delta must not corrupt a stored boolean's type."""
  app_name = 'my_app'
  session = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1', state={'flag': False}
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'new_flag': True}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  assert reloaded.state.get('new_flag') is True
  assert reloaded.state.get('flag') is False
  assert session.state.get('new_flag') is True
  assert session.state.get('flag') is False


@pytest.mark.asyncio
async def test_app_state_dict_valued_delta_replaces_stored_value(
    session_service,
):
  """A dict-valued delta to app: state replaces it, it is not deep-merged."""
  app_name = 'my_app'
  session1 = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'app:cfg': {'name': 'ada', 'role': 'admin'}},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'app:cfg': {'name': 'bob'}}),
  )
  await session_service.append_event(session=session1, event=event)

  # A different user's session should see the replaced, not merged, value.
  session2 = await session_service.create_session(
      app_name=app_name, user_id='u2', session_id='s2'
  )
  assert session2.state.get('app:cfg') == {'name': 'bob'}
  assert session1.state.get('app:cfg') == {'name': 'bob'}


@pytest.mark.asyncio
async def test_user_state_none_valued_delta_is_stored_not_dropped(
    session_service,
):
  """A None-valued delta to user: state stores null, it does not delete it."""
  app_name = 'my_app'
  session1 = await session_service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={'user:pref': 'dark_mode'},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'user:pref': None}),
  )
  await session_service.append_event(session=session1, event=event)

  # Another session for the same user should see the null, not a dropped key.
  session1b = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1b'
  )
  assert 'user:pref' in session1b.state
  assert session1b.state.get('user:pref') is None
  assert 'user:pref' in session1.state
  assert session1.state.get('user:pref') is None


# Floats that need more than 15 significant digits to read back unchanged.
_EXACT_NUMBERS = {
    'ratio': 0.1 + 0.2,
    'epoch_seconds': 1727500000.1234567,
}


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix', ['', 'user:', 'app:'])
async def test_numbers_survive_unrelated_state_delta(session_service, prefix):
  """Stored numbers read back unchanged after an unrelated state_delta."""
  numbers = {prefix + key: value for key, value in _EXACT_NUMBERS.items()}
  session = await session_service.create_session(
      app_name='my_app', user_id='u1', session_id='s1', state=numbers
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={prefix + 'other': 1}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  assert {key: reloaded.state[key] for key in numbers} == numbers


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix', ['', 'user:', 'app:'])
async def test_number_valued_state_delta_is_stored_exactly(
    session_service, prefix
):
  """Numbers written by a state_delta read back unchanged."""
  numbers = {prefix + key: value for key, value in _EXACT_NUMBERS.items()}
  # Seed the scope so the delta is merged into existing state.
  session = await session_service.create_session(
      app_name='my_app',
      user_id='u1',
      session_id='s1',
      state={prefix + 'seed': 1},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta=numbers),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  assert {key: reloaded.state[key] for key in numbers} == numbers


# Integers outside the signed 64-bit range, such as an unsigned 64-bit hash.
_LARGE_INTEGERS = {
    'uint64_hash': 2**64 - 1,
    'big_negative': -(2**70) - 1,
}


@pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 38),
    reason='Exact large integers need the SQLite 3.38+ -> operator.',
)
@pytest.mark.asyncio
@pytest.mark.parametrize('prefix', ['', 'user:', 'app:'])
async def test_large_integers_survive_unrelated_state_delta(
    session_service, prefix
):
  """Integers beyond 64 bits stay exact ints after an unrelated state_delta."""
  numbers = {prefix + key: value for key, value in _LARGE_INTEGERS.items()}
  session = await session_service.create_session(
      app_name='my_app', user_id='u1', session_id='s1', state=numbers
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={prefix + 'other': 1}),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  reloaded_numbers = {key: reloaded.state[key] for key in numbers}
  assert reloaded_numbers == numbers
  assert all(type(value) is int for value in reloaded_numbers.values())


@pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 38),
    reason='Exact large integers need the SQLite 3.38+ -> operator.',
)
@pytest.mark.asyncio
@pytest.mark.parametrize('prefix', ['', 'user:', 'app:'])
async def test_large_integer_state_delta_is_stored_exactly(
    session_service, prefix
):
  """Integers beyond 64 bits written by a state_delta stay exact ints."""
  numbers = {prefix + key: value for key, value in _LARGE_INTEGERS.items()}
  # Seed the scope so the delta is merged into existing state.
  session = await session_service.create_session(
      app_name='my_app',
      user_id='u1',
      session_id='s1',
      state={prefix + 'seed': 1},
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta=numbers),
  )
  await session_service.append_event(session=session, event=event)

  reloaded = await session_service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  reloaded_numbers = {key: reloaded.state[key] for key in numbers}
  assert reloaded_numbers == numbers
  assert all(type(value) is int for value in reloaded_numbers.values())


@pytest.mark.asyncio
async def test_temp_state_is_not_persisted_in_state_or_events(session_service):
  app_name = 'my_app'
  user_id = 'u1'
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id, session_id='s1'
  )
  event = Event(
      invocation_id='inv1',
      author='user',
      actions=EventActions(state_delta={'temp:k1': 'v1', 'sk': 'v2'}),
  )
  await session_service.append_event(session=session, event=event)

  # Temp state IS available in the in-memory session (same invocation)
  assert session.state.get('temp:k1') == 'v1'
  assert session.state.get('sk') == 'v2'

  # Check event as stored in session does not contain temp keys in state_delta
  assert 'temp:k1' not in event.actions.state_delta
  assert event.actions.state_delta.get('sk') == 'v2'


@pytest.mark.asyncio
async def test_temp_state_visible_across_sequential_events(session_service):
  """Temp state set by one event should be readable before the next event.

  This simulates a SequentialAgent where agent-1 writes output_key='temp:out'
  and agent-2 needs to read it from session.state within the same invocation.
  """
  app_name = 'my_app'
  user_id = 'u1'
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id, session_id='s_seq'
  )

  # Agent-1 writes temp state
  event1 = Event(
      invocation_id='inv1',
      author='agent1',
      actions=EventActions(state_delta={'temp:output': 'result_from_a1'}),
  )
  await session_service.append_event(session=session, event=event1)

  # Agent-2 should be able to read temp state from the same session object
  assert session.state.get('temp:output') == 'result_from_a1'

  # But the event delta should NOT contain the temp key (not persisted)
  assert 'temp:output' not in event1.actions.state_delta


@pytest.mark.asyncio
async def test_get_session_respects_user_id(session_service):
  app_name = 'my_app'
  # u1 creates session 's1' and adds an event
  session1 = await session_service.create_session(
      app_name=app_name, user_id='u1', session_id='s1'
  )
  event = Event(invocation_id='inv1', author='user')
  await session_service.append_event(session1, event)
  # u2 creates a session with the same session_id 's1'
  await session_service.create_session(
      app_name=app_name, user_id='u2', session_id='s1'
  )
  # Check that getting s1 for u2 returns u2's session (with no events)
  # not u1's session.
  session2_got = await session_service.get_session(
      app_name=app_name, user_id='u2', session_id='s1'
  )
  assert session2_got.user_id == 'u2'
  assert len(session2_got.events) == 0


@pytest.mark.asyncio
async def test_create_session_with_existing_id_raises_error(session_service):
  app_name = 'my_app'
  user_id = 'test_user'
  session_id = 'existing_session'

  # Create the first session
  await session_service.create_session(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
  )

  # Attempt to create a session with the same ID
  with pytest.raises(AlreadyExistsError):
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )


@pytest.mark.asyncio
async def test_rejected_duplicate_create_session_leaves_state_unchanged(
    session_service,
):
  """A rejected duplicate create leaves app:, user: and session state as-is."""
  app_name = 'my_app'
  user_id = 'test_user'
  session_id = 'existing_session'
  state = {'app:tier': 'free', 'user:theme': 'light', 'draft': 'v1'}
  await session_service.create_session(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      state=state,
  )

  with pytest.raises(AlreadyExistsError):
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state={'app:tier': 'pro', 'user:theme': 'dark', 'draft': 'v2'},
    )

  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session_id
  )
  assert session.state == state


@pytest.mark.asyncio
async def test_create_session_with_padded_duplicate_id_raises_error():
  """Tests that InMemorySessionService checks the duplicate id after
  stripping it, so a whitespace-padded id maps to the same session as its
  trimmed form instead of silently overwriting it."""
  service = InMemorySessionService()
  app_name = 'my_app'
  user_id = 'test_user'
  session_id = 'existing_session'

  await service.create_session(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      state={'keep': 'original'},
  )

  with pytest.raises(AlreadyExistsError):
    await service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=f'  {session_id}  ',
        state={'keep': 'clobbered'},
    )

  session = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session_id
  )
  assert session.state['keep'] == 'original'


@pytest.mark.asyncio
async def test_create_session_with_blank_id_generates_one():
  """Tests that a whitespace-only session id is treated the same as no id
  at all, rather than being stored verbatim."""
  service = InMemorySessionService()

  session = await service.create_session(
      app_name='my_app', user_id='test_user', session_id='   '
  )

  assert session.id.strip()


@pytest.mark.asyncio
async def test_create_session_with_empty_id_generates_one(session_service):
  """An empty session id is replaced by a generated one, as if omitted."""
  first = await session_service.create_session(
      app_name='my_app', user_id='test_user', session_id=''
  )
  second = await session_service.create_session(
      app_name='my_app', user_id='test_user', session_id=''
  )

  assert first.id
  assert second.id
  assert first.id != second.id


@pytest.mark.asyncio
async def test_get_session_finds_session_by_id_passed_to_create(
    session_service,
):
  created = await session_service.create_session(
      app_name='my_app', user_id='test_user', session_id='order-42\n'
  )

  session = await session_service.get_session(
      app_name='my_app', user_id='test_user', session_id='order-42\n'
  )

  assert session is not None
  assert session.id == created.id


@pytest.mark.asyncio
async def test_delete_session_removes_session_by_id_passed_to_create(
    session_service,
):
  created = await session_service.create_session(
      app_name='my_app', user_id='test_user', session_id='order-42\n'
  )

  await session_service.delete_session(
      app_name='my_app', user_id='test_user', session_id='order-42\n'
  )

  assert (
      await session_service.get_session(
          app_name='my_app', user_id='test_user', session_id=created.id
      )
      is None
  )


@pytest.mark.asyncio
async def test_delete_session_removes_events_with_caller_owned_sqlite_engine(
    tmp_path,
):
  """DatabaseSessionService with a caller-supplied SQLite engine must purge

  events on delete_session even when PRAGMA foreign_keys is not enabled.
  """
  db_path = tmp_path / 'caller_owned.db'
  engine = create_async_engine(f'sqlite+aiosqlite:///{db_path}')
  try:
    service = DatabaseSessionService(db_engine=engine)
    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )
    event = Event(
        id='e1',
        invocation_id='inv1',
        author='user',
        content=types.Content(
            parts=[types.Part.from_text(text='hello')], role='user'
        ),
    )
    await service.append_event(session, event)

    await service.delete_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert (
        await service.get_session(
            app_name='app', user_id='user', session_id='s1'
        )
    ) is None

    # Re-create session with the same id and verify previous events do not reappear
    recreated = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert recreated.events == []

    fetched = await service.get_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert fetched is not None
    assert fetched.events == []
  finally:
    await engine.dispose()


@pytest.mark.asyncio
async def test_create_session_concurrent_same_id_raises_already_exists_error(
    tmp_path,
):
  """Two concurrent create_session() calls for the same caller-provided id.

  The has_user_provided_id existence check in create_session() is not atomic
  with the insert that follows it, so both callers can pass the check and
  then race the same INSERT. The loser must see a clean AlreadyExistsError
  (mirroring the up-front check above and the _get_or_create_state
  savepoint pattern for app_state/user_state), not a raw IntegrityError.

  Uses a file-backed sqlite db (not ':memory:') so the two concurrent
  sessions get real, independent connections from the pool instead of
  sharing the single StaticPool connection ':memory:' relies on to survive
  across connections -- sharing one physical connection between the two
  concurrent sessions here made the loser's rollback able to interleave
  with the winner's commit on the same connection.
  """
  db_path = tmp_path / 'race.db'
  session_service = DatabaseSessionService(f'sqlite+aiosqlite:///{db_path}')

  async with session_service:
    app_name = 'my_app'
    user_id = 'user'

    # Pre-warm app_state/user_state with an unrelated session first, so the
    # race below is purely on the StorageSession primary key and not
    # confounded by the (separate) app_state/user_state creation race.
    await session_service.create_session(
        app_name=app_name, user_id=user_id, session_id='warmup-session'
    )

    for i in range(5):
      session_id = f'race-session-{i}'
      results = await asyncio.gather(
          session_service.create_session(
              app_name=app_name, user_id=user_id, session_id=session_id
          ),
          session_service.create_session(
              app_name=app_name, user_id=user_id, session_id=session_id
          ),
          return_exceptions=True,
      )
      errors = [result for result in results if isinstance(result, Exception)]
      successes = [
          result for result in results if not isinstance(result, Exception)
      ]
      assert len(successes) == 1
      assert len(errors) == 1
      assert isinstance(errors[0], AlreadyExistsError)
      assert session_id in str(errors[0])

      final_session = await session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )
      assert final_session is not None
      assert final_session.id == successes[0].id


@pytest.mark.asyncio
async def test_sqlite_create_session_concurrent_same_id_raises_already_exists_error(
    tmp_path,
):
  """Two concurrent create_session() calls on SqliteSessionService with the same caller-provided id."""
  db_path = tmp_path / 'sqlite_race.db'
  session_service = SqliteSessionService(str(db_path))

  app_name = 'my_app'
  user_id = 'user'

  await session_service.create_session(
      app_name=app_name, user_id=user_id, session_id='warmup-session'
  )

  for i in range(5):
    session_id = f'race-session-{i}'
    results = await asyncio.gather(
        session_service.create_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        ),
        session_service.create_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        ),
        return_exceptions=True,
    )
    errors = [result for result in results if isinstance(result, Exception)]
    successes = [
        result for result in results if not isinstance(result, Exception)
    ]
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], AlreadyExistsError)
    assert session_id in str(errors[0])

    final_session = await session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )
    assert final_session is not None
    assert final_session.id == successes[0].id


async def _sqlite_service_with_migrated_padded_row(
    tmp_path,
) -> SqliteSessionService:
  """Stores 'order-42 ' verbatim, as the DatabaseSessionService migration does."""
  db_path = str(tmp_path / 'sqlite.db')
  service = SqliteSessionService(db_path)
  await service.list_sessions(app_name='my_app')  # Creates the schema.
  with sqlite3.connect(db_path) as conn:
    conn.execute(
        'INSERT INTO sessions (app_name, user_id, id, state, create_time,'
        " update_time) VALUES ('my_app', 'user', 'order-42 ', '{}', 0, 0)"
    )
  return service


@pytest.mark.asyncio
async def test_sqlite_create_session_rejects_id_stored_padded(tmp_path):
  service = await _sqlite_service_with_migrated_padded_row(tmp_path)

  with pytest.raises(AlreadyExistsError):
    await service.create_session(
        app_name='my_app', user_id='user', session_id='order-42 '
    )


@pytest.mark.asyncio
async def test_sqlite_get_session_prefers_row_stored_under_padded_id(tmp_path):
  service = await _sqlite_service_with_migrated_padded_row(tmp_path)
  await service.create_session(
      app_name='my_app', user_id='user', session_id='order-42'
  )

  session = await service.get_session(
      app_name='my_app', user_id='user', session_id='order-42 '
  )

  assert session is not None
  assert session.id == 'order-42 '


@pytest.mark.asyncio
async def test_sqlite_delete_session_prefers_row_stored_under_padded_id(
    tmp_path,
):
  service = await _sqlite_service_with_migrated_padded_row(tmp_path)
  await service.create_session(
      app_name='my_app', user_id='user', session_id='order-42'
  )

  await service.delete_session(
      app_name='my_app', user_id='user', session_id='order-42 '
  )

  response = await service.list_sessions(app_name='my_app', user_id='user')
  assert [session.id for session in response.sessions] == ['order-42']


@pytest.mark.asyncio
async def test_append_event_bytes(session_service):
  app_name = 'my_app'
  user_id = 'user'

  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )

  test_content = types.Content(
      role='user',
      parts=[
          types.Part.from_bytes(data=b'test_image_data', mime_type='image/png'),
      ],
  )
  test_grounding_metadata = types.GroundingMetadata(
      search_entry_point=types.SearchEntryPoint(sdk_blob=b'test_sdk_blob')
  )
  event = Event(
      invocation_id='invocation',
      author='user',
      content=test_content,
      grounding_metadata=test_grounding_metadata,
  )
  await session_service.append_event(session=session, event=event)

  assert session.events[0].content == test_content

  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  events = session.events
  assert len(events) == 1
  assert events[0].content == test_content
  assert events[0].grounding_metadata == test_grounding_metadata


@pytest.mark.asyncio
async def test_append_event_complete(session_service):
  app_name = 'my_app'
  user_id = 'user'

  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  event = Event(
      invocation_id='invocation',
      author='user',
      content=types.Content(role='user', parts=[types.Part(text='test_text')]),
      turn_complete=True,
      partial=False,
      actions=EventActions(
          artifact_delta={
              'file': 0,
          },
          transfer_to_agent='agent',
          escalate=True,
      ),
      long_running_tool_ids={'tool1'},
      error_code='error_code',
      error_message='error_message',
      interrupted=True,
      grounding_metadata=types.GroundingMetadata(
          web_search_queries=['query1'],
      ),
      usage_metadata=types.GenerateContentResponseUsageMetadata(
          prompt_token_count=1, candidates_token_count=1, total_token_count=2
      ),
      citation_metadata=types.CitationMetadata(),
      custom_metadata={'custom_key': 'custom_value'},
      timestamp=1700000000.123,
      input_transcription=types.Transcription(
          text='input transcription',
          finished=True,
      ),
      output_transcription=types.Transcription(
          text='output transcription',
          finished=True,
      ),
  )
  await session_service.append_event(session=session, event=event)

  assert (
      await session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session.id
      )
      == session
  )


# pylint: disable=redefined-outer-name
@pytest.mark.asyncio
async def test_append_event_with_requested_tool_confirmations(session_service):
  """Tests that EventActions.requested_tool_confirmations is preserved in session service."""
  app_name = 'my_app'
  user_id = 'user'

  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  event = Event(
      invocation_id='invocation',
      author='user',
      actions=EventActions(
          requested_tool_confirmations={
              'tool_call_1': ToolConfirmation(
                  hint='dynamic hint',
                  confirmed=False,
                  payload={
                      'collection_name': 'photos',
                      'resource_id': 'album_1',
                  },
              )
          }
      ),
  )
  await session_service.append_event(session=session, event=event)

  refreshed_session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert refreshed_session is not None
  assert len(refreshed_session.events) == 1
  retrieved_event = refreshed_session.events[0]
  assert retrieved_event.actions is not None
  assert 'tool_call_1' in retrieved_event.actions.requested_tool_confirmations
  tc = retrieved_event.actions.requested_tool_confirmations['tool_call_1']
  assert tc.hint == 'dynamic hint'
  assert tc.payload == {
      'collection_name': 'photos',
      'resource_id': 'album_1',
  }
  assert not tc.confirmed


@pytest.mark.asyncio
async def test_append_event_with_non_serializable_state_delta(session_service):
  """A value the JSON encoder rejects must not destroy the whole event."""
  app_name = 'my_app'
  user_id = 'user'

  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  event = Event(
      invocation_id='invocation',
      author='user',
      actions=EventActions(
          state_delta={
              'callback': lambda: 1,
              'screenshot': b'\x89PNG\r\n\x1a\n',
              'ok': 2,
          }
      ),
  )
  await session_service.append_event(session=session, event=event)
  assert (
      '"screenshot":"iVBORw0KGgo="'
      in Session(
          id='s',
          app_name=app_name,
          user_id=user_id,
          state={'screenshot': b'\x89PNG\r\n\x1a\n'},
      ).model_dump_json()
  )

  refreshed_session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert refreshed_session is not None
  assert len(refreshed_session.events) == 1
  assert refreshed_session.state['ok'] == 2
  if isinstance(session_service, InMemorySessionService):
    assert refreshed_session.state['screenshot'] == b'\x89PNG\r\n\x1a\n'
    assert callable(refreshed_session.state['callback'])
  else:
    assert refreshed_session.state['screenshot'] == 'iVBORw0KGgo='
    assert isinstance(refreshed_session.state['callback'], str)


@pytest.mark.asyncio
async def test_session_last_update_time_updates_on_event(session_service):
  app_name = 'my_app'
  user_id = 'user'

  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  original_update_time = session.last_update_time

  event_timestamp = original_update_time + 10
  event = Event(
      invocation_id='invocation',
      author='user',
      timestamp=event_timestamp,
  )
  await session_service.append_event(session=session, event=event)

  assert session.last_update_time == pytest.approx(event_timestamp, abs=1e-6)

  refreshed_session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert refreshed_session is not None
  assert refreshed_session.last_update_time == pytest.approx(
      event_timestamp, abs=1e-6
  )
  assert refreshed_session.last_update_time > original_update_time


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'service_type',
    [
        SessionServiceType.IN_MEMORY,
        SessionServiceType.DATABASE,
        SessionServiceType.SQLITE,
    ],
)
async def test_append_event_to_deleted_session_raises_session_not_found(
    service_type, tmp_path
):
  session_service = get_session_service(service_type, tmp_path)
  try:
    app_name = 'my_app'
    user_id = 'user'
    session = await session_service.create_session(
        app_name=app_name, user_id=user_id
    )
    await session_service.delete_session(
        app_name=app_name, user_id=user_id, session_id=session.id
    )

    event = Event(invocation_id='inv1', author='user')
    with pytest.raises(SessionNotFoundError):
      await session_service.append_event(session, event)
  finally:
    if isinstance(session_service, DatabaseSessionService):
      await session_service.close()


@pytest.mark.asyncio
async def test_append_event_to_unknown_session_raises_session_not_found(
    session_service,
):
  session = Session(app_name='my_app', user_id='user', id='never_created')

  event = Event(invocation_id='inv1', author='user')
  with pytest.raises(SessionNotFoundError):
    await session_service.append_event(session, event)


@pytest.mark.asyncio
async def test_append_event_to_stale_session():
  session_service = get_session_service(
      service_type=SessionServiceType.DATABASE
  )

  async with session_service:
    app_name = 'my_app'
    user_id = 'user'
    current_time = datetime.now().astimezone(timezone.utc).timestamp()

    original_session = await session_service.create_session(
        app_name=app_name, user_id=user_id
    )
    event1 = Event(
        invocation_id='inv1',
        author='user',
        timestamp=current_time + 1,
        actions=EventActions(state_delta={'sk1': 'v1'}),
    )
    await session_service.append_event(original_session, event1)

    updated_session = await session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=original_session.id
    )
    event2 = Event(
        invocation_id='inv2',
        author='user',
        timestamp=current_time + 2,
        actions=EventActions(state_delta={'sk2': 'v2'}),
    )
    await session_service.append_event(updated_session, event2)

    # original_session is now stale
    assert original_session.last_update_time < updated_session.last_update_time
    assert len(original_session.events) == 1
    assert 'sk2' not in original_session.state

    # Appending another event to stale original_session should be rejected.
    event3 = Event(
        invocation_id='inv3',
        author='user',
        timestamp=current_time + 3,
        actions=EventActions(state_delta={'sk3': 'v3'}),
    )
    with pytest.raises(StaleSessionError, match='modified in storage'):
      await session_service.append_event(original_session, event3)

    # If we fetch session from DB, it should only contain the committed events.
    session_final = await session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=original_session.id
    )
    assert len(session_final.events) == 2
    assert session_final.state.get('sk1') == 'v1'
    assert session_final.state.get('sk2') == 'v2'
    assert session_final.state.get('sk3') is None
    assert [e.invocation_id for e in session_final.events] == [
        'inv1',
        'inv2',
    ]


async def _database_service_for_schema(
    schema_module: Any, db_path: Path
) -> DatabaseSessionService:
  db_url = f'sqlite+aiosqlite:///{db_path}'
  if schema_module is v0:
    engine = create_async_engine(db_url)
    async with engine.begin() as conn:
      await conn.run_sync(v0.Base.metadata.create_all)
    await engine.dispose()
  return DatabaseSessionService(db_url)


def _batch_events(start: float) -> list[Event]:
  return [
      Event(
          invocation_id='inv1',
          author='agent',
          timestamp=start + 1,
          content=types.Content(role='model', parts=[types.Part(text='a')]),
          actions=EventActions(
              state_delta={'k': 1, 'user:u': 1, 'app:a': 1, 'temp:t': 1}
          ),
      ),
      Event(
          invocation_id='inv1',
          author='agent',
          timestamp=start + 2,
          content=types.Content(role='model', parts=[types.Part(text='b')]),
          actions=EventActions(state_delta={'k': 2, 'user:u': None}),
      ),
      Event(
          invocation_id='inv1',
          author='agent',
          timestamp=start + 3,
          content=types.Content(role='model', parts=[types.Part(text='c')]),
          actions=EventActions(state_delta={'other': 'x'}),
      ),
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize('schema_module', [v0, v1], ids=['v0', 'v1'])
async def test_database_append_events_matches_one_append_per_event(
    schema_module: Any, tmp_path: Path
) -> None:
  """`append_events` has the effect of one `append_event` per event."""
  start = datetime.now().astimezone(timezone.utc).timestamp()
  outcomes = {}
  for mode in ('one_by_one', 'batched'):
    service = await _database_service_for_schema(
        schema_module, tmp_path / f'{mode}.db'
    )
    async with service:
      session = await service.create_session(app_name='app', user_id='u')
      events = _batch_events(start)
      if mode == 'batched':
        returned = await service.append_events(session, events)
      else:
        returned = [await service.append_event(session, e) for e in events]
      assert [e.id for e in returned] == [e.id for e in events]
      assert [e.id for e in session.events] == [e.id for e in events]
      stored = await service.get_session(
          app_name='app', user_id='u', session_id=session.id
      )
      assert [e.id for e in stored.events] == [e.id for e in events]
      assert all('temp:t' not in e.actions.state_delta for e in stored.events)
      outcomes[mode] = (
          [e.actions.state_delta for e in returned],
          [e.content.parts[0].text for e in stored.events],
          dict(session.state),
          session.last_update_time,
          dict(stored.state),
          stored.last_update_time,
      )
      # The session is still current, so it can be appended to again.
      await service.append_event(
          session,
          Event(invocation_id='inv2', author='user', timestamp=start + 4),
      )

  assert outcomes['batched'] == outcomes['one_by_one']
  _, texts, live_state, live_time, stored_state, stored_time = outcomes[
      'batched'
  ]
  assert texts == ['a', 'b', 'c']
  assert stored_state == {'k': 2, 'user:u': None, 'app:a': 1, 'other': 'x'}
  assert live_state['temp:t'] == 1
  assert live_time == stored_time == start + 3


@pytest.mark.asyncio
async def test_database_append_events_uses_one_transaction() -> None:
  """`append_events` commits a batch once."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  async with service:
    session = await service.create_session(app_name='app', user_id='u')
    start = datetime.now().astimezone(timezone.utc).timestamp()
    commits = []
    sqlalchemy_event.listen(
        service.db_engine.sync_engine, 'commit', commits.append
    )
    await service.append_events(session, _batch_events(start))
    assert len(commits) == 1


@pytest.mark.asyncio
async def test_database_append_events_to_stale_session_stores_nothing() -> None:
  """A batch to a stale session stores nothing and leaves the session as is."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  async with service:
    stale = await service.create_session(app_name='app', user_id='u')
    start = stale.last_update_time + 1
    fresh = await service.get_session(
        app_name='app', user_id='u', session_id=stale.id
    )
    await service.append_event(
        fresh, Event(invocation_id='inv0', author='user', timestamp=start)
    )

    stale.state['temp:t'] = 0
    events = _batch_events(start)
    deltas = [dict(e.actions.state_delta) for e in events]

    with pytest.raises(StaleSessionError):
      await service.append_events(stale, events)

    stored = await service.get_session(
        app_name='app', user_id='u', session_id=stale.id
    )
    assert [e.invocation_id for e in stored.events] == ['inv0']
    assert stored.state == {}
    assert stale.events == []
    # The session and the events are left as they were, temp: state included.
    assert stale.state['temp:t'] == 0
    assert [e.actions.state_delta for e in events] == deltas


@pytest.mark.asyncio
@pytest.mark.parametrize('has_marker', [True, False])
@pytest.mark.parametrize('at_commit', [False, True])
async def test_database_append_events_failed_write_stores_nothing(
    has_marker: bool, at_commit: bool
) -> None:
  """A failure while writing the batch rolls back every event in it."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  async with service:
    session = await service.create_session(app_name='app', user_id='u')
    start = datetime.now().astimezone(timezone.utc).timestamp()
    if not has_marker:
      session._storage_update_marker = None
    session.last_update_time -= 0.0001
    original_update_time = session.last_update_time
    original_marker = session._storage_update_marker
    storage_event = service._get_schema_classes().StorageEvent
    real_from_event = storage_event.from_event
    calls = 0

    def fail_on_second_event(*args: Any, **kwargs: Any) -> Any:
      nonlocal calls
      calls += 1
      if calls == 2 and not at_commit:
        raise RuntimeError('write failed')
      return real_from_event(*args, **kwargs)

    events = _batch_events(start)
    if at_commit:
      # A duplicate event id fails only when the batch's SQL is flushed.
      events[2] = events[2].model_copy(update={'id': events[0].id})
    deltas = [dict(e.actions.state_delta) for e in events]
    with mock.patch.object(
        storage_event, 'from_event', side_effect=fail_on_second_event
    ):
      with pytest.raises(IntegrityError if at_commit else RuntimeError):
        await service.append_events(session, events)

    stored = await service.get_session(
        app_name='app', user_id='u', session_id=session.id
    )
    assert stored.events == []
    assert stored.state == {}
    assert session.events == []
    assert session.last_update_time == original_update_time
    assert session._storage_update_marker == original_marker
    # The session and the events are left as they were, temp: state included.
    assert 'temp:t' not in session.state
    assert [e.actions.state_delta for e in events] == deltas
    # Nothing was stored, so the session is still current.
    await service.append_event(
        session, Event(invocation_id='inv2', author='user', timestamp=start)
    )


@pytest.mark.asyncio
async def test_database_append_events_skips_partial_events() -> None:
  """Partial events are returned unchanged and neither stored nor applied."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  async with service:
    session = await service.create_session(app_name='app', user_id='u')
    start = datetime.now().astimezone(timezone.utc).timestamp()
    partial = Event(
        invocation_id='inv1',
        author='agent',
        timestamp=start,
        partial=True,
        actions=EventActions(state_delta={'k': 1, 'temp:t': 1}),
    )
    full = Event(invocation_id='inv1', author='agent', timestamp=start + 1)

    assert await service.append_events(session, [partial, full]) == [
        partial,
        full,
    ]
    with mock.patch.object(service, 'prepare_tables') as prepare_tables:
      assert await service.append_events(session, [partial]) == [partial]
      assert await service.append_events(session, []) == []
    prepare_tables.assert_not_called()

    stored = await service.get_session(
        app_name='app', user_id='u', session_id=session.id
    )
    assert [e.id for e in stored.events] == [full.id]
    assert [e.id for e in session.events] == [full.id]
    assert stored.state == session.state == {}
    assert partial.actions.state_delta == {'k': 1, 'temp:t': 1}


@pytest.mark.asyncio
@pytest.mark.parametrize('schema_module', [v0, v1], ids=['v0', 'v1'])
async def test_append_event_same_timestamp_single_writer_not_stale(
    schema_module: Any, tmp_path: Path
) -> None:
  """A single writer must not be rejected when two events share a timestamp.

  Regression test: `StorageSession.update_time` used to be declared with
  `onupdate=func.now()`. When an event's timestamp equalled the value
  already stored, SQLAlchemy saw no change to that column and omitted it
  from the UPDATE, so `onupdate` fired and wrote the database's own clock
  instead. The in-memory revision marker (read before commit) then no
  longer matched storage, and the next append from the same, only, writer
  was incorrectly rejected as stale.
  """
  db_path = tmp_path / f'{schema_module.__name__}.db'
  db_url = f'sqlite+aiosqlite:///{db_path}'
  if schema_module is v0:
    engine = create_async_engine(db_url)
    async with engine.begin() as conn:
      await conn.run_sync(v0.Base.metadata.create_all)
    await engine.dispose()

  session_service = DatabaseSessionService(db_url)

  async with session_service:
    app_name = 'my_app'
    user_id = 'user'
    same_timestamp = datetime.now().astimezone(timezone.utc).timestamp()

    session = await session_service.create_session(
        app_name=app_name, user_id=user_id
    )
    event1 = Event(
        invocation_id='inv1',
        author='user',
        timestamp=same_timestamp,
    )
    await session_service.append_event(session, event1)

    # Same timestamp as the previous event, with a state change so the
    # UPDATE statement still runs for other columns.
    event2 = Event(
        invocation_id='inv2',
        author='user',
        timestamp=same_timestamp,
        actions=EventActions(state_delta={'sk1': 'v1'}),
    )
    await session_service.append_event(session, event2)

    event3 = Event(
        invocation_id='inv3',
        author='user',
        timestamp=same_timestamp + 1,
    )
    # The same writer appending a third event must not be rejected.
    await session_service.append_event(session, event3)

    assert len(session.events) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'timestamp_increment',
    [
        pytest.param(0.0, id='same_timestamp'),
        pytest.param(1.0, id='increasing_timestamp'),
    ],
)
async def test_database_fresh_writer_rejects_stale_session(
    timestamp_increment: float, tmp_path: Path
) -> None:
  """A committed append invalidates another writer's previously read session."""
  db_url = f'sqlite+aiosqlite:///{tmp_path / "stale_writer.db"}'
  async with (
      DatabaseSessionService(db_url) as writer,
      DatabaseSessionService(db_url) as other_writer,
  ):
    session = await writer.create_session(app_name='app', user_id='user')
    shared_timestamp = 100.0
    await writer.append_event(
        session, Event(id='seed', author='user', timestamp=shared_timestamp)
    )
    stale_session = await other_writer.get_session(
        app_name='app', user_id='user', session_id=session.id
    )
    assert stale_session is not None

    await writer.append_event(
        session,
        Event(
            id='winner',
            author='user',
            timestamp=shared_timestamp + timestamp_increment,
            actions=EventActions(state_delta={'winner': True}),
        ),
    )
    with pytest.raises(StaleSessionError):
      await other_writer.append_event(
          stale_session,
          Event(
              id='stale',
              author='user',
              timestamp=shared_timestamp + 2.0,
              actions=EventActions(state_delta={'stale': True}),
          ),
      )

    reloaded = await writer.get_session(
        app_name='app', user_id='user', session_id=session.id
    )
    assert reloaded is not None
    assert {event.id for event in reloaded.events} == {'seed', 'winner'}
    assert reloaded.state == {'winner': True}


@pytest.mark.asyncio
@pytest.mark.parametrize('batched', [False, True], ids=['one_by_one', 'batch'])
async def test_database_delayed_event_does_not_rewind_stale_writer_marker(
    batched: bool, tmp_path: Path
) -> None:
  """An event older than the stored update time does not rewind the marker.

  The winner appends an event, then a delayed one carrying the timestamp the
  stale copy was read at. The update time must still move forward, so the
  stale copy keeps failing the stale-writer check.
  """
  db_url = f'sqlite+aiosqlite:///{tmp_path / "delayed_event.db"}'
  async with (
      DatabaseSessionService(db_url) as writer,
      DatabaseSessionService(db_url) as other_writer,
  ):
    session = await writer.create_session(app_name='app', user_id='user')
    # Start past create_session's wall-clock timestamp so the seed event sets
    # the marker directly rather than being masked by create_time.
    base_timestamp = session.last_update_time + 10.0
    await writer.append_event(
        session, Event(id='seed', author='user', timestamp=base_timestamp)
    )
    assert session.last_update_time == pytest.approx(base_timestamp)
    stale_session = await other_writer.get_session(
        app_name='app', user_id='user', session_id=session.id
    )
    assert stale_session is not None
    revisions = [session.last_update_time]

    winner_events = [
        Event(
            id='winner',
            author='user',
            timestamp=base_timestamp + 1.0,
            actions=EventActions(state_delta={'winner': True}),
        ),
        Event(
            id='delayed',
            author='user',
            timestamp=base_timestamp,
            actions=EventActions(state_delta={'delayed': True}),
        ),
    ]
    if batched:
      await writer.append_events(session, winner_events)
      revisions.append(session.last_update_time)
    else:
      for event in winner_events:
        await writer.append_event(session, event)
        revisions.append(session.last_update_time)

    assert revisions == sorted(set(revisions))
    with pytest.raises(StaleSessionError):
      await other_writer.append_event(
          stale_session,
          Event(
              id='stale',
              author='user',
              timestamp=base_timestamp + 2.0,
              actions=EventActions(state_delta={'stale': True}),
          ),
      )

    reloaded = await writer.get_session(
        app_name='app', user_id='user', session_id=session.id
    )
    assert reloaded is not None
    # Event timestamps are stored as given; only the update time moves on.
    assert {e.id: e.timestamp for e in reloaded.events} == {
        'seed': pytest.approx(base_timestamp),
        'winner': pytest.approx(base_timestamp + 1.0),
        'delayed': pytest.approx(base_timestamp),
    }
    assert reloaded.state == {'winner': True, 'delayed': True}
    assert reloaded.last_update_time == session.last_update_time
    # The writer that saw every event keeps appending without a false
    # StaleSessionError.
    await writer.append_event(
        session, Event(id='next', author='user', timestamp=base_timestamp)
    )


@pytest.mark.asyncio
async def test_database_event_before_create_time_advances_stale_writer_marker(
    tmp_path: Path,
) -> None:
  """An event earlier than create_time still advances the stale-writer marker."""
  db_url = f'sqlite+aiosqlite:///{tmp_path / "before_create_time.db"}'
  async with (
      DatabaseSessionService(db_url) as writer,
      DatabaseSessionService(db_url) as other_writer,
  ):
    session = await writer.create_session(app_name='app', user_id='user')
    initial_revision = session.last_update_time
    stale_session = await other_writer.get_session(
        app_name='app', user_id='user', session_id=session.id
    )
    assert stale_session is not None

    early_timestamp = initial_revision - 1.0
    await writer.append_event(
        session,
        Event(
            id='early',
            author='user',
            timestamp=early_timestamp,
            actions=EventActions(state_delta={'early': True}),
        ),
    )

    assert session.last_update_time > initial_revision
    with pytest.raises(StaleSessionError):
      await other_writer.append_event(
          stale_session,
          Event(
              id='stale',
              author='user',
              timestamp=initial_revision + 1.0,
              actions=EventActions(state_delta={'stale': True}),
          ),
      )

    reloaded = await writer.get_session(
        app_name='app', user_id='user', session_id=session.id
    )
    assert reloaded is not None
    assert reloaded.events[0].timestamp == pytest.approx(early_timestamp)
    assert reloaded.last_update_time == session.last_update_time
    assert reloaded.state == {'early': True}


@pytest.mark.asyncio
async def test_sqlite_append_event_uses_typed_stale_session_error(tmp_path):
  """The legacy SQLite backend exposes the shared stale-writer contract."""
  service = get_session_service(SessionServiceType.SQLITE, tmp_path)
  session = await service.create_session(app_name='app', user_id='user')
  stale_session = session.model_copy(deep=True)

  await service.append_event(
      session,
      Event(
          invocation_id='winner',
          author='user',
          timestamp=session.last_update_time + 1,
      ),
  )

  with pytest.raises(StaleSessionError) as error:
    await service.append_event(
        stale_session,
        Event(
            invocation_id='stale',
            author='user',
            timestamp=session.last_update_time + 1,
        ),
    )

  assert isinstance(error.value, ValueError)


@pytest.mark.asyncio
@pytest.mark.parametrize('offset', [-1.0, 0.0], ids=['delayed', 'equal'])
async def test_sqlite_revision_advances_for_delayed_or_equal_event(
    tmp_path: Path, offset: float
) -> None:
  """An event not newer than the session still invalidates stale copies."""
  service = SqliteSessionService(str(tmp_path / 'sessions.db'))
  session = await service.create_session(app_name='app', user_id='user')
  stale = session.model_copy(deep=True)
  initial_revision = session.last_update_time
  event = Event(
      invocation_id='first',
      author='agent',
      timestamp=initial_revision + offset,
      actions=EventActions(state_delta={'step': 1}),
  )
  await service.append_event(session, event)
  assert session.last_update_time > initial_revision
  loaded = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  assert loaded is not None
  assert loaded.last_update_time == session.last_update_time
  assert loaded.events[0].timestamp == event.timestamp

  with pytest.raises(StaleSessionError):
    await service.append_event(
        stale,
        Event(
            invocation_id='stale',
            author='agent',
            actions=EventActions(state_delta={'step': 2}),
        ),
    )
  latest = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  assert latest is not None
  assert latest.state['step'] == 1
  assert len(latest.events) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'offsets',
    [[0.0, 0.0], [-1.0, -1.0], [2.0, 1.0]],
    ids=['tied', 'delayed', 'out_of_order'],
)
async def test_sqlite_append_events_tied_or_out_of_order_matches_single(
    tmp_path: Path, offsets: list[float]
) -> None:
  """A batch with tied or out-of-order timestamps matches single appends."""
  service = SqliteSessionService(str(tmp_path / 'sessions.db'))
  base = time.time()
  # Both sessions start at the same update time so their results compare.
  with mock.patch('google.adk.platform.time.get_time', return_value=base):
    single = await service.create_session(app_name='app', user_id='single')
    batched = await service.create_session(app_name='app', user_id='batched')

  def batch() -> list[Event]:
    return [
        Event(invocation_id='inv', author='agent', timestamp=base + offset)
        for offset in offsets
    ]

  stale = batched.model_copy(deep=True)
  await BaseSessionService.append_events(service, single, batch())
  await service.append_events(batched, batch())

  stored_single = await service.get_session(
      app_name='app', user_id='single', session_id=single.id
  )
  stored_batched = await service.get_session(
      app_name='app', user_id='batched', session_id=batched.id
  )
  assert stored_single is not None
  assert stored_batched is not None
  assert stored_batched.last_update_time == stored_single.last_update_time
  assert stored_batched.last_update_time > base + max(offsets)
  assert batched.last_update_time == stored_batched.last_update_time
  assert single.last_update_time == stored_single.last_update_time
  with pytest.raises(StaleSessionError):
    await service.append_events(
        stale, [Event(invocation_id='stale', author='agent')]
    )
  await service.append_events(
      batched, [Event(invocation_id='next', author='agent')]
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('timestamp', [float('inf'), sys.float_info.max])
async def test_sqlite_append_events_rejects_infinite_update_time(
    tmp_path: Path, timestamp: float
) -> None:
  """An update time that would reach infinity is rejected before writing."""
  service = SqliteSessionService(str(tmp_path / 'sessions.db'))
  session = await service.create_session(app_name='app', user_id='user')
  events = [Event(author='agent', timestamp=timestamp), Event(author='agent')]
  with pytest.raises(ValueError):
    await service.append_events(session, events)
  stored = await service.get_session(
      app_name='app', user_id='user', session_id=session.id
  )
  assert stored is not None
  assert stored.last_update_time == session.last_update_time
  assert not stored.events


@pytest.mark.asyncio
async def test_append_event_raises_if_app_state_row_missing():
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    session = await service.create_session(
        app_name='my_app', user_id='user', session_id='s1'
    )
    schema = service._get_schema_classes()
    async with service.database_session_factory() as sql_session:
      await sql_session.execute(
          delete(schema.StorageAppState).where(
              schema.StorageAppState.app_name == session.app_name
          )
      )
      await sql_session.commit()

    event = Event(
        invocation_id='inv1',
        author='user',
        actions=EventActions(state_delta={'k': 'v'}),
    )
    with pytest.raises(ValueError, match='App state missing'):
      await service.append_event(session, event)
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_append_event_raises_if_user_state_row_missing():
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    session = await service.create_session(
        app_name='my_app', user_id='user', session_id='s1'
    )
    schema = service._get_schema_classes()
    async with service.database_session_factory() as sql_session:
      await sql_session.execute(
          delete(schema.StorageUserState).where(
              schema.StorageUserState.app_name == session.app_name,
              schema.StorageUserState.user_id == session.user_id,
          )
      )
      await sql_session.commit()

    event = Event(
        invocation_id='inv1',
        author='user',
        actions=EventActions(state_delta={'k': 'v'}),
    )
    with pytest.raises(ValueError, match='User state missing'):
      await service.append_event(session, event)
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_append_event_concurrent_stale_sessions_reject_stale_writer():
  session_service = get_session_service(
      service_type=SessionServiceType.DATABASE
  )

  async with session_service:
    app_name = 'my_app'
    user_id = 'user'
    session = await session_service.create_session(
        app_name=app_name, user_id=user_id
    )

    iteration_count = 8
    for i in range(iteration_count):
      latest_session = await session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session.id
      )
      stale_session_1 = latest_session.model_copy(deep=True)
      stale_session_2 = latest_session.model_copy(deep=True)
      base_timestamp = latest_session.last_update_time + 10.0
      event_1 = Event(
          invocation_id=f'inv{i}-1',
          author='user',
          timestamp=base_timestamp + 1.0,
          actions=EventActions(state_delta={f'sk{i}-1': f'v{i}-1'}),
      )
      event_2 = Event(
          invocation_id=f'inv{i}-2',
          author='user',
          timestamp=base_timestamp + 2.0,
          actions=EventActions(state_delta={f'sk{i}-2': f'v{i}-2'}),
      )

      results = await asyncio.gather(
          session_service.append_event(stale_session_1, event_1),
          session_service.append_event(stale_session_2, event_2),
          return_exceptions=True,
      )
      errors = [result for result in results if isinstance(result, Exception)]
      successes = [
          result for result in results if not isinstance(result, Exception)
      ]
      assert len(successes) == 1
      assert len(errors) == 1
      assert isinstance(errors[0], StaleSessionError)
      assert 'modified in storage' in str(errors[0])

    session_final = await session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=session.id
    )

    for i in range(iteration_count):
      event_values = {
          session_final.state.get(f'sk{i}-1'),
          session_final.state.get(f'sk{i}-2'),
      }
      assert event_values & {f'v{i}-1', f'v{i}-2'}
      assert None in event_values
    assert len(session_final.events) == iteration_count


@pytest.mark.asyncio
@pytest.mark.parametrize('state_prefix', ['app:', 'user:'])
async def test_append_event_concurrent_shared_state_writes_all_land_on_sqlite_file(
    tmp_path, state_prefix
):
  async with DatabaseSessionService(
      f'sqlite+aiosqlite:///{tmp_path / "sessions.db"}'
  ) as session_service:
    sessions = [
        await session_service.create_session(app_name='my_app', user_id='user')
        for _ in range(5)
    ]

    await asyncio.gather(*(
        session_service.append_event(
            session,
            Event(
                invocation_id=f'inv{i}',
                author='user',
                actions=EventActions(state_delta={f'{state_prefix}k{i}': i}),
            ),
        )
        for i, session in enumerate(sessions)
    ))

    session_final = await session_service.get_session(
        app_name='my_app', user_id='user', session_id=sessions[0].id
    )
  assert {
      key: value
      for key, value in session_final.state.items()
      if key.startswith(state_prefix)
  } == {f'{state_prefix}k{i}': i for i in range(5)}


@pytest.mark.asyncio
async def test_append_event_rejects_stale_writer_from_another_service_on_sqlite_file(
    tmp_path,
):
  db_url = f'sqlite+aiosqlite:///{tmp_path / "sessions.db"}'
  async with (
      DatabaseSessionService(db_url) as service_1,
      DatabaseSessionService(db_url) as service_2,
  ):
    session = await service_1.create_session(app_name='my_app', user_id='user')
    session_1 = await service_1.get_session(
        app_name='my_app', user_id='user', session_id=session.id
    )
    session_2 = await service_2.get_session(
        app_name='my_app', user_id='user', session_id=session.id
    )

    results = await asyncio.gather(
        service_1.append_event(
            session_1, Event(invocation_id='inv1', author='user')
        ),
        service_2.append_event(
            session_2, Event(invocation_id='inv2', author='user')
        ),
        return_exceptions=True,
    )
  errors = [result for result in results if isinstance(result, Exception)]
  assert len(errors) == 1
  assert isinstance(errors[0], StaleSessionError)


@pytest.mark.asyncio
async def test_get_session_reads_while_another_connection_holds_write_lock_on_sqlite_file(
    tmp_path,
):
  db_path = tmp_path / 'sessions.db'
  async with DatabaseSessionService(
      f'sqlite+aiosqlite:///{db_path}', connect_args={'timeout': 0.5}
  ) as session_service:
    session = await session_service.create_session(
        app_name='my_app', user_id='user'
    )
    writer = sqlite3.connect(db_path, isolation_level=None)
    try:
      writer.execute('BEGIN IMMEDIATE')
      session_read = await session_service.get_session(
          app_name='my_app', user_id='user', session_id=session.id
      )
    finally:
      writer.close()
  assert session_read.id == session.id


@pytest.mark.asyncio
async def test_append_event_allows_timestamp_drift_for_current_session():
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    session = await service.create_session(
        app_name='my_app', user_id='user', session_id='s1'
    )
    event1 = Event(
        invocation_id='inv1',
        author='user',
        timestamp=session.last_update_time + 10,
    )
    await service.append_event(session, event1)

    # Simulate a float round-trip mismatch without changing the persisted
    # session revision.
    session.last_update_time -= 0.0001

    event2 = Event(
        invocation_id='inv2',
        author='user',
        timestamp=event1.timestamp + 10,
    )
    await service.append_event(session, event2)

    refreshed_session = await service.get_session(
        app_name='my_app', user_id='user', session_id=session.id
    )
    assert [event.invocation_id for event in refreshed_session.events] == [
        'inv1',
        'inv2',
    ]
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_append_event_allows_markerless_current_session():
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    session = await service.create_session(
        app_name='my_app', user_id='user', session_id='s1'
    )
    event1 = Event(
        invocation_id='inv1',
        author='user',
        timestamp=session.last_update_time + 10,
    )
    await service.append_event(session, event1)

    session._storage_update_marker = None
    session.last_update_time -= 0.0001

    event2 = Event(
        invocation_id='inv2',
        author='user',
        timestamp=event1.timestamp + 10,
    )
    await service.append_event(session, event2)

    refreshed_session = await service.get_session(
        app_name='my_app', user_id='user', session_id=session.id
    )
    assert [event.invocation_id for event in refreshed_session.events] == [
        'inv1',
        'inv2',
    ]
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_append_event_when_session_is_same_ref_as_storage_session():
  """Tests that appending an event to a session only appends it once if the user-passed session and the underlying storage session are the same object."""
  service = InMemorySessionService()
  app_name = 'my_app'
  user_id = 'test_user'

  # Create a session
  session = await service.create_session(app_name=app_name, user_id=user_id)

  # Get the actual storage event object from the underlying storage
  storage_session = service.sessions[app_name][user_id][session.id]

  # Append the event to the storage session directly
  event = Event(invocation_id='inv1', author='user')
  await service.append_event(session=storage_session, event=event)

  # Verify that the storage session has only one event
  final_session = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert len(final_session.events) == 1


@pytest.mark.asyncio
async def test_get_session_with_config(session_service):
  app_name = 'my_app'
  user_id = 'user'

  num_test_events = 5
  base_timestamp = int(time.time())
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  for i in range(1, num_test_events + 1):
    event = Event(author='user', timestamp=base_timestamp + i)
    await session_service.append_event(session, event)

  # No config, expect all events to be returned.
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  events = session.events
  assert len(events) == num_test_events

  # Explicitly requesting zero recent events should return no event history.
  config = GetSessionConfig(num_recent_events=0)
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )
  assert not session.events

  # Only expect the most recent 3 events.
  num_recent_events = 3
  config = GetSessionConfig(num_recent_events=num_recent_events)
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )
  events = session.events
  assert len(events) == num_recent_events
  assert (
      events[0].timestamp
      == base_timestamp + num_test_events - num_recent_events + 1
  )

  # Only expect events after the fourth timestamp (inclusive), i.e., 2 events.
  after_event_index = 4
  after_timestamp = base_timestamp + after_event_index
  config = GetSessionConfig(after_timestamp=after_timestamp)
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )
  events = session.events
  assert len(events) == num_test_events - after_event_index + 1
  assert events[0].timestamp == after_timestamp

  # The first event's own timestamp keeps every event, the first included.
  config = GetSessionConfig(after_timestamp=base_timestamp + 1)
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )
  assert len(session.events) == num_test_events

  # Expect no events if none are > after_timestamp.
  way_after_timestamp = base_timestamp + num_test_events * 10
  config = GetSessionConfig(after_timestamp=way_after_timestamp)
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )
  assert not session.events

  # Both filters applied, i.e., of the 2 events at or after timestamp 4.0, at
  # most 3 are kept, so expect 2 events.
  config = GetSessionConfig(
      after_timestamp=after_timestamp, num_recent_events=num_recent_events
  )
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )
  events = session.events
  assert len(events) == num_test_events - after_event_index + 1


@pytest.mark.asyncio
async def test_partial_events_are_not_persisted(session_service):
  app_name = 'my_app'
  user_id = 'user'
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  original_last_update_time = session.last_update_time
  event = Event(author='user', partial=True)
  returned = await session_service.append_event(session, event)

  assert returned is event
  # Check in-memory session
  assert len(session.events) == 0
  # Partial events must not advance last_update_time.
  assert session.last_update_time == original_last_update_time
  # Check persisted session
  session_got = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert len(session_got.events) == 0
  assert session_got.last_update_time == original_last_update_time


@pytest.mark.asyncio
async def test_get_session_after_timestamp_zero_filters_negative_events(
    session_service,
):
  """after_timestamp=0 is a valid filter, not 'unset' (epoch is not None)."""
  app_name = 'my_app'
  user_id = 'user'
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  await session_service.append_event(
      session, Event(author='user', timestamp=-1.0)
  )
  await session_service.append_event(
      session, Event(author='user', timestamp=1.0)
  )

  config = GetSessionConfig(after_timestamp=0)
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )
  assert [event.timestamp for event in session.events] == [1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('num_recent_events', 'expected'),
    [(None, [30.0, 40.0, 50.0]), (2, [40.0, 50.0])],
    ids=['no_limit', 'limit_2'],
)
async def test_get_session_after_timestamp_keeps_event_appended_before_older_one(
    session_service, num_recent_events, expected
):
  """An older event appended later hides no event at or after the cutoff."""
  app_name = 'my_app'
  user_id = 'user'
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  for timestamp in (30.0, 40.0, 10.0, 50.0):
    await session_service.append_event(
        session, Event(author='user', timestamp=timestamp)
    )

  config = GetSessionConfig(
      after_timestamp=20.0, num_recent_events=num_recent_events
  )
  session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id, config=config
  )

  assert [event.timestamp for event in session.events] == expected


# ---------------------------------------------------------------------------
# Rollback tests – verify _rollback_on_exception_session explicitly rolls back
# on errors
# ---------------------------------------------------------------------------
class _RollbackSpySession:
  """Wraps an AsyncSession to spy on rollback() and optionally fail commit()."""

  def __init__(self, real_session, *, fail_commit=False):
    self._real = real_session
    self._fail_commit = fail_commit
    self.rollback_called = False

  async def __aenter__(self):
    self._real = await self._real.__aenter__()
    return self

  async def __aexit__(self, *args):
    return await self._real.__aexit__(*args)

  async def commit(self):
    if self._fail_commit:
      raise RuntimeError('simulated commit failure')
    return await self._real.commit()

  async def rollback(self):
    self.rollback_called = True
    return await self._real.rollback()

  def __getattr__(self, name):
    return getattr(self._real, name)


@pytest.mark.asyncio
async def test_create_session_calls_rollback_on_commit_failure():
  """Verifies that a commit failure during create_session triggers an explicit
  rollback() call via _rollback_on_exception_session, not just a close()."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    # Ensure tables are initialized.
    await service.create_session(
        app_name='app', user_id='user', session_id='good'
    )

    original_factory = service.database_session_factory
    spy_sessions = []

    def _spy_factory():
      spy = _RollbackSpySession(original_factory(), fail_commit=True)
      spy_sessions.append(spy)
      return spy

    service.database_session_factory = _spy_factory

    with pytest.raises(RuntimeError, match='simulated commit failure'):
      await service.create_session(
          app_name='app', user_id='user', session_id='should_fail'
      )

    # The key assertion: rollback() must have been called explicitly.
    assert len(spy_sessions) == 1
    assert spy_sessions[0].rollback_called, (
        'rollback() was not called – _rollback_on_exception_session is not'
        ' protecting this path'
    )

    # Restore and verify the failed session was not persisted.
    service.database_session_factory = original_factory
    assert (
        await service.get_session(
            app_name='app', user_id='user', session_id='should_fail'
        )
        is None
    )
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_append_event_calls_rollback_on_commit_failure():
  """Verifies that a commit failure during append_event triggers an explicit
  rollback() call via _rollback_on_exception_session."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )

    # Successfully append one event first.
    event1 = Event(
        invocation_id='inv1',
        author='user',
        actions=EventActions(state_delta={'key1': 'value1'}),
    )
    await service.append_event(session, event1)

    original_factory = service.database_session_factory
    spy_sessions = []

    def _spy_factory():
      spy = _RollbackSpySession(original_factory(), fail_commit=True)
      spy_sessions.append(spy)
      return spy

    service.database_session_factory = _spy_factory

    event2 = Event(
        invocation_id='inv2',
        author='user',
        actions=EventActions(state_delta={'key2': 'value2'}),
    )
    with pytest.raises(RuntimeError, match='simulated commit failure'):
      await service.append_event(session, event2)

    assert len(spy_sessions) == 1
    assert spy_sessions[0].rollback_called, (
        'rollback() was not called – _rollback_on_exception_session is not'
        ' protecting this path'
    )

    # Restore and verify only the first event was persisted.
    service.database_session_factory = original_factory
    got = await service.get_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert len(got.events) == 1
    assert got.events[0].invocation_id == 'inv1'
  finally:
    await service.close()


class _CommitOrderSpySession:
  """SQLAlchemy session spy that marks when commit() has completed."""

  def __init__(self, real_session, on_committed):
    self._real = real_session
    self._on_committed = on_committed

  async def __aenter__(self):
    self._real = await self._real.__aenter__()
    return self

  async def __aexit__(self, *args):
    return await self._real.__aexit__(*args)

  async def commit(self):
    result = await self._real.commit()
    self._on_committed()
    return result

  def __getattr__(self, name):
    return getattr(self._real, name)


@pytest.mark.asyncio
async def test_append_event_reads_storage_revision_before_commit():
  """append_event captures session revision before commit completes."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  await service.prepare_tables()
  schema = service._get_schema_classes()
  original_get_update_timestamp = schema.StorageSession.get_update_timestamp
  original_get_update_marker = schema.StorageSession.get_update_marker
  revision_read_state = {'committed': False, 'post_commit_reads': 0}

  def _track_revision_read(original):
    def wrapper(self, *args, **kwargs):
      if revision_read_state['committed']:
        revision_read_state['post_commit_reads'] += 1
      return original(self, *args, **kwargs)

    return wrapper

  schema.StorageSession.get_update_timestamp = _track_revision_read(
      original_get_update_timestamp
  )
  schema.StorageSession.get_update_marker = _track_revision_read(
      original_get_update_marker
  )

  try:
    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )
    event_timestamp = session.last_update_time + 10
    event = Event(
        invocation_id='inv1',
        author='user',
        timestamp=event_timestamp,
    )

    original_factory = service.database_session_factory

    def _spy_factory():
      return _CommitOrderSpySession(
          original_factory(),
          on_committed=lambda: revision_read_state.update({'committed': True}),
      )

    service.database_session_factory = _spy_factory

    await service.append_event(session, event)

    assert revision_read_state['post_commit_reads'] == 0
    assert session.last_update_time == pytest.approx(event_timestamp, abs=1e-6)
    assert session._storage_update_marker is not None
  finally:
    schema.StorageSession.get_update_timestamp = original_get_update_timestamp
    schema.StorageSession.get_update_marker = original_get_update_marker

    await service.close()


@pytest.mark.asyncio
async def test_create_session_reads_storage_revision_before_commit():
  """create_session captures session revision before commit completes."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  await service.prepare_tables()
  schema = service._get_schema_classes()
  original_get_update_timestamp = schema.StorageSession.get_update_timestamp
  original_get_update_marker = schema.StorageSession.get_update_marker
  revision_read_state = {'committed': False, 'post_commit_reads': 0}

  def _track_revision_read(original):
    def wrapper(self, *args, **kwargs):
      if revision_read_state['committed']:
        revision_read_state['post_commit_reads'] += 1
      return original(self, *args, **kwargs)

    return wrapper

  schema.StorageSession.get_update_timestamp = _track_revision_read(
      original_get_update_timestamp
  )
  schema.StorageSession.get_update_marker = _track_revision_read(
      original_get_update_marker
  )

  try:
    original_factory = service.database_session_factory

    def _spy_factory():
      return _CommitOrderSpySession(
          original_factory(),
          on_committed=lambda: revision_read_state.update({'committed': True}),
      )

    service.database_session_factory = _spy_factory

    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )

    assert revision_read_state['post_commit_reads'] == 0
    assert session.last_update_time is not None
    assert session._storage_update_marker is not None
  finally:
    schema.StorageSession.get_update_timestamp = original_get_update_timestamp
    schema.StorageSession.get_update_marker = original_get_update_marker

    await service.close()


@pytest.mark.asyncio
async def test_delete_session_calls_rollback_on_commit_failure():
  """Verifies that a commit failure during delete_session triggers an explicit
  rollback() call via _rollback_on_exception_session."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )

    original_factory = service.database_session_factory
    spy_sessions = []

    def _spy_factory():
      spy = _RollbackSpySession(original_factory(), fail_commit=True)
      spy_sessions.append(spy)
      return spy

    service.database_session_factory = _spy_factory

    with pytest.raises(RuntimeError, match='simulated commit failure'):
      await service.delete_session(
          app_name='app', user_id='user', session_id='s1'
      )

    assert len(spy_sessions) == 1
    assert spy_sessions[0].rollback_called, (
        'rollback() was not called – _rollback_on_exception_session is not'
        ' protecting this path'
    )

    # Restore and verify the session still exists (delete was rolled back).
    service.database_session_factory = original_factory
    got = await service.get_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert got is not None
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_service_recovers_after_multiple_failures():
  """After several consecutive commit failures, every single one must trigger
  a rollback() call and the service must remain functional afterward."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    await service.create_session(
        app_name='app', user_id='user', session_id='seed'
    )

    original_factory = service.database_session_factory
    spy_sessions = []

    def _spy_factory():
      spy = _RollbackSpySession(original_factory(), fail_commit=True)
      spy_sessions.append(spy)
      return spy

    service.database_session_factory = _spy_factory

    num_failures = 5
    for i in range(num_failures):
      with pytest.raises(RuntimeError, match='simulated commit failure'):
        await service.create_session(
            app_name='app', user_id='user', session_id=f'fail_{i}'
        )

    # Every failure must have triggered a rollback.
    assert len(spy_sessions) == num_failures
    for i, spy in enumerate(spy_sessions):
      assert spy.rollback_called, f'rollback() was not called on failure #{i}'

    # Restore and verify the service is still healthy.
    service.database_session_factory = original_factory
    session = await service.create_session(
        app_name='app', user_id='user', session_id='recovered'
    )
    assert session.id == 'recovered'
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_concurrent_prepare_tables_no_race_condition():
  """Verifies that concurrent calls to prepare_tables wait for table creation.
  Reproduces the race condition where concurrent requests
  arrive at startup, prepare_tables must not return before tables exist.
  Previously, the early-return guard checked _db_schema_version (set during
  schema detection) instead of _tables_created, so a second request could
  slip through after schema detection but before table creation finished.
  """
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    # Tables haven't been created yet.
    assert not service._tables_created
    assert service._db_schema_version is None

    # Launch several concurrent create_session calls, each with a unique
    # app_name to avoid IntegrityError on the shared app_states row.
    # Each will call prepare_tables internally.  If the race condition
    # exists, some of these will fail because the "sessions" table doesn't
    # exist yet.
    num_concurrent = 5
    results = await asyncio.gather(
        *[
            service.create_session(
                app_name=f'app_{i}', user_id='user', session_id=f'sess_{i}'
            )
            for i in range(num_concurrent)
        ],
        return_exceptions=True,
    )

    # Every call must succeed – no exceptions allowed.
    for i, result in enumerate(results):
      assert not isinstance(result, BaseException), (
          f'Concurrent create_session #{i} raised {result!r}; tables were'
          ' likely not ready due to the prepare_tables race condition.'
      )

    # All sessions should be retrievable.
    for i in range(num_concurrent):
      session = await service.get_session(
          app_name=f'app_{i}', user_id='user', session_id=f'sess_{i}'
      )
      assert session is not None, f'Session sess_{i} not found after creation.'

    assert service._tables_created
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_prepare_tables_serializes_schema_detection_and_creation():
  """Verifies schema detection and table creation happen atomically under one
  lock, so concurrent callers cannot observe a partially-initialized state.
  After prepare_tables completes, both _db_schema_version and _tables_created
  must be set.
  """
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    assert not service._tables_created
    assert service._db_schema_version is None

    await service.prepare_tables()

    # Both must be set after a single prepare_tables call.
    assert service._tables_created
    assert service._db_schema_version is not None

    # Verify tables actually exist by performing a real operation.
    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert session is not None
    assert session.id == 's1'
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_get_or_create_state_returns_existing_row():
  """_get_or_create_state returns an existing row without inserting."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    await service.prepare_tables()
    schema = service._get_schema_classes()

    # Pre-create the app_state row.
    async with service.database_session_factory() as sql_session:
      sql_session.add(schema.StorageAppState(app_name='app1', state={'k': 'v'}))
      await sql_session.commit()

    # _get_or_create_state should find and return it.
    async with service.database_session_factory() as sql_session:
      row = await database_session_service._get_or_create_state(
          sql_session=sql_session,
          state_model=schema.StorageAppState,
          primary_key='app1',
          defaults={'app_name': 'app1', 'state': {}},
      )
      assert row.app_name == 'app1'
      assert row.state == {'k': 'v'}
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_get_or_create_state_creates_new_row():
  """_get_or_create_state creates a row when none exists."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    await service.prepare_tables()
    schema = service._get_schema_classes()

    async with service.database_session_factory() as sql_session:
      row = await database_session_service._get_or_create_state(
          sql_session=sql_session,
          state_model=schema.StorageAppState,
          primary_key='new_app',
          defaults={'app_name': 'new_app', 'state': {}},
      )
      await sql_session.commit()
      assert row.app_name == 'new_app'
      assert row.state == {}

    # Verify the row was actually persisted.
    async with service.database_session_factory() as sql_session:
      persisted = await sql_session.get(schema.StorageAppState, 'new_app')
      assert persisted is not None
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_get_or_create_state_handles_race_condition():
  """_get_or_create_state recovers when a concurrent INSERT wins the race.

  Simulates the race:
  the initial SELECT returns None (another caller hasn't committed yet), but
  by the time we INSERT, the other caller has committed — so the INSERT fails
  with IntegrityError and we fall back to re-fetching.
  """
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    await service.prepare_tables()
    schema = service._get_schema_classes()

    # Pre-create the row to guarantee the INSERT will fail.
    async with service.database_session_factory() as sql_session:
      sql_session.add(schema.StorageAppState(app_name='race_app', state={}))
      await sql_session.commit()

    # Patch session.get to return None on the first call (simulating the
    # race window), then fall through to the real implementation.
    async with service.database_session_factory() as sql_session:
      original_get = sql_session.get
      call_count = 0

      async def patched_get(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
          return None  # Simulate: row not yet visible
        return await original_get(*args, **kwargs)

      sql_session.get = patched_get

      row = await database_session_service._get_or_create_state(
          sql_session=sql_session,
          state_model=schema.StorageAppState,
          primary_key='race_app',
          defaults={'app_name': 'race_app', 'state': {}},
      )
      assert row.app_name == 'race_app'
      # The function should have called get twice: once before the INSERT
      # (patched to return None) and once after the IntegrityError.
      assert call_count == 2
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_create_session_sequential_same_app_name():
  """Sequential create_session calls for the same app_name work correctly.

  The second call reuses the existing app_states row.
  """
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    s1 = await service.create_session(
        app_name='shared', user_id='u1', session_id='s1'
    )
    s2 = await service.create_session(
        app_name='shared', user_id='u2', session_id='s2'
    )
    assert s1.app_name == 'shared'
    assert s2.app_name == 'shared'

    got1 = await service.get_session(
        app_name='shared', user_id='u1', session_id='s1'
    )
    got2 = await service.get_session(
        app_name='shared', user_id='u2', session_id='s2'
    )
    assert got1 is not None
    assert got2 is not None
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_prepare_tables_idempotent_after_creation():
  """Calling prepare_tables multiple times is safe and idempotent.
  After tables are created, subsequent calls should return immediately via
  the fast path without errors.
  """
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    await service.prepare_tables()
    assert service._tables_created

    # Call again — should be a no-op via the fast path.
    await service.prepare_tables()
    assert service._tables_created

    # Service should still work.
    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert session.id == 's1'
  finally:
    await service.close()


@pytest.mark.asyncio
async def test_public_prepare_tables_eager_initialization():
  """Calling the public prepare_tables() eagerly initializes tables so that
  the first real database operation does not pay the setup cost.
  """
  async with DatabaseSessionService('sqlite+aiosqlite:///:memory:') as service:
    # Before calling prepare_tables, tables are not created.
    assert not service._tables_created
    assert service._db_schema_version is None

    # Eagerly prepare tables via the public API.
    await service.prepare_tables()

    # Tables should now be ready.
    assert service._tables_created
    assert service._db_schema_version is not None

    # Subsequent operations should work without any additional setup cost.
    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )
    assert session.id == 's1'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'state_delta, expect_app_lock, expect_user_lock',
    [
        pytest.param(
            None,
            False,
            False,
            id='no_state_delta',
        ),
        pytest.param(
            {'session_key': 'v'},
            False,
            False,
            id='session_only_delta',
        ),
        pytest.param(
            {'app:key': 'v'},
            True,
            False,
            id='app_delta_only',
        ),
        pytest.param(
            {'user:key': 'v'},
            False,
            True,
            id='user_delta_only',
        ),
        pytest.param(
            {'app:a': '1', 'user:b': '2', 'sk': '3'},
            True,
            True,
            id='all_scopes',
        ),
    ],
)
async def test_append_event_locks_only_scopes_with_deltas(
    state_delta, expect_app_lock, expect_user_lock
):
  """FOR UPDATE should only be requested for state scopes that have deltas."""
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')

  lock_requests = []
  original_fn = database_session_service._select_required_state

  async def tracking_fn(**kwargs):
    lock_requests.append({
        'model': kwargs['state_model'].__tablename__,
        'use_row_level_locking': kwargs['use_row_level_locking'],
    })
    return await original_fn(**kwargs)

  try:
    session = await service.create_session(
        app_name='app', user_id='user', session_id='s1'
    )

    database_session_service._select_required_state = tracking_fn
    lock_requests.clear()

    event_kwargs = {'invocation_id': 'inv', 'author': 'user'}
    if state_delta is not None:
      event_kwargs['actions'] = EventActions(state_delta=state_delta)
    event = Event(**event_kwargs)
    await service.append_event(session, event)

    app_req = next(
        (r for r in lock_requests if r['model'] == 'app_states'), None
    )
    user_req = next(
        (r for r in lock_requests if r['model'] == 'user_states'), None
    )

    # SQLite doesn't support row-level locking so use_row_level_locking is
    # always False. The important check is that locking is not requested
    # when there is no delta (it must never be True without a delta).
    if not expect_app_lock:
      assert (
          app_req is None or not app_req['use_row_level_locking']
      ), 'app_states should not be locked without an app: delta'
    if not expect_user_lock:
      assert (
          user_req is None or not user_req['use_row_level_locking']
      ), 'user_states should not be locked without a user: delta'
  finally:
    database_session_service._select_required_state = original_fn
    await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'state, expected_locks',
    [
        pytest.param(
            None,
            {'app_states': False, 'user_states': False},
            id='no_initial_state',
        ),
        pytest.param(
            {'session_key': 'v'},
            {'app_states': False, 'user_states': False},
            id='session_state_only',
        ),
        pytest.param(
            {'app:key': 'v'},
            {'app_states': True, 'user_states': False},
            id='app_state_only',
        ),
        pytest.param(
            {'user:key': 'v'},
            {'app_states': False, 'user_states': True},
            id='user_state_only',
        ),
        pytest.param(
            {'app:a': '1', 'user:b': '2', 'sk': '3'},
            {'app_states': True, 'user_states': True},
            id='all_scopes',
        ),
    ],
)
async def test_create_session_locks_the_state_rows_its_initial_state_writes(
    state, expected_locks
):
  """With row-level locks, create_session locks just the rows it merges into.

  SQLite ignores FOR UPDATE, so the lock request is checked instead.
  """
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  lock_requests = {}
  original_fn = database_session_service._get_or_create_state

  async def tracking_fn(**kwargs):
    lock_requests[kwargs['state_model'].__tablename__] = kwargs.get(
        'use_row_level_locking', False
    )
    return await original_fn(**kwargs)

  try:
    # An earlier session leaves both state rows in place, so the locking path
    # runs against rows that already exist.
    await service.create_session(app_name='app', user_id='user')
    with (
        mock.patch.object(
            service, '_supports_row_level_locking', return_value=True
        ),
        mock.patch.object(
            database_session_service, '_get_or_create_state', tracking_fn
        ),
    ):
      session = await service.create_session(
          app_name='app', user_id='user', state=state
      )
  finally:
    await service.close()

  assert lock_requests == expected_locks
  assert session.state == (state or {})


@pytest.mark.asyncio
async def test_get_user_state_returns_empty_dict_when_no_state_exists(
    session_service,
):
  """Verifies get_user_state returns empty dict when no state exists."""
  state = await session_service.get_user_state(app_name='my_app', user_id='u1')
  assert not state


@pytest.mark.asyncio
async def test_get_user_state_returns_state_written_via_append_event(
    session_service,
):
  """Verifies get_user_state returns state written via append_event."""
  session = await session_service.create_session(
      app_name='my_app', user_id='u1'
  )
  await session_service.append_event(
      session,
      Event(
          author='system',
          actions=EventActions(
              state_delta={'user:profile': {'name': 'Alice'}, 'session_key': 1}
          ),
      ),
  )

  state = await session_service.get_user_state(app_name='my_app', user_id='u1')

  assert state == {'profile': {'name': 'Alice'}}
  assert 'session_key' not in state


@pytest.mark.asyncio
async def test_get_user_state_is_not_visible_across_users(session_service):
  """Verifies user state is isolated between users."""
  session = await session_service.create_session(
      app_name='my_app', user_id='u1'
  )
  await session_service.append_event(
      session,
      Event(
          author='system',
          actions=EventActions(state_delta={'user:secret': 'only-for-u1'}),
      ),
  )

  other_state = await session_service.get_user_state(
      app_name='my_app', user_id='u2'
  )
  assert not other_state


@pytest.mark.asyncio
async def test_get_user_state_is_not_visible_across_apps(session_service):
  """Verifies user state is isolated between apps."""
  session = await session_service.create_session(
      app_name='my_app', user_id='u1'
  )
  await session_service.append_event(
      session,
      Event(
          author='system',
          actions=EventActions(state_delta={'user:data': 'only-app-a'}),
      ),
  )

  other_state = await session_service.get_user_state(
      app_name='other_app', user_id='u1'
  )
  assert not other_state


@pytest.mark.asyncio
async def test_get_user_state_available_before_session_is_created(
    session_service,
):
  """Verifies user state can be retrieved before a session is created."""
  first_session = await session_service.create_session(
      app_name='my_app', user_id='u1'
  )
  await session_service.append_event(
      first_session,
      Event(
          author='system',
          actions=EventActions(state_delta={'user:ctx': {'v': 1}}),
      ),
  )

  state = await session_service.get_user_state(app_name='my_app', user_id='u1')
  assert state == {'ctx': {'v': 1}}


@pytest.mark.asyncio
async def test_get_user_state_reflects_latest_write(session_service):
  """Verifies get_user_state returns the latest state."""
  session = await session_service.create_session(
      app_name='my_app', user_id='u1'
  )
  await session_service.append_event(
      session,
      Event(
          author='system',
          actions=EventActions(state_delta={'user:counter': 1}),
      ),
  )
  await session_service.append_event(
      session,
      Event(
          author='system',
          actions=EventActions(state_delta={'user:counter': 2}),
      ),
  )

  state = await session_service.get_user_state(app_name='my_app', user_id='u1')
  assert state['counter'] == 2


@pytest.mark.asyncio
async def test_concurrent_appends_to_different_sessions_keep_every_scoped_key(
    session_service,
):
  """Concurrent appends from different sessions keep each app: and user: key.

  Setup: three sessions of one user and three sessions of other users, all in
    one app.
  Act: every session appends an event at once, each writing its own app: key
    and its own user: key.
  Assert: the app scope holds all six app: keys and the shared user holds all
    three of its user: keys.
  """
  user_sessions = [
      await session_service.create_session(
          app_name='my_app', user_id='u1', session_id=f'tab{i}'
      )
      for i in range(3)
  ]
  other_user_sessions = [
      await session_service.create_session(
          app_name='my_app', user_id=f'other{i}', session_id=f'other{i}'
      )
      for i in range(3)
  ]
  sessions = user_sessions + other_user_sessions

  await asyncio.gather(*(
      session_service.append_event(
          session,
          Event(
              invocation_id=f'inv_{session.id}',
              author='user',
              actions=EventActions(
                  state_delta={
                      f'app:seen_{session.id}': True,
                      f'user:seen_{session.id}': True,
                  }
              ),
          ),
      )
      for session in sessions
  ))

  reloaded = await session_service.get_session(
      app_name='my_app', user_id='u1', session_id='tab0'
  )
  assert {key for key in reloaded.state if key.startswith('app:')} == {
      f'app:seen_{session.id}' for session in sessions
  }
  assert await session_service.get_user_state(
      app_name='my_app', user_id='u1'
  ) == {f'seen_{session.id}': True for session in user_sessions}


@pytest.mark.asyncio
async def test_create_session_scoped_state_survives_concurrent_writers(
    session_service,
):
  """Initial app: and user: state is merged with concurrent writes, not lost.

  Setup: one existing session for the user.
  Act: the existing session appends an app: and a user: key while three new
    sessions of the same user are created with their own app: and user: keys.
  Assert: every writer's keys are present in both scopes.
  """
  existing = await session_service.create_session(
      app_name='my_app', user_id='u1', session_id='existing'
  )

  await asyncio.gather(
      session_service.append_event(
          existing,
          Event(
              invocation_id='inv_existing',
              author='user',
              actions=EventActions(
                  state_delta={
                      'app:from_existing': True,
                      'user:from_existing': True,
                  }
              ),
          ),
      ),
      *(
          session_service.create_session(
              app_name='my_app',
              user_id='u1',
              session_id=f'new{i}',
              state={f'app:from_new{i}': True, f'user:from_new{i}': True},
          )
          for i in range(3)
      ),
  )

  reloaded = await session_service.get_session(
      app_name='my_app', user_id='u1', session_id='existing'
  )
  expected_keys = {'from_existing', 'from_new0', 'from_new1', 'from_new2'}
  assert {
      key.removeprefix('app:')
      for key in reloaded.state
      if key.startswith('app:')
  } == expected_keys
  assert (
      set(await session_service.get_user_state(app_name='my_app', user_id='u1'))
      == expected_keys
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('light_copy', [False, True])
async def test_get_user_state_copies_to_session_state_depth(light_copy):
  """get_user_state copies as deeply as a session's own state is copied.

  Light copy exists to skip the recursive copy, so under it nested values stay
  shared with the service; without it they are deep-copied.
  """
  override_feature_enabled(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  )
  try:
    service = InMemorySessionService()
    await service.create_session(
        app_name='my_app',
        user_id='u1',
        session_id='s1',
        state={'user:profile': {'name': 'Alice'}, 'sk1': {'n': 1}},
    )

    user_state = await service.get_user_state(app_name='my_app', user_id='u1')
    user_state['profile']['name'] = 'Mallory'
    user_state['added'] = 1

    session = await service.get_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )
    stored = service.sessions['my_app']['u1']['s1']
    session_state_is_shared = session.state['sk1'] is stored.state['sk1']

    assert (
        user_state['profile'] is service.user_state['my_app']['u1']['profile']
    ) == session_state_is_shared
    assert (
        service.user_state['my_app']['u1']['profile'] == {'name': 'Mallory'}
    ) == session_state_is_shared
    # A later session of the same user reads the same user state.
    later = await service.create_session(
        app_name='my_app', user_id='u1', session_id='s2'
    )
    assert (later.state['user:profile'] == {'name': 'Mallory'}) == (
        session_state_is_shared
    )
    assert 'added' not in service.user_state['my_app']['u1']
  finally:
    override_feature_enabled(
        FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, False
    )


@pytest.mark.parametrize('light_copy', [False, True])
@pytest.mark.parametrize('synchronous', [False, True])
async def test_in_memory_initial_state_uses_configured_copy_depth(
    light_copy, synchronous
):
  """Initial state is stored as deeply copied as the configured copy depth."""
  override_feature_enabled(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  )
  try:
    service = InMemorySessionService()
    initial_state = {
        'app:config': {'values': ['original']},
        'user:profile': {'values': ['original']},
        'cart': {'values': ['original']},
        # Dropped temporary values must not be traversed by deepcopy.
        'temp:ignored': threading.Lock(),
    }
    kwargs = dict(
        app_name='my_app', user_id='u1', session_id='s1', state=initial_state
    )
    if synchronous:
      service.create_session_sync(**kwargs)
    else:
      await service.create_session(**kwargs)

    for key in ('app:config', 'user:profile', 'cart'):
      initial_state[key]['values'].append('changed')
    initial_state['added'] = {'values': ['changed']}
    stored = await service.get_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )

    expected_values = ['original', 'changed'] if light_copy else ['original']
    assert stored.state == {
        key: {'values': expected_values}
        for key in ('app:config', 'user:profile', 'cart')
    }
  finally:
    override_feature_enabled(
        FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, False
    )


@pytest.mark.parametrize('light_copy', [False, True])
async def test_in_memory_append_event_uses_configured_copy_depth(light_copy):
  """Appended events and state deltas copy to the configured copy depth."""
  override_feature_enabled(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  )
  try:
    service = InMemorySessionService()
    session = await service.create_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )
    temp_lock = threading.Lock()
    event = Event(
        invocation_id='inv1',
        author='agent',
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='original answer')]
        ),
        custom_metadata={'tags': ['initial']},
        actions=EventActions(
            state_delta={
                'app:config': {'values': ['original']},
                'user:profile': {'values': ['original']},
                'cart': {'values': ['original']},
                # Dropped temporary values must not be traversed by deepcopy.
                'temp:ignored': temp_lock,
            },
            artifact_delta={'report.txt': 1},
        ),
    )

    await service.append_event(session=session, event=event)
    event.content.parts[0].text = 'mutated after append'
    event.custom_metadata['tags'].append('changed')
    for key in ('app:config', 'user:profile', 'cart'):
      event.actions.state_delta[key]['values'].append('changed')
    event.actions.state_delta['added'] = {'values': ['changed']}
    event.actions.artifact_delta['report.txt'] = 99

    stored = await service.get_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )
    user_state = await service.get_user_state(app_name='my_app', user_id='u1')
    expected_text = 'mutated after append' if light_copy else 'original answer'
    expected_tags = ['initial', 'changed'] if light_copy else ['initial']
    expected_values = ['original', 'changed'] if light_copy else ['original']
    expected_version = 99 if light_copy else 1
    assert session.state['temp:ignored'] is temp_lock
    assert stored.events[0].content.parts[0].text == expected_text
    assert stored.events[0].custom_metadata == {'tags': expected_tags}
    assert stored.events[0].actions.artifact_delta == {
        'report.txt': expected_version
    }
    assert stored.state == {
        key: {'values': expected_values}
        for key in ('app:config', 'user:profile', 'cart')
    }
    assert user_state == {'profile': {'values': expected_values}}
  finally:
    override_feature_enabled(
        FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('light_copy', [False, True])
@pytest.mark.parametrize('session_source', ['create', 'get', 'list'])
async def test_returned_session_scoped_state_uses_configured_copy_depth(
    light_copy, session_source
):
  """Returned sessions copy nested scoped state to the configured depth."""
  override_feature_enabled(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  )
  try:
    service = InMemorySessionService()
    created = await service.create_session(
        app_name='my_app',
        user_id='u1',
        session_id='s1',
        state={
            'app:config': {'theme': 'light'},
            'user:profile': {'name': 'Alice'},
        },
    )

    if session_source == 'create':
      returned = created
    elif session_source == 'get':
      returned = await service.get_session(
          app_name='my_app', user_id='u1', session_id='s1'
      )
    else:
      returned = (
          await service.list_sessions(app_name='my_app', user_id='u1')
      ).sessions[0]

    returned.state['app:config']['theme'] = 'dark'
    returned.state['user:profile']['name'] = 'Mallory'
    later = await service.create_session(
        app_name='my_app', user_id='u1', session_id='s2'
    )

    expected_theme = 'dark' if light_copy else 'light'
    expected_name = 'Mallory' if light_copy else 'Alice'
    assert later.state['app:config']['theme'] == expected_theme
    assert later.state['user:profile']['name'] == expected_name
  finally:
    override_feature_enabled(
        FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, False
    )


class _CountsDeepCopies:
  """A value that records how often it is deep-copied."""

  def __init__(self):
    self.copies = 0

  def __deepcopy__(self, memo):
    self.copies += 1
    return _CountsDeepCopies()


def _mutable_object_ids(value: Any, seen: set[int] | None = None) -> set[int]:
  """Returns the ids of every container and model reachable from value."""
  seen = set() if seen is None else seen
  if isinstance(value, (str, int, float, bytes, enum.Enum, type(None))):
    return seen
  if id(value) in seen:
    return seen
  seen.add(id(value))
  if isinstance(value, dict):
    children = list(value.values())
  elif isinstance(value, (list, tuple, set, frozenset)):
    children = list(value)
  else:
    children = list(vars(value).values())
    children.append(getattr(value, '__pydantic_private__', None))
  for child in children:
    _mutable_object_ids(child, seen)
  return seen


@pytest.mark.asyncio
async def test_in_memory_get_session_copies_only_selected_events():
  """A filtered read pays to copy the events it returns and no others."""
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )
  await service.append_event(
      session, Event(author='user', custom_metadata={'v': _CountsDeepCopies()})
  )
  await service.append_event(session, Event(author='user', invocation_id='i2'))
  stored_old_value = (
      service.sessions['my_app']['u1']['s1'].events[0].custom_metadata['v']
  )

  fetched = await service.get_session(
      app_name='my_app',
      user_id='u1',
      session_id='s1',
      config=GetSessionConfig(num_recent_events=1),
  )

  assert [e.invocation_id for e in fetched.events] == ['i2']
  assert stored_old_value.copies == 0


@pytest.mark.asyncio
async def test_in_memory_get_session_events_share_nothing_with_storage():
  """A returned event equals the stored one but shares no object with it."""
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )
  event = Event(
      author='agent',
      content=types.Content(
          role='model',
          parts=[
              types.Part(text='hi', part_metadata={'k': ['v']}),
              types.Part(
                  function_call=types.FunctionCall(
                      name='tool',
                      args={'a': {'b': 1}},
                      partial_args=[types.PartialArg(json_path='$.a')],
                  )
              ),
          ],
      ),
      usage_metadata=types.GenerateContentResponseUsageMetadata(
          prompt_tokens_details=[
              types.ModalityTokenCount(
                  modality=types.MediaModality.TEXT, token_count=3
              )
          ],
      ),
      output_transcription=types.Transcription(text='hi'),
      actions=EventActions(state_delta={'k': {'n': [1]}}),
      long_running_tool_ids={'f1'},
  )
  await service.append_event(session, event)

  fetched = await service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  stored_event = service.sessions['my_app']['u1']['s1'].events[0]
  assert fetched.events[0] == stored_event
  assert _mutable_object_ids(fetched.events[0]).isdisjoint(
      _mutable_object_ids(stored_event)
  )


@pytest.mark.asyncio
async def test_in_memory_get_session_keeps_shared_state_values_shared():
  """Two state keys holding one value still hold one value after a read."""
  service = InMemorySessionService()
  await service.create_session(app_name='my_app', user_id='u1', session_id='s1')
  stored = service.sessions['my_app']['u1']['s1']
  stored.state['x'] = stored.state['y'] = {'n': [1]}

  fetched = await service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  assert fetched.state['x'] is fetched.state['y']
  assert fetched.state['x'] is not stored.state['x']


@pytest.mark.asyncio
async def test_in_memory_get_session_copies_mock_events():
  """A test that stores a mock event gets a copy of it back, not the mock."""
  service = InMemorySessionService()
  await service.create_session(app_name='my_app', user_id='u1', session_id='s1')
  stored_event = mock.Mock(spec=Event)
  service.sessions['my_app']['u1']['s1'].events.append(stored_event)

  fetched = await service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  assert isinstance(fetched.events[0], mock.Mock)
  assert fetched.events[0] is not stored_event


@pytest.mark.asyncio
async def test_in_memory_list_sessions_omits_events_without_copying_them():
  """An event holding a value that cannot be copied is still listable."""
  service = InMemorySessionService()
  session = await service.create_session(app_name='my_app', user_id='user')
  service.sessions['my_app']['user'][session.id].events.append(
      Event(author='user', custom_metadata={'lock': threading.Lock()})
  )

  response = await service.list_sessions(app_name='my_app', user_id='user')

  assert [listed.events for listed in response.sessions] == [[]]
  assert len(service.sessions['my_app']['user'][session.id].events) == 1


@pytest.mark.asyncio
async def test_in_memory_get_session_copies_private_attributes():
  """A returned session carries the private attributes the stored one has."""
  service = InMemorySessionService()
  await service.create_session(app_name='my_app', user_id='u1', session_id='s1')
  service.sessions['my_app']['u1']['s1']._storage_update_marker = 'm1'

  fetched = await service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )

  assert fetched._storage_update_marker == 'm1'


@pytest.mark.asyncio
async def test_vertex_ai_session_service_raises_not_implemented_for_get_user_state():
  """Verifies VertexAiSessionService raises NotImplementedError."""
  service = VertexAiSessionService(project='proj', location='us-central1')
  with pytest.raises(NotImplementedError):
    await service.get_user_state(app_name='my_app', user_id='u1')


def test_database_session_service_visible_in_module_namespace():
  """DatabaseSessionService must be in dir() so Sphinx autodoc renders it.

  It is imported lazily via module __getattr__, so without an explicit
  __dir__ it drops out of the generated API reference.
  """
  import google.adk.sessions as sessions_module

  assert 'DatabaseSessionService' in dir(sessions_module)
  assert sessions_module.DatabaseSessionService is DatabaseSessionService


@pytest.mark.asyncio
async def test_database_session_service_with_db_url():
  """Test DatabaseSessionService initialization with db_url."""
  # Test db_url as positional argument
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  app_name = 'test_app'
  user_id = 'test_user'

  # Create and retrieve a session
  session = await service.create_session(
      app_name=app_name, user_id=user_id, state={'key': 'value'}
  )
  assert session.app_name == app_name
  assert session.user_id == user_id
  assert session.state == {'key': 'value'}

  # Let's check that we can retrieve it
  retrieved = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert retrieved == session

  # test db_url as keyword argument
  service2 = DatabaseSessionService(db_url='sqlite+aiosqlite:///:memory:')
  session2 = await service2.create_session(
      app_name=app_name, user_id=user_id, state={'key': 'value2'}
  )
  assert session2.state == {'key': 'value2'}


@pytest.mark.asyncio
async def test_database_session_service_with_db_engine():
  """Test DatabaseSessionService initialization with db_engine."""
  # Create an engine manually with StaticPool to avoid flakes
  engine = create_async_engine(
      'sqlite+aiosqlite:///:memory:',
      poolclass=StaticPool,
      connect_args={'check_same_thread': False},
  )

  # Create service with db_engine
  service = DatabaseSessionService(db_engine=engine)
  app_name = 'test_app'
  user_id = 'test_user'

  # Create and retrieve a session
  session = await service.create_session(
      app_name=app_name, user_id=user_id, state={'key': 'value'}
  )
  assert session.app_name == app_name
  assert session.user_id == user_id
  assert session.state == {'key': 'value'}

  # Let's check that we can retrieve it
  retrieved = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )
  assert retrieved == session


@pytest.mark.asyncio
async def test_database_session_service_caller_owned_engine_not_disposed_on_close():
  """Verifies that a caller-owned engine is not disposed when the service is closed."""
  engine = create_async_engine(
      'sqlite+aiosqlite:///:memory:',
      poolclass=StaticPool,
      connect_args={'check_same_thread': False},
  )

  service = DatabaseSessionService(db_engine=engine)

  # Use the service
  session = await service.create_session(app_name='app', user_id='user')
  assert session is not None

  # Close the service
  await service.close()

  # Verify engine is still usable by running a query
  async with engine.connect() as conn:
    result = await conn.execute(text('SELECT 1;'))
    assert result.scalar() == 1


@pytest.mark.asyncio
async def test_database_session_service_requires_one_argument():
  """Test that DatabaseSessionService requires exactly one of db_url or db_engine."""
  # Neither argument provided
  with pytest.raises(
      ValueError,
      match="Exactly one of 'db_url' or 'db_engine' must be provided",
  ):
    DatabaseSessionService()

  # Both arguments provided
  engine = create_async_engine('sqlite+aiosqlite:///:memory:')
  with pytest.raises(
      ValueError,
      match="Exactly one of 'db_url' or 'db_engine' must be provided",
  ):
    DatabaseSessionService(
        db_url='sqlite+aiosqlite:///:memory:', db_engine=engine
    )


@pytest.mark.parametrize(
    'raised_error',
    [
        RuntimeError('boom'),
        ArgumentError('bad argument'),
        ImportError('no driver'),
        InvalidRequestError('not an async driver'),
    ],
)
def test_database_session_service_engine_error_hides_password(raised_error):
  """Engine creation errors must not put the DB password in the message."""
  password = 'sup3r-s3cret'
  db_url = f'postgresql+asyncpg://user:{password}@localhost:5432/db'

  with mock.patch.object(
      database_session_service,
      'create_async_engine',
      side_effect=raised_error,
  ):
    with pytest.raises(ValueError) as exc_info:
      DatabaseSessionService(db_url)

  message = str(exc_info.value)
  assert password not in message
  # The redacted URL is still there, so the error stays diagnosable.
  assert 'postgresql+asyncpg://user:***@localhost:5432/db' in message


def test_database_session_service_malformed_url_reports_usable_error():
  """A URL too malformed to parse still yields a usable, leak-free error."""
  # make_url() itself rejects this, so redaction cannot parse it either and
  # must fall back to a placeholder rather than echoing the raw string.
  db_url = 'definitely not a url sup3r-s3cret'

  with pytest.raises(ValueError) as exc_info:
    DatabaseSessionService(db_url)

  message = str(exc_info.value)
  assert 'sup3r-s3cret' not in message
  assert 'Invalid database URL format or argument' in message
  assert isinstance(exc_info.value.__cause__, ArgumentError)


def test_database_session_service_sync_driver_url_names_async_driver():
  """A synchronous URL is the common mistake, so name the driver that works."""
  with pytest.raises(ValueError) as exc_info:
    DatabaseSessionService('sqlite:///sessions.db')

  message = str(exc_info.value)
  assert 'synchronous' in message
  assert 'sqlite+aiosqlite' in message


@pytest.mark.asyncio
async def test_database_session_service_sqlite_file_timestamp_read_after_reopen(
    tmp_path,
):
  """Regression test for SQLite REAL-affinity timestamp reads."""
  # SQLite REAL-affinity columns can end up storing raw Unix epoch floats
  # instead of the text format SQLAlchemy's DateTime type normally writes
  # (for example, if the row was written by a different code path than the
  # SQLAlchemy ORM). Reading such a row back must not raise TypeError, since
  # TypeDecorator.process_result_value runs after the impl's own result
  # processor, which chokes on a float before process_result_value can run.
  # This test forces that condition directly via raw SQL.
  db_path = tmp_path / 'timestamp_regression.db'
  db_url = f'sqlite+aiosqlite:///{db_path}'
  app_name = 'my_app'
  user_id = 'user'

  service = DatabaseSessionService(db_url)
  try:
    session = await service.create_session(app_name=app_name, user_id=user_id)
    event = Event(author='user', timestamp=time.time())
    await service.append_event(session, event)
  finally:
    await service.close()

  # Directly overwrite the stored timestamp with a raw float via raw SQL,
  # simulating a REAL-affinity column value that bypassed SQLAlchemy's
  # normal text-based DateTime serialization.
  raw_epoch_float = time.time()
  conn = sqlite3.connect(str(db_path))
  try:
    cursor = conn.execute(
        'UPDATE events SET timestamp = ? WHERE session_id = ?',
        (raw_epoch_float, session.id),
    )
    # Without a row here the reopen below never sees a float, and the test
    # would pass without exercising the REAL-affinity path at all.
    assert cursor.rowcount == 1
    conn.commit()
  finally:
    conn.close()

  # Read it back with a fresh service instance; this must not raise
  # TypeError: fromisoformat: argument must be str.
  service2 = DatabaseSessionService(db_url)
  try:
    retrieved_session = await service2.get_session(
        app_name=app_name, user_id=user_id, session_id=session.id
    )
  finally:
    await service2.close()

  assert retrieved_session is not None
  assert len(retrieved_session.events) == 1
  # The returned timestamp is deserialized from the event_data blob rather than
  # from the DATETIME column overwritten above, so it still holds the value the
  # event was created with. Comparing it to the wall clock read for the raw
  # write instead only holds while both reads land in the same second.
  assert retrieved_session.events[0].timestamp == event.timestamp


@pytest.fixture
def local_timezone_with_dst():
  """Runs the test in a local timezone that repeats an hour every autumn.

  ``time.tzset`` is POSIX-only, so on other platforms the test runs in the
  host zone instead. Restoring ``TZ`` without a second ``tzset`` would leave
  the C library pinned for the rest of the session, so both are undone.
  """
  if not hasattr(time, 'tzset'):
    yield
    return
  original_tz = os.environ.get('TZ')
  os.environ['TZ'] = 'America/New_York'
  time.tzset()
  try:
    yield
  finally:
    if original_tz is None:
      del os.environ['TZ']
    else:
      os.environ['TZ'] = original_tz
    time.tzset()


@pytest.mark.asyncio
async def test_get_session_keeps_exact_epoch_across_a_repeated_local_hour(
    session_service, local_timezone_with_dst
):
  """Events written during a repeated local hour read back at the same instant.

  2024-11-03 06:00 and 06:30 UTC are 01:00 and 01:30 in US Eastern for the
  second time that morning; the same local wall-clock times already happened
  an hour earlier. A round trip that reconstructs the epoch from local wall
  clock alone cannot tell the two passes apart, so those events come back an
  hour early and sort into the wrong place in the conversation.
  """
  app_name = 'my_app'
  user_id = 'user'
  # Both instants fall in the repeated hour, so their local times are
  # ambiguous.
  repeated_hour_epochs = [1730613600.0, 1730615400.0]

  session = await session_service.create_session(
      app_name=app_name, user_id=user_id
  )
  for epoch in repeated_hour_epochs:
    await session_service.append_event(
        session, Event(author='user', timestamp=epoch)
    )

  retrieved_session = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )

  assert [
      event.timestamp for event in retrieved_session.events
  ] == repeated_hour_epochs


@pytest.mark.asyncio
@pytest.mark.parametrize('append_ids_in_reverse', [False, True])
async def test_get_session_orders_tied_timestamps_by_id(
    append_ids_in_reverse, tmp_path
):
  """DatabaseSessionService breaks tied timestamps by id, not append order."""
  app_name = 'my_app'
  user_id = 'user'
  event_ids = ['event_a', 'event_m', 'event_z']
  shared_timestamp = 100.0

  service = get_session_service(SessionServiceType.DATABASE, tmp_path)
  try:
    session = await service.create_session(app_name=app_name, user_id=user_id)
    append_order = (
        list(reversed(event_ids)) if append_ids_in_reverse else event_ids
    )
    for event_id in append_order:
      await service.append_event(
          session,
          Event(author='user', id=event_id, timestamp=shared_timestamp),
      )

    retrieved_session = await service.get_session(
        app_name=app_name, user_id=user_id, session_id=session.id
    )
  finally:
    await service.close()

  assert [event.id for event in retrieved_session.events] == event_ids


@pytest.mark.asyncio
@pytest.mark.parametrize('append_ids_in_reverse', [False, True])
async def test_sqlite_session_service_preserves_append_order_on_tied_timestamps(
    append_ids_in_reverse, tmp_path
):
  """SqliteSessionService returns tied-timestamp events in append order."""
  app_name = 'my_app'
  user_id = 'user'
  event_ids = ['event_a', 'event_m', 'event_z']
  shared_timestamp = 100.0

  service = get_session_service(SessionServiceType.SQLITE, tmp_path)
  session = await service.create_session(app_name=app_name, user_id=user_id)
  append_order = (
      list(reversed(event_ids)) if append_ids_in_reverse else event_ids
  )
  for event_id in append_order:
    await service.append_event(
        session,
        Event(author='user', id=event_id, timestamp=shared_timestamp),
    )

  retrieved_session = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session.id
  )

  assert [event.id for event in retrieved_session.events] == append_order


def test_delete_session_sync_removes_only_the_targeted_users_session():
  """Deleting is scoped to one (app, user, session) triple."""
  service = InMemorySessionService()
  app_name = 'my_app'
  service.create_session_sync(app_name=app_name, user_id='u1', session_id='s1')
  service.create_session_sync(app_name=app_name, user_id='u2', session_id='s1')

  service.delete_session_sync(app_name=app_name, user_id='u1', session_id='s1')

  assert (
      service.get_session_sync(app_name=app_name, user_id='u1', session_id='s1')
      is None
  )
  other_user_session = service.get_session_sync(
      app_name=app_name, user_id='u2', session_id='s1'
  )
  assert other_user_session is not None
  assert other_user_session.id == 's1'


def test_delete_session_sync_unknown_session_is_a_noop():
  """Deleting something that is not stored leaves the store untouched."""
  service = InMemorySessionService()
  app_name = 'my_app'
  service.create_session_sync(app_name=app_name, user_id='u1', session_id='s1')

  service.delete_session_sync(
      app_name=app_name, user_id='u1', session_id='unknown_session'
  )
  service.delete_session_sync(
      app_name=app_name, user_id='unknown_user', session_id='s1'
  )
  service.delete_session_sync(
      app_name='unknown_app', user_id='u1', session_id='s1'
  )

  assert (
      service.get_session_sync(app_name=app_name, user_id='u1', session_id='s1')
      is not None
  )


@pytest.mark.asyncio
async def test_delete_session_removes_empty_parent_maps():
  """Deleting a user's last session drops the empty user and app entries."""
  service = InMemorySessionService()
  session = await service.create_session(app_name='app', user_id='user')

  await service.delete_session(
      app_name='app', user_id='user', session_id=session.id
  )

  assert service.sessions == {}


@pytest.mark.asyncio
async def test_delete_session_keeps_users_remaining_sessions():
  """Deleting one session leaves the user's other sessions in place."""
  service = InMemorySessionService()
  deleted = await service.create_session(app_name='app', user_id='user')
  kept = await service.create_session(app_name='app', user_id='user')

  await service.delete_session(
      app_name='app', user_id='user', session_id=deleted.id
  )

  assert list(service.sessions['app']['user']) == [kept.id]


@pytest.mark.asyncio
async def test_list_sessions_sync_strips_events_and_merges_scoped_state():
  """Listed sessions carry merged app/user state but never their events."""
  service = InMemorySessionService()
  app_name = 'my_app'
  session = await service.create_session(
      app_name=app_name,
      user_id='u1',
      session_id='s1',
      state={
          'app:a': 'av',
          'user:u': 'uv',
          'sk': 'sv',
          'temp:t': 'tv',
      },
  )
  await service.append_event(
      session=session,
      event=Event(
          invocation_id='inv1',
          author='user',
          actions=EventActions(state_delta={'sk2': 'sv2'}),
      ),
  )

  response = service.list_sessions_sync(app_name=app_name, user_id='u1')

  assert [s.id for s in response.sessions] == ['s1']
  listed = response.sessions[0]
  # Events are deliberately dropped from the listing.
  assert listed.events == []
  # app: and user: values are merged back in under their prefixes, session
  # state is kept as-is, and temp: state is never stored.
  assert listed.state == {
      'app:a': 'av',
      'user:u': 'uv',
      'sk': 'sv',
      'sk2': 'sv2',
  }


def test_list_sessions_sync_unknown_app_or_user_returns_empty_response():
  """Listing an unknown app or user yields a response with no sessions."""
  service = InMemorySessionService()
  service.create_session_sync(app_name='my_app', user_id='u1', session_id='s1')

  assert service.list_sessions_sync(app_name='unknown_app').sessions == []
  assert (
      service.list_sessions_sync(
          app_name='my_app', user_id='unknown_user'
      ).sessions
      == []
  )
  assert [
      s.id for s in service.list_sessions_sync(app_name='my_app').sessions
  ] == ['s1']


# ---------------------------------------------------------------------------
# append_event idempotency for re-delivered events
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'session_service',
    [InMemorySessionService()],
    ids=['in_memory'],
)
async def test_append_event_is_idempotent_for_same_event_id(session_service):
  """Re-delivering an event must not duplicate entries or double-apply state.

  A caller that retries ``append_event`` (e.g. a write buffer behind an RPC)
  can re-deliver the same event either as the same object or as an equal
  copy, so both must be deduplicated.
  """
  app_name = 'test_app'
  user_id = 'user_dup'
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id, session_id='session_dup'
  )

  event = Event(
      invocation_id='inv_dup',
      author='user',
      actions=EventActions(state_delta={'session:counter': 1}),
  )

  # Re-deliver as the same object and again as an equal copy (a retried
  # call can produce either).
  await session_service.append_event(session=session, event=event)
  await session_service.append_event(session=session, event=event)
  await session_service.append_event(
      session=session, event=event.model_copy(deep=True)
  )

  # The storage session must contain the event exactly once.
  retrieved = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id='session_dup'
  )
  matching = [e for e in retrieved.events if e.id == event.id]
  assert (
      len(matching) == 1
  ), f'Expected 1 occurrence of event {event.id!r}, got {len(matching)}'

  # State must not be double-applied.
  assert (
      retrieved.state.get('session:counter') == 1
  ), 'State was applied more than once — duplicate event caused double-apply'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'session_service',
    [InMemorySessionService()],
    ids=['in_memory'],
)
async def test_append_different_events_not_deduplicated(session_service):
  """Distinct events must both be stored, even when they share an event id.

  Deduplication is keyed on object identity, not event id: a caller can
  legitimately reuse an id across genuinely different events (e.g. a test
  that patches uuid4 to a constant), and keying on id alone would silently
  drop the later events.
  """
  app_name = 'test_app'
  user_id = 'user_multi'
  session = await session_service.create_session(
      app_name=app_name, user_id=user_id, session_id='session_multi'
  )

  # Two genuinely different events that share an id, as happens when a test
  # patches uuid generation to a fixed value.
  shared_id = 'shared-event-id'
  e1 = Event(id=shared_id, invocation_id='inv_a', author='user')
  e2 = Event(id=shared_id, invocation_id='inv_b', author='agent')

  await session_service.append_event(session=session, event=e1)
  await session_service.append_event(session=session, event=e2)

  retrieved = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id='session_multi'
  )
  assert (
      len(retrieved.events) == 2
  ), f'Expected 2 distinct events, got {len(retrieved.events)}'
  assert [e.author for e in retrieved.events] == ['user', 'agent']


@pytest.fixture(params=[False, True], ids=['scan', 'event_id_index'])
def event_id_index(request: pytest.FixtureRequest):
  """Runs a test with IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX off and on."""
  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX, request.param
  ):
    yield request.param


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('event_id_index', 'expected_scans'),
    [(False, 20), (True, 1)],
    indirect=['event_id_index'],
    ids=['scan', 'event_id_index'],
)
async def test_append_event_rescans_stored_events_only_without_event_id_index(
    event_id_index, expected_scans
):
  """Appending distinct events reads the stored events once under the feature.

  Replaying a long history appends one event at a time, so a scan of every
  stored event per append makes the replay quadratic in its length. Without
  the feature every append scans, as it did before the feature existed.
  """
  del event_id_index

  class _CountingList(list):

    def __init__(self):
      super().__init__()
      self.iterations = 0

    def __iter__(self):
      self.iterations += 1
      return super().__iter__()

  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  stored = _CountingList()
  service.sessions['test_app']['u']['s'].events = stored

  for i in range(20):
    await service.append_event(
        session=session, event=Event(invocation_id=f'inv_{i}', author='agent')
    )

  assert len(stored) == 20
  assert stored.iterations == expected_scans


@pytest.mark.asyncio
async def test_append_event_dedupes_an_older_event_after_many_appends(
    event_id_index,
):
  """A re-delivered event is found however many events were stored after it."""
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  events = [Event(invocation_id=f'inv_{i}', author='agent') for i in range(50)]
  for event in events:
    await service.append_event(session=session, event=event)

  await service.append_event(
      session=session, event=events[3].model_copy(deep=True)
  )

  stored = service.sessions['test_app']['u']['s'].events
  assert [e.id for e in stored] == [e.id for e in events]


@pytest.mark.asyncio
async def test_append_event_keeps_distinct_events_that_share_an_id(
    event_id_index,
):
  """An event that shares a stored event's id but differs from it is stored."""
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  first = Event(id='shared-event-id', invocation_id='inv_a', author='user')
  second = Event(id='shared-event-id', invocation_id='inv_b', author='agent')

  await service.append_event(session=session, event=first)
  await service.append_event(session=session, event=second)
  await service.append_event(
      session=session, event=second.model_copy(deep=True)
  )

  stored = service.sessions['test_app']['u']['s'].events
  assert [e.author for e in stored] == ['user', 'agent']


@pytest.mark.asyncio
async def test_get_session_copies_only_selected_events_after_appends(
    event_id_index,
):
  """A filtered read copies no event it does not return, feature on or off."""
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  await service.append_event(
      session, Event(author='user', custom_metadata={'v': _CountsDeepCopies()})
  )
  await service.append_event(session, Event(author='user', invocation_id='i2'))
  stored_old_value = (
      service.sessions['test_app']['u']['s'].events[0].custom_metadata['v']
  )

  fetched = await service.get_session(
      app_name='test_app',
      user_id='u',
      session_id='s',
      config=GetSessionConfig(num_recent_events=1),
  )

  assert [e.invocation_id for e in fetched.events] == ['i2']
  assert stored_old_value.copies == 0


@pytest.mark.asyncio
async def test_append_event_dedupe_follows_stored_events_changed_elsewhere(
    event_id_index,
):
  """The duplicate check reflects stored events added or removed directly."""
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  first = Event(invocation_id='inv_1', author='agent')
  second = Event(invocation_id='inv_2', author='agent')
  await service.append_event(session=session, event=first)
  storage = service.sessions['test_app']['u']['s']

  # Added directly: a re-delivery is still a duplicate.
  storage.events.append(second)
  await service.append_event(session=session, event=second)
  assert [e.id for e in storage.events] == [first.id, second.id]

  # Removed directly: appending it again is not a duplicate.
  storage.events.remove(first)
  await service.append_event(session=session, event=first)
  assert [e.id for e in storage.events] == [second.id, first.id]

  # Replaced by a list with an event not seen before: its re-delivery is a
  # duplicate, and so is that of an event carried over.
  third = Event(invocation_id='inv_3', author='agent')
  storage.events = [*storage.events, third]
  await service.append_event(session=session, event=third)
  await service.append_event(session=session, event=second)
  assert [e.id for e in storage.events] == [second.id, first.id, third.id]


@pytest.mark.asyncio
async def test_append_event_dedupe_follows_an_equal_length_replacement(
    event_id_index,
):
  """A stored list replaced by another of the same length is read again."""
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  old = [Event(invocation_id=f'old_{i}', author='agent') for i in range(3)]
  new = [Event(invocation_id=f'new_{i}', author='agent') for i in range(3)]
  for event in old:
    await service.append_event(session=session, event=event)
  storage = service.sessions['test_app']['u']['s']

  storage.events = list(new)
  await service.append_event(session=session, event=new[1])

  assert [e.id for e in storage.events] == [e.id for e in new]


@pytest.mark.asyncio
async def test_append_event_dedupe_follows_a_last_event_changed_elsewhere(
    event_id_index,
):
  """A last stored event changed directly is noticed.

  The stored list and its length are as they were when the ids were read.
  """
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  first, second, third, fourth = (
      Event(invocation_id=f'inv_{i}', author='agent') for i in range(4)
  )
  await service.append_event(session=session, event=first)
  await service.append_event(session=session, event=second)
  storage = service.sessions['test_app']['u']['s']

  # Replaced in place: a re-delivery of the new last event is a duplicate.
  storage.events[-1] = third
  await service.append_event(session=session, event=third)
  assert [e.id for e in storage.events] == [first.id, third.id]

  # Removed and another added: its re-delivery is a duplicate too.
  storage.events.pop()
  storage.events.append(fourth)
  await service.append_event(session=session, event=fourth)
  assert [e.id for e in storage.events] == [first.id, fourth.id]


@pytest.mark.asyncio
async def test_append_event_reads_ids_of_a_list_changed_elsewhere_once():
  """Ids read from a list that already holds events serve later calls too."""

  class _CountingList(list):

    def __init__(self, events):
      super().__init__(events)
      self.iterations = 0

    def __iter__(self):
      self.iterations += 1
      return super().__iter__()

  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  first = Event(invocation_id='inv_1', author='agent')
  second = Event(invocation_id='inv_2', author='agent')
  stored = _CountingList([first, second])
  service.sessions['test_app']['u']['s'].events = stored

  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX, True
  ):
    await service.append_event(session=session, event=first)
    await service.append_event(session=session, event=second)

  # One read of the ids, then one equality check for each re-delivery.
  assert stored.iterations == 3
  assert [e.id for e in stored] == [first.id, second.id]


def test_stored_event_ids_of_a_session_without_events_are_read_once():
  """The ids of a stored session that has no events are not read twice."""
  session = Session(id='s', app_name='test_app', user_id='u')

  ids_read = in_memory_session_service._stored_event_ids(session)

  assert in_memory_session_service._stored_event_ids(session) is ids_read
  assert ids_read.last is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('event_id_index', 'expected_invocation_ids'),
    [(False, ['inv_2', 'inv_3']), (True, ['inv_2', 'inv_3', 'inv_2'])],
    indirect=['event_id_index'],
    ids=['scan', 'event_id_index'],
)
async def test_append_event_misses_an_in_place_swap_under_event_id_index(
    event_id_index, expected_invocation_ids
):
  """Pins one of two cases the feature changes: an in-place swap is missed.

  A stored event before the last one, replaced in place by one with another id,
  leaves the list, its length and its last event as they were, so under the
  feature an equal re-delivery of the new event is stored a second time. Without
  the feature it is a duplicate. One event removed and another inserted before
  the last one is the same case.
  """
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  first = Event(invocation_id='inv_1', author='agent')
  second = Event(invocation_id='inv_2', author='agent')
  third = Event(invocation_id='inv_3', author='agent')
  await service.append_event(session=session, event=first)
  await service.append_event(session=session, event=third)
  storage = service.sessions['test_app']['u']['s']

  storage.events[0] = second
  await service.append_event(session=session, event=second)

  assert [e.invocation_id for e in storage.events] == expected_invocation_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('light_copy', 'event_id_index', 'expected_ids'),
    [
        (False, False, ['old-id', 'new-id']),
        (False, True, ['old-id', 'new-id']),
        (True, False, ['new-id']),
        (True, True, ['new-id', 'new-id']),
    ],
    indirect=['event_id_index'],
    ids=['deep_scan', 'deep_index', 'light_scan', 'light_index'],
)
async def test_append_event_misses_an_id_set_after_append_under_event_id_index(
    light_copy, event_id_index, expected_ids
):
  """Pins the other case the feature changes: a stored event given a new id.

  Under light copy the stored event is the object that was appended. When the
  caller sets its id afterwards, the ids read earlier still hold the old one,
  so under the feature an equal re-delivery with the new id is stored a second
  time. Without the feature it is a duplicate. Without light copy the stored
  event is a copy and keeps the old id, with the feature or without.
  """
  del event_id_index
  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  ):
    service = InMemorySessionService()
    session = await service.create_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    event = Event(id='old-id', invocation_id='inv_1', author='agent')
    await service.append_event(session=session, event=event)
    storage = service.sessions['test_app']['u']['s']

    event.id = 'new-id'
    await service.append_event(
        session=session, event=event.model_copy(deep=True)
    )

    assert [e.id for e in storage.events] == expected_ids


@pytest.mark.asyncio
async def test_append_event_dedupes_after_a_partial_event(event_id_index):
  """A partial event stores nothing; later events dedupe as before it."""
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  first = Event(invocation_id='inv_1', author='agent')
  second = Event(invocation_id='inv_2', author='agent')
  await service.append_event(session=session, event=first)
  await service.append_event(
      session=session,
      event=Event(invocation_id='inv_partial', author='agent', partial=True),
  )
  await service.append_event(session=session, event=second)

  for event in (second, first):
    await service.append_event(
        session=session, event=event.model_copy(deep=True)
    )

  stored = service.sessions['test_app']['u']['s'].events
  assert [e.id for e in stored] == [first.id, second.id]


@pytest.mark.asyncio
async def test_append_event_dedupes_through_the_stored_session(event_id_index):
  """Appending through the stored session object itself dedupes too."""
  del event_id_index
  service = InMemorySessionService()
  await service.create_session(app_name='test_app', user_id='u', session_id='s')
  storage = service.sessions['test_app']['u']['s']
  events = [Event(invocation_id=f'inv_{i}', author='agent') for i in range(5)]
  for event in events:
    await service.append_event(session=storage, event=event)

  await service.append_event(
      session=storage, event=events[1].model_copy(deep=True)
  )

  assert [e.id for e in storage.events] == [e.id for e in events]


@pytest.mark.asyncio
async def test_append_event_reads_ids_again_after_event_id_index_was_off():
  """Events stored while the feature was off are known once it is on again."""
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  storage = service.sessions['test_app']['u']['s']
  first, second, third, fourth = (
      Event(invocation_id=f'inv_{i}', author='agent') for i in range(4)
  )
  feature = FeatureName.IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX
  with temporary_feature_override(feature, True):
    for event in (first, second, third):
      await service.append_event(session=session, event=event)

  with temporary_feature_override(feature, False):
    await service.append_event(session=session, event=fourth)
    # Same list, length and last event as when the ids were read, with another
    # event in it.
    storage.events.remove(fourth)
    storage.events[0] = fourth

  with temporary_feature_override(feature, True):
    await service.append_event(
        session=session, event=fourth.model_copy(deep=True)
    )

  assert [e.id for e in storage.events] == [fourth.id, second.id, third.id]


@pytest.mark.asyncio
@pytest.mark.parametrize('light_copy', [False, True])
@pytest.mark.parametrize('private_attributes_dropped', [False, True])
async def test_append_event_accepts_a_stored_session_without_an_id_cache(
    light_copy, private_attributes_dropped, event_id_index
):
  """A stored session that holds no id cache is read, appended to and deduped.

  `Session` gives every instance a cache, an unpickled instance too. This is a
  session whose private attributes other code removed or replaced.
  """
  del event_id_index
  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  ):
    service = InMemorySessionService()
    session = await service.create_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    first = Event(invocation_id='inv_1', author='agent')
    await service.append_event(session=session, event=first)
    storage = service.sessions['test_app']['u']['s']
    if private_attributes_dropped:
      object.__setattr__(storage, '__pydantic_private__', None)
    else:
      del storage.__pydantic_private__['_stored_event_ids']

    fetched = await service.get_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    listed = await service.list_sessions(app_name='test_app', user_id='u')
    second = Event(invocation_id='inv_2', author='agent')
    await service.append_event(session=fetched, event=second)
    await service.append_event(
        session=fetched, event=first.model_copy(deep=True)
    )
    await service.append_event(
        session=fetched, event=second.model_copy(deep=True)
    )

    assert len(listed.sessions) == 1
    assert [e.id for e in fetched.events] == [first.id, second.id]
    assert [e.id for e in storage.events] == [first.id, second.id]


@pytest.mark.asyncio
async def test_stored_session_pickles_without_its_event_id_cache(
    event_id_index,
):
  """A stored session's pickle leaves the id cache out, and loads with one.

  The pickle names nothing that code without the cache lacks, the session it
  gives equals the one pickled, and pickling leaves the stored session's own
  cache as it was.
  """
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s', state={'k': 1}
  )
  event = Event(invocation_id='inv_1', author='agent')
  await service.append_event(session=session, event=event)
  storage = service.sessions['test_app']['u']['s']
  cache_before = storage._stored_event_ids

  pickled = pickle.dumps(storage)
  restored = pickle.loads(pickled)

  assert b'StoredEventIds' not in pickled
  assert b'_stored_event_ids' not in pickled
  assert restored == storage
  assert [e.id for e in restored.events] == [event.id]
  assert restored._stored_event_ids.events is None
  assert restored._stored_event_ids.ids == set()
  assert storage._stored_event_ids is cache_before
  assert (cache_before.events is storage.events) == event_id_index


def test_session_unpickled_from_a_state_without_an_id_cache_gets_one():
  """A pickle state made before the id cache existed loads like any other."""
  session = Session(id='s', app_name='test_app', user_id='u', state={'k': 1})
  state = {
      '__dict__': dict(session.__dict__),
      '__pydantic_extra__': None,
      '__pydantic_fields_set__': set(session.__pydantic_fields_set__),
      '__pydantic_private__': {
          k: v
          for k, v in session.__pydantic_private__.items()
          if k != '_stored_event_ids'
      },
  }
  private_before = dict(state['__pydantic_private__'])

  restored = Session.__new__(Session)
  restored.__setstate__(state)

  assert restored == session
  assert isinstance(restored._stored_event_ids, StoredEventIds)
  assert restored._storage_update_marker is None
  assert state['__pydantic_private__'] == private_before


def test_session_pickle_keeps_dropped_private_attributes_dropped():
  """A session without private attributes pickles and loads as one without."""
  session = Session(id='s', app_name='test_app', user_id='u')
  object.__setattr__(session, '__pydantic_private__', None)

  restored = pickle.loads(pickle.dumps(session))

  assert restored.__pydantic_private__ is None
  assert restored.model_dump() == session.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize('light_copy', [False, True])
async def test_append_event_dedupes_on_an_unpickled_stored_session(
    light_copy, event_id_index
):
  """An unpickled session put into `sessions` is appended to and deduped."""
  del event_id_index
  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  ):
    service = InMemorySessionService()
    session = await service.create_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    first = Event(invocation_id='inv_1', author='agent')
    await service.append_event(session=session, event=first)
    service.sessions['test_app']['u']['s'] = pickle.loads(
        pickle.dumps(service.sessions['test_app']['u']['s'])
    )
    storage = service.sessions['test_app']['u']['s']

    fetched = await service.get_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    second = Event(invocation_id='inv_2', author='agent')
    await service.append_event(session=fetched, event=second)
    await service.append_event(
        session=fetched, event=first.model_copy(deep=True)
    )
    await service.append_event(
        session=fetched, event=second.model_copy(deep=True)
    )

    assert [e.id for e in storage.events] == [first.id, second.id]


@pytest.mark.asyncio
async def test_append_event_dedupe_does_not_survive_session_deletion(
    event_id_index,
):
  """A re-created session does not treat the old session's events as stored."""
  del event_id_index
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  event = Event(invocation_id='inv_1', author='agent')
  await service.append_event(session=session, event=event)
  await service.delete_session(app_name='test_app', user_id='u', session_id='s')

  session = await service.create_session(
      app_name='test_app', user_id='u', session_id='s'
  )
  await service.append_event(session=session, event=event)

  stored = service.sessions['test_app']['u']['s'].events
  assert [e.id for e in stored] == [event.id]


@pytest.mark.asyncio
@pytest.mark.parametrize('light_copy', [False, True])
async def test_append_event_keeps_no_events_of_a_session_dropped_elsewhere(
    light_copy, event_id_index
):
  """A session removed from `sessions` directly leaves its events unheld.

  A subclass may evict by popping from `sessions` rather than through
  `delete_session`. Neither the service nor a session it returned earlier may
  keep the evicted session's event list alive.
  """
  del event_id_index

  class _WeakRefList(list):
    pass

  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  ):
    service = InMemorySessionService()
    session = await service.create_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    stored = _WeakRefList()
    service.sessions['test_app']['u']['s'].events = stored
    for i in range(3):
      await service.append_event(
          session=session,
          event=Event(invocation_id=f'inv_{i}', author='agent'),
      )
    fetched = await service.get_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    listed = await service.list_sessions(app_name='test_app', user_id='u')
    assert len(stored) == 3
    stored_ref = weakref.ref(stored)
    del stored

    service.sessions['test_app']['u'].pop('s')
    gc.collect()

    assert stored_ref() is None
    assert len(fetched.events) == 3
    assert len(listed.sessions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('light_copy', [False, True])
async def test_append_event_does_not_change_session_equality(
    light_copy, event_id_index
):
  """Sessions with equal fields are equal whichever of them stored events."""
  del event_id_index
  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, light_copy
  ):
    service = InMemorySessionService()
    session = await service.create_session(
        app_name='test_app', user_id='u', session_id='s'
    )
    event = Event(invocation_id='inv_1', author='agent')
    await service.append_event(session=session, event=event)
    stored = service.sessions['test_app']['u']['s']
    fetched = await service.get_session(
        app_name='test_app', user_id='u', session_id='s'
    )

    built = Session(
        id='s',
        app_name='test_app',
        user_id='u',
        events=[event],
        last_update_time=stored.last_update_time,
    )

    assert stored == built
    assert fetched == built
    assert fetched == stored


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'service_type',
    [
        SessionServiceType.IN_MEMORY,
        SessionServiceType.SQLITE,
        SessionServiceType.DATABASE,
    ],
)
async def test_append_event_applies_and_trims_temp_state_once(
    service_type: SessionServiceType, tmp_path
):
  """Persistent session services must not invoke _apply_temp_state/_trim_temp_delta_state twice."""
  session_service = get_session_service(service_type, tmp_path)
  session = await session_service.create_session(
      app_name='test_app', user_id='user_1', session_id='session_1'
  )
  event = Event(
      invocation_id='inv_1',
      author='agent',
      actions=EventActions(
          state_delta={'temp:scratch': 'ephemeral', 'persisted': 'val'}
      ),
  )
  with (
      mock.patch.object(
          session_service,
          '_apply_temp_state',
          wraps=session_service._apply_temp_state,
      ) as spy_apply,
      mock.patch.object(
          session_service,
          '_trim_temp_delta_state',
          wraps=session_service._trim_temp_delta_state,
      ) as spy_trim,
  ):
    await session_service.append_event(session=session, event=event)
    assert spy_apply.call_count == 1
    assert spy_trim.call_count == 1
  assert session.state.get('temp:scratch') == 'ephemeral'
  assert session.state.get('persisted') == 'val'


@pytest.mark.parametrize(
    'backend',
    [
        b
        for b in _conformance.BACKENDS
        if not b.name.startswith('in_memory_light_copy')
    ],
    ids=lambda b: b.name,
)
async def test_mutating_appended_event_does_not_change_stored_session(
    backend, tmp_path
):
  """Mutating an Event after append_event leaves saved session intact."""
  async with backend.make(tmp_path) as service:
    session = await service.create_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )
    event = Event(
        invocation_id='inv1',
        author='agent',
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='original answer')]
        ),
        custom_metadata={'tags': ['initial']},
        actions=EventActions(
            state_delta={
                'cart': {'items': ['coffee']},
                'user:prefs': {'themes': ['light']},
                'app:config': {'flags': ['v1']},
            },
            artifact_delta={'report.txt': 1},
        ),
    )
    await service.append_event(session=session, event=event)

    event.content.parts[0].text = 'mutated after append'
    event.custom_metadata['tags'].append('mutated')
    event.actions.state_delta['cart']['items'].append('tea')
    event.actions.state_delta['user:prefs']['themes'].append('dark')
    event.actions.state_delta['app:config']['flags'].append('v2')
    event.actions.state_delta['injected'] = 'bad'
    event.actions.artifact_delta['report.txt'] = 99

    reloaded = await service.get_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )
    same_user_session = await service.create_session(
        app_name='my_app', user_id='u1', session_id='s2'
    )
    other_user_session = await service.create_session(
        app_name='my_app', user_id='u2', session_id='s3'
    )
    assert reloaded.events[0].content.parts[0].text == 'original answer'
    assert reloaded.events[0].custom_metadata == {'tags': ['initial']}
    assert reloaded.events[0].actions.state_delta == {
        'cart': {'items': ['coffee']},
        'user:prefs': {'themes': ['light']},
        'app:config': {'flags': ['v1']},
    }
    assert reloaded.events[0].actions.artifact_delta == {'report.txt': 1}
    assert reloaded.state == {
        'cart': {'items': ['coffee']},
        'user:prefs': {'themes': ['light']},
        'app:config': {'flags': ['v1']},
    }
    assert same_user_session.state == {
        'user:prefs': {'themes': ['light']},
        'app:config': {'flags': ['v1']},
    }
    assert other_user_session.state == {'app:config': {'flags': ['v1']}}


@pytest.mark.parametrize(
    'backend',
    [
        b
        for b in _conformance.BACKENDS
        if not b.name.startswith('in_memory_light_copy')
    ],
    ids=lambda b: b.name,
)
async def test_mutating_caller_session_after_append_leaves_storage_intact(
    backend, tmp_path
):
  """Mutating the caller's Session after append_event leaves storage intact."""
  async with backend.make(tmp_path) as service:
    session = await service.create_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )
    event = Event(
        invocation_id='inv1',
        author='agent',
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='original answer')]
        ),
        actions=EventActions(
            state_delta={
                'cart': {'items': ['coffee']},
                'user:prefs': {'themes': ['light']},
                'app:config': {'flags': ['v1']},
            }
        ),
    )
    await service.append_event(session=session, event=event)

    session.events[0].content.parts[0].text = 'mutated via session'
    session.state['cart']['items'].append('tea')
    session.state['user:prefs']['themes'].append('dark')
    session.state['app:config']['flags'].append('v2')

    reloaded = await service.get_session(
        app_name='my_app', user_id='u1', session_id='s1'
    )
    assert reloaded.events[0].content.parts[0].text == 'original answer'
    assert reloaded.state == {
        'cart': {'items': ['coffee']},
        'user:prefs': {'themes': ['light']},
        'app:config': {'flags': ['v1']},
    }


async def test_in_memory_append_event_isolates_state_from_event_delta():
  """Mutating returned session state does not alter its event state_delta."""
  service = InMemorySessionService()
  session = await service.create_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )
  await service.append_event(
      session=session,
      event=Event(
          invocation_id='inv1',
          author='agent',
          actions=EventActions(state_delta={'cart': {'items': ['coffee']}}),
      ),
  )

  reloaded = await service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )
  reloaded.state['cart']['items'].append('tea')

  assert reloaded.events[0].actions.state_delta == {
      'cart': {'items': ['coffee']}
  }


async def test_in_memory_append_event_copies_given_stored_session():
  """Appending onto the stored Session isolates Event and state deltas."""
  service = InMemorySessionService()
  await service.create_session(app_name='my_app', user_id='u1', session_id='s1')
  stored_session = service.sessions['my_app']['u1']['s1']
  event = Event(
      invocation_id='inv1',
      author='agent',
      content=types.Content(
          role='model', parts=[types.Part.from_text(text='original answer')]
      ),
      actions=EventActions(
          state_delta={
              'cart': {'items': ['coffee']},
              'user:prefs': {'themes': ['light']},
              'app:config': {'flags': ['v1']},
          }
      ),
  )

  await service.append_event(session=stored_session, event=event)
  event.content.parts[0].text = 'mutated after append'
  event.actions.state_delta['cart']['items'].append('tea')
  event.actions.state_delta['user:prefs']['themes'].append('dark')
  event.actions.state_delta['app:config']['flags'].append('v2')

  reloaded = await service.get_session(
      app_name='my_app', user_id='u1', session_id='s1'
  )
  user_state = await service.get_user_state(app_name='my_app', user_id='u1')
  same_user_session = await service.create_session(
      app_name='my_app', user_id='u1', session_id='s2'
  )
  other_user_session = await service.create_session(
      app_name='my_app', user_id='u2', session_id='s3'
  )
  assert reloaded.events[0].content.parts[0].text == 'original answer'
  assert reloaded.state == {
      'cart': {'items': ['coffee']},
      'user:prefs': {'themes': ['light']},
      'app:config': {'flags': ['v1']},
  }
  assert user_state == {'prefs': {'themes': ['light']}}
  assert same_user_session.state == {
      'user:prefs': {'themes': ['light']},
      'app:config': {'flags': ['v1']},
  }
  assert other_user_session.state == {'app:config': {'flags': ['v1']}}
