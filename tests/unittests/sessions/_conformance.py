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

"""Backend registry behind the shared session service contract tests.

Every test that takes the ``session_service`` fixture states a behavior all
``BaseSessionService`` implementations owe their callers. A backend is only
held to those behaviors once it is registered here, so one left out of this
list can drift from the contract with no test disagreeing.

A backend that fails a contract test has to record it in ``divergences`` with
a written reason. The test is then marked ``xfail(strict=True)``, so the entry
becomes a defect anyone can pick up, and whoever fixes the backend has to
delete the entry in the same change.

The Vertex AI and Firestore backends are still missing from the list. Each
needs a stateful in-memory stand-in for its storage API first: the Firestore
tests drive a call-by-call mock that holds no state, and the Agent Engine fake
keys sessions by id alone rather than by app and user.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Mapping
import contextlib
import dataclasses
import pathlib

from google.adk.cli.utils.local_storage import PerAgentDatabaseSessionService
from google.adk.errors import SessionPersistenceError
from google.adk.events.event import Event
from google.adk.features import FeatureName
from google.adk.features import override_feature_enabled
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.integrations.mongodb import MongoDbSessionService
from google.adk.integrations.redis._config import RedisSessionServiceConfig
from google.adk.integrations.redis._redis_session_service import RedisSessionService
from google.adk.sessions import BufferedSessionService
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.sessions.sqlite_session_service import SqliteSessionService
import pytest
from typing_extensions import override

from ..integrations.mongodb._fake_mongo import FakeMongoClient
from ..integrations.redis._fake_redis import FakeRedisAsync

_MakeService = Callable[
    [pathlib.Path], contextlib.AbstractAsyncContextManager[BaseSessionService]
]


@dataclasses.dataclass(frozen=True)
class _Backend:
  """A session service implementation held to the shared contract."""

  name: str
  make: _MakeService
  divergences: Mapping[str, str] = dataclasses.field(default_factory=dict)
  """Contract test name -> the written reason this backend fails it today."""


@contextlib.asynccontextmanager
async def _make_in_memory(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  yield InMemorySessionService()


@contextlib.asynccontextmanager
async def _make_in_memory_light_copy(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  override_feature_enabled(
      FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, True
  )
  try:
    yield InMemorySessionService()
  finally:
    override_feature_enabled(
        FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, False
    )


@contextlib.asynccontextmanager
async def _make_in_memory_event_id_index(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX, True
  ):
    yield InMemorySessionService()


@contextlib.asynccontextmanager
async def _make_in_memory_light_copy_event_id_index(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  with temporary_feature_override(
      FeatureName.IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX, True
  ):
    async with _make_in_memory_light_copy(tmp_path) as service:
      yield service


@contextlib.asynccontextmanager
async def _make_database(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  service = DatabaseSessionService('sqlite+aiosqlite:///:memory:')
  try:
    yield service
  finally:
    await service.close()


@contextlib.asynccontextmanager
async def _make_sqlite(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  yield SqliteSessionService(str(tmp_path / 'sqlite.db'))


@contextlib.asynccontextmanager
async def _make_redis(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  yield RedisSessionService(
      config=RedisSessionServiceConfig(key_prefix='conformance:session:'),
      redis_client=FakeRedisAsync(),
  )


@contextlib.asynccontextmanager
async def _make_mongodb(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  yield MongoDbSessionService(
      mongo_client=FakeMongoClient(), database_name='conformance'
  )


@contextlib.asynccontextmanager
async def _make_buffered_in_memory(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  service = BufferedSessionService(InMemorySessionService())
  try:
    yield service
  finally:
    await _close_buffered(service)


@contextlib.asynccontextmanager
async def _make_buffered_database(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  # A file rather than an in-memory database: background writes run while the
  # caller reads, and an in-memory database shares one connection between them.
  delegate = DatabaseSessionService(
      f'sqlite+aiosqlite:///{tmp_path / "buffered.db"}'
  )
  service = BufferedSessionService(delegate)
  try:
    yield service
  finally:
    try:
      await _close_buffered(service)
    finally:
      await delegate.close()


class _BatchingInMemorySessionService(InMemorySessionService):
  """An in-memory store that also takes several events in one call."""

  @override
  async def append_events(
      self, session: Session, events: list[Event]
  ) -> list[Event]:
    return [await self.append_event(session, event) for event in events]


@contextlib.asynccontextmanager
async def _make_buffered_batching(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  del tmp_path
  service = BufferedSessionService(_BatchingInMemorySessionService())
  try:
    yield service
  finally:
    await _close_buffered(service)


async def _close_buffered(service: BufferedSessionService) -> None:
  # A contract test may leave a failed write behind on purpose, and the test
  # itself checks what it expects of it.
  with contextlib.suppress(SessionPersistenceError):
    await service.aclose()


_BUFFERED_DIVERGENCES = {
    'test_append_event_to_unknown_session_raises_session_not_found': (
        'Appends return before the store sees the event, so the missing'
        ' session is reported later, as a SessionPersistenceError from flush.'
    ),
}


_LONE_SURROGATE_REASON = (
    'Stored with model_dump_json(), which raises on a lone surrogate.'
)


@contextlib.asynccontextmanager
async def _make_per_agent_database(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseSessionService]:
  service = PerAgentDatabaseSessionService(agents_root=tmp_path)
  try:
    yield service
  finally:
    await service.close()


CONTRACT_TEST_MODULES = (
    'test_session_service',
    'test_session_service_resume',
)

BACKENDS = [
    _Backend('in_memory', _make_in_memory),
    _Backend('in_memory_light_copy', _make_in_memory_light_copy),
    _Backend('in_memory_event_id_index', _make_in_memory_event_id_index),
    _Backend(
        'in_memory_light_copy_event_id_index',
        _make_in_memory_light_copy_event_id_index,
    ),
    _Backend('database', _make_database),
    _Backend('sqlite', _make_sqlite),
    _Backend(
        'redis',
        _make_redis,
        divergences={
            'test_lone_surrogate_state_survives_a_later_state_delta': (
                _LONE_SURROGATE_REASON
            ),
            'test_event_with_lone_surrogate_round_trips': (
                _LONE_SURROGATE_REASON
            ),
        },
    ),
    _Backend(
        'mongodb',
        _make_mongodb,
        divergences={
            'test_event_with_lone_surrogate_round_trips': (
                _LONE_SURROGATE_REASON
            ),
        },
    ),
    _Backend('per_agent_database', _make_per_agent_database),
    _Backend(
        'buffered_in_memory',
        _make_buffered_in_memory,
        divergences={
            **_BUFFERED_DIVERGENCES,
            'test_append_event_with_non_serializable_state_delta': (
                'The test tells in-memory storage apart by its class, and an'
                ' in-memory store behind BufferedSessionService keeps raw'
                ' Python values just as in-memory storage does.'
            ),
        },
    ),
    _Backend(
        'buffered_database',
        _make_buffered_database,
        divergences=_BUFFERED_DIVERGENCES,
    ),
    _Backend(
        'buffered_batching',
        _make_buffered_batching,
        divergences={
            **_BUFFERED_DIVERGENCES,
            'test_append_event_with_non_serializable_state_delta': (
                'The test tells in-memory storage apart by its class, and an'
                ' in-memory store behind BufferedSessionService keeps raw'
                ' Python values just as in-memory storage does.'
            ),
        },
    ),
]


@pytest.fixture(params=BACKENDS, ids=lambda backend: backend.name)
async def session_service(
    request: pytest.FixtureRequest, tmp_path: pathlib.Path
) -> AsyncIterator[BaseSessionService]:
  """Yields each registered backend in turn, xfailing its known divergences."""
  backend: _Backend = request.param
  divergence = backend.divergences.get(request.node.originalname)
  if divergence is not None:
    request.node.add_marker(pytest.mark.xfail(strict=True, reason=divergence))
  async with backend.make(tmp_path) as service:
    yield service
