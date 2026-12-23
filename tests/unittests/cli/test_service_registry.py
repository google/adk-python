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

import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch
from urllib.parse import quote

from google.adk.cli import service_registry
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.sessions.sqlite_session_service import SqliteSessionService
import pytest


@pytest.fixture(autouse=True)
def mock_services():
  """Mock all service implementation classes to avoid real instantiation."""
  with (
      patch(
          "google.adk.sessions.vertex_ai_session_service.VertexAiSessionService"
      ) as mock_vertex_session,
      patch(
          "google.adk.sessions.database_session_service.DatabaseSessionService"
      ) as mock_db_session,
      patch(
          "google.adk.sessions.sqlite_session_service.SqliteSessionService"
      ) as mock_sqlite_session,
      patch(
          "google.adk.artifacts.gcs_artifact_service.GcsArtifactService"
      ) as mock_gcs_artifact,
      patch(
          "google.adk.memory.vertex_ai_rag_memory_service.VertexAiRagMemoryService"
      ) as mock_rag_memory,
      patch(
          "google.adk.memory.vertex_ai_memory_bank_service.VertexAiMemoryBankService"
      ) as mock_agentengine_memory,
      patch(
          "google.adk.memory._sqlite_memory_service.SqliteMemoryService"
      ) as mock_sqlite_memory,
  ):
    yield {
        "vertex_session": mock_vertex_session,
        "db_session": mock_db_session,
        "sqlite_session": mock_sqlite_session,
        "gcs_artifact": mock_gcs_artifact,
        "rag_memory": mock_rag_memory,
        "agentengine_memory": mock_agentengine_memory,
        "sqlite_memory": mock_sqlite_memory,
    }


@pytest.fixture
def registry():
  from google.adk.cli.service_registry import get_service_registry

  return get_service_registry()


# Session Service Tests
def test_create_session_service_sqlite(registry, mock_services):
  registry.create_session_service("sqlite:///test.db")
  mock_services["sqlite_session"].assert_called_once_with(
      db_path="sqlite:///test.db"
  )


@pytest.mark.parametrize(
    "uri", ["sqlite://", "sqlite:///", "sqlite:///:memory:"]
)
async def test_sqlite_memory_session_uri_keeps_sessions_and_events(
    registry: service_registry.ServiceRegistry,
    monkeypatch: pytest.MonkeyPatch,
    uri: str,
) -> None:
  """SQLite memory URIs retain sessions across service operations."""
  monkeypatch.setattr(
      "google.adk.sessions.sqlite_session_service.SqliteSessionService",
      SqliteSessionService,
  )
  session_service = registry.create_session_service(uri)
  assert session_service is not None
  try:
    session = await session_service.create_session(
        app_name="app", user_id="user", session_id="session", state={"count": 0}
    )
    event = Event(
        author="agent",
        invocation_id="invocation",
        actions=EventActions(state_delta={"count": 1}),
    )
    await session_service.append_event(session, event)

    stored_session = await session_service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )

    assert stored_session is not None
    assert stored_session.state == {"count": 1}
    assert [stored_event.id for stored_event in stored_session.events] == [
        event.id
    ]
  finally:
    if isinstance(session_service, SqliteSessionService):
      await session_service.close()


async def test_sqlite_file_session_uri_persists_sessions(
    registry: service_registry.ServiceRegistry,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """SQLite file URIs retain sessions when a new service opens the file."""
  monkeypatch.setattr(
      "google.adk.sessions.sqlite_session_service.SqliteSessionService",
      SqliteSessionService,
  )
  uri = f"sqlite:///{(tmp_path / 'sessions.db').as_posix()}"
  session_service = registry.create_session_service(uri)
  assert session_service is not None
  session = await session_service.create_session(
      app_name="app", user_id="user", session_id="session", state={"count": 1}
  )
  event = Event(author="agent", invocation_id="invocation")
  await session_service.append_event(session, event)
  reopened_service = registry.create_session_service(uri)
  assert reopened_service is not None

  stored_session = await reopened_service.get_session(
      app_name="app", user_id="user", session_id=session.id
  )

  assert stored_session is not None
  assert stored_session.state == {"count": 1}
  assert [stored_event.id for stored_event in stored_session.events] == [
      event.id
  ]


async def test_sqlite_session_uri_preserves_read_only_mode(
    registry: service_registry.ServiceRegistry,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """A SQLite URI's read-only option reaches the database connection."""
  monkeypatch.setattr(
      "google.adk.sessions.sqlite_session_service.SqliteSessionService",
      SqliteSessionService,
  )
  db_path = tmp_path / "sessions.db"
  writable_service = SqliteSessionService(str(db_path))
  await writable_service.create_session(app_name="app", user_id="user")
  await writable_service.close()

  session_service = registry.create_session_service(
      f"sqlite:///{db_path.as_posix()}?mode=ro"
  )
  assert isinstance(session_service, SqliteSessionService)
  try:
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
      await session_service.create_session(app_name="app", user_id="user")
  finally:
    await session_service.close()


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("mode", [None, "ro", "rw"])
@pytest.mark.parametrize(
    "filename",
    [
        "sessions #1.db",
        pytest.param(
            "sessions ?1.db",
            marks=pytest.mark.skipif(
                os.name == "nt",
                reason="Question marks are not valid Windows filenames",
            ),
        ),
        "sessions %23.db",
        "sessions +&= ü.db",
        "sessions.db",
    ],
)
async def test_sqlite_session_uri_preserves_path_and_mode(
    registry: service_registry.ServiceRegistry,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    relative: bool,
    mode: str | None,
    filename: str,
) -> None:
  """Encoded filenames select the same database and retain URI write permissions."""
  monkeypatch.chdir(tmp_path)
  monkeypatch.setattr(
      "google.adk.sessions.sqlite_session_service.SqliteSessionService",
      SqliteSessionService,
  )
  db_path = tmp_path / filename
  writable_service = SqliteSessionService(str(db_path))
  try:
    session = await writable_service.create_session(
        app_name="app", user_id="user", state={"count": 1}
    )
  finally:
    await writable_service.close()

  uri_path = filename if relative else db_path.as_posix()
  query = f"?mode={mode}&cache=shared" if mode else ""
  session_service = registry.create_session_service(
      f"sqlite:///{quote(uri_path)}{query}"
  )
  assert isinstance(session_service, SqliteSessionService)
  try:
    stored_session = await session_service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
    assert stored_session is not None
    assert stored_session.state == {"count": 1}
    if mode == "ro":
      with pytest.raises(sqlite3.OperationalError, match="readonly"):
        await session_service.create_session(app_name="app", user_id="user")
    else:
      await session_service.create_session(
          app_name="app", user_id="user", session_id="new-session"
      )
  finally:
    await session_service.close()

  reopened_service = SqliteSessionService(str(db_path))
  try:
    added_session = await reopened_service.get_session(
        app_name="app", user_id="user", session_id="new-session"
    )
    assert (added_session is None) == (mode == "ro")
  finally:
    await reopened_service.close()


def test_create_session_service_sqlite_ignores_unsupported_kwargs(
    registry, mock_services, caplog
):
  """Test that SqliteSessionService ignores unsupported kwargs and logs warning."""
  import logging

  with caplog.at_level(logging.WARNING):
    registry.create_session_service(
        "sqlite:///test.db", pool_size=10, agents_dir="foo"
    )

  # SqliteSessionService should only receive db_path, not pool_size
  mock_services["sqlite_session"].assert_called_once_with(
      db_path="sqlite:///test.db"
  )

  # Verify warning was logged about ignored kwargs
  assert (
      "SqliteSessionService does not support additional kwargs" in caplog.text
  )
  assert "pool_size" in caplog.text


def test_create_session_service_postgresql(registry, mock_services):
  registry.create_session_service("postgresql://user:pass@host/db")
  mock_services["db_session"].assert_called_once_with(
      db_url="postgresql://user:pass@host/db"
  )


@patch("google.adk.cli.utils.envs.load_dotenv_for_agent")
def test_create_session_service_agentengine_short(
    mock_load_dotenv, registry, mock_services, monkeypatch
):
  monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
  monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
  registry.create_session_service(
      "agentengine://123", agents_dir="/path/to/agents"
  )
  mock_services["vertex_session"].assert_called_once_with(
      project="test-project", location="us-central1", agent_engine_id="123"
  )
  mock_load_dotenv.assert_called_once_with("", "/path/to/agents")


def test_create_session_service_agentengine_full(registry, mock_services):
  uri = "agentengine://projects/p/locations/l/reasoningEngines/123"
  registry.create_session_service(uri, agents_dir="/path/to/agents")
  mock_services["vertex_session"].assert_called_once_with(
      project="p", location="l", agent_engine_id="123"
  )


# Artifact Service Tests
def test_create_artifact_service_gcs(registry, mock_services):
  registry.create_artifact_service(
      "gs://my-bucket/path/prefix", agents_dir="foo", other_kwarg="bar"
  )
  mock_services["gcs_artifact"].assert_called_once_with(
      bucket_name="my-bucket", other_kwarg="bar"
  )


def test_file_artifact_factory_normalizes_windows_file_uri(monkeypatch):
  monkeypatch.setattr(service_registry, "os", SimpleNamespace(name="nt"))
  mocked_url2pathname = mock.Mock(return_value=r"C:\tmp\adk artifacts")
  monkeypatch.setattr(service_registry, "url2pathname", mocked_url2pathname)

  registry = service_registry.ServiceRegistry()
  service_registry._register_builtin_services(registry)

  with mock.patch(
      "google.adk.artifacts.file_artifact_service.FileArtifactService"
  ) as mock_file_artifact_service:
    registry.create_artifact_service("file:///C:/tmp/adk%20artifacts")

  mocked_url2pathname.assert_called_once_with("/C:/tmp/adk artifacts")
  mock_file_artifact_service.assert_called_once_with(
      root_dir=Path(r"C:\tmp\adk artifacts")
  )


def test_file_artifact_factory_rejects_non_local_authority():
  registry = service_registry.ServiceRegistry()
  service_registry._register_builtin_services(registry)

  with pytest.raises(ValueError, match="local filesystem"):
    registry.create_artifact_service("file://example.com/tmp/adk_artifacts")


# Memory Service Tests
@patch("google.adk.cli.utils.envs.load_dotenv_for_agent")
def test_create_memory_service_rag(
    mock_load_dotenv, registry, mock_services, monkeypatch
):
  monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
  monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
  registry.create_memory_service(
      "rag://corpus-123", agents_dir="/path/to/agents"
  )
  mock_services["rag_memory"].assert_called_once_with(
      rag_corpus=(
          "projects/test-project/locations/us-central1/ragCorpora/corpus-123"
      )
  )
  mock_load_dotenv.assert_called_once_with("", "/path/to/agents")


@patch("google.adk.cli.utils.envs.load_dotenv_for_agent")
def test_create_memory_service_agentengine_short(
    mock_load_dotenv, registry, mock_services, monkeypatch
):
  monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
  monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
  registry.create_memory_service(
      "agentengine://456", agents_dir="/path/to/agents"
  )
  mock_services["agentengine_memory"].assert_called_once_with(
      project="test-project", location="us-central1", agent_engine_id="456"
  )
  mock_load_dotenv.assert_called_once_with("", "/path/to/agents")


def test_create_memory_service_agentengine_full(registry, mock_services):
  uri = "agentengine://projects/p/locations/l/reasoningEngines/456"
  registry.create_memory_service(uri, agents_dir="/path/to/agents")
  mock_services["agentengine_memory"].assert_called_once_with(
      project="p", location="l", agent_engine_id="456"
  )


def test_create_memory_service_memory(registry):
  from google.adk.memory.in_memory_memory_service import InMemoryMemoryService

  memory_service = registry.create_memory_service("memory://")
  assert isinstance(memory_service, InMemoryMemoryService)


# Task Store Tests
def test_create_task_store_memory(registry):
  from google.adk.a2a.utils._bounded_task_store import _BoundedTaskStore

  task_store = registry._create_task_store_service("memory://")
  assert isinstance(task_store, _BoundedTaskStore)


@patch("sqlalchemy.ext.asyncio.create_async_engine")
@patch("a2a.server.tasks.DatabaseTaskStore")
def test_create_task_store_postgresql(
    mock_db_task_store, mock_create_engine, registry
):
  mock_engine = mock_create_engine.return_value
  registry._create_task_store_service("postgresql+asyncpg://user:pass@host/db")
  mock_create_engine.assert_called_once_with(
      "postgresql+asyncpg://user:pass@host/db"
  )
  mock_db_task_store.assert_called_once_with(engine=mock_engine)


def test_create_memory_service_sqlite(registry, mock_services):
  registry.create_memory_service("sqlite:///test.db")
  mock_services["sqlite_memory"].assert_called_with(db_path="sqlite:///test.db")

  registry.create_memory_service("sqlite:////test.db")
  mock_services["sqlite_memory"].assert_called_with(
      db_path="sqlite:////test.db"
  )

  registry.create_memory_service("sqlite:///test.db?mode=ro")
  mock_services["sqlite_memory"].assert_called_with(
      db_path="sqlite:///test.db?mode=ro"
  )


# General Tests
def test_unsupported_scheme(registry, mock_services):
  session_service = registry.create_session_service("unsupported://foo")
  artifact_service = registry.create_artifact_service("unsupported://foo")
  memory_service = registry.create_memory_service("unsupported://foo")
  assert session_service is None
  assert artifact_service is None
  assert memory_service is None
  with pytest.raises(ValueError, match="Unsupported A2A task store URI scheme"):
    registry._create_task_store_service("unsupported://foo")
  for service in [
      "vertex_session",
      "db_session",
      "gcs_artifact",
      "rag_memory",
      "agentengine_memory",
  ]:
    mock_services[service].assert_not_called()


# Custom scheme registration
def _recording_factory(return_value):
  """Returns a (factory, calls) pair; the factory records how it was called."""
  calls = []

  def factory(uri, **kwargs):
    calls.append((uri, kwargs))
    return return_value

  return factory, calls


@pytest.mark.parametrize(
    "register_method,create_method",
    [
        ("register_session_service", "create_session_service"),
        ("register_artifact_service", "create_artifact_service"),
        ("register_memory_service", "create_memory_service"),
    ],
)
def test_register_service_routes_matching_scheme_with_full_uri(
    register_method, create_method
):
  """A registered factory owns its scheme and receives the URI unmodified.

  Built-in factories re-parse the URI themselves (bucket name, db path, agent
  engine id), so the registry must hand over the whole string rather than the
  scheme-stripped remainder.
  """
  registry = service_registry.ServiceRegistry()
  service = object()
  factory, calls = _recording_factory(service)

  getattr(registry, register_method)("custom", factory)
  created = getattr(registry, create_method)(
      "custom://host/path?flag=1", agents_dir="/agents"
  )

  assert created is service
  assert calls == [("custom://host/path?flag=1", {"agents_dir": "/agents"})]
  # A different scheme is not routed to this factory.
  assert getattr(registry, create_method)("other://host") is None
  assert len(calls) == 1


def test_register_session_service_last_registration_wins():
  """Re-registering a scheme replaces it: services.py beats services.yaml."""
  registry = service_registry.ServiceRegistry()
  yaml_factory, yaml_calls = _recording_factory("from-yaml")
  python_factory, _ = _recording_factory("from-python")

  registry.register_session_service("dup", yaml_factory)
  registry.register_session_service("dup", python_factory)

  assert registry.create_session_service("dup://x") == "from-python"
  assert yaml_calls == []


def test_register_service_schemes_are_namespaced_per_service_type():
  """A scheme registered for one service type is unknown to the others."""
  registry = service_registry.ServiceRegistry()
  factory, calls = _recording_factory("session-service")

  registry.register_session_service("shared", factory)

  assert registry.create_artifact_service("shared://x") is None
  assert registry.create_memory_service("shared://x") is None
  with pytest.raises(ValueError, match="Unsupported A2A task store URI scheme"):
    registry._create_task_store_service("shared://x")
  assert calls == []
  assert registry.create_session_service("shared://x") == "session-service"
