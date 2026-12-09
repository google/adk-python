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

"""Tests for the API server's `/ready` readiness endpoint."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from google.adk.cli import api_server as api_server_module
from google.adk.sessions import InMemorySessionService
import pytest


class _UnreachableSessionService(InMemorySessionService):
  """A session service whose store cannot be reached."""

  async def check_ready(self) -> None:
    raise ConnectionError("database is down")


class _HangingSessionService(InMemorySessionService):
  """A session service whose store never answers."""

  async def check_ready(self) -> None:
    await asyncio.Event().wait()


@pytest.fixture(autouse=True)
def _no_telemetry(monkeypatch):
  monkeypatch.setattr(
      api_server_module, "_setup_telemetry", lambda **kwargs: None
  )


def _app(tmp_path, session_service=None, **app_kwargs):
  server = api_server_module.ApiServer(
      agent_loader=MagicMock(),
      session_service=session_service or InMemorySessionService(),
      memory_service=MagicMock(),
      artifact_service=MagicMock(),
      credential_service=MagicMock(),
      eval_sets_manager=MagicMock(),
      eval_set_results_manager=MagicMock(),
      agents_dir=str(tmp_path),
  )
  return server.get_fast_api_app(**app_kwargs)


def test_ready_once_started_with_in_memory_sessions(tmp_path):
  """A started server with in-memory sessions is ready."""
  with TestClient(_app(tmp_path)) as client:
    response = client.get("/ready")

  assert response.status_code == 200
  assert response.json() == {"status": "ok"}


def test_not_ready_before_startup(tmp_path):
  """Before startup has run, the server is not ready, but it is live."""
  client = TestClient(_app(tmp_path))

  response = client.get("/ready")

  assert response.status_code == 503
  assert response.json() == {"status": "unavailable", "reason": "not_serving"}
  assert client.get("/health").status_code == 200


def test_not_ready_after_shutdown(tmp_path):
  """Once shutdown has run, the server is no longer ready."""
  app = _app(tmp_path)
  with TestClient(app):
    pass

  response = TestClient(app).get("/ready")

  assert response.status_code == 503
  assert response.json()["reason"] == "not_serving"


def test_ready_only_after_the_callers_lifespan_starts(tmp_path):
  """A caller's lifespan, such as A2A setup, must finish starting first."""
  seen = []

  @asynccontextmanager
  async def lifespan(app):
    seen.append(TestClient(app).get("/ready").status_code)
    yield

  with TestClient(_app(tmp_path, lifespan=lifespan)) as client:
    seen.append(client.get("/ready").status_code)

  assert seen == [503, 200]


def test_not_ready_when_the_session_store_is_unreachable(tmp_path):
  """A session service that fails its check makes the server not ready."""
  app = _app(tmp_path, session_service=_UnreachableSessionService())
  with TestClient(app) as client:
    response = client.get("/ready")
    health = client.get("/health")

  assert response.status_code == 503
  assert response.json() == {
      "status": "unavailable",
      "reason": "session_service_unavailable",
  }
  assert "database is down" not in response.text
  assert health.status_code == 200


def test_not_ready_when_the_session_store_does_not_answer(
    tmp_path, monkeypatch
):
  """A session service that hangs is cut off by the timeout, not waited on."""
  monkeypatch.setattr(api_server_module, "_READY_CHECK_TIMEOUT_SECONDS", 0.05)
  app = _app(tmp_path, session_service=_HangingSessionService())
  with TestClient(app) as client:
    response = client.get("/ready")

  assert response.status_code == 503
  assert response.json()["reason"] == "session_service_unavailable"
