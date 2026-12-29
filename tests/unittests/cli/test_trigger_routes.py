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

"""Integration tests for /trigger/* endpoints.

Tests exercise the full FastAPI request → TriggerRouter → Runner pipeline
using the same TestClient pattern as test_fast_api.py, with a mocked Runner
that returns deterministic events.
"""

import asyncio
import base64
import json
import signal
from typing import Awaitable
from typing import Callable
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from fastapi import HTTPException
from fastapi import Request
from fastapi.testclient import TestClient
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.loop_agent import LoopAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.cli import fast_api as fast_api_module
from google.adk.cli import trigger_routes as trigger_routes_module
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.cli.trigger_routes import _is_transient_error
from google.adk.cli.trigger_routes import TransientError
from google.adk.cli.trigger_routes import TRIGGER_DELIVERY_STATE_KEY
from google.adk.cli.trigger_routes import TriggerRouter
from google.adk.events.event import Event
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.utils._error_reporting import ENV_DEBUG_ERRORS
from google.adk.workflow import FunctionNode
from google.adk.workflow import RetryConfig
from google.adk.workflow import START
from google.adk.workflow import Workflow
from google.genai import types
import pytest

from .. import testing_utils

# ---------------------------------------------------------------------------
# Dummy agent & mocked runner (same pattern as test_fast_api.py)
# ---------------------------------------------------------------------------


class DummyAgent(BaseAgent):

  def __init__(self, name):
    super().__init__(name=name)
    self.sub_agents = []


root_agent = DummyAgent(name="trigger_test_agent")


def _model_event(text: str = "Agent reply") -> Event:
  return Event(
      author="trigger_test_agent",
      invocation_id="inv-trigger",
      content=types.Content(
          role="model",
          parts=[types.Part(text=text)],
      ),
  )


async def dummy_run_async(
    self,
    user_id,
    session_id,
    new_message,
    state_delta=None,
    run_config: RunConfig | None = None,
    invocation_id: str | None = None,
):
  """Mocked Runner.run_async that echoes input text back."""
  # Extract the input text to echo it back — proves the pipeline works e2e
  input_text = ""
  if new_message and new_message.parts:
    input_text = new_message.parts[0].text or ""

  yield _model_event(f"Processed: {input_text}")
  await asyncio.sleep(0)


_SECRET_ERROR = "Agent crashed: [Errno 2] No such file: '/home/victim/key.json'"
"""An exception message shaped like the ones that leak host detail."""

_SECRET_429 = (
    "429 quota exceeded for project victim-prod calling"
    " https://internal.corp/v1/models"
)
"""A transient-error message shaped like the ones that leak host detail."""


async def dummy_run_async_error(
    self,
    user_id,
    session_id,
    new_message,
    state_delta=None,
    run_config: RunConfig | None = None,
    invocation_id: str | None = None,
):
  """Mocked Runner.run_async that raises an exception."""
  raise RuntimeError(_SECRET_ERROR)
  yield  # make it an async generator  # noqa: E305


def _make_rate_limit_runner(fail_count: int):
  """Create a runner that fails with 429 `fail_count` times, then succeeds."""
  call_count = {"value": 0}

  async def dummy_run_async_rate_limit(
      self,
      user_id,
      session_id,
      new_message,
      state_delta=None,
      run_config: RunConfig | None = None,
      invocation_id: str | None = None,
  ):
    call_count["value"] += 1
    if call_count["value"] <= fail_count:
      raise RuntimeError("429 Resource has been exhausted")
    input_text = ""
    if new_message and new_message.parts:
      input_text = new_message.parts[0].text or ""
    yield _model_event(f"Processed: {input_text}")
    await asyncio.sleep(0)

  return dummy_run_async_rate_limit


async def dummy_run_async_always_429(
    self,
    user_id,
    session_id,
    new_message,
    state_delta=None,
    run_config: RunConfig | None = None,
    invocation_id: str | None = None,
):
  """Mocked Runner.run_async that always raises a 429 error."""
  raise RuntimeError(f"RESOURCE_EXHAUSTED: {_SECRET_429}")
  yield  # noqa: E305


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_REAL_RUN_ASYNC = Runner.run_async


@pytest.fixture(autouse=True)
def patch_runner(monkeypatch):
  monkeypatch.setattr(Runner, "run_async", dummy_run_async)


@pytest.fixture
def mock_agent_loader():

  class MockAgentLoader:

    def __init__(self, agents_dir: str):
      pass

    def load_agent(self, app_name):
      return root_agent

    def list_agents(self):
      return ["test_app"]

    def list_agents_detailed(self):
      return [{
          "name": "test_app",
          "root_agent_name": "trigger_test_agent",
          "description": "Test agent for triggers",
          "language": "python",
          "is_computer_use": False,
      }]

  return MockAgentLoader(".")


@pytest.fixture
def mock_session_service():
  return InMemorySessionService()


@pytest.fixture
def mock_artifact_service():
  service = AsyncMock()
  service.list_artifact_keys = AsyncMock(return_value=[])
  return service


@pytest.fixture
def mock_memory_service():
  return AsyncMock()


def _make_test_client(
    mock_session_service,
    mock_artifact_service,
    mock_memory_service,
    mock_agent_loader,
    trigger_sources: list[str] | None = None,
    trigger_oidc_audience: str | None = None,
    trigger_oidc_service_accounts: list[str] | None = None,
    trigger_auth_verifier: (
        Callable[[Request], None | Awaitable[None]] | None
    ) = None,
    max_llm_calls: int | None = None,
) -> TestClient:
  """Build a TestClient with the given trigger setting."""
  with (
      patch.object(signal, "signal", autospec=True, return_value=None),
      patch.object(
          fast_api_module,
          "create_session_service_from_options",
          autospec=True,
          return_value=mock_session_service,
      ),
      patch.object(
          fast_api_module,
          "create_artifact_service_from_options",
          autospec=True,
          return_value=mock_artifact_service,
      ),
      patch.object(
          fast_api_module,
          "create_memory_service_from_options",
          autospec=True,
          return_value=mock_memory_service,
      ),
      patch.object(
          fast_api_module,
          "AgentLoader",
          autospec=True,
          return_value=mock_agent_loader,
      ),
      patch.object(
          fast_api_module,
          "LocalEvalSetsManager",
          autospec=True,
          return_value=AsyncMock(),
      ),
      patch.object(
          fast_api_module,
          "LocalEvalSetResultsManager",
          autospec=True,
          return_value=AsyncMock(),
      ),
  ):
    app = get_fast_api_app(
        agents_dir=".",
        web=False,
        session_service_uri="",
        artifact_service_uri="",
        memory_service_uri="",
        allow_origins=["*"],
        trigger_sources=trigger_sources,
        trigger_oidc_audience=trigger_oidc_audience,
        trigger_oidc_service_accounts=trigger_oidc_service_accounts,
        trigger_auth_verifier=trigger_auth_verifier,
        max_llm_calls=max_llm_calls,
    )
    return TestClient(app)


@pytest.fixture
def client(
    mock_session_service,
    mock_artifact_service,
    mock_memory_service,
    mock_agent_loader,
):
  """TestClient with all triggers enabled."""
  return _make_test_client(
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      trigger_sources=["pubsub", "eventarc"],
      trigger_auth_verifier=lambda req: None,
  )


@pytest.fixture
def client_no_triggers(
    mock_session_service,
    mock_artifact_service,
    mock_memory_service,
    mock_agent_loader,
):
  """TestClient with triggers disabled (default)."""
  return _make_test_client(
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      trigger_sources=None,
  )


@pytest.fixture
def client_oidc(
    mock_session_service,
    mock_artifact_service,
    mock_memory_service,
    mock_agent_loader,
):
  """TestClient with triggers enabled and OIDC audience verification on."""
  return _make_test_client(
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      trigger_sources=["pubsub", "eventarc"],
      trigger_oidc_audience="https://my-service.example.run.app",
  )


@pytest.fixture
def client_oidc_emails(
    mock_session_service,
    mock_artifact_service,
    mock_memory_service,
    mock_agent_loader,
):
  """TestClient with OIDC and allowed service accounts."""
  return _make_test_client(
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      trigger_sources=["pubsub", "eventarc"],
      trigger_oidc_audience="https://my-service.example.run.app",
      trigger_oidc_service_accounts=[
          "allowed@project.iam",
          "another-allowed@project.iam",
      ],
  )


_PUBSUB_PAYLOAD = {
    "message": {
        "data": base64.b64encode(b"hi").decode("utf-8"),
        "messageId": "msg-oidc",
    },
    "subscription": "projects/p/subscriptions/s",
}
_EVENTARC_PAYLOAD = {
    "data": {"key": "value"},
}

_TRIGGER_ENDPOINTS_AND_PAYLOADS = [
    pytest.param(
        "/apps/test_app/trigger/pubsub",
        _PUBSUB_PAYLOAD,
        id="pubsub",
    ),
    pytest.param(
        "/apps/test_app/trigger/eventarc",
        _EVENTARC_PAYLOAD,
        id="eventarc",
    ),
]


class TestTriggerOidcVerification:
  """Tests for optional OIDC bearer-token verification on trigger routes."""

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_rejects_missing_token(self, client_oidc, endpoint, payload):
    resp = client_oidc.post(endpoint, json=payload)
    assert resp.status_code == 401

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_rejects_non_bearer_scheme(self, client_oidc, endpoint, payload):
    resp = client_oidc.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Basic abc"},
    )
    assert resp.status_code == 401

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_rejects_invalid_token(
      self, client_oidc, monkeypatch, endpoint, payload
  ):
    def _fail(*args, **kwargs):
      raise ValueError("bad token")

    monkeypatch.setattr(
        trigger_routes_module.google_id_token,
        "verify_oauth2_token",
        _fail,
    )
    resp = client_oidc.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer forged.jwt.value"},
    )
    assert resp.status_code == 401

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_accepts_valid_token(
      self, client_oidc, monkeypatch, endpoint, payload
  ):
    captured_audience = []

    def _ok(token, request, audience):
      captured_audience.append(audience)
      return {"aud": audience, "email": "svc@project.iam"}

    monkeypatch.setattr(
        trigger_routes_module.google_id_token,
        "verify_oauth2_token",
        _ok,
    )

    async def dummy_run_async(self, user_id, session_id, new_message, **kwargs):
      yield _model_event("ok")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async)

    resp = client_oidc.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer good.jwt.value"},
    )
    assert resp.status_code == 200
    assert captured_audience == ["https://my-service.example.run.app"]

  @pytest.mark.parametrize(
      "endpoint",
      [
          "/apps/test_app/trigger/pubsub",
          "/apps/test_app/trigger/eventarc",
      ],
  )
  def test_rejects_unauthenticated_junk_body_with_401(
      self, client_oidc, endpoint
  ):
    """Unauthenticated requests with invalid body return 401, not 422."""
    resp = client_oidc.post(
        endpoint,
        json={"junk": "data", "not_a_valid_schema": True},
    )
    assert resp.status_code == 401

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_reuses_http_request(
      self, client_oidc, monkeypatch, endpoint, payload
  ):
    captured_requests = []

    def _ok(token, request, audience):
      captured_requests.append(request)
      return {"aud": audience, "email": "svc@project.iam"}

    monkeypatch.setattr(
        trigger_routes_module.google_id_token,
        "verify_oauth2_token",
        _ok,
    )

    async def dummy_run_async(self, user_id, session_id, new_message, **kwargs):
      yield _model_event("ok")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async)

    client_oidc.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer good.jwt.value"},
    )
    client_oidc.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer good.jwt.value"},
    )
    assert len(captured_requests) == 2
    assert captured_requests[0] is captured_requests[1]

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_unauthenticated_by_default(
      self, client, monkeypatch, endpoint, payload
  ):
    """With no audience configured, no token is required (existing behavior)."""

    async def dummy_run_async(self, user_id, session_id, new_message, **kwargs):
      yield _model_event("ok")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async)

    resp = client.post(endpoint, json=payload)
    assert resp.status_code == 200

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_rejects_untrusted_email(
      self, client_oidc_emails, monkeypatch, endpoint, payload
  ):
    def _ok(token, request, audience):
      return {
          "aud": audience,
          "email": "attacker@project.iam",
          "email_verified": True,
      }

    monkeypatch.setattr(
        trigger_routes_module.google_id_token,
        "verify_oauth2_token",
        _ok,
    )
    resp = client_oidc_emails.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer some.jwt.value"},
    )
    assert resp.status_code == 403
    assert "Untrusted token principal" in resp.json()["detail"]

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_rejects_unverified_email(
      self, client_oidc_emails, monkeypatch, endpoint, payload
  ):
    def _ok(token, request, audience):
      return {
          "aud": audience,
          "email": "allowed@project.iam",
          "email_verified": False,
      }

    monkeypatch.setattr(
        trigger_routes_module.google_id_token,
        "verify_oauth2_token",
        _ok,
    )
    resp = client_oidc_emails.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer some.jwt.value"},
    )
    assert resp.status_code == 403

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  @pytest.mark.parametrize("email_verified", ["false", "true", 1])
  def test_rejects_non_boolean_email_verified(
      self, client_oidc_emails, monkeypatch, endpoint, payload, email_verified
  ):
    """The email_verified claim must be the boolean True."""

    def _ok(token, request, audience):
      return {
          "aud": audience,
          "email": "allowed@project.iam",
          "email_verified": email_verified,
      }

    monkeypatch.setattr(
        trigger_routes_module.google_id_token,
        "verify_oauth2_token",
        _ok,
    )
    resp = client_oidc_emails.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer some.jwt.value"},
    )
    assert resp.status_code == 403
    assert "Untrusted token principal" in resp.json()["detail"]

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_accepts_allowed_email(
      self, client_oidc_emails, monkeypatch, endpoint, payload
  ):
    def _ok(token, request, audience):
      return {
          "aud": audience,
          "email": "allowed@project.iam",
          "email_verified": True,
      }

    monkeypatch.setattr(
        trigger_routes_module.google_id_token,
        "verify_oauth2_token",
        _ok,
    )

    async def dummy_run_async(self, user_id, session_id, new_message, **kwargs):
      yield _model_event("ok")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async)

    resp = client_oidc_emails.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer good.jwt.value"},
    )
    assert resp.status_code == 200

  def test_service_accounts_without_audience_raises_value_error(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
  ):
    with pytest.raises(
        ValueError,
        match="trigger_sources requires trigger_oidc_audience",
    ):
      _make_test_client(
          mock_session_service,
          mock_artifact_service,
          mock_memory_service,
          mock_agent_loader,
          trigger_sources=["pubsub"],
          trigger_oidc_service_accounts=["allowed@project.iam"],
      )


@pytest.fixture
def client_custom_verifier(
    mock_session_service,
    mock_artifact_service,
    mock_memory_service,
    mock_agent_loader,
):
  """TestClient with triggers enabled and a custom verifier."""

  def custom_verifier(request: Request) -> None:
    auth_header = request.headers.get("Authorization", "")
    if auth_header != "Bearer secret-token":
      raise HTTPException(status_code=403, detail="Forbidden")

  return _make_test_client(
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      trigger_sources=["pubsub", "eventarc"],
      trigger_auth_verifier=custom_verifier,
  )


@pytest.fixture
def client_custom_async_verifier(
    mock_session_service,
    mock_artifact_service,
    mock_memory_service,
    mock_agent_loader,
):
  """TestClient with triggers enabled and a custom async verifier."""

  async def custom_async_verifier(request: Request) -> None:
    await asyncio.sleep(0)
    auth_header = request.headers.get("Authorization", "")
    if auth_header != "Bearer async-secret-token":
      raise HTTPException(status_code=403, detail="Forbidden")

  return _make_test_client(
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      trigger_sources=["pubsub", "eventarc"],
      trigger_auth_verifier=custom_async_verifier,
  )


class TestTriggerCustomVerification:
  """Tests for optional custom verifier on trigger routes."""

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_custom_verifier_rejects(
      self, client_custom_verifier, endpoint, payload
  ):
    resp = client_custom_verifier.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer bad-token"},
    )
    assert resp.status_code == 403

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_custom_verifier_accepts(
      self, client_custom_verifier, monkeypatch, endpoint, payload
  ):
    async def dummy_run_async(self, user_id, session_id, new_message, **kwargs):
      yield _model_event("ok")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async)

    resp = client_custom_verifier.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer secret-token"},
    )
    assert resp.status_code == 200

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_custom_async_verifier_rejects(
      self, client_custom_async_verifier, endpoint, payload
  ):
    resp = client_custom_async_verifier.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer bad-token"},
    )
    assert resp.status_code == 403

  @pytest.mark.parametrize("endpoint,payload", _TRIGGER_ENDPOINTS_AND_PAYLOADS)
  def test_custom_async_verifier_accepts(
      self, client_custom_async_verifier, monkeypatch, endpoint, payload
  ):
    async def dummy_run_async(self, user_id, session_id, new_message, **kwargs):
      yield _model_event("ok")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async)

    resp = client_custom_async_verifier.post(
        endpoint,
        json=payload,
        headers={"Authorization": "Bearer async-secret-token"},
    )
    assert resp.status_code == 200

  @pytest.mark.parametrize(
      "endpoint",
      [
          "/apps/test_app/trigger/pubsub",
          "/apps/test_app/trigger/eventarc",
      ],
  )
  def test_custom_verifier_rejects_junk_body_with_403(
      self, client_custom_verifier, endpoint
  ):
    """Custom verifier failure on junk body returns 403, not 422."""
    resp = client_custom_verifier.post(
        endpoint,
        json={"junk": "data"},
        headers={"Authorization": "Bearer bad-token"},
    )
    assert resp.status_code == 403


# ===================================================================
# /apps/test_app/trigger/pubsub — Pub/Sub Push Subscription
# ===================================================================


class TestTriggerPubSub:
  """Integration tests for the Pub/Sub push subscription trigger."""

  def test_success(self, client, monkeypatch):
    """Valid Pub/Sub message is processed and returns success."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    message_data = base64.b64encode(b"Hello from Pub/Sub").decode("utf-8")
    payload = {
        "message": {
            "data": message_data,
            "messageId": "msg-001",
        },
        "subscription": "projects/my-project/subscriptions/my-sub",
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == "Hello from Pub/Sub"
    assert parsed_msg["attributes"] == {}

  def test_message_with_attributes(self, client, monkeypatch):
    """Pub/Sub message with attributes (no data) is processed."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "message": {
            "attributes": {"key": "value", "action": "process"},
            "messageId": "msg-002",
        },
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] is None
    assert parsed_msg["attributes"] == {"key": "value", "action": "process"}

  def test_json_payload_in_data(self, client, monkeypatch):
    """JSON-encoded data in Pub/Sub message is decoded properly."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    inner_json = json.dumps({"order_id": 42, "amount": 99.99})
    message_data = base64.b64encode(inner_json.encode("utf-8")).decode("utf-8")
    payload = {
        "message": {
            "data": message_data,
            "messageId": "msg-003",
        },
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == {"order_id": 42, "amount": 99.99}
    assert parsed_msg["attributes"] == {}

  def test_invalid_base64_returns_400(self, client):
    """Invalid base64 data returns 400."""
    payload = {
        "message": {
            "data": "!!!not-valid-base64!!!",
            "messageId": "msg-bad",
        },
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 400
    assert "base64" in resp.json()["detail"].lower()

  def test_agent_error_returns_500(self, client, monkeypatch):
    """Agent failure returns 500, allowing Pub/Sub to retry."""
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_error)

    message_data = base64.b64encode(b"trigger error").decode("utf-8")
    payload = {
        "message": {"data": message_data},
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 500
    assert "Agent processing failed" in resp.json()["detail"]

  def test_with_subscription_metadata(self, client, monkeypatch):
    """Subscription field is sanitized for user_id (slashes replaced)."""
    captured_user_ids = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_user_ids.append(user_id)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    message_data = base64.b64encode(b"test").decode("utf-8")
    payload = {
        "message": {"data": message_data},
        "subscription": "projects/p/subscriptions/orders-sub",
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert len(captured_user_ids) == 1
    assert captured_user_ids[0] == "projects--p--subscriptions--orders-sub"
    assert "/" not in captured_user_ids[0]

  def test_default_user_id_when_no_subscription(self, client, monkeypatch):
    """Default user_id is used when subscription is absent."""
    captured_user_ids = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_user_ids.append(user_id)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    message_data = base64.b64encode(b"test").decode("utf-8")
    payload = {
        "message": {"data": message_data},
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert len(captured_user_ids) == 1
    assert captured_user_ids[0] == "pubsub-caller"

  def test_subscription_user_id_is_path_safe(
      self, client, mock_session_service
  ):
    """Pub/Sub subscription-derived user_id is stored without slashes."""
    message_data = base64.b64encode(b"test").decode("utf-8")
    payload = {
        "message": {"data": message_data},
        "subscription": "projects/p/subscriptions/orders-sub",
    }

    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert (
        "projects--p--subscriptions--orders-sub"
        in mock_session_service.sessions["test_app"]
    )

  def test_unknown_app_fails_early(
      self, client, mock_agent_loader, mock_session_service
  ):
    """Unknown app fails early and does NOT create a session."""

    def load_agent_raising(app_name):
      if app_name == "unknown_app":
        raise Exception("App not found")
      return root_agent

    mock_agent_loader.load_agent = load_agent_raising

    message_data = base64.b64encode(b"test").decode("utf-8")
    payload = {
        "message": {"data": message_data},
    }
    resp = client.post("/apps/unknown_app/trigger/pubsub", json=payload)

    assert resp.status_code == 500
    assert "unknown_app" not in mock_session_service.sessions

  def test_pubsub_passes_max_llm_calls(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      monkeypatch,
  ):
    """Trigger runs apply max_llm_calls configured on the server."""
    captured_run_configs = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, run_config=None, **kwargs
    ):
      captured_run_configs.append(run_config)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=["pubsub"],
        trigger_auth_verifier=lambda req: None,
        max_llm_calls=37,
    )

    message_data = base64.b64encode(b"test").decode("utf-8")
    payload = {
        "message": {"data": message_data},
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert len(captured_run_configs) == 1
    assert captured_run_configs[0] is not None
    assert captured_run_configs[0].max_llm_calls == 37


# ===================================================================
# /apps/test_app/trigger/eventarc — Eventarc / CloudEvents
# ===================================================================


class TestTriggerEventarc:
  """Integration tests for the Eventarc / CloudEvents trigger."""

  def test_success(self, client, monkeypatch):
    """Valid CloudEvent payload is processed and returns success."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "data": {
            "bucket": "my-bucket",
            "name": "path/to/file.pdf",
            "contentType": "application/pdf",
        },
        "source": "storage.googleapis.com",
        "type": "google.cloud.storage.object.v1.finalized",
        "id": "evt-001",
        "specversion": "1.0",
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == payload["data"]
    assert parsed_msg["attributes"]["ce-id"] == "evt-001"
    assert (
        parsed_msg["attributes"]["ce-type"]
        == "google.cloud.storage.object.v1.finalized"
    )

  def test_source_derived_from_body_sanitized(self, client, monkeypatch):
    """Source from body is sanitized for user_id (slashes replaced)."""
    captured_user_ids = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_user_ids.append(user_id)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "data": {"key": "value"},
        "source": "//pubsub.googleapis.com/projects/p/topics/t",
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 200
    assert len(captured_user_ids) == 1
    assert (
        captured_user_ids[0] == "pubsub.googleapis.com--projects--p--topics--t"
    )
    assert "/" not in captured_user_ids[0]

  def test_source_from_ce_header_sanitized(self, client, monkeypatch):
    """ce-source header is sanitized for user_id (slashes replaced)."""
    captured_user_ids = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_user_ids.append(user_id)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "data": {"key": "value"},
    }
    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json=payload,
        headers={
            "ce-source": (
                "//storage.googleapis.com/projects/_/buckets/my-bucket"
            ),
        },
    )

    assert resp.status_code == 200
    assert len(captured_user_ids) == 1
    assert (
        captured_user_ids[0]
        == "storage.googleapis.com--projects--_--buckets--my-bucket"
    )
    assert "/" not in captured_user_ids[0]

  def test_default_user_id_when_no_source(self, client, monkeypatch):
    """Default user_id is used when source is absent."""
    captured_user_ids = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_user_ids.append(user_id)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "data": {"key": "value"},
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 200
    assert len(captured_user_ids) == 1
    assert captured_user_ids[0] == "eventarc-caller"

  def test_eventarc_source_user_id_is_path_safe(
      self, client, mock_session_service
  ):
    """Eventarc ce-source-derived user_id is stored without slashes."""
    payload = {
        "data": {"key": "value"},
    }
    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json=payload,
        headers={"ce-source": "//pubsub.googleapis.com/projects/p/topics/t"},
    )

    assert resp.status_code == 200
    assert (
        "pubsub.googleapis.com--projects--p--topics--t"
        in mock_session_service.sessions["test_app"]
    )

  def test_complex_event_data(self, client, monkeypatch):
    """Complex nested event data is serialized as JSON for the agent."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "data": {
            "resource": {
                "name": "projects/p/topics/t",
                "labels": {"env": "prod"},
            },
            "insertId": "abc123",
            "timestamp": "2026-01-01T00:00:00Z",
        },
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == payload["data"]

  def test_agent_error_returns_500(self, client, monkeypatch):
    """Agent failure returns 500, allowing Eventarc to retry."""
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_error)

    payload = {
        "data": {"trigger": "error"},
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 500
    assert "Agent processing failed" in resp.json()["detail"]

  def test_minimal_payload(self, client, monkeypatch):
    """Minimal payload with just data field works."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {"data": {}}
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)
    assert resp.status_code == 200

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == {}

  def test_structured_mode_pubsub_wrapper(self, client, monkeypatch):
    """Eventarc structured mode with Pub/Sub envelope is base64-decoded."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    inner_message = "Hello from structured Eventarc"
    encoded_message = base64.b64encode(inner_message.encode("utf-8")).decode(
        "utf-8"
    )
    payload = {
        "data": {
            "message": {
                "data": encoded_message,
            }
        },
        "source": "my-source",
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == "Hello from structured Eventarc"
    assert parsed_msg["attributes"] == {}

  def test_binary_content_mode_pubsub_wrapper(self, client, monkeypatch):
    """Binary content mode: Pub/Sub message wrapper in body, CE attrs in headers."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "message": {
            "data": base64.b64encode(b"hello from eventarc").decode(),
            "messageId": "evt-msg-001",
        },
        "subscription": "projects/p/subscriptions/eventarc-sub",
    }
    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json=payload,
        headers={
            "ce-source": "//pubsub.googleapis.com/projects/p/topics/t",
            "ce-type": "google.cloud.pubsub.topic.v1.messagePublished",
            "ce-id": "binary-test-1",
            "ce-specversion": "1.0",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == "hello from eventarc"
    assert parsed_msg["attributes"] == {}

  def test_binary_content_mode_attributes_only(self, client, monkeypatch):
    """Binary content mode with attributes only (no data)."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "message": {
            "attributes": {"key": "value"},
            "messageId": "evt-msg-002",
        },
    }
    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json=payload,
        headers={"ce-source": "//pubsub.googleapis.com/test"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] is None
    assert parsed_msg["attributes"] == {"key": "value"}

  def test_binary_content_mode_arbitrary_payload(self, client, monkeypatch):
    """Binary content mode with arbitrary JSON payload (not Pub/Sub)."""
    captured_message = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_message.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "bucket": "my-bucket",
        "name": "file.txt",
        "contentType": "application/json",
    }
    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json=payload,
        headers={
            "ce-source": (
                "//storage.googleapis.com/projects/_/buckets/my-bucket"
            ),
            "ce-type": "google.cloud.storage.object.v1.finalized",
            "ce-id": "12345",
            "ce-specversion": "1.0",
        },
    )
    assert resp.status_code == 200
    assert len(captured_message) == 1
    received_data = json.loads(captured_message[0])
    assert received_data["data"]["bucket"] == "my-bucket"
    assert received_data["data"]["name"] == "file.txt"
    assert received_data["attributes"]["ce-id"] == "12345"

  def test_eventarc_passes_max_llm_calls(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
      monkeypatch,
  ):
    """Trigger runs apply max_llm_calls configured on the server."""
    captured_run_configs = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, run_config=None, **kwargs
    ):
      captured_run_configs.append(run_config)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=["eventarc"],
        trigger_auth_verifier=lambda req: None,
        max_llm_calls=42,
    )

    payload = {
        "bucket": "my-bucket",
        "name": "file.txt",
        "contentType": "application/json",
    }
    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json=payload,
        headers={
            "ce-source": (
                "//storage.googleapis.com/projects/_/buckets/my-bucket"
            ),
            "ce-type": "google.cloud.storage.object.v1.finalized",
            "ce-id": "12345",
            "ce-specversion": "1.0",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert len(captured_run_configs) == 1
    assert captured_run_configs[0] is not None
    assert captured_run_configs[0].max_llm_calls == 42


# ===================================================================
# Delivery identity in session state
# ===================================================================


def _capture_delivery_state(monkeypatch) -> list:
  """Patches the runner to record the delivery each run sees in state."""
  captured = []

  async def dummy_run_async_capture(
      self, user_id, session_id, new_message, **kwargs
  ):
    session = await self.session_service.get_session(
        app_name=self.app_name, user_id=user_id, session_id=session_id
    )
    captured.append(session.state.get(TRIGGER_DELIVERY_STATE_KEY))
    yield _model_event("Success")
    await asyncio.sleep(0)

  monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)
  return captured


class TestTriggerDeliveryIdentity:
  """The upstream delivery identity is exposed to the agent's tools."""

  def test_pubsub_message_id_is_in_session_state(self, client, monkeypatch):
    """Pub/Sub messageId and subscription are stored in session state."""
    captured = _capture_delivery_state(monkeypatch)

    payload = {
        "message": {
            "data": base64.b64encode(b"hello").decode(),
            "messageId": "msg-100",
            "publishTime": "2026-01-01T00:00:00Z",
        },
        "subscription": "projects/p/subscriptions/orders-sub",
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert captured == [{
        "source": "pubsub",
        "id": "msg-100",
        "subscription": "projects/p/subscriptions/orders-sub",
        "publish_time": "2026-01-01T00:00:00Z",
    }]

  def test_pubsub_without_message_id_stores_none(self, client, monkeypatch):
    """A Pub/Sub request without messageId still records the source."""
    captured = _capture_delivery_state(monkeypatch)

    payload = {"message": {"data": base64.b64encode(b"hello").decode()}}
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert captured[0]["source"] == "pubsub"
    assert captured[0]["id"] is None

  def test_pubsub_redelivery_lets_tool_skip_repeated_side_effect(
      self, client, monkeypatch
  ):
    """A tool can use the delivery id to avoid repeating a side effect.

    Setup: a runner that pays an invoice through a provider keyed on
      subscription and messageId, then fails on the first attempt with a
      non-transient error. The provider's ledger lives outside the session,
      because each delivery starts with fresh session state.
    Act: deliver the same Pub/Sub message twice, as Pub/Sub does after a
      500 response.
    Assert: the first delivery returns 500, the redelivery returns 200, and
      the payment happened exactly once.
    """
    payments = []
    provider_idempotency_keys = set()

    async def dummy_run_async_pay_then_fail(
        self, user_id, session_id, new_message, **kwargs
    ):
      session = await self.session_service.get_session(
          app_name=self.app_name, user_id=user_id, session_id=session_id
      )
      delivery = session.state[TRIGGER_DELIVERY_STATE_KEY]
      idempotency_key = (delivery["subscription"], delivery["id"])
      if idempotency_key not in provider_idempotency_keys:
        payments.append("INV-1")
        provider_idempotency_keys.add(idempotency_key)
        raise RuntimeError("503 UNAVAILABLE")
      yield _model_event("Already paid")

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_pay_then_fail)

    payload = {
        "message": {
            "data": base64.b64encode(b'{"invoice": "INV-1"}').decode(),
            "messageId": "msg-pay-1",
        },
        "subscription": "projects/p/subscriptions/payments",
    }
    first = client.post("/apps/test_app/trigger/pubsub", json=payload)
    redelivery = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert first.status_code == 500
    assert redelivery.status_code == 200
    assert payments == ["INV-1"]

  def test_eventarc_event_id_is_in_session_state(self, client, monkeypatch):
    """A structured CloudEvent's id, source and type are stored in state."""
    captured = _capture_delivery_state(monkeypatch)

    payload = {
        "data": {"bucket": "my-bucket"},
        "source": "//storage.googleapis.com/projects/_/buckets/my-bucket",
        "type": "google.cloud.storage.object.v1.finalized",
        "id": "evt-100",
        "specversion": "1.0",
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 200
    assert captured == [{
        "source": "eventarc",
        "id": "evt-100",
        "event_source": "//storage.googleapis.com/projects/_/buckets/my-bucket",
        "type": "google.cloud.storage.object.v1.finalized",
    }]

  def test_eventarc_binary_mode_reads_id_from_headers(
      self, client, monkeypatch
  ):
    """In binary content mode the ce-* headers supply the delivery id."""
    captured = _capture_delivery_state(monkeypatch)

    payload = {
        "message": {
            "data": base64.b64encode(b"hello").decode(),
            "messageId": "pubsub-msg-1",
        },
    }
    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json=payload,
        headers={
            "ce-id": "ce-header-1",
            "ce-source": "//pubsub.googleapis.com/projects/p/topics/t",
            "ce-type": "google.cloud.pubsub.topic.v1.messagePublished",
        },
    )

    assert resp.status_code == 200
    assert captured[0]["id"] == "ce-header-1"
    assert (
        captured[0]["event_source"]
        == "//pubsub.googleapis.com/projects/p/topics/t"
    )
    assert (
        captured[0]["type"] == "google.cloud.pubsub.topic.v1.messagePublished"
    )

  def test_eventarc_pubsub_wrapper_without_ce_id_uses_message_id(
      self, client, monkeypatch
  ):
    """A Pub/Sub-wrapped event without ce-id falls back to the messageId."""
    captured = _capture_delivery_state(monkeypatch)

    payload = {
        "message": {
            "data": base64.b64encode(b"hello").decode(),
            "messageId": "pubsub-msg-2",
        },
    }
    resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 200
    assert captured[0]["source"] == "eventarc"
    assert captured[0]["id"] == "pubsub-msg-2"

  def test_retried_attempt_keeps_delivery_in_state(self, client, monkeypatch):
    """An in-process retry after a 429 still sees the delivery identity."""
    captured = []
    attempts = {"count": 0}

    async def dummy_run_async_429_once(
        self, user_id, session_id, new_message, **kwargs
    ):
      session = await self.session_service.get_session(
          app_name=self.app_name, user_id=user_id, session_id=session_id
      )
      captured.append(session.state.get(TRIGGER_DELIVERY_STATE_KEY))
      attempts["count"] += 1
      if attempts["count"] == 1:
        raise RuntimeError("429 Resource has been exhausted")
      yield _model_event("Success")

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_429_once)

    payload = {
        "message": {
            "data": base64.b64encode(b"hello").decode(),
            "messageId": "msg-retry-1",
        },
    }
    with patch(
        "google.adk.cli.trigger_routes.asyncio.sleep", new_callable=AsyncMock
    ):
      resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert [d["id"] for d in captured] == ["msg-retry-1", "msg-retry-1"]


# ===================================================================
# Triggers disabled (default behavior)
# ===================================================================


class TestTriggersDisabled:
  """Verify trigger endpoints return 404 when not enabled."""

  def test_pubsub_returns_404(self, client_no_triggers):
    resp = client_no_triggers.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": base64.b64encode(b"x").decode()}},
    )
    assert resp.status_code == 404

  def test_eventarc_returns_404(self, client_no_triggers):
    resp = client_no_triggers.post(
        "/apps/test_app/trigger/eventarc", json={"data": {}}
    )
    assert resp.status_code == 404


# ===================================================================
# Transient error detection
# ===================================================================


class TestTransientErrorDetection:
  """Unit tests for the _is_transient_error helper."""

  def test_429_in_message(self):
    assert _is_transient_error(RuntimeError("HTTP 429 Too Many Requests"))

  def test_resource_exhausted(self):
    assert _is_transient_error(RuntimeError("RESOURCE_EXHAUSTED"))

  def test_rate_limit(self):
    assert _is_transient_error(RuntimeError("rate limit exceeded"))

  def test_quota(self):
    assert _is_transient_error(RuntimeError("quota exceeded for project"))

  def test_non_transient(self):
    assert not _is_transient_error(RuntimeError("Agent crashed"))

  def test_permission_denied(self):
    assert not _is_transient_error(RuntimeError("PERMISSION_DENIED"))


# ===================================================================
# Retry with exponential backoff
# ===================================================================


class TestRetryLogic:
  """Integration tests for retry with exponential backoff on 429 errors."""

  def test_pubsub_retry_exhausted_returns_500(self, client, monkeypatch):
    """Pub/Sub trigger returns 500 when retries are exhausted."""
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_always_429)

    with patch(
        "google.adk.cli.trigger_routes.asyncio.sleep", new_callable=AsyncMock
    ):
      message_data = base64.b64encode(b"429 test").decode("utf-8")
      payload = {"message": {"data": message_data}}
      resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 500
    assert "Rate limit" in resp.json()["detail"]

  def test_eventarc_retry_exhausted_returns_500(self, client, monkeypatch):
    """Eventarc trigger returns 500 when retries are exhausted."""
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_always_429)

    with patch(
        "google.adk.cli.trigger_routes.asyncio.sleep", new_callable=AsyncMock
    ):
      payload = {"data": {"test": "429"}}
      resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 500
    assert "Rate limit" in resp.json()["detail"]

  def test_non_transient_error_not_retried(self, client, monkeypatch):
    """Non-429 errors are NOT retried — they fail immediately."""
    call_count = 0

    async def counting_error_runner(
        self, user_id, session_id, new_message, **kwargs
    ):
      nonlocal call_count
      call_count += 1
      raise RuntimeError("PERMISSION_DENIED: no access")
      yield  # noqa: E305

    monkeypatch.setattr(Runner, "run_async", counting_error_runner)

    with patch(
        "google.adk.cli.trigger_routes.asyncio.sleep", new_callable=AsyncMock
    ):
      payload = {"data": {"test": True}}
      resp = client.post("/apps/test_app/trigger/eventarc", json=payload)

    assert resp.status_code == 500
    # Non-transient errors should NOT be retried — only 1 call
    assert call_count == 1


# ===================================================================
# Runs that end in an error event
# ===================================================================

_ANSWER = LlmResponse(content=types.ModelContent("Done."))
_EMPTY = LlmResponse(finish_reason=types.FinishReason.STOP)
_BLOCKED = LlmResponse(
    error_code=types.FinishReason.SAFETY, error_message="Blocked"
)
_BLOCKED_MIDWAY = LlmResponse(
    content=types.ModelContent("I will"),
    error_code=types.FinishReason.SAFETY,
    error_message="Blocked",
)
_CUT_OFF_ANSWER = LlmResponse(
    content=types.ModelContent("Paid. The receipt is"),
    error_code=types.FinishReason.MAX_TOKENS,
)
_CALL = types.ModelContent(types.Part.from_function_call(name="pay", args={}))
_ONE_OF_TWO_CALLS_MALFORMED = LlmResponse(
    content=_CALL, error_code=types.FinishReason.MALFORMED_FUNCTION_CALL
)


def _agent(name: str, *responses: LlmResponse, **kwargs) -> LlmAgent:
  def pay() -> str:
    return "paid"

  return LlmAgent(
      name=name,
      model=testing_utils.MockModel.create(responses=list(responses)),
      tools=[pay],
      **kwargs,
  )


def _raise_once() -> MagicMock:
  """A callback or function that fails on its first call only."""
  return MagicMock(side_effect=[TimeoutError("no answer"), None])


class _FailingAgent(BaseAgent):

  async def _run_async_impl(self, ctx):
    yield Event(author=self.name, error_message="Remote agent is down")


def _workflow_with_fallback() -> Workflow:
  agent = _agent("a", _BLOCKED)

  async def answer(ctx: Context) -> str:
    return await ctx.run_node(agent) or "No answer."

  node = FunctionNode(func=answer, rerun_on_resume=True)
  return Workflow(name="workflow", edges=[(START, node)])


def _workflow_with_retried_node() -> Workflow:
  save = _raise_once()

  def save_invoice() -> None:
    save()

  retry_config = RetryConfig(max_attempts=2, initial_delay=0)
  node = FunctionNode(func=save_invoice, retry_config=retry_config)
  return Workflow(name="workflow", edges=[(START, node)])


@pytest.mark.parametrize(
    "path, payload",
    [
        (
            "/apps/test_app/trigger/pubsub",
            {"message": {"data": base64.b64encode(b"x").decode("utf-8")}},
        ),
        ("/apps/test_app/trigger/eventarc", {"data": {"test": True}}),
    ],
    ids=["pubsub", "eventarc"],
)
class TestErrorEvents:
  """A model failure reaches the triggers as an event, not as an exception."""

  @pytest.fixture(autouse=True)
  def use_real_runner(self, patch_runner, monkeypatch):
    monkeypatch.setattr(Runner, "run_async", _REAL_RUN_ASYNC)

  @pytest.fixture
  def mock_artifact_service(self):
    return InMemoryArtifactService()

  @pytest.fixture
  def mock_memory_service(self):
    return InMemoryMemoryService()

  @pytest.mark.parametrize(
      "make_agent, reason",
      [
          pytest.param(
              lambda: _agent("root", _BLOCKED), "SAFETY: Blocked", id="blocked"
          ),
          pytest.param(
              lambda: _agent("root", _BLOCKED_MIDWAY),
              "SAFETY: Blocked",
              id="blocked_midway",
          ),
          pytest.param(
              lambda: _agent("root", _EMPTY),
              "MODEL_RETURNED_NO_CONTENT",
              id="empty",
          ),
          pytest.param(
              lambda: SequentialAgent(
                  name="root",
                  sub_agents=[_agent("a", _ANSWER), _agent("b", _EMPTY)],
              ),
              "MODEL_RETURNED_NO_CONTENT",
              id="last_step",
          ),
          pytest.param(
              lambda: ParallelAgent(
                  name="root",
                  sub_agents=[_agent("a", _BLOCKED), _agent("b", _ANSWER)],
              ),
              "SAFETY: Blocked",
              id="parallel_branch",
          ),
          pytest.param(
              lambda: Workflow(
                  name="workflow", edges=[(START, _agent("a", _BLOCKED))]
              ),
              "SAFETY: Blocked",
              id="workflow_node",
          ),
          pytest.param(
              lambda: _FailingAgent(name="root"),
              "Remote agent is down",
              id="error_without_a_code",
          ),
      ],
  )
  def test_run_that_ends_in_an_error_event_returns_500(
      self, client, mock_agent_loader, caplog, path, payload, make_agent, reason
  ):
    """The message is redelivered, and the reason is in the log."""
    agent = make_agent()
    mock_agent_loader.load_agent = lambda app_name: agent

    with caplog.at_level("ERROR", logger="google_adk"):
      resp = client.post(path, json=payload)

    assert resp.status_code == 500
    assert reason in caplog.text

  def test_error_event_does_not_repeat_the_run_in_the_same_request(
      self, client, mock_agent_loader, path, payload
  ):
    """Only exceptions are retried in the request, whatever the text says."""
    malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="Invalid arguments: check_quota",
    )
    agent = _agent("root", LlmResponse(content=_CALL), malformed)
    mock_agent_loader.load_agent = lambda app_name: agent

    resp = client.post(path, json=payload)

    assert resp.status_code == 500
    assert len(agent.model.requests) == 2

  @pytest.mark.parametrize(
      "make_agent",
      [
          pytest.param(
              lambda: _agent(
                  "root",
                  _ANSWER,
                  before_model_callback=_raise_once(),
                  retry_config=RetryConfig(max_attempts=2, initial_delay=0),
              ),
              id="retried_agent",
          ),
          pytest.param(
              lambda: LoopAgent(
                  name="root",
                  max_iterations=2,
                  sub_agents=[_agent("a", _EMPTY, _ANSWER)],
              ),
              id="second_iteration",
          ),
          pytest.param(
              lambda: SequentialAgent(
                  name="root",
                  sub_agents=[
                      ParallelAgent(
                          name="search",
                          sub_agents=[
                              _agent("a", _BLOCKED),
                              _agent("b", _ANSWER),
                          ],
                      ),
                      _agent("summary", _ANSWER),
                  ],
              ),
              id="summary_after_parallel_branches",
          ),
          pytest.param(
              lambda: SequentialAgent(
                  name="root",
                  sub_agents=[
                      _agent("plan", _BLOCKED),
                      ParallelAgent(
                          name="search",
                          sub_agents=[
                              _agent("a", _ANSWER),
                              _agent("b", _ANSWER),
                          ],
                      ),
                  ],
              ),
              id="parallel_branches_after_an_error",
          ),
          pytest.param(
              lambda: _agent("root", _ONE_OF_TWO_CALLS_MALFORMED, _ANSWER),
              id="other_call_kept",
          ),
          pytest.param(
              lambda: _agent("root", _CUT_OFF_ANSWER), id="cut_off_answer"
          ),
          pytest.param(
              lambda: _agent("root", LlmResponse(content=_CALL), _EMPTY),
              id="nothing_to_add_after_a_tool_call",
          ),
          pytest.param(
              lambda: _agent(
                  "root",
                  LlmResponse(content=_CALL),
                  _EMPTY,
                  before_model_callback=MagicMock(
                      side_effect=[None, TimeoutError("no answer"), None]
                  ),
                  retry_config=RetryConfig(max_attempts=2, initial_delay=0),
              ),
              id="nothing_to_add_after_a_retry",
          ),
          pytest.param(_workflow_with_fallback, id="fallback_output"),
          pytest.param(_workflow_with_retried_node, id="retried_node"),
      ],
  )
  def test_run_that_ends_well_returns_200(
      self, client, mock_agent_loader, path, payload, make_agent
  ):
    """A redelivery would repeat work that is already done."""
    agent = make_agent()
    mock_agent_loader.load_agent = lambda app_name: agent

    resp = client.post(path, json=payload)

    assert resp.status_code == 200


# ===================================================================
# Error detail redaction
# ===================================================================


class TestErrorDetailRedaction:
  """The trigger endpoints must not hand exception text to their caller.

  These endpoints are reachable by remote infrastructure, so an exception
  message -- which routinely carries absolute paths, module locations and
  echoed payloads -- is reconnaissance the caller should never receive. It
  belongs in the log, behind a correlation id.
  """

  @pytest.mark.parametrize(
      "path, payload",
      [
          (
              "/apps/test_app/trigger/pubsub",
              {"message": {"data": base64.b64encode(b"x").decode("utf-8")}},
          ),
          ("/apps/test_app/trigger/eventarc", {"data": {"test": True}}),
      ],
  )
  def test_agent_error_detail_is_redacted(
      self, client, monkeypatch, path, payload
  ):
    """A crashing agent yields a summary and a correlation id, nothing else."""
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_error)

    resp = client.post(path, json=payload)

    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert detail.startswith("Agent processing failed.")
    assert "error_id" in detail
    assert _SECRET_ERROR not in detail
    assert "/home/victim" not in detail

  @pytest.mark.parametrize(
      "path, payload",
      [
          (
              "/apps/test_app/trigger/pubsub",
              {"message": {"data": base64.b64encode(b"x").decode("utf-8")}},
          ),
          ("/apps/test_app/trigger/eventarc", {"data": {"test": True}}),
      ],
  )
  def test_retry_exhausted_detail_is_redacted(
      self, client, monkeypatch, path, payload
  ):
    """The provider's 429 text must not ride out on the TransientError."""
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_always_429)

    with patch(
        "google.adk.cli.trigger_routes.asyncio.sleep", new_callable=AsyncMock
    ):
      resp = client.post(path, json=payload)

    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert detail.startswith("Rate limit exceeded (429). Retryable.")
    assert "error_id" in detail
    assert _SECRET_429 not in detail
    assert "internal.corp" not in detail

  def test_undecodable_data_detail_is_redacted(self, client):
    """The base64 decoder's own message is not echoed back either."""
    resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": "!!!not-base64!!!"}},
    )

    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail.startswith("Invalid base64 message data.")
    assert "error_id" in detail

  def test_debug_flag_restores_exception_detail(self, client, monkeypatch):
    """ADK_DEBUG_ERRORS is the documented opt-in for local debugging."""
    monkeypatch.setenv(ENV_DEBUG_ERRORS, "1")
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_error)

    resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": base64.b64encode(b"x").decode("utf-8")}},
    )

    assert resp.status_code == 500
    assert _SECRET_ERROR in resp.json()["detail"]

  def test_error_id_correlates_with_the_logged_exception(
      self, client, monkeypatch, caplog
  ):
    """The id handed to the caller is the one the full traceback is under."""
    monkeypatch.setattr(Runner, "run_async", dummy_run_async_error)

    with caplog.at_level("ERROR", logger="google_adk"):
      resp = client.post(
          "/apps/test_app/trigger/pubsub",
          json={"message": {"data": base64.b64encode(b"x").decode("utf-8")}},
      )

    error_id = resp.json()["detail"].split("error_id: ")[1].rstrip(")")
    matching = [
        record
        for record in caplog.records
        if f"error_id={error_id}" in record.getMessage()
    ]
    assert len(matching) == 1
    assert _SECRET_ERROR in str(matching[0].exc_info[1])


# ===================================================================
# Semaphore / concurrency control
# ===================================================================


class TestConcurrencyControl:
  """Tests for semaphore-based concurrency limiting."""

  def test_concurrent_pubsub_and_eventarc(self, client):
    """Multiple trigger types can be called without semaphore starvation."""
    # Pub/Sub
    ps_resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": base64.b64encode(b"ps").decode()}},
    )
    assert ps_resp.status_code == 200

    # Eventarc
    ea_resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json={"data": {"key": "value"}},
    )
    assert ea_resp.status_code == 200


# ===================================================================
# Selective trigger registration
# ===================================================================


class TestSelectiveRegistration:
  """Tests that only requested trigger sources are registered."""

  def test_only_pubsub(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
  ):
    """When trigger_sources=['pubsub'], only Pub/Sub is available."""
    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=["pubsub"],
        trigger_auth_verifier=lambda req: None,
    )
    # Pub/Sub should work
    ps_resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": base64.b64encode(b"test").decode()}},
    )
    assert ps_resp.status_code == 200

    # Eventarc should NOT be available
    ea_resp = client.post("/apps/test_app/trigger/eventarc", json={"data": {}})
    assert ea_resp.status_code == 404

  def test_only_eventarc(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
  ):
    """When trigger_sources=['eventarc'], only Eventarc is available."""
    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=["eventarc"],
        trigger_auth_verifier=lambda req: None,
    )
    # Eventarc should work
    ea_resp = client.post(
        "/apps/test_app/trigger/eventarc", json={"data": {"k": "v"}}
    )
    assert ea_resp.status_code == 200

    # Pub/Sub should NOT be available
    ps_resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": base64.b64encode(b"x").decode()}},
    )
    assert ps_resp.status_code == 404


class TestUnknownTriggerSources:
  """Verify unknown trigger sources are filtered and warned about."""

  def test_unknown_source_ignored(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
  ):
    """Unknown source is silently dropped; valid sources still work."""
    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=["unknown_source", "pubsub"],
        trigger_auth_verifier=lambda req: None,
    )
    # "pubsub" should still be registered
    ps_resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": base64.b64encode(b"test").decode()}},
    )
    assert ps_resp.status_code == 200

    # "unknown_source" should NOT be registered
    unknown_resp = client.post(
        "/apps/test_app/trigger/unknown_source", json={"calls": [["test"]]}
    )
    assert unknown_resp.status_code == 404

  def test_all_unknown_sources_results_in_no_endpoints(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
  ):
    """All invalid sources means no trigger endpoints registered."""
    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=["foo", "bar"],
        trigger_auth_verifier=lambda req: None,
    )
    unknown_resp = client.post(
        "/apps/test_app/trigger/unknown_source", json={"calls": [["test"]]}
    )
    assert unknown_resp.status_code == 404


class TestTriggersDisabled:
  """Verify trigger endpoints return 404 when not enabled."""

  def test_pubsub_returns_404(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
  ):
    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=[],
    )
    resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"message": {"data": base64.b64encode(b"x").decode()}},
    )
    assert resp.status_code == 404

  def test_eventarc_returns_404(
      self,
      mock_session_service,
      mock_artifact_service,
      mock_memory_service,
      mock_agent_loader,
  ):
    client = _make_test_client(
        mock_session_service,
        mock_artifact_service,
        mock_memory_service,
        mock_agent_loader,
        trigger_sources=[],
    )
    resp = client.post("/apps/test_app/trigger/eventarc", json={"data": {}})
    assert resp.status_code == 404


# ===================================================================
# Request model validation
# ===================================================================


class TestTriggerRequestModels:
  """Contract tests for the request models behind the trigger endpoints."""

  def test_pubsub_body_without_message_is_rejected_before_the_agent_runs(
      self, client, monkeypatch
  ):
    """`message` is required, so a malformed push is a 422, not a 500 later."""
    invocations = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      invocations.append(new_message)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    resp = client.post(
        "/apps/test_app/trigger/pubsub",
        json={"subscription": "projects/p/subscriptions/s"},
    )

    assert resp.status_code == 422
    assert invocations == []

  def test_pubsub_accepts_the_full_push_envelope(self, client, monkeypatch):
    """Real push bodies carry extra envelope fields we must tolerate."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    payload = {
        "message": {
            "data": base64.b64encode(b"envelope test").decode("utf-8"),
            "attributes": {"k": "v"},
            "messageId": "msg-100",
            "publishTime": "2026-01-01T00:00:00Z",
            "orderingKey": "order-1",
        },
        "subscription": "projects/p/subscriptions/s",
        "deliveryAttempt": 3,
    }
    resp = client.post("/apps/test_app/trigger/pubsub", json=payload)

    assert resp.status_code == 200
    assert len(captured_messages) == 1
    assert json.loads(captured_messages[0]) == {
        "data": "envelope test",
        "attributes": {"k": "v"},
    }

  def test_eventarc_fallback_forwards_only_the_fields_the_caller_set(
      self, client, monkeypatch
  ):
    """Unknown body keys are kept; unset CloudEvents fields are dropped."""
    captured_messages = []

    async def dummy_run_async_capture(
        self, user_id, session_id, new_message, **kwargs
    ):
      captured_messages.append(new_message.parts[0].text)
      yield _model_event("Success")
      await asyncio.sleep(0)

    monkeypatch.setattr(Runner, "run_async", dummy_run_async_capture)

    resp = client.post(
        "/apps/test_app/trigger/eventarc",
        json={"bucket": "my-bucket", "name": "file.txt"},
        headers={
            "ce-source": "//storage.googleapis.com/b",
            "ce-type": "google.cloud.storage.object.v1.finalized",
            "ce-id": "evt-9",
            "ce-specversion": "1.0",
        },
    )

    assert resp.status_code == 200
    assert len(captured_messages) == 1
    parsed_msg = json.loads(captured_messages[0])
    assert parsed_msg["data"] == {"bucket": "my-bucket", "name": "file.txt"}
    assert parsed_msg["attributes"] == {
        "ce-id": "evt-9",
        "ce-type": "google.cloud.storage.object.v1.finalized",
        "ce-source": "//storage.googleapis.com/b",
        "ce-specversion": "1.0",
    }
