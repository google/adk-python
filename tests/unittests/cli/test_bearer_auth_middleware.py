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

"""Tests for the optional Bearer-token auth middleware."""

from typing import Any
from typing import get_type_hints
from typing import List
from typing import Optional
from typing import Tuple

from google.adk.cli.api_server import _BearerAuthMiddleware
import pytest


class _CollectingApp:
  """Minimal ASGI app stub that records whether it was invoked."""

  def __init__(self) -> None:
    self.called = False

  async def __call__(
      self,
      scope: dict[str, object],
      receive: object,
      send: "_ResponseCapture",
  ) -> None:
    self.called = True
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"text/plain")],
    })
    await send({
        "type": "http.response.body",
        "body": b"downstream-ok",
    })


class _ResponseCapture:
  """Captures the events the middleware emits via ``send``."""

  def __init__(self) -> None:
    self.events: List[dict[str, object]] = []

  async def __call__(self, message: dict[str, object]) -> None:
    self.events.append(message)

  @property
  def status(self) -> Optional[int]:
    for event in self.events:
      if event.get("type") == "http.response.start":
        status = event.get("status")
        return status if isinstance(status, int) else None
    return None

  @property
  def headers(self) -> List[Tuple[bytes, bytes]]:
    for event in self.events:
      if event.get("type") == "http.response.start":
        raw_headers = event.get("headers")
        if isinstance(raw_headers, list):
          return list(raw_headers)
    return []

  @property
  def body(self) -> bytes:
    chunks: list[bytes] = []
    for event in self.events:
      if event.get("type") == "http.response.body":
        body = event.get("body", b"")
        if isinstance(body, bytes):
          chunks.append(body)
    return b"".join(chunks)


async def _noop_receive() -> dict[str, object]:
  return {"type": "http.request", "body": b"", "more_body": False}


def _scope(
    path: str = "/run",
    method: str = "POST",
    auth: Optional[bytes] = None,
) -> dict[str, Any]:
  headers: List[Tuple[bytes, bytes]] = []
  if auth is not None:
    headers.append((b"authorization", auth))
  return {
      "type": "http",
      "method": method,
      "path": path,
      "raw_path": path.encode("latin-1"),
      "headers": headers,
  }


@pytest.mark.asyncio
async def test_token_unset_passes_request_through_unchanged() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token=None)

  await middleware(_scope(path="/run"), _noop_receive, send)

  assert downstream.called is True
  assert send.status == 200
  assert send.body == b"downstream-ok"


@pytest.mark.asyncio
async def test_empty_string_token_is_treated_as_unset() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="")

  await middleware(_scope(path="/run"), _noop_receive, send)

  assert downstream.called is True
  assert send.status == 200


@pytest.mark.asyncio
async def test_token_set_request_without_auth_header_is_rejected() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  await middleware(_scope(path="/run"), _noop_receive, send)

  assert downstream.called is False
  assert send.status == 401
  assert b'"authentication required"' in send.body
  assert any(h[0] == b"www-authenticate" for h in send.headers)


@pytest.mark.asyncio
async def test_token_set_wrong_bearer_is_rejected() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  await middleware(
      _scope(path="/run", auth=b"Bearer wrong-token"), _noop_receive, send
  )

  assert downstream.called is False
  assert send.status == 401


@pytest.mark.asyncio
async def test_token_set_correct_bearer_is_accepted() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  await middleware(
      _scope(path="/run", auth=b"Bearer secret-token"), _noop_receive, send
  )

  assert downstream.called is True
  assert send.status == 200
  assert send.body == b"downstream-ok"


@pytest.mark.parametrize("public_path", ["/health", "/version"])
@pytest.mark.asyncio
async def test_token_set_public_paths_are_always_open(
    public_path: str,
) -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  await middleware(_scope(path=public_path, method="GET"), _noop_receive, send)

  assert downstream.called is True
  assert send.status == 200


@pytest.mark.asyncio
async def test_lifespan_scope_passes_through_unchanged() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  scope = {"type": "lifespan"}
  await middleware(scope, _noop_receive, send)

  assert downstream.called is True


@pytest.mark.asyncio
async def test_websocket_request_without_auth_header_is_rejected() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  scope = {
      "type": "websocket",
      "path": "/run_live",
      "headers": [],
  }
  await middleware(scope, _noop_receive, send)

  assert downstream.called is False
  assert any(
      event.get("type") == "websocket.close" and event.get("code") == 1008
      for event in send.events
  )


@pytest.mark.asyncio
async def test_websocket_request_with_wrong_bearer_is_rejected() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  scope = {
      "type": "websocket",
      "path": "/run_live",
      "headers": [(b"authorization", b"Bearer wrong-token")],
  }
  await middleware(scope, _noop_receive, send)

  assert downstream.called is False
  assert any(
      event.get("type") == "websocket.close" and event.get("code") == 1008
      for event in send.events
  )


@pytest.mark.asyncio
async def test_websocket_request_with_correct_bearer_is_accepted() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  scope = {
      "type": "websocket",
      "path": "/run_live",
      "headers": [(b"authorization", b"Bearer secret-token")],
  }
  await middleware(scope, _noop_receive, send)

  assert downstream.called is True


@pytest.mark.asyncio
async def test_session_route_requires_auth_when_token_set() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  scope = _scope(
      path="/apps/example/users/alice/sessions/sess-1",
      method="POST",
  )
  await middleware(scope, _noop_receive, send)

  assert downstream.called is False
  assert send.status == 401


@pytest.mark.asyncio
async def test_token_set_lowercase_bearer_is_accepted() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret-token")

  await middleware(
      _scope(path="/run", auth=b"bearer secret-token"), _noop_receive, send
  )

  assert downstream.called is True
  assert send.status == 200
  assert send.body == b"downstream-ok"


@pytest.mark.asyncio
async def test_token_containing_comma_is_accepted() -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(downstream, token="secret,token")

  await middleware(
      _scope(path="/run", auth=b"Bearer secret,token"), _noop_receive, send
  )

  assert downstream.called is True
  assert send.status == 200
  assert send.body == b"downstream-ok"


def test_cors_preflight_options_request_allowed_when_token_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  from unittest import mock

  from google.adk.cli.api_server import ApiServer
  from starlette.testclient import TestClient

  monkeypatch.setenv("ADK_API_TOKEN", "secret-token")
  server = ApiServer(
      agent_loader=mock.MagicMock(),
      session_service=mock.MagicMock(),
      memory_service=mock.MagicMock(),
      artifact_service=mock.MagicMock(),
      credential_service=mock.MagicMock(),
      eval_sets_manager=mock.MagicMock(),
      eval_set_results_manager=mock.MagicMock(),
      agents_dir="/tmp",
  )
  app = server.get_fast_api_app(allow_origins=["http://example.com"])
  client = TestClient(app)

  response = client.options(
      "/run",
      headers={
          "Origin": "http://example.com",
          "Access-Control-Request-Method": "POST",
          "Access-Control-Request-Headers": "authorization",
      },
  )
  assert response.status_code == 200
  assert (
      response.headers.get("access-control-allow-origin")
      == "http://example.com"
  )


@pytest.mark.parametrize(
    "trigger_path",
    [
        "/trigger/pubsub",
        "/trigger/eventarc",
        "/apps/test_app/trigger/pubsub",
        "/apps/test_app/trigger/eventarc",
    ],
)
@pytest.mark.asyncio
async def test_token_set_trigger_routes_exempt_when_verifier_configured(
    trigger_path: str,
) -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(
      downstream, token="secret-token", exempt_trigger_routes=True
  )

  # When a trigger verifier is configured, trigger routes bypass ADK_API_TOKEN
  # to let TriggerRouter verify trigger-specific auth (e.g. Google OIDC).
  await middleware(
      _scope(
          path=trigger_path,
          method="POST",
          auth=b"Bearer google-oidc-id-token",
      ),
      _noop_receive,
      send,
  )

  assert downstream.called is True
  assert send.status == 200
  assert send.body == b"downstream-ok"


@pytest.mark.parametrize(
    "trigger_path",
    [
        "/trigger/pubsub",
        "/apps/test_app/trigger/pubsub",
    ],
)
@pytest.mark.asyncio
async def test_token_set_trigger_routes_pass_through_without_auth_when_exempt(
    trigger_path: str,
) -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(
      downstream, token="secret-token", exempt_trigger_routes=True
  )

  await middleware(
      _scope(path=trigger_path, method="POST"),
      _noop_receive,
      send,
  )

  assert downstream.called is True
  assert send.status == 200


@pytest.mark.parametrize(
    "trigger_path",
    [
        "/trigger/pubsub",
        "/trigger/eventarc",
        "/apps/test_app/trigger/pubsub",
        "/apps/test_app/trigger/eventarc",
    ],
)
@pytest.mark.asyncio
async def test_token_set_trigger_routes_require_auth_when_no_verifier(
    trigger_path: str,
) -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(
      downstream, token="secret-token", exempt_trigger_routes=False
  )

  await middleware(
      _scope(path=trigger_path, method="POST"),
      _noop_receive,
      send,
  )

  assert downstream.called is False
  assert send.status == 401
  assert b'"authentication required"' in send.body


@pytest.mark.parametrize(
    "trigger_path",
    [
        "/trigger/pubsub",
        "/apps/test_app/trigger/pubsub",
    ],
)
@pytest.mark.asyncio
async def test_token_set_trigger_routes_accept_api_token_when_no_verifier(
    trigger_path: str,
) -> None:
  downstream = _CollectingApp()
  send = _ResponseCapture()
  middleware = _BearerAuthMiddleware(
      downstream, token="secret-token", exempt_trigger_routes=False
  )

  await middleware(
      _scope(path=trigger_path, method="POST", auth=b"Bearer secret-token"),
      _noop_receive,
      send,
  )

  assert downstream.called is True
  assert send.status == 200
  assert send.body == b"downstream-ok"


def test_api_server_trigger_routes_require_token_when_no_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  from unittest import mock

  from google.adk.cli.api_server import ApiServer
  from starlette.testclient import TestClient

  monkeypatch.setenv("ADK_API_TOKEN", "secret-token")
  server = ApiServer(
      agent_loader=mock.MagicMock(),
      session_service=mock.MagicMock(),
      memory_service=mock.MagicMock(),
      artifact_service=mock.MagicMock(),
      credential_service=mock.MagicMock(),
      eval_sets_manager=mock.MagicMock(),
      eval_set_results_manager=mock.MagicMock(),
      agents_dir="/tmp",
      trigger_sources=["pubsub"],
      trigger_auth_verifier=lambda _: None,
  )
  server.trigger_auth_verifier = None
  app = server.get_fast_api_app()
  client = TestClient(app)

  response = client.post("/apps/test_app/trigger/pubsub")
  assert response.status_code == 401
  assert response.json() == {"error": "authentication required"}


def test_api_server_trigger_routes_exempt_when_verifier_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  from unittest import mock

  from google.adk.cli.api_server import ApiServer
  from starlette.testclient import TestClient

  monkeypatch.setenv("ADK_API_TOKEN", "secret-token")
  server = ApiServer(
      agent_loader=mock.MagicMock(),
      session_service=mock.MagicMock(),
      memory_service=mock.MagicMock(),
      artifact_service=mock.MagicMock(),
      credential_service=mock.MagicMock(),
      eval_sets_manager=mock.MagicMock(),
      eval_set_results_manager=mock.MagicMock(),
      agents_dir="/tmp",
      trigger_sources=["pubsub"],
      trigger_oidc_audience="test-audience",
  )
  app = server.get_fast_api_app()
  client = TestClient(app)

  # Without ADK_API_TOKEN, the request passes through _BearerAuthMiddleware to
  # TriggerRouter, where GoogleOidcVerifier rejects it with a detail message.
  response = client.post("/apps/test_app/trigger/pubsub")
  assert response.status_code == 401
  assert "Missing or malformed Authorization bearer token" in response.text


def test_init_type_hints_resolve():
  hints = get_type_hints(_BearerAuthMiddleware.__init__)

  assert hints["token"] == (str | None)
