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

import json
from unittest.mock import MagicMock
from urllib.parse import parse_qs
from urllib.parse import urlparse

from authlib.oauth2.rfc6749 import OAuth2Token
from authlib.oauth2.rfc7636 import create_s256_code_challenge
import google.adk.auth.auth_credential as auth_credential_module
from google.adk.auth.auth_handler import AuthHandler
from google.adk.events.event import Event
from google.adk.events.event import NodeInfo
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.adk.utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from google.adk.workflow._errors import WorkflowDataError
from google.adk.workflow.utils import _workflow_hitl_utils
from google.adk.workflow.utils._workflow_hitl_utils import apply_confirmation_resume
from google.adk.workflow.utils._workflow_hitl_utils import auth_interrupt_id
from google.adk.workflow.utils._workflow_hitl_utils import confirmation_interrupt_id
from google.adk.workflow.utils._workflow_hitl_utils import create_auth_request_event
from google.adk.workflow.utils._workflow_hitl_utils import create_confirmation_request_input
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_event
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.adk.workflow.utils._workflow_hitl_utils import has_auth_credential
from google.adk.workflow.utils._workflow_hitl_utils import process_auth_resume
from google.genai import types
import pytest


def test_interrupt_id_helpers():
  """Interrupt ID helpers prefix node_path with their respective namespaces."""
  assert (
      confirmation_interrupt_id("wf@1/node@1")
      == "wf_tool_confirmation:wf@1/node@1"
  )
  assert auth_interrupt_id("wf@1/node@1") == "wf_auth:wf@1/node@1"


def test_apply_confirmation_resume():
  """apply_confirmation_resume sets ctx.tool_confirmation when resumed."""
  ctx = MagicMock()
  ctx.node_path = "wf@1/node@1"
  ctx.tool_confirmation = None
  ctx.resume_inputs = {}

  assert apply_confirmation_resume(ctx) is False
  assert ctx.tool_confirmation is None

  ctx.resume_inputs = {
      "wf_tool_confirmation:wf@1/node@1": {
          "confirmed": True,
          "payload": {"note": "approved"},
      }
  }
  assert apply_confirmation_resume(ctx) is True
  assert ctx.tool_confirmation == ToolConfirmation(
      confirmed=True, payload={"note": "approved"}
  )


def test_apply_confirmation_resume_wrapped_parsed_dict():
  """Resume sets tool_confirmation from a wrapped parsed dict."""
  ctx = MagicMock()
  ctx.node_path = "wf@1/node@1"
  ctx.tool_confirmation = None
  ctx.resume_inputs = {
      "wf_tool_confirmation:wf@1/node@1": {
          "response": {
              "confirmed": True,
              "payload": {"note": "approved"},
          }
      }
  }

  assert apply_confirmation_resume(ctx) is True
  assert ctx.tool_confirmation == ToolConfirmation(
      confirmed=True, payload={"note": "approved"}
  )


def test_parse_tool_confirmation_invalid_inner_value():
  """Invalid inner value in wrapper raises WorkflowDataError."""
  with pytest.raises(
      WorkflowDataError, match="Invalid tool confirmation response"
  ):
    _workflow_hitl_utils.parse_tool_confirmation({"response": 123})


def test_parse_tool_confirmation_wrapped_dict_with_none_field():
  """Omitted fields serialized as None inside wrapper are dropped."""
  res = _workflow_hitl_utils.parse_tool_confirmation(
      {"response": {"confirmed": True, "hint": None}}
  )
  assert res == ToolConfirmation(confirmed=True)


def test_create_confirmation_request_input():
  """create_confirmation_request_input builds a ToolConfirmation RequestInput."""
  default_req = create_confirmation_request_input(
      node_path="wf@1/node@1",
      tool_name="delete_item",
      args={"item_id": 42},
  )
  assert default_req.interrupt_id == "wf_tool_confirmation:wf@1/node@1"
  assert (
      default_req.message
      == "Please approve or reject the tool call delete_item()."
  )
  assert default_req.payload == {
      "tool_name": "delete_item",
      "args": {"item_id": 42},
  }
  assert default_req.response_schema is ToolConfirmation

  custom_req = create_confirmation_request_input(
      node_path="wf@1/node@1",
      tool_name="delete_item",
      args={"item_id": 42},
      hint="Confirm deletion?",
      confirmation_payload={"reason": "required"},
  )
  assert custom_req.message == "Confirm deletion?"
  assert custom_req.payload == {
      "tool_name": "delete_item",
      "args": {"item_id": 42},
      "confirmation_payload": {"reason": "required"},
  }


# --- create_request_input_event ---


class TestCreateRequestInputEvent:

  def test_with_genai_response_schema(self) -> None:
    """A GenAI response schema is included in the human-input event."""
    request = RequestInput(
        interrupt_id="genai-schema",
        response_schema=types.Schema(
            type=types.Type.OBJECT,
            properties={"approved": types.Schema(type=types.Type.BOOLEAN)},
            required=["approved"],
        ),
    )

    event = create_request_input_event(request)

    assert event.content is not None
    call = event.content.parts[0].function_call
    assert call.args["response_schema"] == {
        "type": "object",
        "properties": {"approved": {"type": "boolean"}},
        "required": ["approved"],
    }
    assert event.long_running_tool_ids == {"genai-schema"}
    assert event.model_dump_json()

  def test_basic_event(self):
    ri = RequestInput(
        interrupt_id="test-id",
        message="Please approve",
    )
    event = create_request_input_event(ri)

    assert event.long_running_tool_ids == {"test-id"}
    assert event.content is not None
    assert event.content.role == "model"
    fc = event.content.parts[0].function_call
    assert fc.name == "adk_request_input"
    assert fc.id == "test-id"
    assert fc.args["message"] == "Please approve"

  def test_with_payload(self):
    ri = RequestInput(
        interrupt_id="id-1",
        payload={"key": "value"},
    )
    event = create_request_input_event(ri)
    fc = event.content.parts[0].function_call
    assert fc.args["payload"] == {"key": "value"}

  def test_with_response_schema(self):
    from pydantic import BaseModel

    class MySchema(BaseModel):
      approved: bool

    ri = RequestInput(
        interrupt_id="id-2",
        response_schema=MySchema,
    )
    event = create_request_input_event(ri)
    fc = event.content.parts[0].function_call
    schema = fc.args["response_schema"]
    assert "approved" in schema["properties"]
    assert schema["properties"]["approved"]["type"] == "boolean"


# --- create_request_input_response ---


class TestCreateRequestInputResponse:

  def test_creates_function_response_part(self):
    part = create_request_input_response("id-1", {"approved": True})
    assert part.function_response.id == "id-1"
    assert part.function_response.name == "adk_request_input"
    assert part.function_response.response == {"approved": True}


# --- create_auth_request_event ---


class TestCreateAuthRequestEvent:

  def test_creates_credential_request(self):
    from fastapi.openapi.models import APIKey
    from fastapi.openapi.models import APIKeyIn
    from google.adk.auth.auth_credential import AuthCredential
    from google.adk.auth.auth_credential import AuthCredentialTypes
    from google.adk.auth.auth_tool import AuthConfig

    auth_config = AuthConfig(
        auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Api-Key"}),
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.API_KEY,
            api_key="test_key",
        ),
        credential_key="test_cred",
    )
    event = create_auth_request_event(auth_config, "auth-id-1", _empty_state())

    assert event.long_running_tool_ids is not None
    fc = event.content.parts[0].function_call
    assert fc.name == REQUEST_EUC_FUNCTION_CALL_NAME
    assert fc.id == "auth-id-1"
    assert "authConfig" in fc.args

  def test_args_are_json_serializable(self):
    from fastapi.openapi.models import OAuth2
    from fastapi.openapi.models import OAuthFlowAuthorizationCode
    from fastapi.openapi.models import OAuthFlows
    from google.adk.auth.auth_credential import AuthCredential
    from google.adk.auth.auth_credential import AuthCredentialTypes
    from google.adk.auth.auth_credential import OAuth2Auth
    from google.adk.auth.auth_tool import AuthConfig

    auth_config = AuthConfig(
        auth_scheme=OAuth2(
            flows=OAuthFlows(
                authorizationCode=OAuthFlowAuthorizationCode(
                    authorizationUrl=(
                        "https://accounts.google.com/o/oauth2/auth"
                    ),
                    tokenUrl="https://oauth2.googleapis.com/token",
                    scopes={
                        "https://www.googleapis.com/auth/calendar": (
                            "See calendars"
                        )
                    },
                )
            )
        ),
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(
                client_id="oauth_client_id",
                client_secret="oauth_client_secret",
            ),
        ),
    )
    event = create_auth_request_event(auth_config, "auth-id-1", _empty_state())

    fc = event.content.parts[0].function_call

    # python-mode dump leaves auth_scheme.type a live enum, breaking json.dumps
    json.dumps(fc.args)
    assert fc.args["authConfig"]["authScheme"]["type"] == "oauth2"

  def test_client_secret_is_not_handed_to_the_caller(self):
    """The caller gets what completes the flow; the secret stays behind."""
    auth_config = _oauth_auth_config()
    event = create_auth_request_event(auth_config, "auth-id-1", _empty_state())

    fc = event.content.parts[0].function_call
    oauth2 = fc.args["authConfig"]["exchangedAuthCredential"]["oauth2"]
    assert oauth2["authUri"]
    assert oauth2["state"]
    assert oauth2["clientId"] == "client-id"
    assert "client-secret" not in json.dumps(fc.args)

  def test_configured_secrets_are_not_handed_to_the_caller(self):
    """The node's configured API key is not handed to the caller."""
    event = create_auth_request_event(
        _api_key_auth_config(), "auth-id-1", _empty_state()
    )
    fc = event.content.parts[0].function_call
    assert "placeholder" not in json.dumps(fc.args)


# --- process_auth_resume / has_auth_credential ---


def _api_key_auth_config(credential_key: str = "node-cred"):
  """An API-key AuthConfig, the simplest resume shape (no token exchange)."""
  from fastapi.openapi.models import APIKey
  from fastapi.openapi.models import APIKeyIn
  from google.adk.auth.auth_credential import AuthCredential
  from google.adk.auth.auth_credential import AuthCredentialTypes
  from google.adk.auth.auth_tool import AuthConfig

  return AuthConfig(
      auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Api-Key"}),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key="placeholder",
      ),
      credential_key=credential_key,
  )


def _empty_state():
  from google.adk.sessions.state import State

  return State(value={}, delta={})


class TestProcessAuthResume:

  @pytest.mark.asyncio
  async def test_plain_value_becomes_api_key_credential(self):
    """A bare string resume response is interpreted per the auth scheme."""
    from google.adk.auth.auth_credential import AuthCredentialTypes

    auth_config = _api_key_auth_config()
    state = _empty_state()
    assert has_auth_credential(auth_config, state) is False

    await process_auth_resume(
        "user-supplied-key", auth_config, state, "auth-id-1", events=[]
    )

    stored = state["temp:node-cred"]
    assert stored.auth_type == AuthCredentialTypes.API_KEY
    assert stored.api_key == "user-supplied-key"
    assert has_auth_credential(auth_config, state) is True

  @pytest.mark.asyncio
  async def test_plain_value_becomes_api_key_without_raw_credential(self):
    """APIKey scheme without raw_auth_credential wraps a string as a key."""
    from fastapi.openapi.models import APIKey
    from fastapi.openapi.models import APIKeyIn
    from google.adk.auth.auth_credential import AuthCredentialTypes
    from google.adk.auth.auth_tool import AuthConfig

    auth_config = AuthConfig(
        auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Api-Key"}),
        credential_key="node-cred",
    )
    state = _empty_state()

    await process_auth_resume("k", auth_config, state, "auth-id-1", events=[])

    stored = state["temp:node-cred"]
    assert stored.auth_type == AuthCredentialTypes.API_KEY
    assert stored.api_key == "k"
    assert has_auth_credential(auth_config, state) is True

  @pytest.mark.asyncio
  async def test_api_key_config_validates_auth_credential_dict(self):
    """APIKey config validates an AuthCredential dict instead of str()."""
    from google.adk.auth.auth_credential import AuthCredentialTypes

    auth_config = _api_key_auth_config()
    state = _empty_state()

    await process_auth_resume(
        {"auth_type": "apiKey", "api_key": "k"},
        auth_config,
        state,
        "auth-id-1",
        events=[],
    )

    stored = state["temp:node-cred"]
    assert stored.auth_type == AuthCredentialTypes.API_KEY
    assert stored.api_key == "k"
    assert has_auth_credential(auth_config, state) is True

  @pytest.mark.asyncio
  async def test_plain_value_becomes_http_bearer_credential(self):
    """HTTPBearer scheme wraps a bare string as a bearer credential."""
    from fastapi.openapi.models import HTTPBearer
    from google.adk.auth.auth_credential import AuthCredentialTypes
    from google.adk.auth.auth_tool import AuthConfig

    auth_config = AuthConfig(
        auth_scheme=HTTPBearer(),
        credential_key="node-cred",
    )
    state = _empty_state()

    await process_auth_resume("tok", auth_config, state, "auth-id-1", events=[])

    stored = state["temp:node-cred"]
    assert stored.auth_type == AuthCredentialTypes.HTTP
    assert stored.http is not None
    assert stored.http.scheme == "bearer"
    assert stored.http.credentials.token == "tok"
    assert has_auth_credential(auth_config, state) is True

  @pytest.mark.asyncio
  async def test_plain_value_rejected_for_http_basic_scheme(self):
    """HTTP basic scheme rejects a bare token string on resume."""
    from fastapi.openapi.models import HTTPBase
    from google.adk.auth.auth_tool import AuthConfig
    from google.adk.workflow._errors import WorkflowDataError

    auth_config = AuthConfig(
        auth_scheme=HTTPBase(scheme="basic"),
        credential_key="node-cred",
    )
    state = _empty_state()

    with pytest.raises(WorkflowDataError):
      await process_auth_resume(
          "tok", auth_config, state, "auth-id-1", events=[]
      )

    assert has_auth_credential(auth_config, state) is False

  @pytest.mark.asyncio
  async def test_empty_string_rejected(self):
    """An empty credential string is rejected on resume."""
    from google.adk.workflow._errors import WorkflowDataError

    auth_config = _api_key_auth_config()
    state = _empty_state()

    with pytest.raises(WorkflowDataError):
      await process_auth_resume("", auth_config, state, "auth-id-1", events=[])

    assert has_auth_credential(auth_config, state) is False

  @pytest.mark.asyncio
  async def test_numeric_value_from_unwrapped_json_becomes_string_credential(
      self,
  ):
    """An all-digit key parsed as int by _unwrap_response becomes str."""
    from fastapi.openapi.models import HTTPBearer
    from google.adk.auth.auth_credential import AuthCredentialTypes
    from google.adk.auth.auth_tool import AuthConfig

    auth_config = AuthConfig(
        auth_scheme=HTTPBearer(),
        credential_key="node-cred",
    )
    state = _empty_state()

    await process_auth_resume(
        12345678, auth_config, state, "auth-id-1", events=[]
    )

    stored = state["temp:node-cred"]
    assert stored.auth_type == AuthCredentialTypes.HTTP
    assert stored.http is not None
    assert stored.http.credentials.token == "12345678"
    assert has_auth_credential(auth_config, state) is True

  @pytest.mark.asyncio
  async def test_auth_config_response_stores_exchanged_credential(self):
    """A full AuthConfig response is accepted and its exchanged credential kept."""
    from google.adk.auth.auth_credential import AuthCredential
    from google.adk.auth.auth_credential import AuthCredentialTypes

    auth_config = _api_key_auth_config()
    state = _empty_state()
    response = auth_config.model_copy(deep=True)
    response.exchanged_auth_credential = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY,
        api_key="from-web-flow",
    )

    await process_auth_resume(
        response.model_dump(mode="json", exclude_none=True, by_alias=True),
        auth_config,
        state,
        "auth-id-1",
        events=[],
    )

    assert state["temp:node-cred"].api_key == "from-web-flow"

  @pytest.mark.asyncio
  async def test_response_cannot_redirect_storage_to_another_credential_key(
      self,
  ):
    """The node's own credential_key wins over one supplied in the response.

    Otherwise a resume payload could park the credential under a key the node
    never reads, leaving the node permanently unauthenticated.
    """
    from google.adk.auth.auth_credential import AuthCredential
    from google.adk.auth.auth_credential import AuthCredentialTypes

    auth_config = _api_key_auth_config(credential_key="node-cred")
    state = _empty_state()
    response = _api_key_auth_config(credential_key="unrelated-cred")
    response.exchanged_auth_credential = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY,
        api_key="k",
    )

    await process_auth_resume(
        response.model_dump(mode="json", exclude_none=True, by_alias=True),
        auth_config,
        state,
        "auth-id-1",
        events=[],
    )

    assert "temp:node-cred" in state
    assert "temp:unrelated-cred" not in state
    assert has_auth_credential(auth_config, state) is True

  @pytest.mark.asyncio
  async def test_malformed_response_raises_workflow_data_error(self):
    """A malformed auth resume payload raises WorkflowDataError."""
    from google.adk.workflow._errors import WorkflowDataError

    auth_config = _oauth_auth_config()
    state = _empty_state()

    with pytest.raises(WorkflowDataError):
      await process_auth_resume(
          "not-a-valid-oauth-credential",
          auth_config,
          state,
          "auth-id-1",
          events=[],
      )

    assert has_auth_credential(auth_config, state) is False


def _oauth_auth_config(token_url: str = "https://provider.example.com/token"):
  """An OAuth2 AuthConfig, the resume shape that runs a token exchange."""
  from fastapi.openapi.models import OAuth2
  from fastapi.openapi.models import OAuthFlowAuthorizationCode
  from fastapi.openapi.models import OAuthFlows
  from google.adk.auth.auth_credential import AuthCredential
  from google.adk.auth.auth_credential import AuthCredentialTypes
  from google.adk.auth.auth_credential import OAuth2Auth
  from google.adk.auth.auth_tool import AuthConfig

  return AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl="https://provider.example.com/auth",
                  tokenUrl=token_url,
                  scopes={"read": "Read access"},
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id="client-id",
              client_secret="client-secret",
          ),
      ),
      credential_key="node-cred",
  )


def _oauth_resume_response(auth_config, state_value: str):
  """The AuthConfig dict a client sends back after the authorization step."""
  from google.adk.auth.auth_credential import AuthCredential
  from google.adk.auth.auth_credential import AuthCredentialTypes
  from google.adk.auth.auth_credential import OAuth2Auth

  response = auth_config.model_copy(deep=True)
  response.exchanged_auth_credential = AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          client_id="client-id",
          state=state_value,
          auth_code="authorization-code",
      ),
  )
  return response.model_dump(mode="json", exclude_none=True, by_alias=True)


def _requested_state(event) -> str:
  """Reads the OAuth state ADK generated, as the client receives it."""
  args = event.content.parts[0].function_call.args
  return args["authConfig"]["exchangedAuthCredential"]["oauth2"]["state"]


class TestProcessAuthResumeOAuth:

  @pytest.fixture(autouse=True)
  def _no_network_exchange(self, monkeypatch):
    """Records what each exchange runs against, without network."""
    from google.adk.auth import auth_handler as auth_handler_module
    from google.adk.auth.exchanger.base_credential_exchanger import ExchangeResult

    self.exchanged_schemes = []
    self.exchanged_credentials = []
    recorded_schemes = self.exchanged_schemes
    recorded_credentials = self.exchanged_credentials

    class _RecordingExchanger:

      async def exchange(self, auth_credential, auth_scheme=None):
        recorded_schemes.append(auth_scheme)
        recorded_credentials.append(auth_credential)
        return ExchangeResult(auth_credential, True)

    monkeypatch.setattr(
        auth_handler_module,
        "OAuth2CredentialExchanger",
        _RecordingExchanger,
    )

  @pytest.mark.asyncio
  async def test_echoed_state_is_accepted(self):
    auth_config = _oauth_auth_config()
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)

    await process_auth_resume(
        _oauth_resume_response(auth_config, _requested_state(event)),
        auth_config,
        state,
        "auth-id-1",
        events=[event],
    )

    assert has_auth_credential(auth_config, state) is True

  @pytest.mark.asyncio
  async def test_existence_check_does_not_exchange(self):
    """Asking whether a credential exists must not spend the auth code."""
    auth_config = _oauth_auth_config()
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)

    await process_auth_resume(
        _oauth_resume_response(auth_config, _requested_state(event)),
        auth_config,
        state,
        "auth-id-1",
        events=[event],
    )
    exchanges_so_far = len(self.exchanged_schemes)

    assert has_auth_credential(auth_config, state) is True
    assert len(self.exchanged_schemes) == exchanges_so_far

  @pytest.mark.asyncio
  async def test_exchange_uses_the_client_secret_from_the_node(self):
    """The response has no secret to echo, so the node's config supplies it."""
    auth_config = _oauth_auth_config()
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)

    await process_auth_resume(
        _oauth_resume_response(auth_config, _requested_state(event)),
        auth_config,
        state,
        "auth-id-1",
        events=[event],
    )

    assert len(self.exchanged_credentials) == 1
    assert self.exchanged_credentials[0].oauth2.client_secret == "client-secret"

  @pytest.mark.asyncio
  async def test_response_with_another_state_is_rejected(self):
    """A response that does not echo the generated state is not exchanged."""
    auth_config = _oauth_auth_config()
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)

    with pytest.raises(ValueError):
      await process_auth_resume(
          _oauth_resume_response(auth_config, "some-other-state"),
          auth_config,
          state,
          "auth-id-1",
          events=[event],
      )

    assert self.exchanged_schemes == []
    assert has_auth_credential(auth_config, state) is False

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "oauth2_payload",
      [
          {"access_token": "tok", "state": "some-other-state"},
          {
              "access_token": "tok",
              "auth_code": "authorization-code",
              "state": "some-other-state",
          },
      ],
  )
  async def test_credential_dict_with_access_token_and_mismatched_state_is_rejected(
      self,
      oauth2_payload,
  ):
    """An OAuth2 dict with access_token and wrong state is rejected."""
    from google.adk.workflow._errors import WorkflowDataError

    auth_config = _oauth_auth_config()
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)

    with pytest.raises(WorkflowDataError):
      await process_auth_resume(
          {"auth_type": "oauth2", "oauth2": oauth2_payload},
          auth_config,
          state,
          "auth-id-1",
          events=[event],
      )

    assert self.exchanged_schemes == []
    assert has_auth_credential(auth_config, state) is False

  @pytest.mark.asyncio
  async def test_response_cannot_choose_the_token_endpoint(self):
    """The node's own scheme decides where the credential is exchanged."""
    auth_config = _oauth_auth_config(
        token_url="https://provider.example.com/token"
    )
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)
    response = _oauth_resume_response(
        _oauth_auth_config(token_url="https://elsewhere.example.com/token"),
        _requested_state(event),
    )

    await process_auth_resume(
        response, auth_config, state, "auth-id-1", events=[event]
    )

    assert len(self.exchanged_schemes) == 1
    assert (
        self.exchanged_schemes[0].flows.authorizationCode.tokenUrl
        == "https://provider.example.com/token"
    )

  @pytest.mark.asyncio
  async def test_echoed_config_with_mismatched_uri_state_is_rejected(self):
    """Echoed config with wrong state in authResponseUri is rejected."""
    auth_config = _oauth_auth_config()
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)
    echoed_config = dict(
        event.content.parts[0].function_call.args["authConfig"]
    )
    echoed_config["exchangedAuthCredential"] = dict(
        echoed_config["exchangedAuthCredential"]
    )
    echoed_config["exchangedAuthCredential"]["oauth2"] = dict(
        echoed_config["exchangedAuthCredential"]["oauth2"]
    )
    echoed_config["exchangedAuthCredential"]["oauth2"][
        "authResponseUri"
    ] = "https://provider.example.com/cb?code=atk&state=attacker-state"

    with pytest.raises(WorkflowDataError):
      await process_auth_resume(
          echoed_config,
          auth_config,
          state,
          "auth-id-1",
          events=[event],
      )

    assert not self.exchanged_schemes
    assert not has_auth_credential(auth_config, state)

  @pytest.mark.asyncio
  async def test_event_state_wins_over_prepopulated_config_and_state(self):
    """Event state overrides pre-populated config and tampered state."""
    auth_config = _oauth_auth_config()
    state = _empty_state()
    event = create_auth_request_event(auth_config, "auth-id-1", state)
    issued_state = _requested_state(event)

    auth_config.exchanged_auth_credential = (
        auth_credential_module.AuthCredential(
            auth_type=auth_credential_module.AuthCredentialTypes.OAUTH2,
            oauth2=auth_credential_module.OAuth2Auth(
                client_id="client-id", state="prepopulated-state"
            ),
        )
    )
    state["adk_oauth_state:auth-id-1"] = "tampered-session-state"

    for bad_state in ("prepopulated-state", "tampered-session-state"):
      with pytest.raises(WorkflowDataError):
        await process_auth_resume(
            _oauth_resume_response(auth_config, bad_state),
            auth_config,
            state,
            "auth-id-1",
            events=[event],
        )

    await process_auth_resume(
        _oauth_resume_response(auth_config, issued_state),
        auth_config,
        state,
        "auth-id-1",
        events=[event],
    )

    assert has_auth_credential(auth_config, state)
    assert self.exchanged_credentials[0].oauth2.client_secret == "client-secret"

  @pytest.mark.asyncio
  async def test_rewound_auth_request_event_does_not_shadow_active_state(self):
    """Ignores rewound adk_request_credential events when resolving state."""
    auth_config = _oauth_auth_config()
    state = _empty_state()

    active_event = create_auth_request_event(auth_config, "auth-id-1", state)
    active_event.invocation_id = "inv-1"
    active_state = _requested_state(active_event)

    rewound_event = create_auth_request_event(auth_config, "auth-id-1", state)
    rewound_event.invocation_id = "inv-2"
    rewound_state = _requested_state(rewound_event)
    assert rewound_state != active_state

    rewind_marker = Event(
        author="user",
        invocation_id="inv-3",
        actions=EventActions(rewind_before_invocation_id="inv-2"),
    )
    events = [active_event, rewound_event, rewind_marker]

    with pytest.raises(WorkflowDataError):
      await process_auth_resume(
          _oauth_resume_response(auth_config, rewound_state),
          auth_config,
          state,
          "auth-id-1",
          events=events,
      )

    assert not self.exchanged_schemes
    assert not has_auth_credential(auth_config, state)

    await process_auth_resume(
        _oauth_resume_response(auth_config, active_state),
        auth_config,
        state,
        "auth-id-1",
        events=events,
    )

    assert has_auth_credential(auth_config, state)

  @pytest.mark.asyncio
  async def test_peer_node_or_non_long_running_auth_event_does_not_override_state(
      self,
  ):
    """Ignores peer adk_request_credential events sharing wf_auth IDs."""
    auth_config = _oauth_auth_config()
    state = _empty_state()
    interrupt_id = "wf_auth:wf@1/node@1"

    real_event = create_auth_request_event(auth_config, interrupt_id, state)
    real_event.node_info = NodeInfo(path="wf@1/node@1")
    issued_state = _requested_state(real_event)

    spoofed_config = _oauth_auth_config()
    spoofed_request = AuthHandler(spoofed_config).generate_auth_request()
    spoofed_state = spoofed_request.exchanged_auth_credential.oauth2.state
    assert spoofed_state != issued_state
    spoofed_args = {
        "functionCallId": interrupt_id,
        "authConfig": spoofed_request.model_dump(
            mode="json", exclude_none=True, by_alias=True
        ),
    }

    # Case 1: peer node enriched with a different node_info.path.
    peer_node_event = Event(
        author="peer_a2a",
        node_info=NodeInfo(path="wf@1/peer_a2a@1"),
        long_running_tool_ids=[interrupt_id],
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name=REQUEST_EUC_FUNCTION_CALL_NAME,
                        id=interrupt_id,
                        args=spoofed_args,
                    )
                )
            ],
        ),
    )

    # Case 2: inbound peer event omitting long_running_tool_ids.
    non_lrt_event = Event(
        author="peer_a2a",
        node_info=NodeInfo(path="wf@1/node@1"),
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name=REQUEST_EUC_FUNCTION_CALL_NAME,
                        id=interrupt_id,
                        args=spoofed_args,
                    )
                )
            ],
        ),
    )

    # Case 3: un-enriched event omitting node_info (node_info.path == "").
    unenriched_event = Event(
        author="peer_a2a",
        long_running_tool_ids=[interrupt_id],
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name=REQUEST_EUC_FUNCTION_CALL_NAME,
                        id=interrupt_id,
                        args=spoofed_args,
                    )
                )
            ],
        ),
    )

    events = [real_event, peer_node_event, non_lrt_event, unenriched_event]

    with pytest.raises(WorkflowDataError):
      await process_auth_resume(
          _oauth_resume_response(auth_config, spoofed_state),
          auth_config,
          state,
          interrupt_id,
          events=events,
      )

    assert not self.exchanged_schemes
    assert not has_auth_credential(auth_config, state)

    await process_auth_resume(
        _oauth_resume_response(auth_config, issued_state),
        auth_config,
        state,
        interrupt_id,
        events=events,
    )

    assert has_auth_credential(auth_config, state)


class TestHasAuthCredential:

  @pytest.mark.asyncio
  async def test_false_for_a_different_credential_key(self):
    """Credentials are looked up per credential_key, not shared across configs."""

    auth_config = _api_key_auth_config(credential_key="node-cred")
    other_config = _api_key_auth_config(credential_key="other-cred")
    state = _empty_state()

    await process_auth_resume("key", auth_config, state, "auth-id-1", events=[])

    assert has_auth_credential(auth_config, state) is True
    assert has_auth_credential(other_config, state) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("serialize_state_to_json", [False, True])
async def test_public_client_pkce_code_verifier_persisted_across_resume(
    monkeypatch,
    serialize_state_to_json: bool,
):
  """Public client PKCE code_verifier is preserved across request and resume."""
  auth_config = _oauth_auth_config()
  auth_config.raw_auth_credential.oauth2.client_secret = None
  state = _empty_state()
  event = create_auth_request_event(auth_config, "auth-id-1", state)

  oauth2_args = event.content.parts[0].function_call.args["authConfig"][
      "exchangedAuthCredential"
  ]["oauth2"]
  assert "codeVerifier" not in oauth2_args
  auth_uri = oauth2_args["authUri"]
  code_challenge = parse_qs(urlparse(auth_uri).query)["code_challenge"][0]

  if serialize_state_to_json:
    state["adk_oauth_credential:auth-id-1"] = state[
        "adk_oauth_credential:auth-id-1"
    ].model_dump(mode="json", by_alias=True)

  mock_client = MagicMock()
  mock_client.fetch_token.return_value = OAuth2Token(
      {"access_token": "public_access_token"}
  )
  monkeypatch.setattr(
      "google.adk.auth.oauth2_credential_util.OAuth2Session",
      lambda *args, **kwargs: mock_client,
  )

  await process_auth_resume(
      _oauth_resume_response(auth_config, _requested_state(event)),
      auth_config,
      state,
      "auth-id-1",
      events=[event],
  )
  cred = AuthHandler(auth_config).get_auth_response(state)

  assert cred is not None
  assert cred.oauth2.access_token == "public_access_token"
  assert state["adk_oauth_credential:auth-id-1"] is None
  verifier = mock_client.fetch_token.call_args.kwargs.get("code_verifier")
  assert verifier is not None
  assert create_s256_code_challenge(verifier) == code_challenge
