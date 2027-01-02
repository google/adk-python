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

"""Tests for toolset authentication functionality."""

import logging
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import Mock
from unittest.mock import patch

from fastapi.openapi.models import APIKey
from fastapi.openapi.models import APIKeyIn
from fastapi.openapi.models import HTTPBearer
from fastapi.openapi.models import OAuth2
from fastapi.openapi.models import OAuthFlowAuthorizationCode
from fastapi.openapi.models import OAuthFlows
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import HttpAuth
from google.adk.auth.auth_credential import HttpCredentials
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.auth.auth_preprocessor import TOOLSET_AUTH_CREDENTIAL_ID_PREFIX
from google.adk.auth.auth_tool import AuthConfig
from google.adk.auth.auth_tool import AuthToolArguments
from google.adk.auth.credential_service import base_credential_service
from google.adk.auth.credential_service import in_memory_credential_service
from google.adk.events.event import Event
from google.adk.flows.llm_flows.base_llm_flow import _resolve_toolset_auth
from google.adk.flows.llm_flows.base_llm_flow import TOOLSET_AUTH_CREDENTIAL_ID_PREFIX as FLOW_PREFIX
from google.adk.flows.llm_flows.functions import build_auth_request_event
from google.adk.flows.llm_flows.functions import REQUEST_EUC_FUNCTION_CALL_NAME
from google.adk.flows.llm_flows.tools import _toolset_auth
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.adk.utils import _function_call_names
from google.genai import types
import pytest

from .. import testing_utils


class MockToolset(BaseToolset):
  """A mock toolset for testing."""

  def __init__(
      self,
      auth_config: AuthConfig | None = None,
      tools: list[BaseTool] | None = None,
  ):
    super().__init__()
    self._auth_config = auth_config
    self._tools = tools or []

  def get_auth_config(self) -> AuthConfig | None:
    return self._auth_config

  async def get_tools(self, readonly_context=None) -> list[BaseTool]:
    return self._tools

  async def close(self):
    pass


def create_oauth2_auth_config() -> AuthConfig:
  """Create a sample OAuth2 auth config for testing."""
  return AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl="https://example.com/auth",
                  tokenUrl="https://example.com/token",
                  scopes={"read": "Read access"},
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id="test_client_id",
              client_secret="test_client_secret",
          ),
      ),
  )


class TestToolsetAuthPrefixConstant:
  """Test that prefix constants are consistent."""

  def test_prefix_constants_match(self):
    """Ensure auth_preprocessor and _reasoning use the same prefix."""
    assert TOOLSET_AUTH_CREDENTIAL_ID_PREFIX == FLOW_PREFIX
    assert TOOLSET_AUTH_CREDENTIAL_ID_PREFIX == "_adk_toolset_auth_"


class TestResolveToolsetAuth:
  """Tests for _resolve_toolset_auth."""

  @pytest.fixture
  def mock_invocation_context(self):
    """Create a mock invocation context."""
    ctx = Mock(spec=InvocationContext)
    ctx._state_schema = None
    ctx.invocation_id = "test-invocation-id"
    ctx.end_invocation = False
    ctx.branch = None
    ctx.session = Mock()
    ctx.session.state = {}
    ctx.session.id = "test-session-id"
    ctx.credential_service = None
    ctx.app_name = "test-app"
    ctx.user_id = "test-user"
    ctx.credential_by_key = {}
    return ctx

  @pytest.fixture
  def mock_agent(self):
    """Create a mock LLM agent."""
    agent = Mock()
    agent.name = "test-agent"
    agent.tools = []
    return agent

  @pytest.mark.asyncio
  async def test_no_tools_returns_no_events(
      self, mock_invocation_context, mock_agent
  ):
    """Test that no events are yielded when agent has no tools."""
    mock_agent.tools = []

    events = []
    async for event in _resolve_toolset_auth(
        mock_invocation_context, mock_agent
    ):
      events.append(event)

    assert len(events) == 0
    assert mock_invocation_context.end_invocation is False

  @pytest.mark.asyncio
  async def test_toolset_without_auth_config_skipped(
      self, mock_invocation_context, mock_agent
  ):
    """Test that toolsets without auth config are skipped."""
    toolset = MockToolset(auth_config=None)
    mock_agent.tools = [toolset]

    events = []
    async for event in _resolve_toolset_auth(
        mock_invocation_context, mock_agent
    ):
      events.append(event)

    assert len(events) == 0
    assert mock_invocation_context.end_invocation is False

  @pytest.mark.asyncio
  async def test_toolset_with_credential_available_populates_context(
      self, mock_invocation_context, mock_agent
  ):
    """Test that credential is stored in invocation context when available."""
    auth_config = create_oauth2_auth_config()
    toolset = MockToolset(auth_config=auth_config)
    mock_agent.tools = [toolset]

    # Mock CredentialManager to return a credential
    mock_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(access_token="test-token"),
    )

    with patch(
        "google.adk.auth.credential_manager.CredentialManager"
    ) as MockCredentialManager:
      mock_manager = AsyncMock()
      mock_manager.get_auth_credential = AsyncMock(return_value=mock_credential)
      MockCredentialManager.return_value = mock_manager

      events = []
      async for event in _resolve_toolset_auth(
          mock_invocation_context, mock_agent
      ):
        events.append(event)

    # No auth request events - credential was available
    assert len(events) == 0
    assert mock_invocation_context.end_invocation is False
    # Credential should be stored in invocation context, not auth_config
    assert (
        mock_invocation_context.credential_by_key[auth_config.credential_key]
        == mock_credential
    )
    assert auth_config.exchanged_auth_credential is None

  @pytest.mark.asyncio
  async def test_toolset_auth_uses_copy_and_does_not_mutate_shared_config(
      self, mock_invocation_context, mock_agent
  ):
    """Test that _resolve_toolset_auth uses a copy and does not mutate shared config."""
    auth_config = create_oauth2_auth_config()
    toolset = MockToolset(auth_config=auth_config)
    mock_agent.tools = [toolset]

    def create_mock_cm(cfg):
      m = AsyncMock()
      m._auth_config = cfg

      async def get_cred(ctx):
        cfg.exchanged_auth_credential = AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(auth_uri="https://example.com/consent"),
        )
        return None

      m.get_auth_credential = AsyncMock(side_effect=get_cred)
      return m

    with patch(
        "google.adk.auth.credential_manager.CredentialManager",
        side_effect=create_mock_cm,
    ):
      events = []
      async for event in _resolve_toolset_auth(
          mock_invocation_context, mock_agent
      ):
        events.append(event)

    # Should yield one auth request event
    assert len(events) == 1
    assert mock_invocation_context.end_invocation is True

    # The shared auth_config should NOT be mutated
    assert auth_config.exchanged_auth_credential is None

  @pytest.mark.asyncio
  async def test_toolset_without_credential_yields_auth_event(
      self, mock_invocation_context, mock_agent
  ):
    """Test that auth request event is yielded when credential not available."""
    auth_config = create_oauth2_auth_config()
    toolset = MockToolset(auth_config=auth_config)
    mock_agent.tools = [toolset]

    with patch(
        "google.adk.auth.credential_manager.CredentialManager"
    ) as MockCredentialManager:
      mock_manager = AsyncMock()
      mock_manager.get_auth_credential = AsyncMock(return_value=None)
      MockCredentialManager.return_value = mock_manager

      events = []
      async for event in _resolve_toolset_auth(
          mock_invocation_context, mock_agent
      ):
        events.append(event)

    # Should yield one auth request event
    assert len(events) == 1
    assert mock_invocation_context.end_invocation is True

    # Check event structure
    event = events[0]
    assert event.invocation_id == "test-invocation-id"
    assert event.author == "test-agent"
    assert event.content is not None
    assert len(event.content.parts) == 1

    # Check function call
    fc = event.content.parts[0].function_call
    assert fc.name == REQUEST_EUC_FUNCTION_CALL_NAME
    # The args use camelCase aliases from the pydantic model
    assert fc.args["functionCallId"].startswith(
        TOOLSET_AUTH_CREDENTIAL_ID_PREFIX
    )
    assert "MockToolset" in fc.args["functionCallId"]

  @pytest.mark.asyncio
  async def test_multiple_toolsets_needing_auth(
      self, mock_invocation_context, mock_agent
  ):
    """Test that multiple toolsets needing auth yield multiple function calls."""
    auth_config1 = create_oauth2_auth_config()
    auth_config2 = create_oauth2_auth_config()
    toolset1 = MockToolset(auth_config=auth_config1)
    toolset2 = MockToolset(auth_config=auth_config2)
    mock_agent.tools = [toolset1, toolset2]

    with patch(
        "google.adk.auth.credential_manager.CredentialManager"
    ) as MockCredentialManager:
      mock_manager = AsyncMock()
      mock_manager.get_auth_credential = AsyncMock(return_value=None)
      MockCredentialManager.return_value = mock_manager

      events = []
      async for event in _resolve_toolset_auth(
          mock_invocation_context, mock_agent
      ):
        events.append(event)

    # Should yield one event with multiple function calls
    # But since both toolsets have same class name, they'll have same ID
    # and only one will be in pending_auth_requests (dict overwrites)
    assert len(events) == 1
    assert mock_invocation_context.end_invocation is True

  @pytest.mark.asyncio
  async def test_resolving_credentials_requests_nothing(
      self, mock_invocation_context, mock_agent
  ):
    """Credentials can be resolved without asking the user for the rest."""
    signed_in_config = create_oauth2_auth_config()
    signed_in_config.credential_key = "signed_in"
    signed_out_config = create_oauth2_auth_config()
    signed_out_config.credential_key = "signed_out"

    class SignedOutToolset(MockToolset):
      pass

    mock_agent.tools = [
        MockToolset(auth_config=signed_in_config),
        SignedOutToolset(auth_config=signed_out_config),
    ]
    credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(access_token="test-token"),
    )

    def create_mock_cm(cfg):
      manager = AsyncMock()
      manager.get_auth_credential = AsyncMock(
          return_value=credential if cfg.credential_key == "signed_in" else None
      )
      return manager

    with patch(
        "google.adk.auth.credential_manager.CredentialManager",
        side_effect=create_mock_cm,
    ):
      pending = await _toolset_auth.resolve_toolset_credentials(
          mock_invocation_context, mock_agent
      )

    assert mock_invocation_context.credential_by_key == {
        "signed_in": credential
    }
    assert list(pending) == [
        f"{TOOLSET_AUTH_CREDENTIAL_ID_PREFIX}SignedOutToolset"
    ]
    assert mock_invocation_context.end_invocation is False


class _BearerTokenToolset(BaseToolset):
  """A toolset that lists its tools only to a caller holding its token."""

  def __init__(self, tools: list[BaseTool]):
    super().__init__()
    self._auth_config = AuthConfig(
        auth_scheme=HTTPBearer(), credential_key="reports_api"
    )
    self._tools = tools

  def get_auth_config(self) -> AuthConfig:
    return self._auth_config

  async def get_tools(
      self, readonly_context: ReadonlyContext | None = None
  ) -> list[BaseTool]:
    if readonly_context is None or not readonly_context.get_credential(
        "reports_api"
    ):
      raise PermissionError("HTTP 401: the reports API requires a bearer token")
    return self._tools


_BEARER_CREDENTIAL = AuthCredential(
    auth_type=AuthCredentialTypes.HTTP,
    http=HttpAuth(
        scheme="bearer", credentials=HttpCredentials(token="reports-token")
    ),
)


_CONFIRM_NAME = _function_call_names.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME


class TestToolsetCredentialOnResume:
  """A call resumed after a pause lists its toolset with the credential."""

  async def _run(
      self, runner: Runner, session: Session, part: types.Part
  ) -> list[Event]:
    return [
        event
        async for event in runner.run_async(
            user_id=session.user_id,
            session_id=session.id,
            new_message=types.Content(role="user", parts=[part]),
        )
    ]

  def _function_call(
      self, events: list[Event], name: str
  ) -> types.FunctionCall:
    for event in events:
      for function_call in event.get_function_calls():
        if function_call.name == name:
          return function_call
    raise AssertionError(f"No call to {name} in the events.")

  def _auth_answer(
      self, events: list[Event], credential: AuthCredential
  ) -> types.Part:
    auth_call = self._function_call(events, REQUEST_EUC_FUNCTION_CALL_NAME)
    auth_config = AuthConfig.model_validate(auth_call.args["authConfig"])
    auth_config.exchanged_auth_credential = credential
    return types.Part(
        function_response=types.FunctionResponse(
            id=auth_call.id,
            name=REQUEST_EUC_FUNCTION_CALL_NAME,
            response=auth_config.model_dump(exclude_none=True, by_alias=True),
        )
    )

  def _make_runner(
      self,
      session_service: InMemorySessionService,
      credential_service: base_credential_service.BaseCredentialService,
      toolsets: list[BaseToolset],
      *responses: types.Part | str,
  ) -> Runner:
    # A fresh agent and toolset per runner, the way a new process serving
    # the same sessions and credentials would build them.
    agent = LlmAgent(
        name="reports_agent",
        model=testing_utils.MockModel.create(responses=list(responses)),
        tools=toolsets,
    )
    return Runner(
        app_name="reports_app",
        agent=agent,
        session_service=session_service,
        credential_service=credential_service,
    )

  @pytest.mark.asyncio
  async def test_auth_answer_served_by_another_process_resumes_the_call(self):
    """The resumed call is found and run, not reported as an unknown tool.

    Setup: `export_report` asks for its own API key on every call, and its
      toolset lists it only with a bearer token.
    Act:
      - Run 1 (first runner): the user asks for the export; the run pauses
        on the toolset's bearer token request.
      - Run 2 (first runner): the user answers with the token; the toolset
        lists `export_report`, which pauses on its API key request.
      - Run 3 (second runner, fresh agent and toolset): the user answers
        with the API key.
    Assert: run 3 runs the call paused in run 2 once and returns its result.
    """
    export_auth = AuthConfig(
        auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Export-Key"}),
        credential_key="export_bucket",
    )
    exported = []

    def export_report(tool_context: ToolContext) -> dict[str, str]:
      if not tool_context.get_auth_response(export_auth):
        tool_context.request_credential(export_auth)
        return {"status": "pending_auth"}
      exported.append(tool_context.function_call_id)
      return {"result": "exported"}

    tool = FunctionTool(func=export_report)
    session_service = InMemorySessionService()
    credential_service = (
        in_memory_credential_service.InMemoryCredentialService()
    )
    session = await session_service.create_session(
        app_name="reports_app", user_id="user"
    )
    paused_runner = self._make_runner(
        session_service,
        credential_service,
        [_BearerTokenToolset([tool])],
        types.Part(
            function_call=types.FunctionCall(name="export_report", args={})
        ),
    )
    events = await self._run(
        paused_runner, session, types.Part(text="export the report")
    )
    events = await self._run(
        paused_runner, session, self._auth_answer(events, _BEARER_CREDENTIAL)
    )
    export_call = self._function_call(events, "export_report")

    resuming_runner = self._make_runner(
        session_service,
        credential_service,
        [_BearerTokenToolset([tool])],
        "report exported",
    )
    events = await self._run(
        resuming_runner,
        session,
        self._auth_answer(
            events,
            AuthCredential(
                auth_type=AuthCredentialTypes.API_KEY, api_key="export-key"
            ),
        ),
    )

    assert exported == [export_call.id]
    export_responses = []
    for event in events:
      for function_response in event.get_function_responses():
        if function_response.name == "export_report":
          export_responses.append(function_response.response)
    assert export_responses == [{"result": "exported"}]

  @pytest.mark.asyncio
  async def test_approval_served_by_another_process_resumes_the_call(self):
    """An approved call runs instead of failing to list its toolset.

    Setup: `send_email` requires confirmation, and its toolset lists it only
      with a bearer token.
    Act:
      - Run 1 (first runner): the user asks for an email; the run pauses on
        the toolset's bearer token request.
      - Run 2 (first runner): the user answers with the token; the run pauses
        on the confirmation request for `send_email`.
      - Run 3 (second runner, fresh agent and toolset): the user approves.
    Assert: run 3 sends the email once and the agent replies.
    """
    sent = []

    def send_email(to: str) -> dict[str, str]:
      sent.append(to)
      return {"result": f"sent to {to}"}

    tool = FunctionTool(func=send_email, require_confirmation=True)
    session_service = InMemorySessionService()
    credential_service = (
        in_memory_credential_service.InMemoryCredentialService()
    )
    session = await session_service.create_session(
        app_name="reports_app", user_id="user"
    )
    paused_runner = self._make_runner(
        session_service,
        credential_service,
        [_BearerTokenToolset([tool])],
        types.Part(
            function_call=types.FunctionCall(
                name="send_email", args={"to": "bob"}
            )
        ),
    )
    events = await self._run(paused_runner, session, types.Part(text="email"))
    events = await self._run(
        paused_runner, session, self._auth_answer(events, _BEARER_CREDENTIAL)
    )
    confirmation_call = self._function_call(events, _CONFIRM_NAME)

    resuming_runner = self._make_runner(
        session_service,
        credential_service,
        [_BearerTokenToolset([tool])],
        "email sent",
    )
    events = await self._run(
        resuming_runner,
        session,
        types.Part(
            function_response=types.FunctionResponse(
                id=confirmation_call.id,
                name=_CONFIRM_NAME,
                response={"confirmed": True},
            )
        ),
    )

    assert sent == ["bob"]
    assert testing_utils.simplify_events(events)[-1] == (
        "reports_agent",
        "email sent",
    )

  @pytest.mark.asyncio
  async def test_approval_without_toolset_credential_names_the_toolset(self):
    """An approval whose toolset has no credential fails naming the toolset.

    Setup: `send_email` requires confirmation.
    Act:
      - Run 1 (first runner, toolset needs no credential): the run pauses on
        the confirmation request for `send_email`.
      - Run 2 (second runner, toolset has no credential and lists nothing):
        the user approves.
    Assert: run 2 fails naming the toolset that has no credential.
    """

    def send_email(to: str) -> dict[str, str]:
      return {"result": f"sent to {to}"}

    tool = FunctionTool(func=send_email, require_confirmation=True)
    session_service = InMemorySessionService()
    credential_service = (
        in_memory_credential_service.InMemoryCredentialService()
    )
    session = await session_service.create_session(
        app_name="reports_app", user_id="user"
    )
    paused_runner = self._make_runner(
        session_service,
        credential_service,
        [MockToolset(tools=[tool])],
        types.Part(
            function_call=types.FunctionCall(
                name="send_email", args={"to": "bob"}
            )
        ),
    )
    events = await self._run(paused_runner, session, types.Part(text="email"))
    confirmation_call = self._function_call(events, _CONFIRM_NAME)

    signed_out_runner = self._make_runner(
        session_service,
        credential_service,
        [
            MockToolset(
                auth_config=AuthConfig(
                    auth_scheme=HTTPBearer(), credential_key="reports_api"
                )
            )
        ],
    )
    with pytest.raises(
        ValueError, match="whose tools may be missing: MockToolset"
    ):
      await self._run(
          signed_out_runner,
          session,
          types.Part(
              function_response=types.FunctionResponse(
                  id=confirmation_call.id,
                  name=_CONFIRM_NAME,
                  response={"confirmed": True},
              )
          ),
      )

  @pytest.mark.asyncio
  async def test_auth_answer_without_toolset_credential_names_the_toolset(
      self, caplog
  ):
    """An auth answer whose toolset has no credential logs the toolset.

    Setup: `export_report` asks for its own API key on every call.
    Act:
      - Run 1 (first runner, toolset needs no credential): the run pauses on
        the API key request of `export_report`.
      - Run 2 (second runner, toolset has no credential and lists nothing):
        the user answers with the API key.
    Assert: run 2 does not run the call and warns naming the toolset.
    """
    export_auth = AuthConfig(
        auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Export-Key"}),
        credential_key="export_bucket",
    )
    exported = []

    def export_report(tool_context: ToolContext) -> dict[str, str]:
      if not tool_context.get_auth_response(export_auth):
        tool_context.request_credential(export_auth)
        return {"status": "pending_auth"}
      exported.append(tool_context.function_call_id)
      return {"result": "exported"}

    session_service = InMemorySessionService()
    credential_service = (
        in_memory_credential_service.InMemoryCredentialService()
    )
    session = await session_service.create_session(
        app_name="reports_app", user_id="user"
    )
    paused_runner = self._make_runner(
        session_service,
        credential_service,
        [MockToolset(tools=[FunctionTool(func=export_report)])],
        types.Part(
            function_call=types.FunctionCall(name="export_report", args={})
        ),
    )
    events = await self._run(
        paused_runner, session, types.Part(text="export the report")
    )

    signed_out_runner = self._make_runner(
        session_service,
        credential_service,
        [
            MockToolset(
                auth_config=AuthConfig(
                    auth_scheme=HTTPBearer(), credential_key="reports_api"
                )
            )
        ],
    )
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      await self._run(
          signed_out_runner,
          session,
          self._auth_answer(
              events,
              AuthCredential(
                  auth_type=AuthCredentialTypes.API_KEY, api_key="export-key"
              ),
          ),
      )

    assert not exported
    assert "whose tools may be missing: MockToolset" in caplog.text

  @pytest.mark.asyncio
  async def test_auth_answer_with_listed_tool_does_not_warn(self, caplog):
    """A resumed call whose tool is listed logs no missing-credential warning.

    Setup: `export_report` asks for its own API key on every call.
    Act:
      - Run 1 (first runner, toolset needs no credential): the run pauses on
        the API key request of `export_report`.
      - Run 2 (second runner, same toolset plus another toolset with no
        credential): the user answers with the API key.
    Assert: run 2 runs the call and logs no missing-credential warning.
    """
    export_auth = AuthConfig(
        auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Export-Key"}),
        credential_key="export_bucket",
    )
    exported = []

    def export_report(tool_context: ToolContext) -> dict[str, str]:
      if not tool_context.get_auth_response(export_auth):
        tool_context.request_credential(export_auth)
        return {"status": "pending_auth"}
      exported.append(tool_context.function_call_id)
      return {"result": "exported"}

    tool = FunctionTool(func=export_report)
    session_service = InMemorySessionService()
    credential_service = (
        in_memory_credential_service.InMemoryCredentialService()
    )
    session = await session_service.create_session(
        app_name="reports_app", user_id="user"
    )
    paused_runner = self._make_runner(
        session_service,
        credential_service,
        [MockToolset(tools=[tool])],
        types.Part(
            function_call=types.FunctionCall(name="export_report", args={})
        ),
    )
    events = await self._run(
        paused_runner, session, types.Part(text="export the report")
    )
    export_call = self._function_call(events, "export_report")

    resuming_runner = self._make_runner(
        session_service,
        credential_service,
        [
            MockToolset(tools=[tool]),
            MockToolset(
                auth_config=AuthConfig(
                    auth_scheme=HTTPBearer(), credential_key="reports_api"
                )
            ),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      await self._run(
          resuming_runner,
          session,
          self._auth_answer(
              events,
              AuthCredential(
                  auth_type=AuthCredentialTypes.API_KEY, api_key="export-key"
              ),
          ),
      )

    assert exported == [export_call.id]
    assert "whose tools may be missing" not in caplog.text


class TestAuthPreprocessorToolsetAuthSkip:
  """Tests for auth preprocessor skipping toolset auth."""

  def test_toolset_auth_prefix_skipped(self):
    """Test that function calls with toolset auth prefix are skipped."""
    from google.adk.auth.auth_preprocessor import TOOLSET_AUTH_CREDENTIAL_ID_PREFIX

    # Verify the prefix is correct
    assert TOOLSET_AUTH_CREDENTIAL_ID_PREFIX == "_adk_toolset_auth_"

    # Test that a function_call_id starting with this prefix would be skipped
    toolset_function_call_id = f"{TOOLSET_AUTH_CREDENTIAL_ID_PREFIX}McpToolset"
    assert toolset_function_call_id.startswith(
        TOOLSET_AUTH_CREDENTIAL_ID_PREFIX
    )

    # Regular tool auth function_call_id should NOT start with prefix
    regular_function_call_id = "call_123"
    assert not regular_function_call_id.startswith(
        TOOLSET_AUTH_CREDENTIAL_ID_PREFIX
    )


class TestCallbackContextGetAuthResponse:
  """Tests for CallbackContext.get_auth_response method."""

  @pytest.fixture
  def mock_invocation_context(self):
    """Create a mock invocation context."""
    ctx = Mock(spec=InvocationContext)
    ctx._state_schema = None
    ctx.session = Mock()
    ctx.session.state = {}
    return ctx

  def test_get_auth_response_returns_none_when_no_response(
      self, mock_invocation_context
  ):
    """Test that get_auth_response returns None when no auth response in state."""
    callback_context = CallbackContext(mock_invocation_context)
    auth_config = create_oauth2_auth_config()

    result = callback_context.get_auth_response(auth_config)

    # Should return None when no auth response is stored
    assert result is None

  def test_get_auth_response_delegates_to_auth_handler(
      self, mock_invocation_context
  ):
    """Test that get_auth_response delegates to AuthHandler."""
    callback_context = CallbackContext(mock_invocation_context)
    auth_config = create_oauth2_auth_config()

    # AuthHandler is imported inside the method, so we patch the module
    with patch("google.adk.auth.auth_handler.AuthHandler") as MockAuthHandler:
      mock_handler = Mock()
      mock_handler._get_auth_response_sync = Mock(return_value=None)
      MockAuthHandler.return_value = mock_handler

      callback_context.get_auth_response(auth_config)

      MockAuthHandler.assert_called_once_with(auth_config)
      session = mock_invocation_context.session
      mock_handler._get_auth_response_sync.assert_called_once_with(
          callback_context.state,
          lock_scope=(session.app_name, session.user_id, session.id),
      )


class TestBuildAuthRequestEvent:
  """Tests for build_auth_request_event helper function."""

  @pytest.fixture
  def mock_invocation_context(self):
    """Create a mock invocation context."""
    ctx = Mock(spec=InvocationContext)
    ctx._state_schema = None
    ctx.invocation_id = "test-invocation-id"
    ctx.branch = None
    ctx.agent = Mock()
    ctx.agent.name = "test-agent"
    return ctx

  def test_builds_event_with_auth_requests(self, mock_invocation_context):
    """Test that build_auth_request_event creates correct event."""
    auth_requests = {
        "call_123": create_oauth2_auth_config(),
    }

    event = build_auth_request_event(mock_invocation_context, auth_requests)

    assert event.invocation_id == "test-invocation-id"
    assert event.author == "test-agent"
    assert event.content is not None
    assert len(event.content.parts) == 1

    fc = event.content.parts[0].function_call
    assert fc.name == REQUEST_EUC_FUNCTION_CALL_NAME
    assert fc.args["functionCallId"] == "call_123"

  def test_multiple_auth_requests_create_multiple_parts(
      self, mock_invocation_context
  ):
    """Test that multiple auth requests create multiple function call parts."""
    config1 = create_oauth2_auth_config()
    config2 = create_oauth2_auth_config()
    config2.credential_key = "different_key"
    auth_requests = {
        "call_1": config1,
        "call_2": config2,
    }

    event = build_auth_request_event(mock_invocation_context, auth_requests)

    assert len(event.content.parts) == 2
    function_call_ids = {
        p.function_call.args["functionCallId"] for p in event.content.parts
    }
    assert function_call_ids == {"call_1", "call_2"}

  def test_duplicate_auth_requests_are_deduplicated(
      self, mock_invocation_context
  ):
    """Test that auth requests with the same credential key are deduplicated."""
    config1 = create_oauth2_auth_config()
    config2 = create_oauth2_auth_config()
    # Ensure they have the same credential key
    assert config1.credential_key == config2.credential_key

    auth_requests = {
        "call_1": config1,
        "call_2": config2,
    }

    event = build_auth_request_event(mock_invocation_context, auth_requests)

    assert len(event.content.parts) == 1
    fc = event.content.parts[0].function_call
    assert fc.name == REQUEST_EUC_FUNCTION_CALL_NAME
    assert fc.args["functionCallId"] == "call_1"

  def test_always_adds_long_running_tool_ids(self, mock_invocation_context):
    """Test that long_running_tool_ids is always set."""
    auth_requests = {"call_123": create_oauth2_auth_config()}

    event = build_auth_request_event(mock_invocation_context, auth_requests)

    assert event.long_running_tool_ids is not None
    assert len(event.long_running_tool_ids) == 1

  def test_custom_author_overrides_default(self, mock_invocation_context):
    """Test that custom author overrides default agent name."""
    auth_requests = {"call_123": create_oauth2_auth_config()}

    event = build_auth_request_event(
        mock_invocation_context, auth_requests, author="custom-author"
    )

    assert event.author == "custom-author"

  def test_role_is_set_in_content(self, mock_invocation_context):
    """Test that role is set in content."""
    auth_requests = {"call_123": create_oauth2_auth_config()}

    event = build_auth_request_event(
        mock_invocation_context, auth_requests, role="model"
    )

    assert event.content.role == "model"
