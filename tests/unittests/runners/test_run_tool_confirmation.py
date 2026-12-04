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

"""Tests for HITL flows with different agent structures."""

import asyncio
import copy
from unittest import mock

from fastapi.openapi.models import APIKey
from fastapi.openapi.models import APIKeyIn
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.base_agent import BaseAgentState
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.agents.sequential_agent import SequentialAgentState
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_tool import AuthConfig
from google.adk.errors._session_persistence_error import SessionPersistenceError
from google.adk.errors._stale_session_error import StaleSessionError
from google.adk.events._internal_metadata import CONFIRMATION_CLAIM_KEY
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.ui_widget import UiWidget
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models import BaseLlm
from google.adk.models import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.adk.sessions._buffered_session_service import BufferedSessionService
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.adk.utils.context_utils import Aclosing
from google.genai.types import Content
from google.genai.types import FunctionCall
from google.genai.types import FunctionResponse
from google.genai.types import GenerateContentResponse
from google.genai.types import Part
import pytest

from .. import testing_utils

HINT_TEXT = (
    "Please approve or reject the tool call _test_function() by"
    " responding with a FunctionResponse with an"
    " expected ToolConfirmation payload."
)

TOOL_CALL_ERROR_RESPONSE = {
    "error": "This tool call requires confirmation, please approve or reject."
}


def _create_llm_response_from_tools(
    tools: list[FunctionTool],
) -> GenerateContentResponse:
  """Creates a mock LLM response containing a function call."""
  parts = [
      Part(function_call=FunctionCall(name=tool.name, args={}))
      for tool in tools
  ]
  return testing_utils.LlmResponse(
      content=testing_utils.ModelContent(parts=parts)
  )


def _create_llm_response_from_text(text: str) -> GenerateContentResponse:
  """Creates a mock LLM response containing text."""
  return testing_utils.LlmResponse(
      content=testing_utils.ModelContent(parts=[Part(text=text)])
  )


def _test_function(
    tool_context: ToolContext,
) -> dict[str, str]:
  return {"result": f"confirmed={tool_context.tool_confirmation.confirmed}"}


def _test_request_confirmation_function_with_custom_schema(
    tool_context: ToolContext,
) -> dict[str, str]:
  """A test tool function that requests confirmation, but with a custom payload schema."""
  if not tool_context.tool_confirmation:
    tool_context.request_confirmation(
        hint="test hint for request_confirmation with custom payload schema",
        payload={
            "test_custom_payload": {
                "int_field": 0,
                "str_field": "",
                "bool_field": False,
            }
        },
    )
    return TOOL_CALL_ERROR_RESPONSE
  return {
      "result": f"confirmed={tool_context.tool_confirmation.confirmed}",
      "custom_payload": tool_context.tool_confirmation.payload,
  }


class _ScriptedLlm(BaseLlm):
  """Issues scripted calls until the awaited response arrives.

  Answers "done" once a function response is present: the response
  named wait_for, or any function response when wait_for is None.
  Otherwise issues the scripted calls in one response.
  """

  model: str = "scripted"
  calls: list[FunctionCall] = []
  wait_for: str | None = None

  async def generate_content_async(self, llm_request, stream=False):
    answered = any(
        part.function_response
        and (
            self.wait_for is None
            or part.function_response.name == self.wait_for
        )
        for content in llm_request.contents
        for part in content.parts or []
    )
    if answered:
      yield LlmResponse(
          content=Content(role="model", parts=[Part(text="done")])
      )
      return
    yield LlmResponse(
        content=Content(
            role="model",
            parts=[
                Part(function_call=call.model_copy(deep=True))
                for call in self.calls
            ],
        )
    )


def _make_runner(
    tools: list[FunctionTool],
    model: BaseLlm,
    db_url: str | None = None,
    session_service: BaseSessionService | None = None,
) -> Runner:
  """Builds a Runner for a single agent with the given tools and model.

  The session service comes from db_url unless session_service is given.
  """
  service = session_service
  if service is None:
    service = DatabaseSessionService(db_url=db_url)
  agent = LlmAgent(name="agent", model=model, tools=tools)
  return Runner(app_name="app", agent=agent, session_service=service)


async def _send(
    runner: Runner,
    session_id: str,
    part: Part,
    run_config: RunConfig | None = None,
) -> list:
  """Sends one user part and collects the run's events."""
  message = Content(role="user", parts=[part])
  return [
      event
      async for event in runner.run_async(
          user_id="u",
          session_id=session_id,
          new_message=message,
          run_config=run_config,
      )
  ]


async def _send_collect(
    runner: Runner,
    session_id: str,
    message: Content,
) -> tuple[list, BaseException | None]:
  """Sends one user message, collecting events and any raised error."""
  events = []
  error = None
  try:
    async for event in runner.run_async(
        user_id="u", session_id=session_id, new_message=message
    ):
      events.append(event)
  except BaseException as e:  # noqa: BLE001 - the test asserts on it
    error = e
  return events, error


def _confirmation_fc_id(events: list[Event]) -> str:
  """Returns the id of the single confirmation function call."""
  return next(
      call.id
      for event in events
      for call in event.get_function_calls()
      if call.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
  )


def _confirmation_part(confirmation_fc_id: str) -> Part:
  """Builds the approval part for one confirmation function call."""
  return Part(
      function_response=FunctionResponse(
          id=confirmation_fc_id,
          name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
          response={"confirmed": True},
      )
  )


class BaseHITLTest:
  """Base class for HITL tests with common fixtures."""

  @pytest.fixture
  def runner(self, agent: BaseAgent) -> testing_utils.InMemoryRunner:
    """Provides an in-memory runner for the agent."""
    return testing_utils.InMemoryRunner(root_agent=agent)


class TestHITLConfirmationFlowWithSingleAgent(BaseHITLTest):
  """Tests the HITL confirmation flow with a single LlmAgent."""

  @pytest.fixture
  def tools(self) -> list[FunctionTool]:
    """Provides the tools for the agent."""
    return [FunctionTool(func=_test_function, require_confirmation=True)]

  @pytest.fixture
  def llm_responses(
      self, tools: list[FunctionTool]
  ) -> list[GenerateContentResponse]:
    """Provides mock LLM responses for the tests."""
    return [
        _create_llm_response_from_tools(tools),
        _create_llm_response_from_text("test llm response after tool call"),
    ]

  @pytest.fixture
  def mock_model(
      self, llm_responses: list[GenerateContentResponse]
  ) -> testing_utils.MockModel:
    """Provides a mock model with predefined responses."""
    return testing_utils.MockModel(responses=llm_responses)

  @pytest.fixture
  def agent(
      self, mock_model: testing_utils.MockModel, tools: list[FunctionTool]
  ) -> LlmAgent:
    """Provides a single LlmAgent for the test."""
    return LlmAgent(name="root_agent", model=mock_model, tools=tools)

  @pytest.mark.asyncio
  @pytest.mark.parametrize("tool_call_confirmed", [True, False])
  async def test_confirmation_flow(
      self,
      runner: testing_utils.InMemoryRunner,
      agent: LlmAgent,
      tool_call_confirmed: bool,
  ):
    """Tests HITL flow where all tool calls are confirmed."""
    user_query = testing_utils.UserContent("test user query")
    events = await runner.run_async(user_query)
    tools = agent.tools

    expected_parts = [
        (
            agent.name,
            Part(function_call=FunctionCall(name=tools[0].name, args={})),
        ),
        (
            agent.name,
            Part(
                function_call=FunctionCall(
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    args={
                        "originalFunctionCall": {
                            "name": tools[0].name,
                            "id": mock.ANY,
                            "args": {},
                        },
                        "toolConfirmation": {
                            "hint": HINT_TEXT,
                            "confirmed": False,
                        },
                    },
                )
            ),
        ),
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=tools[0].name, response=TOOL_CALL_ERROR_RESPONSE
                )
            ),
        ),
    ]

    simplified = testing_utils.simplify_events(copy.deepcopy(events))
    for i, (agent_name, part) in enumerate(expected_parts):
      assert simplified[i][0] == agent_name
      assert simplified[i][1] == part

    ask_for_confirmation_function_call_id = (
        events[1].content.parts[0].function_call.id
    )
    invocation_id = events[1].invocation_id
    user_confirmation = testing_utils.UserContent(
        Part(
            function_response=FunctionResponse(
                id=ask_for_confirmation_function_call_id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={"confirmed": tool_call_confirmed},
            )
        )
    )
    events = await runner.run_async(user_confirmation)

    expected_parts_final = [
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=tools[0].name,
                    response={"result": f"confirmed={tool_call_confirmed}"}
                    if tool_call_confirmed
                    else {"error": "This tool call is rejected."},
                )
            ),
        ),
        (agent.name, "test llm response after tool call"),
    ]
    for event in events:
      assert event.invocation_id == invocation_id
    assert (
        testing_utils.simplify_events(copy.deepcopy(events))
        == expected_parts_final
    )


class TestHITLConfirmationFlowWithCustomPayloadSchema(BaseHITLTest):
  """Tests the HITL confirmation flow with a single agent, for custom confirmation payload schema."""

  @pytest.fixture
  def tools(self) -> list[FunctionTool]:
    """Provides the tools for the agent."""
    return [
        FunctionTool(
            func=_test_request_confirmation_function_with_custom_schema
        )
    ]

  @pytest.fixture
  def llm_responses(
      self, tools: list[FunctionTool]
  ) -> list[GenerateContentResponse]:
    """Provides mock LLM responses for the tests."""
    return [
        _create_llm_response_from_tools(tools),
        _create_llm_response_from_text("test llm response after tool call"),
        _create_llm_response_from_text(
            "test llm response after final tool call"
        ),
    ]

  @pytest.fixture
  def mock_model(
      self, llm_responses: list[GenerateContentResponse]
  ) -> testing_utils.MockModel:
    """Provides a mock model with predefined responses."""
    return testing_utils.MockModel(responses=llm_responses)

  @pytest.fixture
  def agent(
      self, mock_model: testing_utils.MockModel, tools: list[FunctionTool]
  ) -> LlmAgent:
    """Provides a single LlmAgent for the test."""
    return LlmAgent(name="root_agent", model=mock_model, tools=tools)

  @pytest.mark.asyncio
  @pytest.mark.parametrize("tool_call_confirmed", [True, False])
  async def test_confirmation_flow(
      self,
      runner: testing_utils.InMemoryRunner,
      agent: LlmAgent,
      tool_call_confirmed: bool,
  ):
    """Tests HITL flow with custom payload schema."""
    tools = agent.tools
    user_query = testing_utils.UserContent("test user query")
    events = await runner.run_async(user_query)

    expected_parts = [
        (
            agent.name,
            Part(function_call=FunctionCall(name=tools[0].name, args={})),
        ),
        (
            agent.name,
            Part(
                function_call=FunctionCall(
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    args={
                        "originalFunctionCall": {
                            "name": tools[0].name,
                            "id": mock.ANY,
                            "args": {},
                        },
                        "toolConfirmation": {
                            "hint": (
                                "test hint for request_confirmation with"
                                " custom payload schema"
                            ),
                            "confirmed": False,
                            "payload": {
                                "test_custom_payload": {
                                    "int_field": 0,
                                    "str_field": "",
                                    "bool_field": False,
                                }
                            },
                        },
                    },
                )
            ),
        ),
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=tools[0].name, response=TOOL_CALL_ERROR_RESPONSE
                )
            ),
        ),
        (agent.name, "test llm response after tool call"),
    ]

    simplified = testing_utils.simplify_events(copy.deepcopy(events))
    for i, (agent_name, part) in enumerate(expected_parts):
      assert simplified[i][0] == agent_name
      assert simplified[i][1] == part

    ask_for_confirmation_function_call_id = (
        events[1].content.parts[0].function_call.id
    )
    invocation_id = events[1].invocation_id
    custom_payload = {
        "test_custom_payload": {
            "int_field": 123,
            "str_field": "test_str",
            "bool_field": True,
        }
    }
    user_confirmation = testing_utils.UserContent(
        Part(
            function_response=FunctionResponse(
                id=ask_for_confirmation_function_call_id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={
                    "confirmed": tool_call_confirmed,
                    "payload": custom_payload,
                },
            )
        )
    )
    events = await runner.run_async(user_confirmation)

    expected_response = {
        "result": f"confirmed={tool_call_confirmed}",
        "custom_payload": custom_payload,
    }
    expected_parts_final = [
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=tools[0].name,
                    response=expected_response,
                )
            ),
        ),
        (agent.name, "test llm response after final tool call"),
    ]
    for event in events:
      assert event.invocation_id == invocation_id
    assert (
        testing_utils.simplify_events(copy.deepcopy(events))
        == expected_parts_final
    )


class TestHITLConfirmationFlowWithResumableApp:
  """Tests the HITL confirmation flow with a resumable app."""

  @pytest.fixture
  def tools(self) -> list[FunctionTool]:
    """Provides the tools for the agent."""
    return [FunctionTool(func=_test_function, require_confirmation=True)]

  @pytest.fixture
  def llm_responses(
      self, tools: list[FunctionTool]
  ) -> list[GenerateContentResponse]:
    """Provides mock LLM responses for the tests."""
    return [
        _create_llm_response_from_tools(tools),
        _create_llm_response_from_text("test llm response after tool call"),
    ]

  @pytest.fixture
  def mock_model(
      self, llm_responses: list[GenerateContentResponse]
  ) -> testing_utils.MockModel:
    """Provides a mock model with predefined responses."""
    return testing_utils.MockModel(responses=llm_responses)

  @pytest.fixture
  def agent(
      self, mock_model: testing_utils.MockModel, tools: list[FunctionTool]
  ) -> LlmAgent:
    """Provides a single LlmAgent for the test."""
    return LlmAgent(name="root_agent", model=mock_model, tools=tools)

  @pytest.fixture
  def runner(self, agent: LlmAgent) -> testing_utils.InMemoryRunner:
    """Provides an in-memory runner for the agent."""
    # Mark the app as resumable. So that the invocation will be paused when
    # tool confirmation is requested.
    app = App(
        name="test_app",
        resumability_config=ResumabilityConfig(is_resumable=True),
        root_agent=agent,
    )
    return testing_utils.InMemoryRunner(app=app)

  @pytest.mark.asyncio
  async def test_pause_and_resume_on_request_confirmation(
      self,
      runner: testing_utils.InMemoryRunner,
      agent: LlmAgent,
  ):
    """Tests HITL flow where all tool calls are confirmed."""
    events = runner.run("test user query")

    # Verify that the invocation is paused when tool confirmation is requested.
    # The tool call returns error response, and summarization was skipped.
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(events)
    ) == [
        (
            agent.name,
            Part(function_call=FunctionCall(name=agent.tools[0].name, args={})),
        ),
        (
            agent.name,
            Part(
                function_call=FunctionCall(
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    args={
                        "originalFunctionCall": {
                            "name": agent.tools[0].name,
                            "id": mock.ANY,
                            "args": {},
                        },
                        "toolConfirmation": {
                            "hint": HINT_TEXT,
                            "confirmed": False,
                        },
                    },
                )
            ),
        ),
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=agent.tools[0].name, response=TOOL_CALL_ERROR_RESPONSE
                )
            ),
        ),
    ]
    ask_for_confirmation_function_call_id = (
        events[1].content.parts[0].function_call.id
    )
    invocation_id = events[1].invocation_id
    user_confirmation = testing_utils.UserContent(
        Part(
            function_response=FunctionResponse(
                id=ask_for_confirmation_function_call_id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={"confirmed": True},
            )
        )
    )
    events = await runner.run_async(
        user_confirmation, invocation_id=invocation_id
    )
    expected_parts_final = [
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=agent.tools[0].name,
                    response={"result": "confirmed=True"},
                )
            ),
        ),
        (agent.name, "test llm response after tool call"),
        (agent.name, testing_utils.END_OF_AGENT),
    ]
    for event in events:
      assert event.invocation_id == invocation_id
    assert (
        testing_utils.simplify_resumable_app_events(copy.deepcopy(events))
        == expected_parts_final
    )

  @pytest.mark.asyncio
  async def test_pause_and_resume_on_request_confirmation_without_invocation_id(
      self,
      runner: testing_utils.InMemoryRunner,
      agent: LlmAgent,
  ):
    """Tests HITL flow where all tool calls are confirmed."""
    events = runner.run("test user query")

    # Verify that the invocation is paused when tool confirmation is requested.
    # The tool call returns error response, and summarization was skipped.
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(events)
    ) == [
        (
            agent.name,
            Part(function_call=FunctionCall(name=agent.tools[0].name, args={})),
        ),
        (
            agent.name,
            Part(
                function_call=FunctionCall(
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    args={
                        "originalFunctionCall": {
                            "name": agent.tools[0].name,
                            "id": mock.ANY,
                            "args": {},
                        },
                        "toolConfirmation": {
                            "hint": HINT_TEXT,
                            "confirmed": False,
                        },
                    },
                )
            ),
        ),
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=agent.tools[0].name, response=TOOL_CALL_ERROR_RESPONSE
                )
            ),
        ),
    ]
    ask_for_confirmation_function_call_id = (
        events[1].content.parts[0].function_call.id
    )
    invocation_id = events[1].invocation_id
    user_confirmation = testing_utils.UserContent(
        Part(
            function_response=FunctionResponse(
                id=ask_for_confirmation_function_call_id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={"confirmed": True},
            )
        )
    )
    events = await runner.run_async(user_confirmation)
    expected_parts_final = [
        (
            agent.name,
            Part(
                function_response=FunctionResponse(
                    name=agent.tools[0].name,
                    response={"result": "confirmed=True"},
                )
            ),
        ),
        (agent.name, "test llm response after tool call"),
        (agent.name, testing_utils.END_OF_AGENT),
    ]
    for event in events:
      assert event.invocation_id == invocation_id
    assert (
        testing_utils.simplify_resumable_app_events(copy.deepcopy(events))
        == expected_parts_final
    )


class TestHITLConfirmationFlowWithSequentialAgentAndResumableApp:
  """Tests the HITL confirmation flow with a resumable sequential agent app."""

  @pytest.fixture
  def tools(self) -> list[FunctionTool]:
    """Provides the tools for the agent."""
    return [FunctionTool(func=_test_function, require_confirmation=True)]

  @pytest.fixture
  def llm_responses(
      self, tools: list[FunctionTool]
  ) -> list[GenerateContentResponse]:
    """Provides mock LLM responses for the tests."""
    return [
        _create_llm_response_from_tools(tools),
        _create_llm_response_from_text("test llm response after tool call"),
        _create_llm_response_from_text("test llm response from second agent"),
    ]

  @pytest.fixture
  def mock_model(
      self, llm_responses: list[GenerateContentResponse]
  ) -> testing_utils.MockModel:
    """Provides a mock model with predefined responses."""
    return testing_utils.MockModel(responses=llm_responses)

  @pytest.fixture
  def agent(
      self, mock_model: testing_utils.MockModel, tools: list[FunctionTool]
  ) -> SequentialAgent:
    """Provides a single LlmAgent for the test."""
    return SequentialAgent(
        name="root_agent",
        sub_agents=[
            LlmAgent(name="agent1", model=mock_model, tools=tools),
            LlmAgent(name="agent2", model=mock_model, tools=[]),
        ],
    )

  @pytest.fixture
  def runner(self, agent: SequentialAgent) -> testing_utils.InMemoryRunner:
    """Provides an in-memory runner for the agent."""
    # Mark the app as resumable. So that the invocation will be paused when
    # tool confirmation is requested.
    app = App(
        name="test_app",
        resumability_config=ResumabilityConfig(is_resumable=True),
        root_agent=agent,
    )
    return testing_utils.InMemoryRunner(app=app)

  @pytest.mark.asyncio
  async def test_pause_and_resume_on_request_confirmation(
      self,
      runner: testing_utils.InMemoryRunner,
      agent: SequentialAgent,
  ):
    """Tests HITL flow where all tool calls are confirmed."""

    # Test setup:
    # - root_agent is a SequentialAgent with two sub-agents: sub_agent1 and
    #   sub_agent2.
    #   - sub_agent1 has a tool call that asks for HITL confirmation.
    #   - sub_agent2 does not have any tool calls.
    # - The test will:
    #   - Run the query and verify that the invocation is paused when tool
    #     confirmation is requested, at sub_agent1.
    #   - Resume the invocation and execute the tool call from sub_agent1.
    #   - Verify that root_agent continues to run sub_agent2.

    events = runner.run("test user query")
    sub_agent1 = agent.sub_agents[0]
    sub_agent2 = agent.sub_agents[1]

    # Step 1:
    # Verify that the invocation is paused when tool confirmation is requested.
    # So that no intermediate llm response is generated.
    # And the second sub agent is not started.
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(events)
    ) == [
        (
            agent.name,
            SequentialAgentState(current_sub_agent=sub_agent1.name).model_dump(
                mode="json"
            ),
        ),
        (
            sub_agent1.name,
            Part(
                function_call=FunctionCall(
                    name=sub_agent1.tools[0].name, args={}
                )
            ),
        ),
        (
            sub_agent1.name,
            Part(
                function_call=FunctionCall(
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    args={
                        "originalFunctionCall": {
                            "name": sub_agent1.tools[0].name,
                            "id": mock.ANY,
                            "args": {},
                        },
                        "toolConfirmation": {
                            "hint": HINT_TEXT,
                            "confirmed": False,
                        },
                    },
                )
            ),
        ),
        (
            sub_agent1.name,
            Part(
                function_response=FunctionResponse(
                    name=sub_agent1.tools[0].name,
                    response=TOOL_CALL_ERROR_RESPONSE,
                )
            ),
        ),
    ]
    ask_for_confirmation_function_call_id = (
        events[2].content.parts[0].function_call.id
    )
    invocation_id = events[2].invocation_id

    # Step 2:
    # Resume the invocation and confirm the tool call from sub_agent1, and
    # sub_agent2 will continue.
    user_confirmation = testing_utils.UserContent(
        Part(
            function_response=FunctionResponse(
                id=ask_for_confirmation_function_call_id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={"confirmed": True},
            )
        )
    )
    events = await runner.run_async(
        user_confirmation, invocation_id=invocation_id
    )
    expected_parts_final = [
        (
            sub_agent1.name,
            Part(
                function_response=FunctionResponse(
                    name=sub_agent1.tools[0].name,
                    response={"result": "confirmed=True"},
                )
            ),
        ),
        (sub_agent1.name, "test llm response after tool call"),
        (sub_agent1.name, testing_utils.END_OF_AGENT),
        (
            agent.name,
            SequentialAgentState(current_sub_agent=sub_agent2.name).model_dump(
                mode="json"
            ),
        ),
        (sub_agent2.name, "test llm response from second agent"),
        (sub_agent2.name, testing_utils.END_OF_AGENT),
        (agent.name, testing_utils.END_OF_AGENT),
    ]
    for event in events:
      assert event.invocation_id == invocation_id
    assert (
        testing_utils.simplify_resumable_app_events(copy.deepcopy(events))
        == expected_parts_final
    )


class TestHITLConfirmationFlowWithParallelAgentAndResumableApp:
  """Tests the HITL confirmation flow with a resumable sequential agent app."""

  @pytest.fixture
  def tools(self) -> list[FunctionTool]:
    """Provides the tools for the agent."""
    return [FunctionTool(func=_test_function, require_confirmation=True)]

  @pytest.fixture
  def llm_responses(
      self, tools: list[FunctionTool]
  ) -> list[GenerateContentResponse]:
    """Provides mock LLM responses for the tests."""
    return [
        _create_llm_response_from_tools(tools),
        _create_llm_response_from_text("test llm response after tool call"),
    ]

  @pytest.fixture
  def agent(
      self,
      tools: list[FunctionTool],
      llm_responses: list[GenerateContentResponse],
  ) -> ParallelAgent:
    """Provides a single ParallelAgent for the test."""
    return ParallelAgent(
        name="root_agent",
        sub_agents=[
            LlmAgent(
                name="agent1",
                model=testing_utils.MockModel(responses=llm_responses),
                tools=tools,
            ),
            LlmAgent(
                name="agent2",
                model=testing_utils.MockModel(responses=llm_responses),
                tools=tools,
            ),
        ],
    )

  @pytest.fixture
  def runner(self, agent: ParallelAgent) -> testing_utils.InMemoryRunner:
    """Provides an in-memory runner for the agent."""
    # Mark the app as resumable. So that the invocation will be paused when
    # tool confirmation is requested.
    app = App(
        name="test_app",
        resumability_config=ResumabilityConfig(is_resumable=True),
        root_agent=agent,
    )
    return testing_utils.InMemoryRunner(app=app)

  @pytest.mark.asyncio
  async def test_pause_and_resume_on_request_confirmation(
      self,
      runner: testing_utils.InMemoryRunner,
      agent: ParallelAgent,
  ):
    """Tests HITL flow where all tool calls are confirmed."""
    events = runner.run("test user query")

    # Test setup:
    # - root_agent is a ParallelAgent with two sub-agents: sub_agent1 and
    #   sub_agent2.
    # - Both sub_agents have a tool call that asks for HITL confirmation.
    # - The test will:
    #   - Run the query and verify that each branch is paused when tool
    #     confirmation is requested.
    #   - Resume the invocation and execute the tool call of each branch.

    sub_agent1 = agent.sub_agents[0]
    sub_agent2 = agent.sub_agents[1]

    # Verify that each branch is paused after the long running tool call.
    # So that no intermediate llm response is generated.
    root_agent_events = [event for event in events if event.branch is None]
    sub_agent1_branch_events = [
        event
        for event in events
        if event.branch == f"{agent.name}.{sub_agent1.name}"
    ]
    sub_agent2_branch_events = [
        event
        for event in events
        if event.branch == f"{agent.name}.{sub_agent2.name}"
    ]
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(root_agent_events)
    ) == [
        (
            agent.name,
            BaseAgentState().model_dump(mode="json"),
        ),
    ]
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(sub_agent1_branch_events)
    ) == [
        (
            sub_agent1.name,
            Part(
                function_call=FunctionCall(
                    name=sub_agent1.tools[0].name, args={}
                )
            ),
        ),
        (
            sub_agent1.name,
            Part(
                function_call=FunctionCall(
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    args={
                        "originalFunctionCall": {
                            "name": sub_agent1.tools[0].name,
                            "id": mock.ANY,
                            "args": {},
                        },
                        "toolConfirmation": {
                            "hint": HINT_TEXT,
                            "confirmed": False,
                        },
                    },
                )
            ),
        ),
        (
            sub_agent1.name,
            Part(
                function_response=FunctionResponse(
                    name=sub_agent1.tools[0].name,
                    response=TOOL_CALL_ERROR_RESPONSE,
                )
            ),
        ),
    ]
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(sub_agent2_branch_events)
    ) == [
        (
            sub_agent2.name,
            Part(
                function_call=FunctionCall(
                    name=sub_agent2.tools[0].name, args={}
                )
            ),
        ),
        (
            sub_agent2.name,
            Part(
                function_call=FunctionCall(
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    args={
                        "originalFunctionCall": {
                            "name": sub_agent2.tools[0].name,
                            "id": mock.ANY,
                            "args": {},
                        },
                        "toolConfirmation": {
                            "hint": HINT_TEXT,
                            "confirmed": False,
                        },
                    },
                )
            ),
        ),
        (
            sub_agent2.name,
            Part(
                function_response=FunctionResponse(
                    name=sub_agent2.tools[0].name,
                    response=TOOL_CALL_ERROR_RESPONSE,
                )
            ),
        ),
    ]

    ask_for_confirmation_function_call_ids = [
        sub_agent1_branch_events[1].content.parts[0].function_call.id,
        sub_agent2_branch_events[1].content.parts[0].function_call.id,
    ]
    assert (
        sub_agent1_branch_events[1].invocation_id
        == sub_agent2_branch_events[1].invocation_id
    )
    invocation_id = sub_agent1_branch_events[1].invocation_id

    # Resume the invocation and confirm the tool call from sub_agent1.
    user_confirmations = [
        testing_utils.UserContent(
            Part(
                function_response=FunctionResponse(
                    id=id,
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    response={"confirmed": True},
                )
            )
        )
        for id in ask_for_confirmation_function_call_ids
    ]

    events = await runner.run_async(
        user_confirmations[0], invocation_id=invocation_id
    )
    for event in events:
      assert event.invocation_id == invocation_id

    root_agent_events = [event for event in events if event.branch is None]
    sub_agent1_branch_events = [
        event
        for event in events
        if event.branch == f"{agent.name}.{sub_agent1.name}"
    ]
    sub_agent2_branch_events = [
        event
        for event in events
        if event.branch == f"{agent.name}.{sub_agent2.name}"
    ]

    # Verify that sub_agent1 is resumed and final; sub_agent2 is still paused;
    # root_agent is not final.
    assert not root_agent_events
    assert not sub_agent2_branch_events
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(sub_agent1_branch_events)
    ) == [
        (
            sub_agent1.name,
            Part(
                function_response=FunctionResponse(
                    name=sub_agent1.tools[0].name,
                    response={"result": "confirmed=True"},
                )
            ),
        ),
        (sub_agent1.name, "test llm response after tool call"),
        (sub_agent1.name, testing_utils.END_OF_AGENT),
    ]

    # Resume the invocation again and confirm the tool call from sub_agent2.
    events = await runner.run_async(
        user_confirmations[1], invocation_id=invocation_id
    )
    for event in events:
      assert event.invocation_id == invocation_id

    # Verify that sub_agent2 is resumed and final; root_agent is final.
    assert testing_utils.simplify_resumable_app_events(
        copy.deepcopy(events)
    ) == [
        (
            sub_agent2.name,
            Part(
                function_response=FunctionResponse(
                    name=sub_agent2.tools[0].name,
                    response={"result": "confirmed=True"},
                )
            ),
        ),
        (sub_agent2.name, "test llm response after tool call"),
        (sub_agent2.name, testing_utils.END_OF_AGENT),
        (agent.name, testing_utils.END_OF_AGENT),
    ]


class TestHITLConfirmationWithUngatedParallelSibling:
  """Tests a gated call issued in parallel with an ungated sibling call."""

  @pytest.mark.parametrize("confirmed", [True, False])
  @pytest.mark.asyncio
  async def test_sibling_result_survives_caller_stopping_at_pause(
      self, confirmed: bool
  ):
    """The sibling runs once and its result reaches the model on resume."""
    sibling_calls = []
    widget = UiWidget(id="w1", provider="mcp")

    def _gated_tool() -> dict[str, str]:
      return {"result": "gated ran"}

    def _sibling_tool(tool_context: ToolContext) -> dict[str, str]:
      sibling_calls.append(tool_context.function_call_id)
      tool_context.state["sibling_ran"] = True
      tool_context.actions.render_ui_widgets = [widget]
      return {"result": "sibling ran"}

    gated_tool = FunctionTool(func=_gated_tool, require_confirmation=True)
    sibling_tool = FunctionTool(func=_sibling_tool)
    mock_model = testing_utils.MockModel(
        responses=[
            _create_llm_response_from_tools([gated_tool, sibling_tool]),
            _create_llm_response_from_text("final response"),
        ]
    )
    agent = LlmAgent(
        name="root_agent",
        model=mock_model,
        tools=[gated_tool, sibling_tool],
    )
    runner = testing_utils.InMemoryRunner(root_agent=agent)
    session = runner.session

    pause_event = None
    async with Aclosing(
        runner.runner.run_async(
            user_id=session.user_id,
            session_id=session.id,
            new_message=testing_utils.UserContent("test user query"),
        )
    ) as agen:
      async for event in agen:
        if event.is_final_response():
          pause_event = event
          break

    assert pause_event is not None
    confirmation_calls = pause_event.get_function_calls()
    assert [fc.name for fc in confirmation_calls] == [
        REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
    ]
    assert len(sibling_calls) == 1
    assert runner.session.state["sibling_ran"] is True
    settled_event = runner.session.events[-2]
    assert settled_event.actions.render_ui_widgets == [widget]
    assert settled_event.timestamp <= pause_event.timestamp

    user_confirmation = testing_utils.UserContent(
        Part(
            function_response=FunctionResponse(
                id=confirmation_calls[0].id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={"confirmed": confirmed},
            )
        )
    )
    events = await runner.run_async(user_confirmation)

    assert len(sibling_calls) == 1
    assert testing_utils.simplify_events(copy.deepcopy(events))[-1] == (
        agent.name,
        "final response",
    )
    responses_sent_to_model = [
        {fr.name: fr.response for fr in content_responses}
        for content in mock_model.requests[-1].contents
        if (
            content_responses := [
                part.function_response
                for part in content.parts or []
                if part.function_response
            ]
        )
    ]
    expected_gated_response = (
        {"result": "gated ran"}
        if confirmed
        else {"error": "This tool call is rejected."}
    )
    assert responses_sent_to_model == [{
        gated_tool.name: expected_gated_response,
        sibling_tool.name: {"result": "sibling ran"},
    }]


class TestHITLConfirmationReplay:
  """Tests delivering the same confirmation response more than once."""

  @pytest.mark.parametrize("confirmed", [True, False])
  @pytest.mark.asyncio
  async def test_repeated_confirmation_does_not_rerun_tool(
      self, confirmed: bool
  ):
    """A confirmation already acted on does not run the tool again."""
    tool_calls = []

    def _transfer(tool_context: ToolContext) -> dict[str, str]:
      tool_calls.append(tool_context.function_call_id)
      return {"result": "transferred"}

    tool = FunctionTool(func=_transfer, require_confirmation=True)
    mock_model = testing_utils.MockModel(
        responses=[
            _create_llm_response_from_tools([tool]),
            _create_llm_response_from_text("response after first resume"),
        ]
    )
    agent = LlmAgent(name="root_agent", model=mock_model, tools=[tool])
    # The repeated confirmation response is itself a second response to the
    # same function call, which the invariant checker rejects by design.
    runner = testing_utils.InMemoryRunner(
        root_agent=agent, check_invariants=False
    )

    events = await runner.run_async(
        testing_utils.UserContent("test user query")
    )
    user_confirmation = testing_utils.UserContent(
        Part(
            function_response=FunctionResponse(
                id=events[1].content.parts[0].function_call.id,
                name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response={"confirmed": confirmed},
            )
        )
    )
    await runner.run_async(user_confirmation)
    assert len(tool_calls) == (1 if confirmed else 0)

    events = await runner.run_async(user_confirmation)

    assert len(tool_calls) == (1 if confirmed else 0)
    assert not events

  @pytest.mark.asyncio
  async def test_repeated_confirmation_with_non_confirmation_response_continues(
      self,
  ):
    """A replayed confirmation with another response does not end the turn."""
    tool_calls = []
    auth_config = AuthConfig(
        auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Api-Key"}),
        credential_key="my_key",
    )

    def _transfer(tool_context: ToolContext) -> dict[str, str]:
      tool_calls.append(tool_context.function_call_id)
      return {"result": "transferred"}

    def _fetch(tool_context: ToolContext) -> dict[str, str]:
      if not tool_context.get_auth_response(auth_config):
        tool_context.request_credential(auth_config)
        return {"status": "pending_auth"}
      return {"result": "fetched"}

    tool = FunctionTool(func=_transfer, require_confirmation=True)
    auth_tool = FunctionTool(func=_fetch)
    mock_model = testing_utils.MockModel(
        responses=[
            _create_llm_response_from_tools([tool, auth_tool]),
            _create_llm_response_from_text("waiting for auth"),
            _create_llm_response_from_text("completed after auth"),
        ]
    )
    agent = LlmAgent(
        name="root_agent", model=mock_model, tools=[tool, auth_tool]
    )
    runner = testing_utils.InMemoryRunner(
        root_agent=agent, check_invariants=False
    )

    events = await runner.run_async(
        testing_utils.UserContent("test user query")
    )
    confirmation_fc_id = next(
        fc.id
        for event in events
        for fc in event.get_function_calls()
        if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
    )
    auth_fc_id = next(
        fc.id
        for event in events
        for fc in event.get_function_calls()
        if fc.name == "adk_request_credential"
    )
    confirmation_response = Part(
        function_response=FunctionResponse(
            id=confirmation_fc_id,
            name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
            response={"confirmed": True},
        )
    )
    await runner.run_async(testing_utils.UserContent(confirmation_response))
    assert len(tool_calls) == 1

    auth_response = AuthConfig(
        auth_scheme=auth_config.auth_scheme,
        credential_key=auth_config.credential_key,
        exchanged_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.API_KEY,
            api_key="secret_key",
        ),
    )
    events = await runner.run_async(
        Content(
            role="user",
            parts=[
                confirmation_response,
                Part(
                    function_response=FunctionResponse(
                        id=auth_fc_id,
                        name="adk_request_credential",
                        response=auth_response.model_dump(
                            exclude_none=True, by_alias=True
                        ),
                    )
                ),
            ],
        )
    )

    assert len(tool_calls) == 1
    assert testing_utils.simplify_events(copy.deepcopy(events))[-1] == (
        agent.name,
        "completed after auth",
    )

  @pytest.mark.asyncio
  async def test_overlapping_confirmation_runs_tool_once(self, tmp_path):
    """Two overlapping requests with one confirmation run the tool once.

    Models two server replicas on one database receiving the same
    confirmation while the first replica's tool is still running: the tool
    runs once, both requests complete, and the session stores one result.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"
    tool_calls = []
    tool_started = asyncio.Event()

    async def delete_item(item_id: str) -> dict:
      tool_calls.append(item_id)
      tool_started.set()
      await asyncio.sleep(0.5)
      return {"deleted": item_id}

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    runner_a = _make_runner([tool], model, db_url=db_url)
    runner_b = _make_runner([tool], model, db_url=db_url)
    session = await runner_a.session_service.create_session(
        app_name="app", user_id="u"
    )

    events = await _send(runner_a, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))
    turn_a = asyncio.create_task(_send(runner_a, session.id, confirmation))
    await tool_started.wait()
    # The same confirmation reaches replica B while A's tool runs.
    turn_b = asyncio.create_task(_send(runner_b, session.id, confirmation))
    await asyncio.gather(turn_a, turn_b)

    assert tool_calls == ["item-3"]
    stored_session = await runner_a.session_service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    tool_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(tool_results) == 1
    assert tool_results[0].response == {"deleted": "item-3"}

  @pytest.mark.asyncio
  async def test_overlapping_confirmation_with_state_write_keeps_result_and_state(
      self, tmp_path
  ):
    """A state-writing tool keeps its result and non-conflicting state.

    The tool writes `deleted_count` and `shared` while a concurrent writer
    changes `shared`. The result is stored, `deleted_count` survives, and
    `shared` keeps the concurrent writer's value instead of the stale one.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"
    tool_calls = []
    tool_started = asyncio.Event()

    async def delete_item(item_id: str, tool_context: ToolContext) -> dict:
      tool_calls.append(item_id)
      tool_context.state["deleted_count"] = len(tool_calls)
      tool_context.state["shared"] = 5
      tool_started.set()
      await asyncio.sleep(0.5)
      return {"deleted": item_id}

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    runner_a = _make_runner([tool], model, db_url=db_url)
    runner_b = _make_runner([tool], model, db_url=db_url)
    session = await runner_a.session_service.create_session(
        app_name="app", user_id="u"
    )
    # Seed the shared key the tool and the concurrent writer both change.
    await runner_a.session_service.append_event(
        session,
        Event(
            author="agent",
            content=Content(parts=[Part(text="seed")]),
            actions=EventActions(state_delta={"shared": 0}),
        ),
    )

    events = await _send(runner_a, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))
    turn_a = asyncio.create_task(_send(runner_a, session.id, confirmation))
    await tool_started.wait()
    # A concurrent writer changes `shared` while A's tool runs.
    concurrent_session = await runner_b.session_service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    await runner_b.session_service.append_event(
        concurrent_session,
        Event(
            author="agent",
            content=Content(parts=[Part(text="concurrent")]),
            actions=EventActions(state_delta={"shared": 99}),
        ),
    )
    # The same confirmation reaches replica B while A's tool runs.
    turn_b = asyncio.create_task(_send(runner_b, session.id, confirmation))
    await asyncio.gather(turn_a, turn_b)

    assert tool_calls == ["item-3"]
    stored_session = await runner_a.session_service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    tool_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(tool_results) == 1
    assert tool_results[0].response == {"deleted": "item-3"}
    assert stored_session.state["deleted_count"] == 1
    assert stored_session.state["shared"] == 99

  @pytest.mark.asyncio
  async def test_state_write_survives_concurrent_event_sorting_before_boundary(
      self, tmp_path
  ):
    """A concurrent write sorting before the boundary does not get lost.

    Stored history is ordered by timestamp, so a concurrent event whose
    timestamp predates the snapshot's newest event sorts before the
    rebase boundary, where the position check cannot see it. The durable
    before-and-after state still shows `shared` moved, so the tool's
    stale write to it is dropped while its other write survives.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"
    tool_calls = []
    tool_started = asyncio.Event()

    async def delete_item(item_id: str, tool_context: ToolContext) -> dict:
      tool_calls.append(item_id)
      tool_context.state["deleted_count"] = len(tool_calls)
      tool_context.state["shared"] = 5
      tool_started.set()
      await asyncio.sleep(0.5)
      return {"deleted": item_id}

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    runner_a = _make_runner([tool], model, db_url=db_url)
    runner_b = _make_runner([tool], model, db_url=db_url)
    session = await runner_a.session_service.create_session(
        app_name="app", user_id="u"
    )
    # Seed the shared key the tool and the concurrent writer both change.
    await runner_a.session_service.append_event(
        session,
        Event(
            author="agent",
            content=Content(parts=[Part(text="seed")]),
            actions=EventActions(state_delta={"shared": 0}),
        ),
    )

    events = await _send(runner_a, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))
    turn_a = asyncio.create_task(_send(runner_a, session.id, confirmation))
    await tool_started.wait()
    # A concurrent writer changes `shared` while A's tool runs, with an
    # event timestamp older than the snapshot's newest event, so it sorts
    # before the rebase boundary in the reloaded history.
    concurrent_session = await runner_b.session_service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    await runner_b.session_service.append_event(
        concurrent_session,
        Event(
            author="agent",
            content=Content(parts=[Part(text="concurrent")]),
            actions=EventActions(state_delta={"shared": 99}),
            timestamp=1.0,
        ),
    )
    # The same confirmation reaches replica B while A's tool runs.
    turn_b = asyncio.create_task(_send(runner_b, session.id, confirmation))
    await asyncio.gather(turn_a, turn_b)

    assert tool_calls == ["item-3"]
    stored_session = await runner_a.session_service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    tool_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(tool_results) == 1
    assert tool_results[0].response == {"deleted": "item-3"}
    assert stored_session.state["deleted_count"] == 1
    assert stored_session.state["shared"] == 99

  @pytest.mark.asyncio
  async def test_confirmation_retry_after_tool_failure_runs_tool_again(
      self, tmp_path
  ):
    """A retried approval runs the tool again after it raised.

    The claim is released when the tool call fails, so the approval is
    not silently ignored: the retry re-runs the tool and stores its result.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"
    tool_calls = []

    async def delete_item(item_id: str) -> dict:
      tool_calls.append(item_id)
      if len(tool_calls) == 1:
        raise RuntimeError("boom")
      return {"deleted": item_id}

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    runner = _make_runner([tool], model, db_url=db_url)
    service = runner.session_service
    session = await service.create_session(app_name="app", user_id="u")

    events = await _send(runner, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))
    with pytest.raises(RuntimeError, match="boom"):
      await _send(runner, session.id, confirmation)
    assert tool_calls == ["item-3"]

    await _send(runner, session.id, confirmation)
    assert tool_calls == ["item-3", "item-3"]
    stored_session = await service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    tool_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(tool_results) == 1
    assert tool_results[0].response == {"deleted": "item-3"}

  @pytest.mark.asyncio
  async def test_overlapping_plain_turns_serialize(self, tmp_path):
    """Two overlapping plain turns both complete, serialized in storage.

    A stateless append that goes stale retries after a reload, as at the
    PR head: only a state-delta append needs a confirmation claim to
    retry. Turn B answers later, so turn A's retry lands before B's
    response and neither turn fails.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"

    class _TextLlm(BaseLlm):
      """Answers with text after a pause, so two turns can overlap."""

      model: str = "text"
      delay: float = 0.5

      async def generate_content_async(self, llm_request, stream=False):
        await asyncio.sleep(self.delay)
        yield LlmResponse(
            content=Content(role="model", parts=[Part(text="hi")])
        )

    runner_a = _make_runner([], _TextLlm(), db_url=db_url)
    runner_b = _make_runner([], _TextLlm(delay=1.5), db_url=db_url)
    session = await runner_a.session_service.create_session(
        app_name="app", user_id="u"
    )

    turn_a = asyncio.create_task(_send(runner_a, session.id, Part(text="one")))
    # Start B once A's user event is stored, while A still runs.
    for _ in range(100):
      stored = await runner_a.session_service.get_session(
          app_name="app", user_id="u", session_id=session.id
      )
      if len(stored.events) >= 1:
        break
      await asyncio.sleep(0.05)
    turn_b = asyncio.create_task(_send(runner_b, session.id, Part(text="two")))
    results = await asyncio.gather(turn_a, turn_b, return_exceptions=True)

    assert not isinstance(results[0], BaseException)
    assert not isinstance(results[1], BaseException)
    stored_session = await runner_a.session_service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    assert [
        part.text
        for event in stored_session.events
        for part in event.content.parts or []
        if part.text and event.content
    ] == ["one", "two", "hi", "hi"]

  @pytest.mark.asyncio
  async def test_buffered_stale_claim_still_stores_tool_result(self, tmp_path):
    """A stale buffered claim still stores the tool result and finishes.

    The claim's buffered persist fails stale, so the processor reloads
    and rebinds its own invocation-context copy and the tool runs. The
    runner still holds another copy pointing at the failed session
    object, so persisting the tool result must reload and rebind that
    copy too instead of failing the run.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/buffered-repro.db"
    delegate = DatabaseSessionService(db_url=db_url)
    session_service = BufferedSessionService(delegate)
    tool_calls = []
    tool_started = asyncio.Event()

    async def delete_item(item_id: str) -> dict:
      tool_calls.append(item_id)
      tool_started.set()
      await asyncio.sleep(0.5)
      return {"deleted": item_id}

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    runner = _make_runner([tool], model, session_service=session_service)
    session = await session_service.create_session(app_name="app", user_id="u")

    events = await _send(runner, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))

    # The claim's persist hits a stale conflict in storage once, as after
    # another writer advanced the session.
    real_append = delegate.append_event
    claim_failed = False

    async def _append_once(session, event):
      nonlocal claim_failed
      if not claim_failed and (event.custom_metadata or {}).get(
          CONFIRMATION_CLAIM_KEY
      ):
        claim_failed = True
        raise StaleSessionError("injected database conflict")
      return await real_append(session, event)

    with mock.patch.object(delegate, "append_event", side_effect=_append_once):
      events = await _send(runner, session.id, confirmation)

    assert claim_failed
    assert tool_calls == ["item-3"]
    assert any(
        part.text == "done"
        for event in events
        for part in (event.content.parts if event.content else [])
        if part.text
    )
    # The tool result and the closing model event are queued in the buffer
    # until the service flushes; read storage only after the flush.
    await session_service.aclose()
    stored_session = await delegate.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    tool_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(tool_results) == 1
    assert tool_results[0].response == {"deleted": "item-3"}

  @pytest.mark.asyncio
  async def test_confirmation_retry_after_partial_batch_failure_keeps_completed_call(
      self, tmp_path
  ):
    """A failed sibling does not discard a completed call's result.

    Two confirmed tools run in one batch; the first completes and the
    second raises. The completed result is yielded and stored, and only
    the failed call's claim is released, so a retried approval runs the
    failed tool again without re-running the completed one.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"
    tool_calls = []

    async def delete_item(item_id: str) -> dict:
      tool_calls.append(("delete_item", item_id))
      return {"deleted": item_id}

    async def fail_item(item_id: str) -> dict:
      tool_calls.append(("fail_item", item_id))
      await asyncio.sleep(0.1)
      raise RuntimeError("boom")

    tools = [
        FunctionTool(delete_item, require_confirmation=True),
        FunctionTool(fail_item, require_confirmation=True),
    ]
    model = _ScriptedLlm(
        calls=[
            FunctionCall(name="delete_item", args={"item_id": "item-3"}),
            FunctionCall(name="fail_item", args={"item_id": "item-9"}),
        ]
    )
    runner = _make_runner(tools, model, db_url=db_url)
    service = runner.session_service
    session = await service.create_session(app_name="app", user_id="u")

    events, _ = await _send_collect(
        runner,
        session.id,
        Content(role="user", parts=[Part(text="delete items")]),
    )
    confirmation_ids = [
        call.id
        for event in events
        for call in event.get_function_calls()
        if call.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
    ]
    assert len(confirmation_ids) == 2
    confirmation = Content(
        role="user",
        parts=[
            _confirmation_part(confirmation_id)
            for confirmation_id in confirmation_ids
        ],
    )

    events, error = await _send_collect(runner, session.id, confirmation)
    assert isinstance(error, RuntimeError)
    assert str(error) == "boom"
    assert tool_calls == [
        ("delete_item", "item-3"),
        ("fail_item", "item-9"),
    ]
    assert any(
        function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") == "item-3"
        for event in events
        for function_response in event.get_function_responses()
    )
    stored_session = await service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    delete_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(delete_results) == 1
    assert delete_results[0].response == {"deleted": "item-3"}

    # The retried approval runs only the failed tool again.
    _, error = await _send_collect(runner, session.id, confirmation)
    assert isinstance(error, RuntimeError)
    assert tool_calls == [
        ("delete_item", "item-3"),
        ("fail_item", "item-9"),
        ("fail_item", "item-9"),
    ]
    stored_session = await service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    delete_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(delete_results) == 1

  @pytest.mark.asyncio
  async def test_confirmation_retry_after_after_tool_callback_failure_keeps_result(
      self, tmp_path
  ):
    """A tool whose after-tool callback raises keeps its result.

    The tool already produced a response before its after-tool callback
    raised, so that response is yielded and stored, and the retried
    approval does not run the tool again.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"
    tool_calls = []

    async def delete_item(item_id: str) -> dict:
      tool_calls.append(item_id)
      return {"deleted": item_id}

    def _failing_after_tool(tool, args, tool_context, tool_response):
      # Only the real run raises: the confirmation gate also runs
      # after-tool callbacks on its "requires confirmation" error response.
      if isinstance(tool_response, dict) and "deleted" in tool_response:
        raise RuntimeError("callback boom")

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    agent = LlmAgent(
        name="agent",
        model=model,
        tools=[tool],
        after_tool_callback=_failing_after_tool,
    )
    service = DatabaseSessionService(db_url=db_url)
    runner = Runner(app_name="app", agent=agent, session_service=service)
    session = await service.create_session(app_name="app", user_id="u")

    events = await _send(runner, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))
    with pytest.raises(RuntimeError, match="callback boom"):
      await _send(runner, session.id, confirmation)
    assert tool_calls == ["item-3"]
    stored_session = await service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    tool_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(tool_results) == 1
    assert tool_results[0].response == {"deleted": "item-3"}

    # The retried approval drops the consumed confirmation and finishes
    # without running the tool again.
    events = await _send(runner, session.id, confirmation)
    assert tool_calls == ["item-3"]
    assert not events

  @pytest.mark.asyncio
  async def test_overlapping_confirmation_with_truncated_load_keeps_older_write(
      self, tmp_path
  ):
    """A truncated approval load must not suppress an older tool write.

    The approval turn loads only the recent events, so the older event
    that wrote `shared_key` is missing from the stale snapshot. When the
    result append goes stale against a concurrent writer, the rebase
    must keep the tool's write to the older key and drop only the key
    the concurrent writer changed. The yielded result carries the same
    delta storage kept.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/repro.db"
    tool_started = asyncio.Event()

    async def delete_item(item_id: str, tool_context: ToolContext) -> dict:
      tool_context.state["shared_key"] = "tool"
      tool_context.state["fresh_key"] = 1
      tool_started.set()
      await asyncio.sleep(0.5)
      return {"deleted": item_id}

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    runner_a = _make_runner([tool], model, db_url=db_url)
    runner_b = _make_runner([tool], model, db_url=db_url)
    service = runner_a.session_service
    session = await service.create_session(app_name="app", user_id="u")
    await service.append_event(
        session,
        Event(
            author="agent",
            content=Content(parts=[Part(text="old")]),
            actions=EventActions(state_delta={"shared_key": "old"}),
        ),
    )
    for index in range(4):
      await service.append_event(
          session,
          Event(
              author="user",
              content=Content(parts=[Part(text=f"filler {index}")]),
          ),
      )

    events = await _send(runner_a, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))
    stored = await service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    truncated = RunConfig(
        get_session_config=GetSessionConfig(
            num_recent_events=len(stored.events) - 1
        )
    )
    turn_a = asyncio.create_task(
        _send(runner_a, session.id, confirmation, run_config=truncated)
    )
    await tool_started.wait()
    concurrent_session = await service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    await service.append_event(
        concurrent_session,
        Event(
            author="user",
            content=Content(parts=[Part(text="concurrent")]),
            actions=EventActions(state_delta={"other_key": 99}),
        ),
    )
    turn_b = asyncio.create_task(_send(runner_b, session.id, confirmation))
    results = await asyncio.gather(turn_a, turn_b)

    yielded_results = [
        event
        for event in results[0]
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(yielded_results) == 1
    assert (yielded_results[0].actions.state_delta or {}) == {
        "shared_key": "tool",
        "fresh_key": 1,
    }
    stored_session = await service.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    assert stored_session.state["shared_key"] == "tool"
    assert stored_session.state["fresh_key"] == 1
    assert stored_session.state["other_key"] == 99
    stored_results = [
        event
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(stored_results) == 1
    assert stored_results[0].actions.state_delta == (
        yielded_results[0].actions.state_delta or {}
    )

  @pytest.mark.asyncio
  async def test_buffered_confirmation_result_becomes_durable_after_concurrent_writer(
      self, tmp_path
  ):
    """A buffered confirmed result becomes durable despite a stale flush.

    A second replica's duplicate approval advances storage while the
    first replica's tool runs, so the buffered result write goes stale
    and is only discovered at flush time. The result must be re-appended
    after a reload and verified durable before it is yielded.
    """
    db_url = f"sqlite+aiosqlite:///{tmp_path}/buffered-repro.db"
    delegate = DatabaseSessionService(db_url=db_url)
    buffered = BufferedSessionService(delegate)
    tool_calls = []
    tool_started = asyncio.Event()

    async def delete_item(item_id: str) -> dict:
      tool_calls.append(item_id)
      tool_started.set()
      await asyncio.sleep(0.5)
      return {"deleted": item_id}

    tool = FunctionTool(delete_item, require_confirmation=True)
    model = _ScriptedLlm(
        calls=[FunctionCall(name="delete_item", args={"item_id": "item-3"})],
        wait_for="delete_item",
    )
    runner_a = _make_runner([tool], model, session_service=buffered)
    runner_b = _make_runner([tool], model, session_service=delegate)
    session = await buffered.create_session(app_name="app", user_id="u")

    events = await _send(runner_a, session.id, Part(text="delete item-3"))
    confirmation = _confirmation_part(_confirmation_fc_id(events))
    turn_a = asyncio.create_task(_send(runner_a, session.id, confirmation))
    await tool_started.wait()
    turn_b = asyncio.create_task(_send(runner_b, session.id, confirmation))
    results = await asyncio.gather(turn_a, turn_b)

    assert tool_calls == ["item-3"]
    assert any(
        function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") == "item-3"
        for event in results[0]
        for function_response in event.get_function_responses()
    )
    stored_session = await delegate.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    tool_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(tool_results) == 1
    assert tool_results[0].response == {"deleted": "item-3"}
    await buffered.aclose()

  @pytest.mark.asyncio
  async def test_buffered_result_write_failure_recovers_through_generator_unwind(
      self, tmp_path
  ):
    """A buffered result write that fails twice still becomes durable.

    Two confirmed tools run in one batch; the first completes and the
    second raises. The completed result's buffered write fails stale on
    both flush attempts, so the error unwinds the confirmation generator.
    Recovery stores the result directly and releases only the failed
    call: the result and its state delta are durable, and a retried
    approval runs only the failed tool again. The failed turn itself
    raises the buffered write failure, not the tool error.
    """
    from google.adk.events._internal_metadata import CONFIRMATION_CLAIM_RELEASE_KEY
    from google.adk.events._internal_metadata import CONFIRMATION_RESULT_KEY

    db_url = f"sqlite+aiosqlite:///{tmp_path}/buffered-repro.db"
    delegate = DatabaseSessionService(db_url=db_url)
    buffered = BufferedSessionService(delegate)
    tool_calls = []

    async def delete_item(item_id: str, tool_context: ToolContext) -> dict:
      tool_calls.append(("delete_item", item_id))
      tool_context.state["deleted_count"] = len(tool_calls)
      return {"deleted": item_id}

    async def fail_item(item_id: str) -> dict:
      tool_calls.append(("fail_item", item_id))
      await asyncio.sleep(0.1)
      raise RuntimeError("boom")

    tools = [
        FunctionTool(delete_item, require_confirmation=True),
        FunctionTool(fail_item, require_confirmation=True),
    ]
    model = _ScriptedLlm(
        calls=[
            FunctionCall(name="delete_item", args={"item_id": "item-3"}),
            FunctionCall(name="fail_item", args={"item_id": "item-9"}),
        ]
    )
    runner = _make_runner(tools, model, session_service=buffered)
    session = await buffered.create_session(app_name="app", user_id="u")

    events, _ = await _send_collect(
        runner,
        session.id,
        Content(role="user", parts=[Part(text="delete items")]),
    )
    confirmation_ids = [
        call.id
        for event in events
        for call in event.get_function_calls()
        if call.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
    ]
    assert len(confirmation_ids) == 2
    confirmation = Content(
        role="user",
        parts=[
            _confirmation_part(confirmation_id)
            for confirmation_id in confirmation_ids
        ],
    )

    # The completed result's buffered write fails stale on the first two
    # delegate attempts (both runner flushes), then succeeds, so the
    # generator unwinds into recovery instead of the runner's retry.
    real_append = delegate.append_event
    result_write_attempts = []

    async def _append_failing_result_twice(session, event):
      # Only the marked kept result counts: the turn-1 placeholder
      # responses carry the same tool names but no marker, and failing
      # one of those would poison the whole session before the tools run.
      if (event.custom_metadata or {}).get(CONFIRMATION_RESULT_KEY) and any(
          response.name == "delete_item"
          for response in event.get_function_responses()
      ):
        result_write_attempts.append(event)
        if len(result_write_attempts) <= 2:
          raise StaleSessionError("injected database conflict")
      return await real_append(session, event)

    with mock.patch.object(
        delegate, "append_event", side_effect=_append_failing_result_twice
    ):
      events, error = await _send_collect(runner, session.id, confirmation)

    # The buffered write failure is the failed turn's error; recovery
    # stored the result and released only the failed call anyway.
    assert isinstance(error, SessionPersistenceError)
    assert tool_calls == [
        ("delete_item", "item-3"),
        ("fail_item", "item-9"),
    ]
    # Flush without closing: the retried approval below still runs
    # through this service, and a closed service would fail it before
    # the tools run.
    await buffered.flush_session(
        app_name="app", user_id="u", session_id=session.id
    )
    stored_session = await delegate.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    delete_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(delete_results) == 1
    assert delete_results[0].response == {"deleted": "item-3"}
    assert stored_session.state["deleted_count"] == 1
    released_ids = [
        fc_id
        for event in stored_session.events
        for fc_id in (event.custom_metadata or {}).get(
            CONFIRMATION_CLAIM_RELEASE_KEY, []
        )
    ]
    assert len(released_ids) == 1

    # The retried approval runs only the failed tool again.
    _, error = await _send_collect(runner, session.id, confirmation)
    assert isinstance(error, RuntimeError)
    assert tool_calls == [
        ("delete_item", "item-3"),
        ("fail_item", "item-9"),
        ("fail_item", "item-9"),
    ]
    await buffered.aclose()
    stored_session = await delegate.get_session(
        app_name="app", user_id="u", session_id=session.id
    )
    delete_results = [
        function_response
        for event in stored_session.events
        for function_response in event.get_function_responses()
        if function_response.name == "delete_item"
        and (function_response.response or {}).get("deleted") is not None
    ]
    assert len(delete_results) == 1
