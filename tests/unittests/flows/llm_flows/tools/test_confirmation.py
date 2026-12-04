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
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock
from unittest.mock import create_autospec
from unittest.mock import patch

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.errors._session_persistence_error import SessionPersistenceError
from google.adk.errors._stale_session_error import StaleSessionError
from google.adk.events._internal_metadata import CONFIRMATION_CLAIM_ATTEMPT_KEY
from google.adk.events._internal_metadata import CONFIRMATION_CLAIM_KEY
from google.adk.events._internal_metadata import CONFIRMATION_CLAIM_RELEASE_KEY
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.flows.llm_flows import functions
from google.adk.flows.llm_flows.tools._batch_executor import _KEPT_FUNCTION_RESPONSE_EVENT_ATTR
from google.adk.flows.llm_flows.tools._confirmation import _drop_consumed_confirmations
from google.adk.flows.llm_flows.tools._confirmation import _persist_result_event
from google.adk.flows.llm_flows.tools._confirmation import _release_confirmation_claim
from google.adk.flows.llm_flows.tools._confirmation import _resolve_confirmation_targets
from google.adk.flows.llm_flows.tools._confirmation import _store_confirmation_claim
from google.adk.flows.llm_flows.tools._confirmation import request_processor
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.models.llm_request import LlmRequest
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.sessions._buffered_session_service import BufferedSessionService
from google.adk.sessions._session_util import get_confirmation_read_baseline
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types
import pytest

from .... import testing_utils

MOCK_TOOL_NAME = "mock_tool"
MOCK_FUNCTION_CALL_ID = "mock_function_call_id"
MOCK_CONFIRMATION_FUNCTION_CALL_ID = "mock_confirmation_function_call_id"
MOCK_TOOL_2_NAME = "mock_tool_2"
MOCK_FUNCTION_CALL_ID_2 = "mock_function_call_id_2"
MOCK_CONFIRMATION_FUNCTION_CALL_ID_2 = "mock_confirmation_function_call_id_2"


def mock_tool(param1: str):
  """Mock tool function."""
  return f"Mock tool result with {param1}"


def mock_tool_2(param1: str):
  """Second mock tool function."""
  return f"Second mock tool result with {param1}"


@pytest.mark.asyncio
async def test_request_confirmation_processor_no_events():
  """Test that the processor returns None when there are no events."""
  agent = LlmAgent(name="test_agent", tools=[mock_tool])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  events = []
  async for event in request_processor.run_async(
      invocation_context, llm_request
  ):
    events.append(event)

  assert not events


@pytest.mark.asyncio
async def test_request_confirmation_processor_no_function_responses():
  """Test that the processor returns None when the user event has no function responses."""
  agent = LlmAgent(name="test_agent", tools=[mock_tool])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  invocation_context.session.events.append(
      Event(author="user", content=types.Content())
  )

  events = []
  async for event in request_processor.run_async(
      invocation_context, llm_request
  ):
    events.append(event)

  assert not events


@pytest.mark.asyncio
async def test_request_confirmation_processor_no_confirmation_function_response():
  """Test that the processor returns None when no confirmation function response is present."""
  agent = LlmAgent(name="test_agent", tools=[mock_tool])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name="other_function", response={}
                      )
                  )
              ]
          ),
      )
  )

  events = []
  async for event in request_processor.run_async(
      invocation_context, llm_request
  ):
    events.append(event)

  assert not events


@pytest.mark.asyncio
async def test_request_confirmation_processor_success():
  """Test the successful processing of a tool confirmation."""
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )

  # Add original tool call to history
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[types.Part(function_call=original_function_call)]
          ),
      )
  )

  tool_confirmation = ToolConfirmation(confirmed=False, hint="test hint")
  tool_confirmation_args = {
      "originalFunctionCall": original_function_call.model_dump(
          exclude_none=True, by_alias=True
      ),
      "toolConfirmation": tool_confirmation.model_dump(
          by_alias=True, exclude_none=True
      ),
  }

  # Event with the request for confirmation
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=tool_confirmation_args,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  )
              ]
          ),
      )
  )

  # Event with the user's confirmation
  user_confirmation = ToolConfirmation(confirmed=True)
  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": user_confirmation.model_dump_json()
                          },
                      )
                  )
              ]
          ),
      )
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"result": "Mock tool result with test"},
                  )
              )
          ]
      ),
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, llm_request
    ):
      events.append(event)

    assert len(events) == 1
    assert events[0] == expected_event

    mock_handle_function_call_list_async.assert_called_once()
    args, _ = mock_handle_function_call_list_async.call_args

    assert list(args[1]) == [original_function_call]  # function_calls
    assert args[3] == {MOCK_FUNCTION_CALL_ID}  # tools_to_confirm
    assert (
        args[4][MOCK_FUNCTION_CALL_ID] == user_confirmation
    )  # tool_confirmation_dict


@pytest.mark.asyncio
async def test_request_confirmation_processor_tool_not_confirmed():
  """Test when the tool execution is not confirmed by the user."""
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )

  # Add original tool call to history
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[types.Part(function_call=original_function_call)]
          ),
      )
  )

  tool_confirmation = ToolConfirmation(confirmed=False, hint="test hint")
  tool_confirmation_args = {
      "originalFunctionCall": original_function_call.model_dump(
          exclude_none=True, by_alias=True
      ),
      "toolConfirmation": tool_confirmation.model_dump(
          by_alias=True, exclude_none=True
      ),
  }

  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=tool_confirmation_args,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  )
              ]
          ),
      )
  )

  user_confirmation = ToolConfirmation(confirmed=False)
  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": user_confirmation.model_dump_json()
                          },
                      )
                  )
              ]
          ),
      )
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = Event(
        author="agent",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name=MOCK_TOOL_NAME,
                        id=MOCK_FUNCTION_CALL_ID,
                        response={"error": "Tool execution not confirmed"},
                    )
                )
            ]
        ),
    )

    events = []
    async for event in request_processor.run_async(
        invocation_context, llm_request
    ):
      events.append(event)

    assert len(events) == 1
    mock_handle_function_call_list_async.assert_called_once()
    args, _ = mock_handle_function_call_list_async.call_args
    assert (
        args[4][MOCK_FUNCTION_CALL_ID] == user_confirmation
    )  # tool_confirmation_dict


TRANSFER_TOOL_NAME = "transfer_to_agent"
TRANSFER_FC_ID = "transfer_fc_id"
TRANSFER_CONFIRMATION_FC_ID = "transfer_confirmation_fc_id"


def _build_transfer_confirmation_events(
    confirmed: bool,
    agent_name: str,
) -> list[Event]:
  """Helper to build the agent + user events for a transfer_to_agent confirmation."""
  original_fc = types.FunctionCall(
      name=TRANSFER_TOOL_NAME,
      args={"agent_name": "sub_agent"},
      id=TRANSFER_FC_ID,
  )
  tool_confirmation = ToolConfirmation(
      confirmed=False, hint="Approve transfer?"
  )
  original_fc_event = Event(
      author=agent_name,
      content=types.Content(parts=[types.Part(function_call=original_fc)]),
  )
  confirmation_requested_event = Event(
      author="user",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=TRANSFER_TOOL_NAME,
                      id=TRANSFER_FC_ID,
                      response={"status": "waiting_for_confirm"},
                  )
              )
          ]
      ),
      actions=EventActions(
          requested_tool_confirmations={TRANSFER_FC_ID: tool_confirmation}
      ),
  )
  agent_event = Event(
      author=agent_name,
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                      args={
                          "originalFunctionCall": original_fc.model_dump(
                              exclude_none=True, by_alias=True
                          ),
                          "toolConfirmation": tool_confirmation.model_dump(
                              by_alias=True, exclude_none=True
                          ),
                      },
                      id=TRANSFER_CONFIRMATION_FC_ID,
                  )
              )
          ]
      ),
  )
  user_confirmation = ToolConfirmation(confirmed=confirmed)
  user_event = Event(
      author="user",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                      id=TRANSFER_CONFIRMATION_FC_ID,
                      response={
                          "response": user_confirmation.model_dump_json()
                      },
                  )
              )
          ]
      ),
  )
  return [
      original_fc_event,
      confirmation_requested_event,
      agent_event,
      user_event,
  ]


@pytest.mark.asyncio
async def test_request_confirmation_transfer_to_agent_approved():
  """Test that transfer_to_agent is injected into tools_dict when confirmed."""
  sub_agent = LlmAgent(name="sub_agent", model="gemini-2.0-flash")
  agent = LlmAgent(
      name="orchestrator", model="gemini-2.0-flash", sub_agents=[sub_agent]
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  invocation_context.session.events.extend(
      _build_transfer_confirmation_events(confirmed=True, agent_name=agent.name)
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=TRANSFER_TOOL_NAME,
                      id=TRANSFER_FC_ID,
                      response={},
                  )
              )
          ]
      ),
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle:
    mock_handle.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, llm_request
    ):
      events.append(event)

    assert len(events) == 1
    mock_handle.assert_called_once()
    args, _ = mock_handle.call_args
    tools_dict = args[2]
    assert TRANSFER_TOOL_NAME in tools_dict


@pytest.mark.asyncio
async def test_request_confirmation_transfer_to_agent_rejected():
  """Test that transfer_to_agent is injected even when rejected."""
  sub_agent = LlmAgent(name="sub_agent", model="gemini-2.0-flash")
  agent = LlmAgent(
      name="orchestrator", model="gemini-2.0-flash", sub_agents=[sub_agent]
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  invocation_context.session.events.extend(
      _build_transfer_confirmation_events(
          confirmed=False, agent_name=agent.name
      )
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=TRANSFER_TOOL_NAME,
                      id=TRANSFER_FC_ID,
                      response={"error": "Tool execution not confirmed"},
                  )
              )
          ]
      ),
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle:
    mock_handle.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, llm_request
    ):
      events.append(event)

    assert len(events) == 1
    mock_handle.assert_called_once()
    args, _ = mock_handle.call_args
    tools_dict = args[2]
    assert TRANSFER_TOOL_NAME in tools_dict


@pytest.mark.asyncio
async def test_request_confirmation_no_sub_agents_no_transfer_tool():
  """Test that transfer_to_agent is NOT injected when agent has no sub_agents."""
  agent = LlmAgent(
      name="test_agent", model="gemini-2.0-flash", tools=[mock_tool]
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  original_fc = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )
  tool_confirmation = ToolConfirmation(confirmed=False, hint="test hint")
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(parts=[types.Part(function_call=original_fc)]),
      )
  )
  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=MOCK_TOOL_NAME,
                          id=MOCK_FUNCTION_CALL_ID,
                          response={"status": "waiting_for_confirm"},
                      )
                  )
              ]
          ),
          actions=EventActions(
              requested_tool_confirmations={
                  MOCK_FUNCTION_CALL_ID: tool_confirmation
              }
          ),
      )
  )
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args={
                              "originalFunctionCall": original_fc.model_dump(
                                  exclude_none=True, by_alias=True
                              ),
                              "toolConfirmation": tool_confirmation.model_dump(
                                  by_alias=True, exclude_none=True
                              ),
                          },
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  )
              ]
          ),
      )
  )

  user_confirmation = ToolConfirmation(confirmed=True)
  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": user_confirmation.model_dump_json()
                          },
                      )
                  )
              ]
          ),
      )
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"result": "Mock tool result with test"},
                  )
              )
          ]
      ),
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle:
    mock_handle.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, llm_request
    ):
      events.append(event)

    assert len(events) == 1
    mock_handle.assert_called_once()
    args, _ = mock_handle.call_args
    tools_dict = args[2]
    assert TRANSFER_TOOL_NAME not in tools_dict
    assert MOCK_TOOL_NAME in tools_dict


@pytest.mark.asyncio
async def test_request_confirmation_processor_finds_user_confirmation_in_default_branch():
  """Processor finds user confirmation in default branch when agent is in child branch.

  Setup:
    - Agent in 'child_branch'.
    - RequestConfirmation event in 'child_branch'.
    - User response event in default branch (None).
  Act: Run request_processor.
  Assert: Processor finds the response and triggers tool execution.
  """
  # Arrange
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  # Set branch for the agent context
  invocation_context.branch = "child_branch"
  llm_request = LlmRequest()

  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )

  # Add original tool call to history
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          branch="child_branch",
          content=types.Content(
              parts=[types.Part(function_call=original_function_call)]
          ),
      )
  )

  tool_confirmation = ToolConfirmation(confirmed=False, hint="test hint")
  tool_confirmation_args = {
      "originalFunctionCall": original_function_call.model_dump(
          exclude_none=True, by_alias=True
      ),
      "toolConfirmation": tool_confirmation.model_dump(
          by_alias=True, exclude_none=True
      ),
  }

  # Event with the request for confirmation (in child branch)
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          branch="child_branch",
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=tool_confirmation_args,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  )
              ]
          ),
      )
  )

  # Event with the user's confirmation (in default branch, branch=None)
  user_confirmation = ToolConfirmation(confirmed=True)
  invocation_context.session.events.append(
      Event(
          author="user",
          branch=None,
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": user_confirmation.model_dump_json()
                          },
                      )
                  )
              ]
          ),
      )
  )

  expected_event = Event(
      author="agent",
      branch="child_branch",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"result": "Mock tool result with test"},
                  )
              )
          ]
      ),
  )

  # Act & Assert
  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, llm_request
    ):
      events.append(event)

    assert len(events) == 1
    assert events[0] == expected_event


@pytest.mark.asyncio
async def test_request_confirmation_processor_dynamic_success():
  """Test successful processing of dynamic tool confirmation (require_confirmation=False)."""
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=False)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )

  # 1. Event with the original tool call
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[types.Part(function_call=original_function_call)]
          ),
      )
  )

  # 2. Event with the tool's response requesting confirmation dynamically.
  # This event needs to have actions.requested_tool_confirmations.
  tool_confirmation_request = ToolConfirmation(
      confirmed=False, hint="dynamic hint"
  )
  original_response_event = Event(
      author="user",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"status": "waiting_for_confirm"},
                  )
              )
          ]
      ),
      actions=EventActions(
          requested_tool_confirmations={
              MOCK_FUNCTION_CALL_ID: tool_confirmation_request
          }
      ),
  )
  invocation_context.session.events.append(original_response_event)

  # 3. Confirmation request event from the agent to the client.
  tool_confirmation_args = {
      "originalFunctionCall": original_function_call.model_dump(
          exclude_none=True, by_alias=True
      ),
      "toolConfirmation": tool_confirmation_request.model_dump(
          by_alias=True, exclude_none=True
      ),
  }
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=tool_confirmation_args,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  )
              ]
          ),
      )
  )

  # 4. Event with the user's confirmation response.
  user_confirmation = ToolConfirmation(confirmed=True)
  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": user_confirmation.model_dump_json()
                          },
                      )
                  )
              ]
          ),
      )
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"result": "Mock tool result with test"},
                  )
              )
          ]
      ),
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, llm_request
    ):
      events.append(event)

    assert len(events) == 1
    assert events[0] == expected_event

    mock_handle_function_call_list_async.assert_called_once()
    args, _ = mock_handle_function_call_list_async.call_args

    assert list(args[1]) == [original_function_call]  # function_calls
    assert args[3] == {MOCK_FUNCTION_CALL_ID}  # tools_to_confirm
    assert (
        args[4][MOCK_FUNCTION_CALL_ID] == user_confirmation
    )  # tool_confirmation_dict


@pytest.mark.parametrize(
    "tools, original_args, confirmation_args, expected_exception_match",
    [
        (
            [],
            {"param1": "test"},
            {"param1": "test"},
            "is not registered",
        ),
        (
            [FunctionTool(mock_tool, require_confirmation=False)],
            {"param1": "test"},
            {"param1": "test"},
            "does not require confirmation",
        ),
        (
            [FunctionTool(mock_tool, require_confirmation=True)],
            {"param1": "test"},
            {"param1": "tampered"},
            "arguments mismatch",
        ),
    ],
)
@pytest.mark.asyncio
async def test_request_confirmation_processor_rejections(
    tools, original_args, confirmation_args, expected_exception_match
):
  """Test various validation rejections in request confirmation processor."""
  agent = LlmAgent(name="test_agent", tools=tools)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args=original_args, id=MOCK_FUNCTION_CALL_ID
  )

  # 1. Event with the original tool call
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[types.Part(function_call=original_function_call)]
          ),
      )
  )

  # 2. Confirmation request event from the agent to the client.
  confirmation_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args=confirmation_args, id=MOCK_FUNCTION_CALL_ID
  )
  tool_confirmation = ToolConfirmation(confirmed=False, hint="test hint")
  tool_confirmation_args = {
      "originalFunctionCall": confirmation_function_call.model_dump(
          exclude_none=True, by_alias=True
      ),
      "toolConfirmation": tool_confirmation.model_dump(
          by_alias=True, exclude_none=True
      ),
  }

  invocation_context.session.events.append(
      Event(
          author=agent.name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=tool_confirmation_args,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  )
              ]
          ),
      )
  )

  # 3. Event with the user's confirmation response.
  user_confirmation = ToolConfirmation(confirmed=True)
  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": user_confirmation.model_dump_json()
                          },
                      )
                  )
              ]
          ),
      )
  )

  with pytest.raises(ValueError, match=expected_exception_match):
    async for _ in request_processor.run_async(invocation_context, llm_request):
      pass


def _build_consumed_dynamic_confirmation_events(
    agent_name: str,
) -> list[Event]:
  """Builds a session where a dynamic confirmation was already acted on.

  Reproduces the state the processor sees on the *second* LLM step of a turn:
  a tool was gated at runtime by a policy plugin, the user approved, the
  processor re-executed the tool, and the model then made one more tool call —
  which sends the flow through preprocessing again while the approval is still
  the last user event.

  Args:
    agent_name: Author to use for the agent-authored events.

  Returns:
    The session events, in order.
  """
  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )
  tool_confirmation_request = ToolConfirmation(
      confirmed=False, hint="dynamic hint"
  )
  return [
      # 1. The model calls the tool.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[types.Part(function_call=original_function_call)]
          ),
      ),
      # 2. The tool is gated at runtime and requests confirmation.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=MOCK_TOOL_NAME,
                          id=MOCK_FUNCTION_CALL_ID,
                          response={"status": "waiting_for_confirm"},
                      )
                  )
              ]
          ),
          actions=EventActions(
              requested_tool_confirmations={
                  MOCK_FUNCTION_CALL_ID: tool_confirmation_request
              }
          ),
      ),
      # 3. ADK asks the client to confirm.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          args={
                              "originalFunctionCall": (
                                  original_function_call.model_dump(
                                      exclude_none=True, by_alias=True
                                  )
                              ),
                              "toolConfirmation": (
                                  tool_confirmation_request.model_dump(
                                      by_alias=True, exclude_none=True
                                  )
                              ),
                          },
                      )
                  )
              ]
          ),
      ),
      # 4. The user approves.
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": (
                                  ToolConfirmation(
                                      confirmed=True
                                  ).model_dump_json()
                              )
                          },
                      )
                  )
              ]
          ),
      ),
      # 5. The processor re-executed the tool. Note this response carries no
      # `requested_tool_confirmations`.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=MOCK_TOOL_NAME,
                          id=MOCK_FUNCTION_CALL_ID,
                          response={"result": "Mock tool result with test"},
                      )
                  )
              ]
          ),
      ),
      # 6. The model makes one more tool call, forcing another LLM step.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name="another_tool", id="another_function_call_id"
                      )
                  )
              ]
          ),
      ),
  ]


@pytest.mark.asyncio
async def test_request_confirmation_processor_consumed_dynamic_confirmation_is_noop():
  """A dynamic confirmation already acted on must not be processed again."""
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=False)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_consumed_dynamic_confirmation_events(agent.name)
  )

  events = []
  async for event in request_processor.run_async(
      invocation_context, LlmRequest()
  ):
    events.append(event)

  assert not events


@pytest.mark.asyncio
async def test_request_confirmation_processor_consumed_confirmation_ignores_deregistered_tool():
  """A consumed confirmation must not fail when the toolset has moved on.

  Toolsets are resolved per step, so a tool present when the user approved can
  be gone by the next step (e.g. a disconnected MCP toolset). That must not
  abort the invocation.
  """
  agent = LlmAgent(name="test_agent", tools=[])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_consumed_dynamic_confirmation_events(agent.name)
  )

  events = []
  async for event in request_processor.run_async(
      invocation_context, LlmRequest()
  ):
    events.append(event)

  assert not events


@pytest.mark.asyncio
async def test_request_confirmation_processor_consumed_confirmation_skips_revalidation():
  """A consumed confirmation must not re-invoke `check_require_confirmation`.

  It is a user-overridable hook that may be expensive or have side effects, so
  it must not run once per LLM step for the rest of the turn.
  """
  check_require_confirmation_calls = []

  class _CountingFunctionTool(FunctionTool):

    async def check_require_confirmation(self, args, tool_context) -> bool:
      check_require_confirmation_calls.append(args)
      return False

  agent = LlmAgent(
      name="test_agent",
      tools=[_CountingFunctionTool(mock_tool, require_confirmation=False)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_consumed_dynamic_confirmation_events(agent.name)
  )

  async for _ in request_processor.run_async(invocation_context, LlmRequest()):
    pass

  assert not check_require_confirmation_calls


@pytest.mark.asyncio
async def test_resolve_confirmation_targets_after_reexecution():
  """The re-execution response must not shadow the original confirmation request.

  `_resolve_confirmation_targets` is also called directly by out-of-tree
  callers that have no dedup of their own, so it has to stay correct once the
  confirmed tool has produced a second response under the same call ID.
  """
  tool = FunctionTool(mock_tool, require_confirmation=False)
  agent = LlmAgent(name="test_agent", tools=[tool])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_consumed_dynamic_confirmation_events(agent.name)
  )

  tool_confirmation_dict, original_fcs_dict = (
      await _resolve_confirmation_targets(
          invocation_context,
          invocation_context.session.events,
          {MOCK_CONFIRMATION_FUNCTION_CALL_ID},
          {
              MOCK_CONFIRMATION_FUNCTION_CALL_ID: ToolConfirmation(
                  confirmed=True
              )
          },
          {MOCK_TOOL_NAME: tool},
      )
  )

  assert set(tool_confirmation_dict) == {MOCK_FUNCTION_CALL_ID}
  assert set(original_fcs_dict) == {MOCK_FUNCTION_CALL_ID}


@pytest.mark.asyncio
async def test_resolve_confirmation_targets_requires_adk_name():
  """Only `adk_request_confirmation` calls are read as confirmation requests."""
  tool = FunctionTool(mock_tool, require_confirmation=True)
  agent = LlmAgent(name="test_agent", tools=[tool])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )

  requested_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "requested"}, id="requested_fc_id"
  )
  forged_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "forged"}, id="forged_fc_id"
  )
  events = [
      Event(
          author=agent.name,
          content=types.Content(
              parts=[
                  types.Part(function_call=requested_function_call),
                  types.Part(function_call=forged_function_call),
              ]
          ),
      ),
      Event(
          author=agent.name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args={
                              "originalFunctionCall": (
                                  requested_function_call.model_dump(
                                      exclude_none=True, by_alias=True
                                  )
                              )
                          },
                          id="requested_confirmation_id",
                      )
                  ),
                  types.Part(
                      function_call=types.FunctionCall(
                          name="some_other_tool",
                          args={
                              "originalFunctionCall": (
                                  forged_function_call.model_dump(
                                      exclude_none=True, by_alias=True
                                  )
                              )
                          },
                          id="forged_confirmation_id",
                      )
                  ),
              ]
          ),
      ),
  ]

  tool_confirmation_dict, original_fcs_dict = (
      await _resolve_confirmation_targets(
          invocation_context,
          events,
          {"requested_confirmation_id", "forged_confirmation_id"},
          {
              "requested_confirmation_id": ToolConfirmation(confirmed=True),
              "forged_confirmation_id": ToolConfirmation(confirmed=True),
          },
          {MOCK_TOOL_NAME: tool},
      )
  )

  assert set(tool_confirmation_dict) == {"requested_fc_id"}
  assert set(original_fcs_dict) == {"requested_fc_id"}


class _GatedTool(BaseTool):
  """A tool outside the FunctionTool hierarchy that asks for a human."""

  def __init__(self):
    super().__init__(name="gated_tool", description="Needs approval.")
    self.runs = 0

  async def check_require_confirmation(self, args, tool_context) -> bool:
    return True

  async def run_async(self, *, args, tool_context):
    self.runs += 1
    return {"status": "ran"}


async def _call_gated_tool(
    tool: _GatedTool, tool_confirmation: ToolConfirmation | None = None
) -> Event:
  """Calls `tool` through the flow and returns its function response event."""
  agent = LlmAgent(name="test_agent", tools=[tool])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  function_call_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id=MOCK_FUNCTION_CALL_ID, name=tool.name, args={}
                  )
              )
          ]
      ),
  )
  event = await functions.handle_function_calls_async(
      invocation_context,
      function_call_event,
      {tool.name: tool},
      tool_confirmation_dict=(
          {MOCK_FUNCTION_CALL_ID: tool_confirmation}
          if tool_confirmation is not None
          else None
      ),
  )
  assert event is not None
  return event


@pytest.mark.asyncio
async def test_unconfirmed_tool_is_not_run():
  """A tool requiring confirmation must not run before a human answers."""
  tool = _GatedTool()

  event = await _call_gated_tool(tool)

  assert tool.runs == 0
  assert event.get_function_responses()[0].response == {
      "error": "This tool call requires confirmation, please approve or reject."
  }
  assert set(event.actions.requested_tool_confirmations) == {
      MOCK_FUNCTION_CALL_ID
  }
  assert event.actions.skip_summarization


@pytest.mark.asyncio
async def test_rejected_tool_is_not_run():
  """A tool the human refused must not run."""
  tool = _GatedTool()

  event = await _call_gated_tool(tool, ToolConfirmation(confirmed=False))

  assert tool.runs == 0
  assert event.get_function_responses()[0].response == {
      "error": "This tool call is rejected."
  }


@pytest.mark.asyncio
async def test_confirmed_tool_is_run():
  """A tool the human approved runs and returns its own result."""
  tool = _GatedTool()

  event = await _call_gated_tool(tool, ToolConfirmation(confirmed=True))

  assert tool.runs == 1
  assert event.get_function_responses()[0].response == {"status": "ran"}


@pytest.mark.asyncio
async def test_tool_answering_the_hook_with_a_non_bool_is_run():
  """A hook that answers with anything but True must not hold the call.

  An autospecced tool answers it with a truthy mock, so gating on truthiness
  strands every test that drives a mocked tool through the flow.
  """
  tool = create_autospec(BaseTool, instance=True)
  tool.name = "mocked_tool"
  tool.description = "Answers the hook with a mock."
  tool.run_async.return_value = {"status": "ran"}
  agent = LlmAgent(name="test_agent")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  function_call_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id=MOCK_FUNCTION_CALL_ID, name=tool.name, args={}
                  )
              )
          ]
      ),
  )

  event = await functions.handle_function_calls_async(
      invocation_context, function_call_event, {tool.name: tool}
  )

  tool.run_async.assert_awaited_once()
  assert event is not None
  assert event.get_function_responses()[0].response == {"status": "ran"}


@pytest.mark.asyncio
async def test_request_confirmation_processor_skips_events_authored_by_other_agent():
  """Test that confirmation requests authored by another agent are skipped."""
  agent = LlmAgent(name="current_agent", tools=[mock_tool])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  llm_request = LlmRequest()

  # A confirmation request authored by another agent (e.g., sub-agent or remote agent),
  # with no prior function call from current_agent in history.
  other_agent_name = "other_agent"
  tool_confirmation = ToolConfirmation(confirmed=False, hint="other hint")
  tool_confirmation_args = {
      "originalFunctionCall": {
          "id": "remote_fc_123",
          "name": "remote_tool",
          "args": {"key": "value"},
      },
      "toolConfirmation": tool_confirmation.model_dump(
          by_alias=True, exclude_none=True
      ),
  }

  invocation_context.session.events.append(
      Event(
          author=other_agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=tool_confirmation_args,
                          id="remote_confirm_123",
                      )
                  )
              ]
          ),
      )
  )

  # User confirms the request
  user_confirmation = ToolConfirmation(confirmed=True)
  invocation_context.session.events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id="remote_confirm_123",
                          response={
                              "response": user_confirmation.model_dump_json()
                          },
                      )
                  )
              ]
          ),
      )
  )

  events = []
  async for event in request_processor.run_async(
      invocation_context, llm_request
  ):
    events.append(event)

  # Current agent should skip the other agent's confirmation request without error.
  assert not events


def _build_claimed_confirmation_events(
    agent_name: str,
    *,
    duplicate_approval: bool,
) -> list[Event]:
  """Builds a session where another request already claimed the approval.

  Reproduces the state a second replica sees when it loads the session while
  the first replica's tool is still running: the user approved, the first
  replica stored a claim for the confirmed call, and (when
  ``duplicate_approval`` is set) the same confirmation arrived again as the
  last user event, as after a client retry.

  Args:
    agent_name: Author to use for the agent-authored events.
    duplicate_approval: Whether the confirmation is answered a second time
      by a later user event.

  Returns:
    The session events, in order.
  """
  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )
  tool_confirmation_args = {
      "originalFunctionCall": original_function_call.model_dump(
          exclude_none=True, by_alias=True
      ),
      "toolConfirmation": (
          ToolConfirmation(confirmed=False, hint="test hint").model_dump(
              by_alias=True, exclude_none=True
          )
      ),
  }
  user_approval = Event(
      author="user",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                      id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      response={
                          "response": (
                              ToolConfirmation(confirmed=True).model_dump_json()
                          )
                      },
                  )
              )
          ]
      ),
  )
  events = [
      # 1. The model calls the tool.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[types.Part(function_call=original_function_call)]
          ),
      ),
      # 2. ADK asks the client to confirm.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=tool_confirmation_args,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  )
              ]
          ),
      ),
      # 3. The user approves.
      user_approval,
      # 4. Another request claims the confirmed call before running it.
      Event(
          author=agent_name,
          custom_metadata={CONFIRMATION_CLAIM_KEY: [MOCK_FUNCTION_CALL_ID]},
      ),
  ]
  if duplicate_approval:
    # 5. The same confirmation arrives again, as after a client retry.
    events.append(user_approval)
  return events


@pytest.mark.asyncio
async def test_request_confirmation_processor_claim_consumes_confirmation():
  """A claimed confirmation must not run the tool again.

  A second request carrying the same confirmation loads the session while
  the first request's tool is still running. The claim stored by the first
  request consumes the confirmation, so the second request ends its turn
  without re-running the tool.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_claimed_confirmation_events(agent.name, duplicate_approval=True)
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert not events
    assert invocation_context.end_invocation is True
    mock_handle_function_call_list_async.assert_not_called()


@pytest.mark.asyncio
async def test_request_confirmation_processor_claim_in_current_turn_keeps_turn_open():
  """A claim stored in the current turn does not end the invocation.

  When the claim sits after the last user event, the tool was claimed by this
  turn and the turn must continue (for example, so the model can answer once
  the tool result lands), matching the existing function-response rule.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_claimed_confirmation_events(agent.name, duplicate_approval=False)
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert not events
    assert invocation_context.end_invocation is False
    mock_handle_function_call_list_async.assert_not_called()


async def _agent_context(
    *tool_fns: Callable[..., Any],
) -> tuple[LlmAgent, InvocationContext]:
  """Builds a test agent with confirmation-gated tools and a context."""
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(fn, require_confirmation=True) for fn in tool_fns],
  )
  return agent, await testing_utils.create_invocation_context(agent=agent)


async def _two_call_context() -> tuple[LlmAgent, InvocationContext]:
  """Builds a two-tool agent and context with two confirmed calls."""
  agent, invocation_context = await _agent_context(mock_tool, mock_tool_2)
  invocation_context.session.events.extend(
      _build_two_call_confirmation_events(agent.name)
  )
  return agent, invocation_context


def _two_call_confirmations() -> dict[str, ToolConfirmation]:
  """Confirms both calls of a two-call approval."""
  return {
      MOCK_CONFIRMATION_FUNCTION_CALL_ID: ToolConfirmation(confirmed=True),
      MOCK_CONFIRMATION_FUNCTION_CALL_ID_2: ToolConfirmation(confirmed=True),
  }


def _remaining_two_call_confirmations(
    *extra_events: Event,
) -> dict[str, ToolConfirmation]:
  """Drops consumed confirmations from a two-call approval plus events."""
  events = _build_two_call_confirmation_events("test_agent")
  events.extend(extra_events)
  remaining, _ = _drop_consumed_confirmations(
      events, _two_call_confirmations(), 3
  )
  return remaining


def _function_response_event(
    author: str, *responses: tuple[str, str, Any]
) -> Event:
  """Builds an event carrying one response per (tool name, call id, result)."""
  return Event(
      author=author,
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=name, id=fc_id, response={"result": result}
                  )
              )
              for name, fc_id, result in responses
          ]
      ),
  )


def _error_with_kept_event(error: Exception, kept_event: Event) -> Exception:
  """Stashes a completed response event on an error, as the batch does."""
  setattr(error, _KEPT_FUNCTION_RESPONSE_EVENT_ATTR, kept_event)
  return error


def _untagged_claim_event(agent_name: str, fc_id: str) -> Event:
  """Builds a claim event with no attempt tag, authored by the agent."""
  return Event(
      author=agent_name,
      custom_metadata={CONFIRMATION_CLAIM_KEY: [fc_id]},
  )


def _untagged_release_event(agent_name: str, fc_id: str) -> Event:
  """Builds a release event with no attempt tag, authored by the agent."""
  return Event(
      author=agent_name,
      custom_metadata={CONFIRMATION_CLAIM_RELEASE_KEY: [fc_id]},
  )


def _mock_handle_function_calls(**kwargs: Any) -> patch:
  """Patches the function-call handler the processor dispatches to."""
  return patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async",
      **kwargs,
  )


async def _run_processor(invocation_context: InvocationContext) -> list[Event]:
  """Runs the confirmation processor and collects the events it yields."""
  return [
      event
      async for event in request_processor.run_async(
          invocation_context, LlmRequest()
      )
  ]


async def _abandoned_first_yield(
    invocation_context: InvocationContext,
) -> Event:
  """Yields the processor's first event, then closes it mid-yield.

  The consumer abandons the yield after failing to append it: closing
  the generator runs the release logic without re-raising the tool error.
  """
  agen = request_processor.run_async(invocation_context, LlmRequest())
  yielded = await agen.__anext__()
  await agen.aclose()
  return yielded


def _stored_responses(
    events: list[Event], *fc_ids: str
) -> list[types.FunctionResponse]:
  """Returns the stored function responses for the given call ids."""
  return [
      response
      for event in events
      for response in event.get_function_responses()
      if response.id in fc_ids
  ]


def _stored_released_ids(events: list[Event]) -> list[str]:
  """Returns the call ids released by stored claim-release events."""
  return [
      fc_id
      for event in events
      for fc_id in (event.custom_metadata or {}).get(
          CONFIRMATION_CLAIM_RELEASE_KEY, []
      )
  ]


@pytest.mark.asyncio
async def test_request_confirmation_processor_released_claim_runs_tool_again():
  """A released claim does not consume the confirmation.

  The claimed tool call failed instead of producing a result, so the
  processor released the claim. A retried approval must run the tool
  again instead of being dropped as already consumed.
  """
  agent, invocation_context = await _agent_context(mock_tool)
  events = _build_claimed_confirmation_events(
      agent.name, duplicate_approval=True
  )
  events.append(_untagged_release_event(agent.name, MOCK_FUNCTION_CALL_ID))
  invocation_context.session.events.extend(events)

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = (
        _function_response_event(
            agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "ok")
        )
    )

    yielded = await _run_processor(invocation_context)

    assert len(yielded) == 1
    mock_handle_function_call_list_async.assert_called_once()


def _build_two_call_confirmation_events(agent_name: str) -> list[Event]:
  """Builds a session with two confirmed tool calls awaiting execution."""
  calls = [
      (
          MOCK_TOOL_NAME,
          MOCK_FUNCTION_CALL_ID,
          MOCK_CONFIRMATION_FUNCTION_CALL_ID,
          {"param1": "test"},
      ),
      (
          MOCK_TOOL_2_NAME,
          MOCK_FUNCTION_CALL_ID_2,
          MOCK_CONFIRMATION_FUNCTION_CALL_ID_2,
          {"param1": "test2"},
      ),
  ]
  events = [
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=name, args=args, id=fc_id
                      )
                  )
                  for name, fc_id, _, args in calls
              ]
          ),
      )
  ]
  for name, fc_id, confirmation_fc_id, args in calls:
    original_function_call = types.FunctionCall(name=name, args=args, id=fc_id)
    tool_confirmation_args = {
        "originalFunctionCall": original_function_call.model_dump(
            exclude_none=True, by_alias=True
        ),
        "toolConfirmation": (
            ToolConfirmation(confirmed=False, hint="test hint").model_dump(
                by_alias=True, exclude_none=True
            )
        ),
    }
    events.append(
        Event(
            author=agent_name,
            content=types.Content(
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                            args=tool_confirmation_args,
                            id=confirmation_fc_id,
                        )
                    )
                ]
            ),
        )
    )
  events.append(
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=confirmation_fc_id,
                          response={
                              "response": (
                                  ToolConfirmation(
                                      confirmed=True
                                  ).model_dump_json()
                              )
                          },
                      )
                  )
                  for _, _, confirmation_fc_id, _ in calls
              ]
          ),
      )
  )
  return events


@pytest.mark.asyncio
async def test_failed_yield_of_kept_result_persists_it_before_releasing_siblings():
  """A kept result whose yield fails is stored before failed calls release.

  The consumer abandons the kept-result yield after failing to append
  it. The completed call must not stay claimed with no durable response:
  the result is persisted directly, and only then is the failed
  sibling's claim released, so a retried approval runs the failed call
  again without re-running the completed one.
  """
  agent, invocation_context = await _two_call_context()

  kept_event = _function_response_event(
      agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "kept")
  )
  error = _error_with_kept_event(ValueError("tool 2 failed"), kept_event)

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.side_effect = error
    yielded = await _abandoned_first_yield(invocation_context)
    assert yielded is kept_event

  stored_events = invocation_context.session.events
  kept_responses = _stored_responses(stored_events, MOCK_FUNCTION_CALL_ID)
  assert len(kept_responses) == 1
  assert kept_responses[0].response == {"result": "kept"}
  assert _stored_released_ids(stored_events) == [MOCK_FUNCTION_CALL_ID_2]


@pytest.mark.asyncio
async def test_failed_yield_and_failed_recovery_keeps_failed_calls_claimed():
  """When the kept result cannot be stored either, nothing is released.

  The yield failed and persisting the result directly failed too, so
  releasing the failed sibling would leave the completed call claimed
  with no durable response. The failed call stays claimed until the
  completed call has a stored response.
  """
  agent, invocation_context = await _two_call_context()

  kept_event = _function_response_event(
      agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "kept")
  )
  error = _error_with_kept_event(ValueError("tool 2 failed"), kept_event)

  service = invocation_context.session_service
  real_append = service.append_event

  async def _append_failing_for_kept_result(session, event):
    # Only storing the kept result fails: the claim and a release still
    # store fine, so an unconditional release would land and fail the
    # test instead of being masked by the store failure.
    if any(
        response.id == MOCK_FUNCTION_CALL_ID
        for response in event.get_function_responses()
    ):
      raise RuntimeError("store down")
    return await real_append(session, event)

  with (
      _mock_handle_function_calls() as mock_handle_function_call_list_async,
      patch.object(
          service,
          "append_event",
          AsyncMock(side_effect=_append_failing_for_kept_result),
      ),
  ):
    mock_handle_function_call_list_async.side_effect = error
    yielded = await _abandoned_first_yield(invocation_context)
    assert yielded is kept_event

  stored_events = invocation_context.session.events
  assert not _stored_responses(stored_events, MOCK_FUNCTION_CALL_ID)
  assert not _stored_released_ids(stored_events)


@pytest.mark.asyncio
async def test_request_confirmation_processor_reclaim_after_release_consumes_again():
  """A claim stored after a release consumes the confirmation again.

  The retried approval claimed the call again, so a further duplicate
  approval must not run the tool a third time.
  """
  agent, invocation_context = await _agent_context(mock_tool)
  events = _build_claimed_confirmation_events(
      agent.name, duplicate_approval=True
  )
  events.append(_untagged_release_event(agent.name, MOCK_FUNCTION_CALL_ID))
  events.append(_untagged_claim_event(agent.name, MOCK_FUNCTION_CALL_ID))
  invocation_context.session.events.extend(events)

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    yielded = await _run_processor(invocation_context)

    assert not yielded
    assert invocation_context.end_invocation is False
    mock_handle_function_call_list_async.assert_not_called()


@pytest.mark.asyncio
async def test_request_confirmation_processor_claims_before_running_tool():
  """The processor stores a claim before re-executing a confirmed tool."""
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_claimed_confirmation_events(agent.name, duplicate_approval=False)[
          :3
      ]
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"result": "Mock tool result with test"},
                  )
              )
          ]
      ),
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert len(events) == 1
    assert events[0] == expected_event
    mock_handle_function_call_list_async.assert_called_once()

  stored_session = await invocation_context.session_service.get_session(
      app_name="test_app",
      user_id="test_user",
      session_id=invocation_context.session.id,
  )
  claim_events = [
      event
      for event in stored_session.events
      if (event.custom_metadata or {}).get(CONFIRMATION_CLAIM_KEY)
  ]
  assert len(claim_events) == 1
  assert claim_events[0].custom_metadata[CONFIRMATION_CLAIM_KEY] == [
      MOCK_FUNCTION_CALL_ID
  ]


@pytest.mark.asyncio
async def test_request_confirmation_processor_claim_conflict_with_consumed_reload_ends_invocation():
  """A stale claim append ends the turn when the reload shows it consumed.

  When another request claims the confirmed calls first, this request's
  claim append goes stale. The reload shows the claim in storage, so this
  request ends its turn without running the tool: the winning request runs
  it.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  history = _build_claimed_confirmation_events(
      agent.name, duplicate_approval=False
  )[:3]
  invocation_context.session.events.extend(history)

  # Mirror the history into the stored session, plus the claim another
  # request stored, so the reload sees the confirmation as consumed.
  service = invocation_context.session_service
  stored_session = await service.get_session(
      app_name="test_app",
      user_id="test_user",
      session_id=invocation_context.session.id,
  )
  for event in history:
    await service.append_event(stored_session, event)
  await service.append_event(
      stored_session,
      Event(
          author=agent.name,
          custom_metadata={CONFIRMATION_CLAIM_KEY: [MOCK_FUNCTION_CALL_ID]},
      ),
  )

  real_append = service.append_event
  calls = []

  async def _append_once(session, event):
    calls.append(event)
    if len(calls) == 1:
      raise StaleSessionError("stale")
    return await real_append(session, event)

  with (
      patch.object(
          service, "append_event", AsyncMock(side_effect=_append_once)
      ),
      patch(
          "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
      ) as mock_handle_function_call_list_async,
  ):
    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert not events
    assert invocation_context.end_invocation is True
    mock_handle_function_call_list_async.assert_not_called()
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_request_confirmation_processor_claim_conflict_with_unconsumed_reload_retries_claim():
  """A stale claim append retries when the reload shows it unconsumed.

  An unrelated event may have advanced the session instead of another
  claim, so a stale claim alone must not drop the approval: the processor
  reloads, finds the confirmation still unconsumed, and stores the claim.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  history = _build_claimed_confirmation_events(
      agent.name, duplicate_approval=False
  )[:3]
  invocation_context.session.events.extend(history)

  # Mirror the history into the stored session, without a claim, so the
  # reload shows the confirmation as still unconsumed.
  service = invocation_context.session_service
  stored_session = await service.get_session(
      app_name="test_app",
      user_id="test_user",
      session_id=invocation_context.session.id,
  )
  for event in history:
    await service.append_event(stored_session, event)

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"result": "Mock tool result with test"},
                  )
              )
          ]
      ),
  )

  real_append = service.append_event
  calls = []

  async def _append_once(session, event):
    calls.append(event)
    if len(calls) == 1:
      raise StaleSessionError("stale")
    return await real_append(session, event)

  with (
      patch.object(
          service, "append_event", AsyncMock(side_effect=_append_once)
      ),
      patch(
          "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
      ) as mock_handle_function_call_list_async,
  ):
    mock_handle_function_call_list_async.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert len(events) == 1
    assert events[0] == expected_event
    assert invocation_context.end_invocation is False
    mock_handle_function_call_list_async.assert_called_once()
    # The claim attempt, the retried claim, and the yielded result the
    # bare consumer never stored: the processor persists it itself.
    assert len(calls) == 3
    assert calls[2] == expected_event


@pytest.mark.asyncio
async def test_request_confirmation_processor_claim_on_user_event_is_ignored():
  """A claim key on a user-authored event must not suppress the tool.

  Claims are written by this module with the agent as author, so a claim
  carried by a user event can only be planted by the caller.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  history = _build_claimed_confirmation_events(
      agent.name, duplicate_approval=False
  )[:3]
  history[2].custom_metadata = {CONFIRMATION_CLAIM_KEY: [MOCK_FUNCTION_CALL_ID]}
  invocation_context.session.events.extend(history)

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = Event(
        author="agent",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name=MOCK_TOOL_NAME,
                        id=MOCK_FUNCTION_CALL_ID,
                        response={"result": "Mock tool result with test"},
                    )
                )
            ]
        ),
    )

    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert len(events) == 1
    mock_handle_function_call_list_async.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_claim", ["not-a-list", [123, None]])
async def test_request_confirmation_processor_malformed_claim_is_ignored(
    bad_claim,
):
  """A malformed claim value must not crash the scan or suppress the tool."""
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events.extend(
      _build_claimed_confirmation_events(agent.name, duplicate_approval=False)[
          :3
      ]
  )
  invocation_context.session.events.append(
      Event(
          author=agent.name,
          custom_metadata={CONFIRMATION_CLAIM_KEY: bad_claim},
      )
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = Event(
        author="agent",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name=MOCK_TOOL_NAME,
                        id=MOCK_FUNCTION_CALL_ID,
                        response={"result": "Mock tool result with test"},
                    )
                )
            ]
        ),
    )

    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert len(events) == 1
    mock_handle_function_call_list_async.assert_called_once()


@pytest.mark.asyncio
async def test_request_confirmation_processor_claim_is_durable_before_tool_runs():
  """The claim reaches storage before the tool runs, even when buffered.

  A session service that buffers writes must not let the tool start while
  the claim is still queued: a second replica would see no claim and run
  the tool too. The processor flushes the claim before dispatching.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  delegate = InMemorySessionService()
  session_service = BufferedSessionService(delegate)
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  invocation_context = InvocationContext(
      artifact_service=InMemoryArtifactService(),
      session_service=session_service,
      memory_service=InMemoryMemoryService(),
      plugin_manager=PluginManager([]),
      invocation_id="test_id",
      agent=agent,
      session=session,
      user_content=types.Content(role="user", parts=[]),
      run_config=RunConfig(),
  )
  invocation_context.session.events.extend(
      _build_claimed_confirmation_events(agent.name, duplicate_approval=False)[
          :3
      ]
  )

  claim_durable_at_tool_time = []

  async def _handle_function_calls(*args, **kwargs):
    stored_session = await delegate.get_session(
        app_name="test_app",
        user_id="test_user",
        session_id=session.id,
    )
    claim_durable_at_tool_time.append(
        any(
            (event.custom_metadata or {}).get(CONFIRMATION_CLAIM_KEY)
            for event in stored_session.events
        )
    )
    return Event(
        author="agent",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name=MOCK_TOOL_NAME,
                        id=MOCK_FUNCTION_CALL_ID,
                        response={"result": "Mock tool result with test"},
                    )
                )
            ]
        ),
    )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async",
      side_effect=_handle_function_calls,
  ) as mock_handle_function_call_list_async:
    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert len(events) == 1
    mock_handle_function_call_list_async.assert_called_once()

  assert claim_durable_at_tool_time == [True]
  await session_service.aclose()


def _build_two_tool_confirmation_events(agent_name: str) -> list[Event]:
  """Builds a session where the user approved two tools together."""
  original_function_call = types.FunctionCall(
      name=MOCK_TOOL_NAME, args={"param1": "test"}, id=MOCK_FUNCTION_CALL_ID
  )
  original_function_call_2 = types.FunctionCall(
      name=MOCK_TOOL_2_NAME,
      args={"param1": "test"},
      id=MOCK_FUNCTION_CALL_ID_2,
  )

  def _confirmation_args(original_function_call: types.FunctionCall):
    return {
        "originalFunctionCall": original_function_call.model_dump(
            exclude_none=True, by_alias=True
        ),
        "toolConfirmation": (
            ToolConfirmation(confirmed=False, hint="test hint").model_dump(
                by_alias=True, exclude_none=True
            )
        ),
    }

  return [
      # 1. The model calls both tools.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(function_call=original_function_call),
                  types.Part(function_call=original_function_call_2),
              ]
          ),
      ),
      # 2. ADK asks the client to confirm both.
      Event(
          author=agent_name,
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=_confirmation_args(original_function_call),
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                      )
                  ),
                  types.Part(
                      function_call=types.FunctionCall(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          args=_confirmation_args(original_function_call_2),
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID_2,
                      )
                  ),
              ]
          ),
      ),
      # 3. The user approves both.
      Event(
          author="user",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID,
                          response={
                              "response": (
                                  ToolConfirmation(
                                      confirmed=True
                                  ).model_dump_json()
                              )
                          },
                      )
                  ),
                  types.Part(
                      function_response=types.FunctionResponse(
                          name=functions.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                          id=MOCK_CONFIRMATION_FUNCTION_CALL_ID_2,
                          response={
                              "response": (
                                  ToolConfirmation(
                                      confirmed=True
                                  ).model_dump_json()
                              )
                          },
                      )
                  ),
              ]
          ),
      ),
  ]


@pytest.mark.asyncio
async def test_request_confirmation_processor_claim_conflict_runs_only_unclaimed_tool():
  """A partial claim dispatches only the calls the request still owns.

  One request approves two tools while another request claims one of
  them. The first request's claim conflicts; the reload shows one call
  already claimed, so it claims and runs only the other one.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[
          FunctionTool(mock_tool, require_confirmation=True),
          FunctionTool(mock_tool_2, require_confirmation=True),
      ],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  history = _build_two_tool_confirmation_events(agent.name)
  invocation_context.session.events.extend(history)

  # Mirror the history into the stored session, with a claim for the
  # first tool only, so the reload shows it as already claimed.
  service = invocation_context.session_service
  stored_session = await service.get_session(
      app_name="test_app",
      user_id="test_user",
      session_id=invocation_context.session.id,
  )
  for event in history:
    await service.append_event(stored_session, event)
  await service.append_event(
      stored_session,
      Event(
          author=agent.name,
          custom_metadata={CONFIRMATION_CLAIM_KEY: [MOCK_FUNCTION_CALL_ID]},
      ),
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_2_NAME,
                      id=MOCK_FUNCTION_CALL_ID_2,
                      response={"result": "Second mock tool result with test"},
                  )
              )
          ]
      ),
  )

  real_append = service.append_event
  calls = []

  async def _append_once(session, event):
    calls.append(event)
    if len(calls) == 1:
      raise StaleSessionError("stale")
    return await real_append(session, event)

  with (
      patch.object(
          service, "append_event", AsyncMock(side_effect=_append_once)
      ),
      patch(
          "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
      ) as mock_handle_function_call_list_async,
  ):
    mock_handle_function_call_list_async.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert len(events) == 1
    assert events[0] == expected_event
    assert invocation_context.end_invocation is False
    mock_handle_function_call_list_async.assert_called_once()
    function_calls = mock_handle_function_call_list_async.call_args.args[1]
    assert [call.id for call in function_calls] == [MOCK_FUNCTION_CALL_ID_2]
    assert mock_handle_function_call_list_async.call_args.args[3] == {
        MOCK_FUNCTION_CALL_ID_2
    }
    # The claim attempt, the retried claim for the unclaimed call, and
    # the yielded result the bare consumer never stored: the processor
    # persists it itself.
    assert len(calls) == 3
    assert calls[1].custom_metadata[CONFIRMATION_CLAIM_KEY] == [
        MOCK_FUNCTION_CALL_ID_2
    ]
    assert calls[2] == expected_event


@pytest.mark.asyncio
async def test_request_confirmation_processor_buffered_stale_flush_retries_claim(
    tmp_path,
):
  """A stale buffered flush retries the claim on a fresh session object.

  A buffering service rejects later writes on a session object whose
  queued write failed, so retrying on the same object never reaches
  storage. The processor reloads and retries on the freshly loaded
  session, and the tool runs only after the claim is durable.
  """
  agent = LlmAgent(
      name="test_agent",
      tools=[FunctionTool(mock_tool, require_confirmation=True)],
  )
  db_url = f"sqlite+aiosqlite:///{tmp_path}/buffered.db"
  delegate = DatabaseSessionService(db_url=db_url)
  session_service = BufferedSessionService(delegate)
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  invocation_context = InvocationContext(
      artifact_service=InMemoryArtifactService(),
      session_service=session_service,
      memory_service=InMemoryMemoryService(),
      plugin_manager=PluginManager([]),
      invocation_id="test_id",
      agent=agent,
      session=session,
      user_content=types.Content(role="user", parts=[]),
      run_config=RunConfig(),
  )
  history = _build_claimed_confirmation_events(
      agent.name, duplicate_approval=False
  )[:3]
  invocation_context.session.events.extend(history)

  # Mirror the history into storage so the reload re-checks against the
  # approval, then advance storage past this request with an unrelated
  # event from a second service on the same database, so the claim's
  # buffered persist goes stale.
  stored_session = await session_service.get_session(
      app_name="test_app",
      user_id="test_user",
      session_id=session.id,
  )
  for event in history:
    await session_service.append_event(stored_session, event)
  await session_service.flush_session(
      app_name="test_app",
      user_id="test_user",
      session_id=session.id,
  )

  other_service = DatabaseSessionService(db_url=db_url)
  other_session = await other_service.get_session(
      app_name="test_app",
      user_id="test_user",
      session_id=session.id,
  )
  await other_service.append_event(
      other_session,
      Event(
          author="user",
          content=types.Content(
              parts=[types.Part(text="unrelated")],
          ),
      ),
  )

  expected_event = Event(
      author="agent",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=MOCK_TOOL_NAME,
                      id=MOCK_FUNCTION_CALL_ID,
                      response={"result": "Mock tool result with test"},
                  )
              )
          ]
      ),
  )

  with patch(
      "google.adk.flows.llm_flows.functions.handle_function_call_list_async"
  ) as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = expected_event

    events = []
    async for event in request_processor.run_async(
        invocation_context, LlmRequest()
    ):
      events.append(event)

    assert len(events) == 1
    assert events[0] == expected_event
    assert invocation_context.end_invocation is False
    mock_handle_function_call_list_async.assert_called_once()

  stored_session = await delegate.get_session(
      app_name="test_app",
      user_id="test_user",
      session_id=session.id,
  )
  claim_events = [
      event
      for event in stored_session.events
      if (event.custom_metadata or {}).get(CONFIRMATION_CLAIM_KEY)
  ]
  assert len(claim_events) == 1
  assert claim_events[0].custom_metadata[CONFIRMATION_CLAIM_KEY] == [
      MOCK_FUNCTION_CALL_ID
  ]
  await session_service.aclose()


def _claim_event_for(
    fc_id: str, attempt_id: str, invocation_id: str = "invocation-1"
) -> Event:
  """Builds a claim event for one call under one attempt."""
  return Event(
      invocation_id=invocation_id,
      author="agent",
      custom_metadata={
          CONFIRMATION_CLAIM_KEY: [fc_id],
          CONFIRMATION_CLAIM_ATTEMPT_KEY: attempt_id,
      },
  )


def _release_event_for(fc_id: str, attempt_id: str | None = None) -> Event:
  """Builds a release event, optionally tagged with the attempt it cancels."""
  metadata = {CONFIRMATION_CLAIM_RELEASE_KEY: [fc_id]}
  if attempt_id is not None:
    metadata[CONFIRMATION_CLAIM_ATTEMPT_KEY] = attempt_id
  return Event(
      invocation_id="invocation-1",
      author="agent",
      custom_metadata=metadata,
  )


@pytest.mark.asyncio
async def test_release_cancels_only_the_claim_it_was_issued_for():
  """A release does not cancel a newer claim from another attempt.

  Replica A claimed the call and released it. Replica B reclaimed the
  call with an earlier clock, so B's claim sorts before A's release in
  load order. The old release must not cancel B's claim: B owns the
  call, so the confirmation still counts as consumed.
  """
  remaining = _remaining_two_call_confirmations(
      _claim_event_for(MOCK_FUNCTION_CALL_ID, "attempt-b"),
      _claim_event_for(MOCK_FUNCTION_CALL_ID, "attempt-a"),
      _release_event_for(MOCK_FUNCTION_CALL_ID, "attempt-a"),
  )

  assert MOCK_CONFIRMATION_FUNCTION_CALL_ID not in remaining


@pytest.mark.asyncio
async def test_matching_release_cancels_its_own_claim():
  """A release tagged with the claim's attempt cancels that claim."""
  remaining = _remaining_two_call_confirmations(
      _claim_event_for(MOCK_FUNCTION_CALL_ID, "attempt-a"),
      _release_event_for(MOCK_FUNCTION_CALL_ID, "attempt-a"),
  )

  assert MOCK_CONFIRMATION_FUNCTION_CALL_ID in remaining


@pytest.mark.asyncio
async def test_matching_release_before_claim_cancels_it():
  """A same-attempt release sorting before its claim cancels it.

  Storage order is not commit order under clock skew: a release from
  the same attempt cancels its claim at any position, so a claim whose
  release sorts before it does not consume the confirmation.
  """
  remaining = _remaining_two_call_confirmations(
      _release_event_for(MOCK_FUNCTION_CALL_ID, "attempt-a"),
      _claim_event_for(MOCK_FUNCTION_CALL_ID, "attempt-a"),
  )

  assert MOCK_CONFIRMATION_FUNCTION_CALL_ID in remaining


@pytest.mark.asyncio
async def test_legacy_release_without_attempt_cancels_claim():
  """A release written before attempt tagging still cancels the claim."""
  remaining = _remaining_two_call_confirmations(
      _claim_event_for(MOCK_FUNCTION_CALL_ID, "attempt-b"),
      _release_event_for(MOCK_FUNCTION_CALL_ID),
  )

  assert MOCK_CONFIRMATION_FUNCTION_CALL_ID in remaining


@pytest.mark.asyncio
async def test_all_completed_batch_with_failed_result_write_still_persists_result():
  """An all-completed batch still recovers its kept result.

  Both confirmed calls completed, so no call failed — but the runner
  could not store the kept result. Recovery must run even with no
  failed siblings: otherwise the approval stays consumed with no
  durable response.
  """
  agent, invocation_context = await _two_call_context()

  kept_event = _function_response_event(
      agent.name,
      (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "kept"),
      (MOCK_TOOL_2_NAME, MOCK_FUNCTION_CALL_ID_2, "kept-2"),
  )
  error = _error_with_kept_event(
      ValueError("after-tool callback failed"), kept_event
  )

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.side_effect = error
    yielded = await _abandoned_first_yield(invocation_context)
    assert yielded is kept_event

  stored_events = invocation_context.session.events
  kept_responses = _stored_responses(
      stored_events, MOCK_FUNCTION_CALL_ID, MOCK_FUNCTION_CALL_ID_2
  )
  assert len(kept_responses) == 2
  assert not _stored_released_ids(stored_events)


@pytest.mark.asyncio
async def test_completed_yield_skipped_by_partial_replacement_is_persisted():
  """A yielded kept result the runner skipped is persisted afterwards.

  The yield completed, but the runner never stored the event — an
  on_event replacement marked the response partial, so persistence was
  skipped while the generator resumed. A resumed yield is not proof of
  durability: the processor checks storage and persists the result
  itself, and only then releases the failed sibling.
  """
  agent, invocation_context = await _two_call_context()

  kept_event = _function_response_event(
      agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "kept")
  )
  error = _error_with_kept_event(ValueError("tool 2 failed"), kept_event)

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.side_effect = error
    agen = request_processor.run_async(invocation_context, LlmRequest())
    yielded = await agen.__anext__()
    assert yielded is kept_event
    # The consumer takes the event but never stores it, as when the
    # runner skips persistence for a partial replacement. Resuming the
    # generator re-raises the tool error after the release logic runs.
    with pytest.raises(ValueError, match="tool 2 failed"):
      await agen.__anext__()

  stored_events = invocation_context.session.events
  kept_responses = _stored_responses(stored_events, MOCK_FUNCTION_CALL_ID)
  assert len(kept_responses) == 1
  assert kept_responses[0].response == {"result": "kept"}
  assert _stored_released_ids(stored_events) == [MOCK_FUNCTION_CALL_ID_2]


@pytest.mark.asyncio
async def test_success_yield_skipped_by_partial_replacement_is_persisted():
  """A yielded success result the runner skipped is persisted afterwards.

  The success-path yield completed, but the runner never stored the
  event. The processor must not take a resumed yield as proof of
  durability: it checks storage and persists the result itself.
  """
  agent, invocation_context = await _two_call_context()

  result_event = _function_response_event(
      agent.name,
      (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "done"),
      (MOCK_TOOL_2_NAME, MOCK_FUNCTION_CALL_ID_2, "done-2"),
  )

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.return_value = result_event
    agen = request_processor.run_async(invocation_context, LlmRequest())
    yielded = await agen.__anext__()
    assert yielded is result_event
    # The consumer takes the event but never stores it, as when the
    # runner skips persistence for a partial replacement.
    with pytest.raises(StopAsyncIteration):
      await agen.__anext__()

  stored_events = invocation_context.session.events
  kept_responses = _stored_responses(
      stored_events, MOCK_FUNCTION_CALL_ID, MOCK_FUNCTION_CALL_ID_2
  )
  assert len(kept_responses) == 2


@pytest.mark.asyncio
async def test_claim_conflict_with_own_committed_claim_runs_tool():
  """A stale flush after the claim committed does not drop the approval.

  The claim's own write committed, but the flush reports a stale error
  recorded from an earlier write chain. The reload must recognize this
  attempt's own claim by its event id and attempt instead of treating
  the confirmation as claimed by another request.
  """
  agent, invocation_context = await _two_call_context()
  confirmations = _two_call_confirmations()
  service = invocation_context.session_service
  flush_calls = []

  async def _flush_once(**kwargs):
    flush_calls.append(1)
    if len(flush_calls) == 1:
      raise SessionPersistenceError("flush failed") from StaleSessionError(
          "stale"
      )

  with patch.object(
      service, "flush_session", AsyncMock(side_effect=_flush_once)
  ):
    owned = await _store_confirmation_claim(
        invocation_context,
        confirmations,
        [MOCK_FUNCTION_CALL_ID, MOCK_FUNCTION_CALL_ID_2],
    )

  assert owned == [MOCK_FUNCTION_CALL_ID, MOCK_FUNCTION_CALL_ID_2]


@pytest.mark.asyncio
async def test_release_retry_notices_already_stored_release():
  """A release whose first store committed is not stored twice.

  The release's own write committed, but the flush reports a stale
  error from an earlier write chain. The retry must notice the release
  is already durable instead of appending it again.
  """
  agent, invocation_context = await _agent_context()
  service = invocation_context.session_service
  real_append = service.append_event
  append_calls = []

  async def _append_recording(session, event):
    append_calls.append(event)
    return await real_append(session, event)

  flush_calls = []

  async def _flush_once(**kwargs):
    flush_calls.append(1)
    if len(flush_calls) == 1:
      raise SessionPersistenceError("flush failed") from StaleSessionError(
          "stale"
      )

  with (
      patch.object(
          service, "append_event", AsyncMock(side_effect=_append_recording)
      ),
      patch.object(
          service, "flush_session", AsyncMock(side_effect=_flush_once)
      ),
  ):
    await _release_confirmation_claim(
        invocation_context, [MOCK_FUNCTION_CALL_ID]
    )

  release_appends = [
      event
      for event in append_calls
      if (event.custom_metadata or {}).get(CONFIRMATION_CLAIM_RELEASE_KEY)
  ]
  assert len(release_appends) == 1


@pytest.mark.asyncio
async def test_persist_result_event_accepts_already_stored_result():
  """Recovery checks storage before attempting another write.

  Cancellation interrupted a flush after the result committed, so the
  result is already durable. Recovery must accept it instead of
  re-submitting the same id, which a database rejects as a uniqueness
  failure even though the response is stored.
  """
  agent, invocation_context = await _agent_context()
  service = invocation_context.session_service
  claim_event = _claim_event_for(
      MOCK_FUNCTION_CALL_ID,
      invocation_context.attempt_id,
      invocation_context.invocation_id,
  )
  await service.append_event(invocation_context.session, claim_event)
  result_event = _function_response_event(
      agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "done")
  )
  await service.append_event(invocation_context.session, result_event)
  append_calls = []

  async def _append_rejecting_duplicate(session, event):
    append_calls.append(event)
    raise SessionPersistenceError("duplicate key value")

  with patch.object(
      service,
      "append_event",
      AsyncMock(side_effect=_append_rejecting_duplicate),
  ):
    durable = await _persist_result_event(invocation_context, result_event)

  assert durable is True
  assert append_calls == []


@pytest.mark.asyncio
async def test_persist_result_event_refuses_when_claim_is_gone():
  """Recovery does not store a result for a claim this attempt lost.

  The fresh session shows no claim owned by this attempt, so the result
  is no longer ours to store: another attempt owns the call now, and
  storing our copy would race its result.
  """
  agent, invocation_context = await _agent_context()
  service = invocation_context.session_service
  result_event = _function_response_event(
      agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "done")
  )
  append_calls = []

  async def _append_recording(session, event):
    append_calls.append(event)
    return await service.append_event(session, event)

  with patch.object(
      service, "append_event", AsyncMock(side_effect=_append_recording)
  ):
    durable = await _persist_result_event(invocation_context, result_event)

  assert durable is False
  assert append_calls == []


@pytest.mark.asyncio
async def test_persist_result_event_refuses_when_claim_released_and_reclaimed():
  """Recovery does not store a result for a call this attempt released.

  This attempt claimed the call, released it when the tool failed, and
  another attempt reclaimed it. The old claim alone does not prove this
  attempt still owns the call: storing our result would race the new
  owner's.
  """
  agent, invocation_context = await _agent_context()
  service = invocation_context.session_service
  for event in [
      _claim_event_for(
          MOCK_FUNCTION_CALL_ID,
          invocation_context.attempt_id,
          invocation_context.invocation_id,
      ),
      _release_event_for(MOCK_FUNCTION_CALL_ID, invocation_context.attempt_id),
      _claim_event_for(
          MOCK_FUNCTION_CALL_ID,
          "attempt-other",
          invocation_context.invocation_id,
      ),
  ]:
    await service.append_event(invocation_context.session, event)
  result_event = _function_response_event(
      agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "done")
  )
  append_calls = []

  async def _append_recording(session, event):
    append_calls.append(event)
    return await service.append_event(session, event)

  with patch.object(
      service, "append_event", AsyncMock(side_effect=_append_recording)
  ):
    durable = await _persist_result_event(invocation_context, result_event)

  assert durable is False
  assert append_calls == []


@pytest.mark.asyncio
async def test_started_long_running_call_is_not_released_when_sibling_fails():
  """A started long-running call keeps its claim when a sibling fails.

  The long-running call returned nothing, so the batch has no response
  event for it — but it already started, and its real response arrives
  later. Releasing its claim would let a retried approval run it again
  while the first run is still going. Only the failed sibling's claim
  is released.
  """
  from google.adk.flows.llm_flows.tools._batch_executor import _STARTED_FUNCTION_CALL_IDS_ATTR

  agent, invocation_context = await _two_call_context()

  error = ValueError("tool 2 failed")
  setattr(
      error,
      _STARTED_FUNCTION_CALL_IDS_ATTR,
      {MOCK_FUNCTION_CALL_ID},
  )

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.side_effect = error
    with pytest.raises(ValueError, match="tool 2 failed"):
      async for _ in request_processor.run_async(
          invocation_context, LlmRequest()
      ):
        pass

  stored_events = invocation_context.session.events
  assert _stored_released_ids(stored_events) == [MOCK_FUNCTION_CALL_ID_2]


async def test_child_cancelled_batch_recovers_kept_result():
  """A callback cancelling itself does not lose the confirmed batch.

  The batch raises CancelledError from a child while the invocation
  itself was not cancelled. The confirmation flow harvests the kept
  result, persists it, and releases only the failed call's claim — and
  the cancellation still unwinds as a CancelledError, so the runner
  swallows it as before.
  """
  agent, invocation_context = await _two_call_context()

  kept_event = _function_response_event(
      agent.name, (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "kept")
  )
  error = _error_with_kept_event(asyncio.CancelledError(), kept_event)

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.side_effect = error
    yielded = []
    with pytest.raises(asyncio.CancelledError):
      async for event in request_processor.run_async(
          invocation_context, LlmRequest()
      ):
        yielded.append(event)

  assert yielded and yielded[0] is kept_event

  stored_events = invocation_context.session.events
  assert _stored_responses(stored_events, MOCK_FUNCTION_CALL_ID)
  assert _stored_released_ids(stored_events) == [MOCK_FUNCTION_CALL_ID_2]


@pytest.mark.asyncio
async def test_confirmed_batch_clears_read_baseline():
  """A confirmed batch drops its read baseline when it finishes.

  The baseline belongs to the batch alone: a later event's rebase must
  compare against its own read, not this batch's. Without the clear, a
  later stale write in the same invocation would be rebased against the
  old snapshot and lose this invocation's own durable movement.
  """
  agent, invocation_context = await _two_call_context()
  invocation_context.session.state["x"] = 0
  success_event = _function_response_event(
      agent.name,
      (MOCK_TOOL_NAME, MOCK_FUNCTION_CALL_ID, "done"),
      (MOCK_TOOL_2_NAME, MOCK_FUNCTION_CALL_ID_2, "done-2"),
  )
  seen_baselines = []

  async def _handle(invocation_context, *args, **kwargs):
    seen_baselines.append(
        get_confirmation_read_baseline(invocation_context.session)
    )
    return success_event

  with _mock_handle_function_calls() as mock_handle_function_call_list_async:
    mock_handle_function_call_list_async.side_effect = _handle
    events = await _run_processor(invocation_context)

  assert seen_baselines == [{"x": 0}]
  assert len(events) == 1
  assert get_confirmation_read_baseline(invocation_context.session) is None
