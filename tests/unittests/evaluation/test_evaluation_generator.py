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

import asyncio
import builtins
import contextlib
from types import SimpleNamespace
from typing import AsyncGenerator
import warnings

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import Agent
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.apps.app import App
from google.adk.evaluation import evaluation_generator as evaluation_generator_module
from google.adk.evaluation._efficiency_evaluators import InferenceCallCountV1Evaluator
from google.adk.evaluation._efficiency_evaluators import TimeToFirstResponseTokenV1Evaluator
from google.adk.evaluation._efficiency_evaluators import TokenUsageV1Evaluator
from google.adk.evaluation.app_details import AgentDetails
from google.adk.evaluation.app_details import AppDetails
from google.adk.evaluation.conversation_scenarios import ConversationScenario
from google.adk.evaluation.eval_case import EvalCase
from google.adk.evaluation.eval_case import get_all_tool_calls
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import SessionInput
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.evaluation_generator import _LiveSession
from google.adk.evaluation.evaluation_generator import _send_audio_to_live
from google.adk.evaluation.evaluation_generator import EvaluationGenerator
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.request_intercepter_plugin import _RequestIntercepterPlugin
from google.adk.evaluation.simulation.llm_backed_user_simulator import LlmBackedUserSimulator
from google.adk.evaluation.simulation.llm_backed_user_simulator import LlmBackedUserSimulatorConfig
from google.adk.evaluation.simulation.static_user_simulator import StaticUserSimulator
from google.adk.evaluation.simulation.user_simulator import BaseUserSimulatorConfig
from google.adk.evaluation.simulation.user_simulator import NextUserMessage
from google.adk.evaluation.simulation.user_simulator import Status as UserSimulatorStatus
from google.adk.evaluation.simulation.user_simulator import UserSimulator
from google.adk.events._internal_metadata import INTERNAL_METADATA_PREFIX
from google.adk.events._internal_metadata import RESTORED_EVENT_KEY
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.flows.llm_flows.base_llm_flow import BaseLlmFlow
from google.adk.live import _live_llm_flow
from google.adk.live._context_updater import ContextUpdater
from google.adk.live.live_request_queue import LiveRequestQueue
from google.adk.models.base_llm import BaseLlm
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.adk.models.gemini_llm_connection import GeminiLlmConnection
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins._tool_call_integrity_plugin import ToolCallIntegrityPlugin
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.tool_context import ToolContext
from google.adk.utils.streaming_utils import StreamingResponseAggregator
from google.genai import types
from pydantic import Field
import pytest

from tests.unittests import testing_utils


def _build_event(
    author: str,
    parts: list[types.Part],
    invocation_id: str,
    *,
    role: str | None = None,
) -> Event:
  """Builds an Event object with specified parts."""

  return Event(
      author=author,
      content=types.Content(
          role=role or ("user" if author == "user" else "model"),
          parts=parts,
      ),
      invocation_id=invocation_id,
  )


def _build_transcription_event(
    author: str,
    text: str,
    invocation_id: str,
    *,
    partial: bool,
    is_input: bool = False,
) -> Event:
  """Builds a transcription-bearing Event (text in *_transcription, no content)."""

  transcription = types.Transcription(text=text)
  return Event(
      author=author,
      invocation_id=invocation_id,
      input_transcription=transcription if is_input else None,
      output_transcription=None if is_input else transcription,
      partial=partial,
  )


class TestConvertEventsToEvalInvocation:
  """Test cases for EvaluationGenerator.convert_events_to_eval_invocations method."""

  def test_convert_events_to_eval_invocations_empty(
      self,
  ):
    """Tests conversion with an empty list of events."""
    invocations = EvaluationGenerator.convert_events_to_eval_invocations([])
    assert invocations == []

  def test_convert_single_turn_text_only(
      self,
  ):
    """Tests a single turn with a text response."""
    events = [
        _build_event("user", [types.Part(text="Hello")], "inv1"),
        _build_event("agent", [types.Part(text="Hi there!")], "inv1"),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 1
    invocation = invocations[0]
    assert invocation.invocation_id == "inv1"
    assert invocation.user_content.parts[0].text == "Hello"
    assert invocation.final_response.parts[0].text == "Hi there!"
    # The final-response event is kept so that its efficiency metadata
    # survives, but its text is dropped to avoid duplicating the final
    # response for judges that read the intermediate events.
    events = invocation.intermediate_data.invocation_events
    assert len(events) == 1
    assert events[0].content is None

  def test_convert_keeps_text_response_over_trailing_audio(
      self,
  ):
    """A text response is kept over trailing audio-only events of the turn."""
    events = [
        _build_event("user", [types.Part(text="Hi")], "inv1"),
        _build_event("agent", [types.Part(text="Hello there.")], "inv1"),
        _build_event(
            "agent",
            [
                types.Part(
                    inline_data=types.Blob(
                        mime_type="audio/pcm", data=b"fake-audio"
                    )
                )
            ],
            "inv1",
        ),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 1
    invocation = invocations[0]
    assert invocation.final_response.parts[0].text == "Hello there."
    intermediate = invocation.intermediate_data.invocation_events
    assert len(intermediate) == 2
    # The text event is the final response: kept in order, without its text.
    assert intermediate[0].content is None
    assert intermediate[1].content.parts[0].inline_data.data == b"fake-audio"

  def test_convert_single_turn_tool_call(
      self,
  ):
    """Tests a single turn with a tool call."""
    events = [
        _build_event("user", [types.Part(text="what is the weather?")], "inv1"),
        _build_event(
            "agent",
            [
                types.Part(
                    function_call=types.FunctionCall(
                        name="get_weather", args={}
                    )
                )
            ],
            "inv1",
        ),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 1
    invocation = invocations[0]
    assert invocation.user_content.parts[0].text == "what is the weather?"
    assert invocation.final_response is None
    events = invocation.intermediate_data.invocation_events
    assert len(events) == 1
    assert events[0].author == "agent"
    assert events[0].content.parts[0].function_call.name == "get_weather"

  def test_convert_single_turn_tool_and_text_response(
      self,
  ):
    """Tests a single turn with a tool call and a final text response."""
    events = [
        _build_event("user", [types.Part(text="what is the weather?")], "inv1"),
        _build_event(
            "agent",
            [
                types.Part(
                    function_call=types.FunctionCall(
                        name="get_weather", args={}
                    )
                )
            ],
            "inv1",
        ),
        _build_event("agent", [types.Part(text="It is sunny in SF.")], "inv1"),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 1
    invocation = invocations[0]
    assert invocation.final_response.parts[0].text == "It is sunny in SF."
    events = invocation.intermediate_data.invocation_events
    assert len(events) == 2
    assert events[0].content.parts[0].function_call.name == "get_weather"
    # The final-response event is kept, without its text.
    assert events[1].content is None

  def test_multi_turn(
      self,
  ):
    """Tests a conversation with multiple turns."""
    events = [
        _build_event("user", [types.Part(text="Hello")], "inv1"),
        _build_event("agent", [types.Part(text="Hi there!")], "inv1"),
        _build_event("user", [types.Part(text="How are you?")], "inv2"),
        _build_event("agent", [types.Part(text="I am fine.")], "inv2"),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 2
    assert invocations[0].user_content.parts[0].text == "Hello"
    assert invocations[0].final_response.parts[0].text == "Hi there!"
    assert invocations[1].user_content.parts[0].text == "How are you?"
    assert invocations[1].final_response.parts[0].text == "I am fine."

  def test_multi_agent(
      self,
  ):
    """Tests a multi-agent scenario creating multiple steps."""
    events = [
        _build_event("user", [types.Part(text="Do something")], "inv1"),
        _build_event(
            "root_agent",
            [
                types.Part(
                    function_call=types.FunctionCall(name="tool1", args={})
                )
            ],
            "inv1",
        ),
        _build_event(
            "sub_agent_1",
            [
                types.Part(
                    function_call=types.FunctionCall(name="tool2", args={})
                )
            ],
            "inv1",
        ),
        _build_event(
            "sub_agent_1",
            [
                types.Part(
                    function_call=types.FunctionCall(name="tool3", args={})
                ),
                types.Part(text="intermediate response"),
            ],
            "inv1",
        ),
        _build_event(
            "sub_agent_2",
            [
                types.Part(
                    function_call=types.FunctionCall(name="tool4", args={})
                )
            ],
            "inv1",
        ),
        _build_event("root_agent", [types.Part(text="All done.")], "inv1"),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 1
    invocation = invocations[0]
    assert invocation.final_response.parts[0].text == "All done."
    events = invocation.intermediate_data.invocation_events

    assert len(events) == 5
    assert events[0].author == "root_agent"
    assert events[1].author == "sub_agent_1"
    assert events[2].author == "sub_agent_1"
    assert events[3].author == "sub_agent_2"
    # The final-response event is kept, without its text.
    assert events[4].content is None

  def test_convert_multi_agent_final_responses(
      self,
  ):
    """Tests that only the last final response is excluded from intermediate data."""
    events = [
        _build_event("user", [types.Part(text="Hello")], "inv1"),
        _build_event("agent1", [types.Part(text="First response")], "inv1"),
        _build_event("agent2", [types.Part(text="Second response")], "inv1"),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 1
    invocation = invocations[0]
    assert invocation.final_response.parts[0].text == "Second response"

    intermediate_events = invocation.intermediate_data.invocation_events
    assert len(intermediate_events) == 2
    # agent1 keeps its content because it is not the final event.
    assert intermediate_events[0].author == "agent1"
    assert intermediate_events[0].content.parts[0].text == "First response"
    # agent2 is the final event: kept for its metadata, without its text.
    assert intermediate_events[1].author == "agent2"
    assert intermediate_events[1].content is None

  def test_convert_preserves_grounding_metadata_from_final_response(
      self,
  ):
    """Tests final grounding metadata is available to evaluators."""
    grounding_metadata = types.GroundingMetadata(
        web_search_queries=["recent AI news"]
    )
    events = [
        _build_event("user", [types.Part(text="What's new in AI?")], "inv1"),
        Event(
            author="agent",
            content=types.Content(parts=[types.Part(text="Here are sources.")]),
            invocation_id="inv1",
            grounding_metadata=grounding_metadata,
        ),
    ]

    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    assert len(invocations) == 1
    invocation_events = invocations[0].intermediate_data.invocation_events
    assert len(invocation_events) == 1
    assert invocation_events[0].content is None
    assert invocation_events[0].grounding_metadata == grounding_metadata


class TestNormalizeLiveTranscriptions:
  """Test cases for EvaluationGenerator._normalize_live_transcriptions method."""

  def test_output_transcription_becomes_model_content(self):
    """A consolidated output transcription is folded into model content."""
    events = [
        _build_transcription_event(
            "agent", "Hello there.", "inv1", partial=False
        )
    ]

    normalized = EvaluationGenerator._normalize_live_transcriptions(events)

    assert len(normalized) == 1
    assert normalized[0].content.role == "model"
    assert normalized[0].content.parts[0].text == "Hello there."
    assert normalized[0].output_transcription is None

  def test_input_transcription_becomes_user_content(self):
    """A consolidated input transcription becomes user content and keeps its marker."""
    events = [
        _build_transcription_event(
            "user", "Kick off a task.", "inv1", partial=False, is_input=True
        )
    ]

    normalized = EvaluationGenerator._normalize_live_transcriptions(events)

    assert len(normalized) == 1
    assert normalized[0].content.role == "user"
    assert normalized[0].content.parts[0].text == "Kick off a task."
    assert normalized[0].input_transcription == events[0].input_transcription

  def test_partial_transcriptions_are_passed_through(self):
    """Partial fragments are left as-is to avoid duplicating the turn text."""
    partial = _build_transcription_event("agent", "Hel", "inv1", partial=True)

    normalized = EvaluationGenerator._normalize_live_transcriptions([partial])

    assert normalized[0].content is None
    assert normalized[0].output_transcription.text == "Hel"

  def test_content_events_are_passed_through_untouched(self):
    """Events that already carry content (text or audio) are not rewritten."""
    audio = _build_event(
        "agent",
        [types.Part(inline_data=types.Blob(mime_type="audio/pcm", data=b"a"))],
        "inv1",
    )

    normalized = EvaluationGenerator._normalize_live_transcriptions([audio])

    assert normalized[0] is audio


class TestGetAppDetailsByInvocationId:
  """Test cases for EvaluationGenerator._get_app_details_by_invocation_id method."""

  def test_get_app_details_by_invocation_id_empty(self, mocker):
    """Tests with an empty list of events."""
    mock_request_intercepter = mocker.MagicMock(spec=_RequestIntercepterPlugin)
    app_details = EvaluationGenerator._get_app_details_by_invocation_id(
        [], mock_request_intercepter
    )
    assert app_details == {}

  def test_get_app_details_by_invocation_id_no_model_requests(self, mocker):
    """Tests when request_intercepter returns no model requests."""
    mock_request_intercepter = mocker.MagicMock(spec=_RequestIntercepterPlugin)
    mock_request_intercepter.get_model_request.return_value = None
    events = [
        _build_event("user", [types.Part(text="Hello")], "inv1"),
        _build_event("agent", [types.Part(text="Hi there!")], "inv1"),
    ]
    app_details = EvaluationGenerator._get_app_details_by_invocation_id(
        events, mock_request_intercepter
    )
    assert app_details == {"inv1": AppDetails(agent_details={})}
    mock_request_intercepter.get_model_request.assert_called_once_with(
        events[1]
    )

  def test_get_app_details_single_invocation_single_agent(self, mocker):
    """Tests a single invocation with one agent."""
    mock_request_intercepter = mocker.MagicMock(spec=_RequestIntercepterPlugin)
    mock_llm_request = LlmRequest(model="test")
    mock_llm_request.config.system_instruction = "instruction1"
    mock_llm_request.config.tools = [types.Tool()]
    mock_request_intercepter.get_model_request.return_value = mock_llm_request

    events = [
        _build_event("user", [types.Part(text="Hello")], "inv1"),
        _build_event("agent", [types.Part(text="Hi there!")], "inv1"),
    ]
    app_details = EvaluationGenerator._get_app_details_by_invocation_id(
        events, mock_request_intercepter
    )

    expected_app_details = {
        "inv1": AppDetails(
            agent_details={
                "agent": AgentDetails(
                    name="agent",
                    instructions="instruction1",
                    tool_declarations=[types.Tool()],
                )
            }
        )
    }
    assert app_details == expected_app_details
    mock_request_intercepter.get_model_request.assert_called_once_with(
        events[1]
    )

  def test_get_app_details_multiple_invocations_multiple_agents(self, mocker):
    """Tests multiple invocations with multiple agents."""
    mock_request_intercepter = mocker.MagicMock(spec=_RequestIntercepterPlugin)

    def get_model_request_side_effect(event):
      mock_llm_request = LlmRequest(model="test")
      if event.invocation_id == "inv1" and event.author == "agent1":
        mock_llm_request.config.system_instruction = "instruction1"
        mock_llm_request.config.tools = [
            types.Tool(
                function_declarations=[types.FunctionDeclaration(name="tool1")]
            )
        ]
        return mock_llm_request
      if event.invocation_id == "inv2" and event.author == "agent2":
        mock_llm_request.config.system_instruction = "instruction2"
        return mock_llm_request
      return None

    mock_request_intercepter.get_model_request.side_effect = (
        get_model_request_side_effect
    )

    events = [
        _build_event("user", [types.Part(text="Hello")], "inv1"),
        _build_event("agent1", [types.Part(text="Hi there!")], "inv1"),
        _build_event("user", [types.Part(text="Hello again")], "inv2"),
        _build_event("agent2", [types.Part(text="Hi again!")], "inv2"),
        _build_event(
            "agent1", [types.Part(text="Hi again from agent1")], "inv2"
        ),  # no request
    ]
    app_details = EvaluationGenerator._get_app_details_by_invocation_id(
        events, mock_request_intercepter
    )

    expected_app_details = {
        "inv1": AppDetails(
            agent_details={
                "agent1": AgentDetails(
                    name="agent1",
                    instructions="instruction1",
                    tool_declarations=[
                        types.Tool(
                            function_declarations=[
                                types.FunctionDeclaration(name="tool1")
                            ]
                        )
                    ],
                )
            }
        ),
        "inv2": AppDetails(
            agent_details={
                "agent2": AgentDetails(
                    name="agent2",
                    instructions="instruction2",
                    tool_declarations=[],
                )
            }
        ),
    }
    assert app_details == expected_app_details
    assert mock_request_intercepter.get_model_request.call_count == 3


class TestGenerateInferencesForSingleUserInvocation:
  """Test cases for EvaluationGenerator._generate_inferences_for_single_user_invocation method."""

  @pytest.mark.asyncio
  async def test_generate_inferences_with_mock_runner(self, mocker):
    """Tests inference generation with a mocked runner."""
    runner = mocker.MagicMock()

    agent_parts = [types.Part(text="Agent response")]

    async def mock_run_async(*args, **kwargs):
      yield _build_event(
          author="agent",
          parts=agent_parts,
          invocation_id="inv1",
      )

    runner.run_async.return_value = mock_run_async()

    user_content = types.Content(parts=[types.Part(text="User query")])

    events = [
        event
        async for event in (
            EvaluationGenerator._generate_inferences_for_single_user_invocation(
                runner, "test_user", "test_session", user_content
            )
        )
    ]

    assert len(events) == 2
    assert events[0].author == "user"
    assert events[0].content == user_content
    assert events[0].invocation_id == "inv1"
    assert events[1].author == "agent"
    assert events[1].content.parts == agent_parts

    runner.run_async.assert_called_once_with(
        user_id="test_user",
        session_id="test_session",
        new_message=user_content,
    )

  @pytest.mark.asyncio
  async def test_silent_turn_yields_user_event_with_fresh_invocation_id(
      self, mocker
  ):
    """A silent runner turn yields the user event with a fresh invocation ID."""
    runner = mocker.create_autospec(
        evaluation_generator_module.Runner, instance=True
    )

    async def empty_run_async(*args, **kwargs):
      del args, kwargs
      return
      yield

    runner.run_async.side_effect = empty_run_async

    first_query = types.Content(parts=[types.Part(text="First silent query")])
    second_query = types.Content(parts=[types.Part(text="Second silent query")])

    first_events = [
        event
        async for event in (
            EvaluationGenerator._generate_inferences_for_single_user_invocation(
                runner, "test_user", "test_session", first_query
            )
        )
    ]
    second_events = [
        event
        async for event in (
            EvaluationGenerator._generate_inferences_for_single_user_invocation(
                runner, "test_user", "test_session", second_query
            )
        )
    ]

    assert len(first_events) == 1
    assert first_events[0].author == "user"
    assert first_events[0].content == first_query
    assert first_events[0].invocation_id
    assert len(second_events) == 1
    assert second_events[0].author == "user"
    assert second_events[0].content == second_query
    assert second_events[0].invocation_id
    assert first_events[0].invocation_id != second_events[0].invocation_id


class TestGenerateInferencesForSingleUserInvocationLive:
  """Test cases for EvaluationGenerator._generate_inferences_for_single_user_invocation_live method."""

  @pytest.mark.asyncio
  async def test_generate_inferences_live(self, mocker):
    """Tests live inference generation."""
    mock_live_request_queue = mocker.MagicMock()
    event_queue = asyncio.Queue()
    turn_complete_event = asyncio.Event()

    user_content = types.Content(parts=[types.Part(text="User query")])
    invocation_id = "inv1"

    agent_event = _build_event(
        "agent", [types.Part(text="Agent response")], invocation_id
    )
    other_event = _build_event(
        "agent", [types.Part(text="Other response")], "inv2"
    )

    gen = EvaluationGenerator._generate_inferences_for_single_user_invocation_live(
        live_request_queue=mock_live_request_queue,
        event_queue=event_queue,
        user_message=user_content,
        current_invocation_id=invocation_id,
        turn_complete_event=turn_complete_event,
        live_timeout_seconds=300,
    )

    # First yield should be the user message
    first_event = await gen.__anext__()
    assert first_event.author == "user"
    assert first_event.content == user_content
    assert first_event.invocation_id == invocation_id

    # Mock turn_complete_event.wait to avoid blocking
    turn_complete_event.wait = mocker.AsyncMock()

    # Put events in queue BEFORE advancing
    await event_queue.put(agent_event)
    await event_queue.put(other_event)

    # Now advance to get the next event
    second_event = await gen.__anext__()

    assert mock_live_request_queue.send_content.called
    mock_live_request_queue.send_content.assert_called_once_with(user_content)

    assert second_event == agent_event

    # The generator should be exhausted now because other_event doesn't match invocation_id
    with pytest.raises(StopAsyncIteration):
      await gen.__anext__()

  @pytest.mark.asyncio
  async def test_generate_inferences_live_yields_transcription_events_as_is(
      self, mocker
  ):
    """The live loop yields transcription events unchanged, adding no synthetic events.

    Transcription-to-text consolidation happens later in
    `convert_events_to_eval_invocations`, so the inference loop must forward the
    raw events (partial and consolidated) without emitting extra events.
    """
    mock_live_request_queue = mocker.MagicMock()
    event_queue = asyncio.Queue()
    turn_complete_event = asyncio.Event()

    user_content = types.Content(parts=[types.Part(text="User query")])
    invocation_id = "inv1"

    partial_event = Event(
        author="agent",
        content=types.Content(parts=[]),
        invocation_id=invocation_id,
        output_transcription=types.Transcription(text="Hello "),
        partial=True,
    )
    final_transcription = Event(
        author="agent",
        content=types.Content(parts=[]),
        invocation_id=invocation_id,
        output_transcription=types.Transcription(text="Hello there."),
        partial=False,
    )

    gen = EvaluationGenerator._generate_inferences_for_single_user_invocation_live(
        live_request_queue=mock_live_request_queue,
        event_queue=event_queue,
        user_message=user_content,
        current_invocation_id=invocation_id,
        turn_complete_event=turn_complete_event,
        live_timeout_seconds=300,
    )

    # First yield should be the user message.
    first_event = await gen.__anext__()
    assert first_event.author == "user"
    assert first_event.content == user_content
    assert first_event.invocation_id == invocation_id

    # Mock turn_complete_event.wait to avoid blocking.
    turn_complete_event.wait = mocker.AsyncMock()

    await event_queue.put(partial_event)
    await event_queue.put(final_transcription)

    # Both transcription events are yielded unchanged, and nothing else follows.
    assert await gen.__anext__() == partial_event
    assert await gen.__anext__() == final_transcription
    with pytest.raises(StopAsyncIteration):
      await gen.__anext__()

  @pytest.mark.asyncio
  async def test_generate_inferences_live_streams_audio_as_realtime(
      self, mocker
  ):
    """An audio message is streamed to the agent as bracketed realtime input.

    The agent should receive the audio as realtime input (not a content turn),
    bracketed by activity markers, while the full Content (text + audio) is
    preserved in the yielded user Event for trajectory logging and autorater
    evaluation.
    """
    mock_live_request_queue = mocker.MagicMock()
    event_queue = asyncio.Queue()
    turn_complete_event = asyncio.Event()

    text_part = types.Part(text="User query")
    audio_part = types.Part(
        inline_data=types.Blob(mime_type="audio/pcm", data=b"fake-audio")
    )
    user_content = types.Content(role="user", parts=[text_part, audio_part])
    invocation_id = "inv1"

    agent_event = _build_event(
        "agent", [types.Part(text="Agent response")], invocation_id
    )

    gen = EvaluationGenerator._generate_inferences_for_single_user_invocation_live(
        live_request_queue=mock_live_request_queue,
        event_queue=event_queue,
        user_message=user_content,
        current_invocation_id=invocation_id,
        turn_complete_event=turn_complete_event,
        live_timeout_seconds=300,
    )

    # The yielded user event preserves the full content (text + audio).
    first_event = await gen.__anext__()
    assert first_event.author == "user"
    assert first_event.content == user_content
    assert len(first_event.content.parts) == 2

    # Mock turn_complete_event.wait to avoid blocking
    turn_complete_event.wait = mocker.AsyncMock()
    await event_queue.put(agent_event)

    second_event = await gen.__anext__()
    assert second_event == agent_event

    # The agent receives the audio as realtime input, not a content turn.
    mock_live_request_queue.send_content.assert_not_called()
    mock_live_request_queue.send_activity_start.assert_called_once()
    mock_live_request_queue.send_activity_end.assert_called_once()
    sent_blob = mock_live_request_queue.send_realtime.call_args.args[0]
    assert sent_blob.data == b"fake-audio"

  @pytest.mark.asyncio
  async def test_generate_inferences_live_audio_only_message(self, mocker):
    """Audio-only messages are streamed to the agent as realtime input."""
    mock_live_request_queue = mocker.MagicMock()
    event_queue = asyncio.Queue()
    turn_complete_event = asyncio.Event()

    audio_part = types.Part(
        inline_data=types.Blob(mime_type="audio/pcm", data=b"fake-audio")
    )
    user_content = types.Content(role="user", parts=[audio_part])
    invocation_id = "inv1"

    agent_event = _build_event(
        "agent", [types.Part(text="Agent response")], invocation_id
    )

    gen = EvaluationGenerator._generate_inferences_for_single_user_invocation_live(
        live_request_queue=mock_live_request_queue,
        event_queue=event_queue,
        user_message=user_content,
        current_invocation_id=invocation_id,
        turn_complete_event=turn_complete_event,
        live_timeout_seconds=300,
    )

    first_event = await gen.__anext__()
    assert first_event.content == user_content

    # Mock turn_complete_event.wait to avoid blocking
    turn_complete_event.wait = mocker.AsyncMock()
    await event_queue.put(agent_event)
    await gen.__anext__()

    mock_live_request_queue.send_content.assert_not_called()
    sent_blob = mock_live_request_queue.send_realtime.call_args.args[0]
    assert sent_blob.data == b"fake-audio"

  @pytest.mark.asyncio
  async def test_generate_inferences_live_text_only_message_unchanged(
      self, mocker
  ):
    """Text-only messages are forwarded to the agent unchanged."""
    mock_live_request_queue = mocker.MagicMock()
    event_queue = asyncio.Queue()
    turn_complete_event = asyncio.Event()

    user_content = types.Content(
        role="user", parts=[types.Part(text="User query")]
    )
    invocation_id = "inv1"

    agent_event = _build_event(
        "agent", [types.Part(text="Agent response")], invocation_id
    )

    gen = EvaluationGenerator._generate_inferences_for_single_user_invocation_live(
        live_request_queue=mock_live_request_queue,
        event_queue=event_queue,
        user_message=user_content,
        current_invocation_id=invocation_id,
        turn_complete_event=turn_complete_event,
        live_timeout_seconds=300,
    )

    await gen.__anext__()
    turn_complete_event.wait = mocker.AsyncMock()
    await event_queue.put(agent_event)
    await gen.__anext__()

    # No audio present, so the original content object is sent as-is.
    mock_live_request_queue.send_content.assert_called_once_with(user_content)

  @pytest.mark.asyncio
  async def test_generate_inferences_live_audio_with_text_streams_audio(
      self, mocker
  ):
    """A part carrying both text and audio still streams its audio as realtime.

    A single part may carry both a transcript and inline audio; its audio is
    streamed as realtime input so the agent can decode it.
    """
    mock_live_request_queue = mocker.MagicMock()
    event_queue = asyncio.Queue()
    turn_complete_event = asyncio.Event()

    combined_part = types.Part(
        text="User query",
        inline_data=types.Blob(mime_type="audio/pcm", data=b"fake-audio"),
    )
    user_content = types.Content(role="user", parts=[combined_part])
    invocation_id = "inv1"

    agent_event = _build_event(
        "agent", [types.Part(text="Agent response")], invocation_id
    )

    gen = EvaluationGenerator._generate_inferences_for_single_user_invocation_live(
        live_request_queue=mock_live_request_queue,
        event_queue=event_queue,
        user_message=user_content,
        current_invocation_id=invocation_id,
        turn_complete_event=turn_complete_event,
        live_timeout_seconds=300,
    )

    first_event = await gen.__anext__()
    assert first_event.content == user_content

    # Mock turn_complete_event.wait to avoid blocking
    turn_complete_event.wait = mocker.AsyncMock()
    await event_queue.put(agent_event)
    await gen.__anext__()

    mock_live_request_queue.send_content.assert_not_called()
    sent_blob = mock_live_request_queue.send_realtime.call_args.args[0]
    assert sent_blob.data == b"fake-audio"


class TestGetOrCreateEvalSession:
  """Test cases for _get_or_create_eval_session."""

  @pytest.mark.asyncio
  async def test_appends_initial_events_on_create(self):
    """Seed events are appended and their state_delta applies on create."""
    session_service = InMemorySessionService()
    seed_event = _build_event(
        "user", [types.Part(text="prior seed event")], "inv_seed"
    )
    seed_event.actions = EventActions(
        state_delta={"persisted": "val", "temp:scratch": "x"}
    )
    initial_session = SessionInput(
        app_name="test_app",
        user_id="test_user",
        session_id="s1",
        events=[seed_event],
    )

    session = await evaluation_generator_module._get_or_create_eval_session(
        session_service=session_service,
        initial_session=initial_session,
        fallback_session_id=None,
    )

    assert len(session.events) == 1
    assert session.events[0].content.role == "user"
    assert session.events[0].content.parts[0].text == "prior seed event"
    assert session.state["persisted"] == "val"
    assert initial_session.events[0].actions.state_delta == {
        "persisted": "val",
        "temp:scratch": "x",
    }

  @pytest.mark.asyncio
  async def test_marks_initial_events_restored_and_strips_internal_metadata(
      self,
  ):
    """Seed events are marked restored with ADK-internal metadata stripped."""
    session_service = InMemorySessionService()
    seed_event = _build_event(
        "user", [types.Part(text="prior seed event")], "inv_seed"
    )
    seed_event.custom_metadata = {
        "user_tag": "keep",
        INTERNAL_METADATA_PREFIX + "fc_hmac": {"c1": "v1:spoofed"},
    }
    initial_session = SessionInput(
        app_name="test_app",
        user_id="test_user",
        session_id="s1",
        events=[seed_event],
    )

    session = await evaluation_generator_module._get_or_create_eval_session(
        session_service=session_service,
        initial_session=initial_session,
        fallback_session_id=None,
    )

    assert session.events[0].custom_metadata == {
        "user_tag": "keep",
        RESTORED_EVENT_KEY: True,
    }
    assert initial_session.events[0].custom_metadata == {
        "user_tag": "keep",
        INTERNAL_METADATA_PREFIX + "fc_hmac": {"c1": "v1:spoofed"},
    }

  @pytest.mark.asyncio
  async def test_pinned_session_skips_appending_events_if_already_exists(self):
    """Seed events are not appended to an existing pinned session."""
    session_service = InMemorySessionService()
    existing = await session_service.create_session(
        app_name="test_app",
        user_id="test_user",
        session_id="s1",
    )
    existing_event = _build_event("user", [types.Part(text="existing")], "inv0")
    await session_service.append_event(existing, existing_event)

    seed_event = _build_event("user", [types.Part(text="new seed")], "inv_seed")
    initial_session = SessionInput(
        app_name="test_app",
        user_id="test_user",
        session_id="s1",
        events=[seed_event],
    )

    session = await evaluation_generator_module._get_or_create_eval_session(
        session_service=session_service,
        initial_session=initial_session,
        fallback_session_id=None,
    )

    assert len(session.events) == 1
    assert session.events[0].content.role == "user"
    assert session.events[0].content.parts[0].text == "existing"


class TestSendAudioToLive:
  """Test cases for _send_audio_to_live."""

  def test_brackets_audio_with_activity_markers(self, mocker):
    """Audio is streamed between an activity start and end marker."""
    queue = mocker.MagicMock()
    content = types.Content(
        role="user",
        parts=[
            types.Part(
                inline_data=types.Blob(mime_type="audio/pcm", data=b"1234")
            )
        ],
    )

    _send_audio_to_live(queue, content)

    queue.send_activity_start.assert_called_once()
    queue.send_activity_end.assert_called_once()
    queue.send_realtime.assert_called_once()

  def test_splits_audio_into_chunks(self, mocker):
    """Audio larger than the chunk size is streamed in multiple realtime sends."""
    queue = mocker.MagicMock()
    # 2.5 chunks worth of audio -> 3 realtime sends.
    data = b"\x00" * (16000 * 2 + 8000)
    content = types.Content(
        role="user",
        parts=[
            types.Part(inline_data=types.Blob(mime_type="audio/pcm", data=data))
        ],
    )

    _send_audio_to_live(queue, content)

    assert queue.send_realtime.call_count == 3
    sent = b"".join(
        call.args[0].data for call in queue.send_realtime.call_args_list
    )
    assert sent == data

  def test_preserves_blob_mime_type(self, mocker):
    """The source blob's mime type is carried on each realtime send."""
    queue = mocker.MagicMock()
    content = types.Content(
        role="user",
        parts=[
            types.Part(
                inline_data=types.Blob(
                    mime_type="audio/pcm;rate=16000", data=b"12"
                )
            )
        ],
    )

    _send_audio_to_live(queue, content)

    sent_blob = queue.send_realtime.call_args.args[0]
    assert sent_blob.mime_type == "audio/pcm;rate=16000"


@pytest.fixture
def mock_runner(mocker):
  """Provides a mock Runner for testing."""
  mock_runner_cls = mocker.patch(
      "google.adk.evaluation.evaluation_generator.Runner"
  )
  mock_runner_instance = mocker.AsyncMock()
  mock_runner_instance.__aenter__.return_value = mock_runner_instance
  mock_runner_cls.return_value = mock_runner_instance
  yield mock_runner_instance


@pytest.fixture
def mock_session_service(mocker):
  """Provides a mock InMemorySessionService for testing."""
  mock_session_service_cls = mocker.patch(
      "google.adk.evaluation.evaluation_generator.InMemorySessionService"
  )
  mock_session_service_instance = mocker.MagicMock()
  mock_session_service_instance.create_session = mocker.AsyncMock()
  mock_session_service_cls.return_value = mock_session_service_instance
  yield mock_session_service_instance


class TestGenerateInferencesFromRootAgent:
  """Test cases for EvaluationGenerator._generate_inferences_from_root_agent method."""

  @pytest.mark.asyncio
  async def test_generates_inferences_with_user_simulator(
      self, mocker, mock_runner, mock_session_service
  ):
    """Tests that inferences are generated by interacting with a user simulator."""
    mock_agent = mocker.MagicMock()
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)

    # Mock user simulator will produce one message, then stop.
    async def get_next_user_message_side_effect(*args, **kwargs):
      if mock_user_sim.get_next_user_message.call_count == 1:
        return NextUserMessage(
            status=UserSimulatorStatus.SUCCESS,
            user_message=types.Content(parts=[types.Part(text="message 1")]),
        )
      return NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED)

    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        side_effect=get_next_user_message_side_effect
    )

    mock_generate_inferences = mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_for_single_user_invocation"
    )
    mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._get_app_details_by_invocation_id"
    )
    mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator.convert_events_to_eval_invocations"
    )

    # Each call to _generate_inferences_for_single_user_invocation will
    # yield one user and one agent event.
    async def mock_generate_inferences_side_effect(
        runner, user_id, session_id, user_content
    ):
      yield _build_event("user", user_content.parts, "inv1")
      yield _build_event("agent", [types.Part(text="agent_response")], "inv1")

    mock_generate_inferences.side_effect = mock_generate_inferences_side_effect

    await EvaluationGenerator._generate_inferences_from_root_agent(
        root_agent=mock_agent,
        user_simulator=mock_user_sim,
    )

    # Check that user simulator was called until it stopped.
    assert mock_user_sim.get_next_user_message.call_count == 2

    # Check that we generated inferences for each user message.
    assert mock_generate_inferences.call_count == 1

    # Check the content of the user messages passed to inference generation
    mock_generate_inferences.assert_called_once()
    called_with_content = mock_generate_inferences.call_args.args[3]
    assert called_with_content.parts[0].text == "message 1"

  @pytest.mark.asyncio
  async def test_records_a_duration_for_each_invocation(
      self, mocker, mock_runner, mock_session_service
  ):
    """Each turn is timed while it runs and the durations reach the converter.

    Timing is taken here rather than reconstructed from event timestamps
    afterwards: an event is stamped when it is constructed, which for a model
    call is before the request is even sent, so a span between such stamps
    would omit the last call entirely.
    """
    mock_agent = mocker.MagicMock()
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)

    async def get_next_user_message_side_effect(*args, **kwargs):
      count = mock_user_sim.get_next_user_message.call_count
      if count <= 2:
        return NextUserMessage(
            status=UserSimulatorStatus.SUCCESS,
            user_message=types.Content(
                parts=[types.Part(text=f"message {count}")]
            ),
        )
      return NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED)

    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        side_effect=get_next_user_message_side_effect
    )

    mock_generate_inferences = mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_for_single_user_invocation"
    )
    mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._get_app_details_by_invocation_id"
    )
    mock_convert = mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator.convert_events_to_eval_invocations"
    )

    turns = iter(["inv1", "inv2"])

    async def mock_generate_inferences_side_effect(
        runner, user_id, session_id, user_content
    ):
      invocation_id = next(turns)
      yield _build_event("user", user_content.parts, invocation_id)
      yield _build_event("agent", [types.Part(text="ok")], invocation_id)

    mock_generate_inferences.side_effect = mock_generate_inferences_side_effect

    await EvaluationGenerator._generate_inferences_from_root_agent(
        root_agent=mock_agent,
        user_simulator=mock_user_sim,
    )

    durations = mock_convert.call_args.args[2]
    model_durations = mock_convert.call_args.kwargs[
        "model_durations_per_invocation"
    ]
    tool_durations = mock_convert.call_args.kwargs[
        "tool_durations_per_invocation"
    ]
    # One entry per turn in each, keyed by that turn's invocation id.
    for measured in (durations, model_durations, tool_durations):
      assert set(measured) == {"inv1", "inv2"}
    values = [
        value
        for measured in (durations, model_durations, tool_durations)
        for value in measured.values()
    ]
    assert all(value >= 0 for value in values)
    # Rounded to milliseconds rather than carrying the float's full, and
    # meaningless, precision. A raw `time.monotonic()` difference would keep
    # far more digits than this.
    assert all(value == round(value, 3) for value in values)
    # This run made no model or tool call, so the whole turn was the
    # framework's own time -- a measured zero, not a missing measurement.
    assert set(model_durations.values()) == {0.0}
    assert set(tool_durations.values()) == {0.0}

  @pytest.mark.asyncio
  async def test_pinned_session_id_reused_across_runs_no_collision(
      self, mocker, mock_runner
  ):
    """A reused (pinned) session_id does not collide on a rerun."""
    session_service = InMemorySessionService()
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)
    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        return_value=NextUserMessage(
            status=UserSimulatorStatus.STOP_SIGNAL_DETECTED
        )
    )

    # Two runs share one session_service, mirroring num_runs=2.
    for _ in range(2):
      await EvaluationGenerator._generate_inferences_from_root_agent(
          root_agent=mocker.MagicMock(),
          user_simulator=mock_user_sim,
          initial_session=SessionInput(
              app_name="test_app", user_id="u", session_id="fixed"
          ),
          session_service=session_service,
      )

    assert (
        await session_service.get_session(
            app_name="test_app", user_id="u", session_id="fixed"
        )
        is not None
    )

  @pytest.mark.asyncio
  async def test_pinned_session_id_preserves_existing_session(
      self, mocker, mock_runner
  ):
    """A session the caller prepared keeps its events and state."""
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app",
        user_id="u",
        session_id="fixed",
        state={"prepared_by": "caller"},
    )
    await session_service.append_event(
        session, _build_event("user", [types.Part(text="earlier turn")], "inv0")
    )
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)
    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        return_value=NextUserMessage(
            status=UserSimulatorStatus.STOP_SIGNAL_DETECTED
        )
    )

    await EvaluationGenerator._generate_inferences_from_root_agent(
        root_agent=mocker.MagicMock(),
        user_simulator=mock_user_sim,
        initial_session=SessionInput(
            app_name="test_app", user_id="u", session_id="fixed", state={}
        ),
        session_service=session_service,
    )

    reloaded = await session_service.get_session(
        app_name="test_app", user_id="u", session_id="fixed"
    )
    assert reloaded.state["prepared_by"] == "caller"
    assert [e.content.parts[0].text for e in reloaded.events] == [
        "earlier turn"
    ]

  @pytest.mark.asyncio
  async def test_initial_session_prepopulates_events(self, mocker):
    """Seeded events are stored in the session and sent to the model."""
    session_service = InMemorySessionService()
    seed_event = _build_event(
        "user", [types.Part(text="prior context")], "inv_seed"
    )
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)
    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        side_effect=[
            NextUserMessage(
                status=UserSimulatorStatus.SUCCESS,
                user_message=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="current query")],
                ),
            ),
            NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED),
        ]
    )
    mock_model = testing_utils.MockModel.create(responses=["agent response"])
    agent = Agent(name="test_agent", model=mock_model)

    await EvaluationGenerator._generate_inferences_from_root_agent(
        root_agent=agent,
        user_simulator=mock_user_sim,
        initial_session=SessionInput(
            app_name="test_app",
            user_id="u",
            session_id="fixed",
            events=[seed_event],
        ),
        session_service=session_service,
    )

    reloaded = await session_service.get_session(
        app_name="test_app", user_id="u", session_id="fixed"
    )
    assert reloaded is not None
    assert reloaded.events[0].content.role == "user"
    assert reloaded.events[0].content.parts[0].text == "prior context"
    assert len(mock_model.requests) == 1
    request = mock_model.requests[0]
    assert any(
        c.role == "user"
        and any(p.text == "prior context" for p in c.parts or [])
        for c in request.contents
    )

  @pytest.mark.asyncio
  async def test_initial_session_seeded_tool_call_passes_integrity_plugin(
      self, mocker
  ):
    """Seeded historical tool calls pass ToolCallIntegrityPlugin checks."""
    session_service = InMemorySessionService()
    seeded_events = [
        _build_event("user", [types.Part(text="check order")], "inv_seed"),
        _build_event(
            "test_agent",
            [
                types.Part(
                    function_call=types.FunctionCall(
                        id="call_1", name="lookup", args={"order": "42"}
                    )
                )
            ],
            "inv_seed",
        ),
        _build_event(
            "user",
            [
                types.Part(
                    function_response=types.FunctionResponse(
                        id="call_1", name="lookup", response={"status": "ok"}
                    )
                )
            ],
            "inv_seed",
        ),
    ]
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)
    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        side_effect=[
            NextUserMessage(
                status=UserSimulatorStatus.SUCCESS,
                user_message=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="any update?")],
                ),
            ),
            NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED),
        ]
    )
    mock_model = testing_utils.MockModel.create(responses=["all set"])
    agent = Agent(name="test_agent", model=mock_model)
    app = App(
        name="test_app",
        root_agent=agent,
        plugins=[ToolCallIntegrityPlugin(secret_key=b"test-secret")],
    )

    invocations = (
        await EvaluationGenerator._generate_inferences_from_root_agent(
            root_agent=agent,
            user_simulator=mock_user_sim,
            initial_session=SessionInput(
                app_name="test_app",
                user_id="u",
                session_id="fixed",
                events=seeded_events,
            ),
            session_service=session_service,
            app=app,
        )
    )

    assert len(invocations) == 1
    assert invocations[0].final_response.parts[0].text == "all set"
    assert len(mock_model.requests) == 1

  @pytest.mark.asyncio
  async def test_generates_inferences_with_user_simulator_live(
      self, mocker, mock_runner, mock_session_service
  ):
    """Tests that inferences are generated by interacting with a user simulator in live mode."""
    mock_agent = mocker.MagicMock()
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)

    # Mock user simulator will produce one message, then stop.
    async def get_next_user_message_side_effect(*args, **kwargs):
      if mock_user_sim.get_next_user_message.call_count == 1:
        return NextUserMessage(
            status=UserSimulatorStatus.SUCCESS,
            user_message=types.Content(parts=[types.Part(text="message 1")]),
        )
      return NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED)

    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        side_effect=get_next_user_message_side_effect
    )

    mock_generate_inferences_live = mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_for_single_user_invocation_live"
    )
    mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._get_app_details_by_invocation_id"
    )
    mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator.convert_events_to_eval_invocations"
    )

    # Mock _LiveSession context manager
    mock_live_session = mocker.MagicMock()
    mock_live_session.__aenter__ = mocker.AsyncMock(
        return_value=mock_live_session
    )
    mock_live_session.__aexit__ = mocker.AsyncMock(return_value=None)
    mock_live_session.live_request_queue = mocker.MagicMock()
    mock_live_session.event_queue = asyncio.Queue()
    mock_live_session.turn_complete_event = asyncio.Event()
    mock_live_session.live_finished = asyncio.Event()

    mock_live_session_cls = mocker.patch(
        "google.adk.evaluation.evaluation_generator._LiveSession",
        return_value=mock_live_session,
    )

    # Each call to _generate_inferences_for_single_user_invocation_live will
    # yield one user and one agent event.
    async def mock_generate_inferences_live_side_effect(*args, **kwargs):
      yield _build_event("user", [types.Part(text="message 1")], "inv1")
      yield _build_event("agent", [types.Part(text="agent_response")], "inv1")

    mock_generate_inferences_live.side_effect = (
        mock_generate_inferences_live_side_effect
    )

    await EvaluationGenerator._generate_inferences_from_root_agent_live(
        root_agent=mock_agent,
        user_simulator=mock_user_sim,
        live_timeout_seconds=600,
    )

    # Check that user simulator was called until it stopped.
    assert mock_user_sim.get_next_user_message.call_count == 2

    # Check that we generated inferences for each user message.
    mock_generate_inferences_live.assert_called_once()
    called_with_content = mock_generate_inferences_live.call_args.kwargs[
        "user_message"
    ]
    assert called_with_content.parts[0].text == "message 1"
    assert (
        mock_generate_inferences_live.call_args.kwargs["live_timeout_seconds"]
        == 600
    )

    # Verify that the agent response was collected
    mock_convert = EvaluationGenerator.convert_events_to_eval_invocations
    mock_convert.assert_called_once()
    events_passed = mock_convert.call_args.args[0]

    agent_events = [e for e in events_passed if e.author == "agent"]
    assert len(agent_events) == 1
    assert agent_events[0].content.parts[0].text == "agent_response"

    # Verify that the _LiveSession constructor was called
    mock_live_session_cls.assert_called_once()

  @pytest.mark.asyncio
  async def test_records_a_duration_for_each_live_invocation(
      self, mocker, mock_runner, mock_session_service
  ):
    """Live turns are timed too, so invocation_duration_v1 is not n/a."""
    mock_user_sim = mocker.MagicMock(spec=UserSimulator)

    async def get_next_user_message_side_effect(*args, **kwargs):
      count = mock_user_sim.get_next_user_message.call_count
      if count <= 2:
        return NextUserMessage(
            status=UserSimulatorStatus.SUCCESS,
            user_message=types.Content(
                parts=[types.Part(text=f"message {count}")]
            ),
        )
      return NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED)

    mock_user_sim.get_next_user_message = mocker.AsyncMock(
        side_effect=get_next_user_message_side_effect
    )
    mock_generate_inferences_live = mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_for_single_user_invocation_live"
    )
    mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._get_app_details_by_invocation_id"
    )
    mock_convert = mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator.convert_events_to_eval_invocations"
    )
    mock_live_session = mocker.MagicMock()
    mock_live_session.__aenter__ = mocker.AsyncMock(
        return_value=mock_live_session
    )
    mock_live_session.__aexit__ = mocker.AsyncMock(return_value=None)
    mock_live_session.live_finished = asyncio.Event()
    mocker.patch(
        "google.adk.evaluation.evaluation_generator._LiveSession",
        return_value=mock_live_session,
    )

    invocation_ids = []

    async def mock_generate_inferences_live_side_effect(*args, **kwargs):
      invocation_id = kwargs["current_invocation_id"]
      invocation_ids.append(invocation_id)
      mock_live_session.turn_completed = True
      yield _build_event("user", kwargs["user_message"].parts, invocation_id)
      yield _build_event("agent", [types.Part(text="ok")], invocation_id)

    mock_generate_inferences_live.side_effect = (
        mock_generate_inferences_live_side_effect
    )

    await EvaluationGenerator._generate_inferences_from_root_agent_live(
        root_agent=mocker.MagicMock(),
        user_simulator=mock_user_sim,
    )

    durations = mock_convert.call_args.args[2]
    # One entry per turn, keyed by that turn's invocation id.
    assert len(invocation_ids) == 2
    assert set(durations) == set(invocation_ids)
    assert all(value >= 0 for value in durations.values())
    assert all(value == round(value, 3) for value in durations.values())

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      ("send_turn_complete", "expect_duration"),
      [
          # The turn completed and the stream then ended cleanly.
          (True, True),
          # The stream ended mid-turn, before any `turn_complete`.
          (False, False),
      ],
  )
  async def test_live_duration_when_stream_ends_after_the_turn(
      self, mocker, send_turn_complete, expect_duration
  ):
    """A completed turn keeps its duration even if the stream then ends."""
    run_turn = (
        EvaluationGenerator._generate_inferences_for_single_user_invocation_live
    )

    async def run_turn_then_yield_to_event_loop(**kwargs):
      async for event in run_turn(**kwargs):
        yield event
      # Let the stream end before the caller checks on the turn, as it does
      # when the final `turn_complete` is followed right away by a clean EOF.
      await asyncio.sleep(0.05)

    mocker.patch.object(
        EvaluationGenerator,
        "_generate_inferences_for_single_user_invocation_live",
        staticmethod(run_turn_then_yield_to_event_loop),
    )

    class _OneTurnConnection(BaseLlmConnection):

      def __init__(self):
        self._inbox = asyncio.Queue()
        self._received_once = False

      async def send_history(self, history):
        pass

      async def send_content(self, content):
        if content.role != "tool":
          await self._inbox.put(content)

      async def send_realtime(self, blob):
        pass

      async def send_context_update(
          self, *, system_instruction=None, tools=None
      ):
        pass

      async def receive(self):
        if self._received_once:
          # A `receive()` that yields nothing means the connection is closed.
          return
        self._received_once = True
        await self._inbox.get()
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="ok")])
        )
        if send_turn_complete:
          yield LlmResponse(turn_complete=True)

      async def close(self):
        pass

    class _OneTurnModel(BaseLlm):
      model: str = "one-turn-model"

      async def generate_content_async(self, llm_request, stream=False):
        raise NotImplementedError("Only the live path is used.")
        yield  # pylint: disable=unreachable

      @contextlib.asynccontextmanager
      async def connect(self, llm_request):
        yield _OneTurnConnection()

    user_simulator = StaticUserSimulator(
        static_conversation=[
            Invocation(
                invocation_id="t0",
                user_content=types.Content(
                    role="user", parts=[types.Part(text="hi")]
                ),
            )
        ]
    )

    invocations = (
        await EvaluationGenerator._generate_inferences_from_root_agent_live(
            root_agent=LlmAgent(
                name="agent", model=_OneTurnModel(), instruction="Reply."
            ),
            user_simulator=user_simulator,
            live_timeout_seconds=10,
        )
    )

    assert len(invocations) == 1
    assert invocations[0].final_response.parts[0].text == "ok"
    assert (invocations[0].duration is not None) == expect_duration


class TestGenerateResponses:
  """Test cases for EvaluationGenerator.generate_responses method."""

  @pytest.mark.asyncio
  async def test_generate_responses_passes_config_to_simulator_instance(
      self, mocker
  ):
    """Tests that user_simulator_config reaches the actual UserSimulator instance when UserSimulatorProvider is not mocked."""
    mock_process_query = mocker.patch(
        "google.adk.evaluation.evaluation_generator.EvaluationGenerator._process_query",
        new_callable=mocker.AsyncMock,
        return_value=[],
    )

    user_simulator_config = LlmBackedUserSimulatorConfig(
        model="gemini-2.5-flash",
        max_allowed_invocations=5,
        custom_instructions=(
            "custom {{ stop_signal }} {{ conversation_plan }} {{"
            " conversation_history }}"
        ),
    )
    eval_set = EvalSet(
        eval_set_id="test_set",
        eval_cases=[
            EvalCase(
                eval_id="case_0",
                conversation_scenario=ConversationScenario(
                    starting_prompt="hello",
                    conversation_plan="test plan",
                ),
            )
        ],
    )

    await EvaluationGenerator.generate_responses(
        eval_set=eval_set,
        agent_module_path="some.agent.module",
        repeat_num=1,
        user_simulator_config=user_simulator_config,
    )

    mock_process_query.assert_called_once()
    user_simulator = mock_process_query.call_args.args[1]
    assert isinstance(user_simulator, LlmBackedUserSimulator)
    assert user_simulator._config.model == "gemini-2.5-flash"
    assert user_simulator._config.max_allowed_invocations == 5
    assert (
        user_simulator._config.custom_instructions
        == "custom {{ stop_signal }} {{ conversation_plan }} {{"
        " conversation_history }}"
    )


class TestLiveSessionCallbacks:
  """Unit tests verifying that _LiveSession manually triggers callbacks."""

  @pytest.mark.asyncio
  async def test_live_session_manually_triggers_callbacks(self, mocker):
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.agents.llm_agent import Agent
    from google.adk.models.llm_request import LlmRequest

    # 1. Setup mock runner, agent, and session
    mock_runner = mocker.MagicMock()
    mock_runner.session_service.append_event = mocker.AsyncMock()
    mock_session = mocker.MagicMock()
    mock_agent = mocker.MagicMock(spec=Agent)
    mock_runner.agent = mock_agent
    mock_runner._find_agent_to_run.return_value = mock_agent

    mock_agent.name = "test_agent"

    # Mock _llm_flow._preprocess_async to set dummy instruction
    async def mock_preprocess_async(invocation_context, llm_request):
      llm_request.config.system_instruction = "mock instruction"
      return
      yield  # make it an async generator

    mock_flow = mocker.MagicMock()
    mock_flow._preprocess_async = mock_preprocess_async
    mock_agent._llm_flow = mock_flow

    # Mock run_live stream yielding one event
    mock_event = Event(
        author="agent",
        content=types.Content(parts=[types.Part(text="Hello")]),
        invocation_id="test_invocation_id",
    )

    async def mock_run_live(*args, **kwargs):
      yield mock_event

    mock_agent.run_live.return_value = mock_run_live()

    # Mock plugin_manager on invocation context
    mock_plugin_manager = mocker.MagicMock()
    mock_plugin_manager.run_before_model_callback = mocker.AsyncMock()
    mock_plugin_manager.run_after_model_callback = mocker.AsyncMock()
    mock_runner._new_invocation_context.return_value.plugin_manager = (
        mock_plugin_manager
    )
    mock_runner._new_invocation_context.return_value.agent = mock_agent

    # 2. Instantiate and enter _LiveSession
    live_session = _LiveSession(
        runner=mock_runner,
        session=mock_session,
        user_id="test_user",
        session_id="test_session",
    )

    # Directly run _consume_events as a coroutine for synchronous-style testing
    await live_session._consume_events()

    # 3. Assertions
    mock_plugin_manager.run_before_model_callback.assert_called_once()
    called_before_args = mock_plugin_manager.run_before_model_callback.call_args
    assert isinstance(
        called_before_args.kwargs["callback_context"], CallbackContext
    )
    assert isinstance(called_before_args.kwargs["llm_request"], LlmRequest)
    assert (
        called_before_args.kwargs["llm_request"].config.system_instruction
        == "mock instruction"
    )

    mock_plugin_manager.run_after_model_callback.assert_called_once()
    called_after_args = mock_plugin_manager.run_after_model_callback.call_args
    assert isinstance(
        called_after_args.kwargs["callback_context"], CallbackContext
    )
    assert isinstance(called_after_args.kwargs["llm_response"], Event)
    assert called_after_args.kwargs["llm_response"] == mock_event

  @pytest.mark.asyncio
  async def test_live_session_manually_triggers_callbacks_with_tools(
      self, mocker
  ):
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.agents.llm_agent import Agent
    from google.adk.models.llm_request import LlmRequest

    # 1. Setup mock runner, agent, and session
    mock_runner = mocker.MagicMock()
    mock_runner.session_service.append_event = mocker.AsyncMock()
    mock_session = mocker.MagicMock()
    mock_agent = mocker.MagicMock(spec=Agent)
    mock_runner.agent = mock_agent
    mock_runner._find_agent_to_run.return_value = mock_agent

    mock_agent.name = "test_agent"

    # Set up a mock tool
    mock_tool = mocker.MagicMock()
    mock_tool.name = "get_weather"
    mock_decl = types.FunctionDeclaration(
        name="get_weather",
        description="Get weather details",
    )
    mock_tool._get_declaration.return_value = mock_decl

    # Mock _llm_flow._preprocess_async to set instruction and append tool
    async def mock_preprocess_async(invocation_context, llm_request):
      llm_request.config.system_instruction = "mock instruction"
      llm_request.append_tools([mock_tool])
      return
      yield  # make it an async generator

    mock_flow = mocker.MagicMock()
    mock_flow._preprocess_async = mock_preprocess_async
    mock_agent._llm_flow = mock_flow

    # Mock run_live stream yielding one event
    mock_event = Event(
        author="agent",
        content=types.Content(parts=[types.Part(text="Hello")]),
        invocation_id="test_invocation_id",
    )

    async def mock_run_live(*args, **kwargs):
      yield mock_event

    mock_agent.run_live.return_value = mock_run_live()

    # Mock plugin_manager on invocation context
    mock_plugin_manager = mocker.MagicMock()
    mock_plugin_manager.run_before_model_callback = mocker.AsyncMock()
    mock_plugin_manager.run_after_model_callback = mocker.AsyncMock()
    mock_runner._new_invocation_context.return_value.plugin_manager = (
        mock_plugin_manager
    )
    mock_runner._new_invocation_context.return_value.agent = mock_agent

    # 2. Instantiate and enter _LiveSession
    live_session = _LiveSession(
        runner=mock_runner,
        session=mock_session,
        user_id="test_user",
        session_id="test_session",
    )

    # Directly run _consume_events as a coroutine
    await live_session._consume_events()

    # 3. Assertions
    mock_plugin_manager.run_before_model_callback.assert_called_once()
    called_before_args = mock_plugin_manager.run_before_model_callback.call_args
    assert isinstance(
        called_before_args.kwargs["callback_context"], CallbackContext
    )

    llm_request = called_before_args.kwargs["llm_request"]
    assert isinstance(llm_request, LlmRequest)
    assert llm_request.config.system_instruction == "mock instruction"

    # Assert that tool was correctly wrapped under types.Tool format
    assert len(llm_request.config.tools) == 1
    wrapped_tool = llm_request.config.tools[0]
    assert isinstance(wrapped_tool, types.Tool)
    assert len(wrapped_tool.function_declarations) == 1
    assert wrapped_tool.function_declarations[0].name == "get_weather"

    mock_plugin_manager.run_after_model_callback.assert_called_once()
    called_after_args = mock_plugin_manager.run_after_model_callback.call_args
    assert isinstance(
        called_after_args.kwargs["callback_context"], CallbackContext
    )
    assert isinstance(called_after_args.kwargs["llm_response"], Event)
    assert called_after_args.kwargs["llm_response"] == mock_event


class TestLiveSessionNodeRouting:
  """Verifies non-Agent BaseNode roots are driven via `Runner.run_live`."""

  @pytest.mark.asyncio
  async def test_workflow_root_uses_runner_run_live(self, mocker):
    from google.adk.workflow import Workflow

    # A Workflow has no `_llm_flow`/`run_live`; the session must fall back to
    # `Runner.run_live`, which handles node scheduling and function calls.
    mock_workflow = mocker.MagicMock(spec=Workflow)
    mock_runner = mocker.MagicMock()
    mock_runner.agent = mock_workflow

    mock_event = Event(
        author="agent",
        content=types.Content(parts=[types.Part(text="Hi")]),
        invocation_id="unused",
        turn_complete=True,
    )

    async def mock_run_live(*args, **kwargs):
      yield mock_event

    mock_runner.run_live.return_value = mock_run_live()

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="test_user",
        session_id="test_session",
    )

    await live_session._consume_events()

    # The Agent-only driver must not be touched for a Workflow root.
    mock_runner._new_invocation_context.assert_not_called()
    mock_runner.run_live.assert_called_once()
    call_kwargs = mock_runner.run_live.call_args.kwargs
    assert call_kwargs["user_id"] == "test_user"
    assert call_kwargs["session_id"] == "test_session"

    # The event is re-stamped with the turn's invocation id and enqueued, and
    # the agent's turn-complete releases the waiter.
    queued_event = await live_session.event_queue.get()
    assert queued_event.invocation_id == live_session.current_invocation_id
    assert live_session.turn_complete_event.is_set()
    assert live_session.live_finished.is_set()

  @pytest.mark.asyncio
  async def test_workflow_root_swallows_tool_call_turn_complete(self, mocker):
    from google.adk.workflow import Workflow

    # The intermediate `turn_complete` that accompanies a tool call must not
    # release the waiter; only the true end-of-turn after the model continues.
    mock_workflow = mocker.MagicMock(spec=Workflow)
    mock_runner = mocker.MagicMock()
    mock_runner.agent = mock_workflow

    # A tool call and its `turn_complete` arrive as separate events.
    fc_event = Event(
        author="dob_verifier_agent",
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="validate_date_of_birth",
                        args={"dob": "1985-07-12"},
                    )
                )
            ]
        ),
        invocation_id="unused",
    )
    intermediate_turn_complete = Event(
        author="dob_verifier_agent",
        invocation_id="unused",
        turn_complete=True,
    )
    # The real end-of-turn after the model continues.
    final_event = Event(
        author="dob_verifier_agent",
        content=types.Content(
            parts=[types.Part(text="Your identity is verified.")]
        ),
        invocation_id="unused",
        turn_complete=True,
    )

    async def mock_run_live(*args, **kwargs):
      yield fc_event
      assert not live_session.turn_complete_event.is_set()
      yield intermediate_turn_complete
      assert not live_session.turn_complete_event.is_set()
      yield final_event

    mock_runner.run_live.return_value = mock_run_live()

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="test_user",
        session_id="test_session",
    )
    mocker.patch.object(
        live_session,
        "_record_node_app_details",
        new=mocker.AsyncMock(return_value={}),
    )

    await live_session._consume_node_events()

    # The waiter is released only on the true end-of-turn.
    assert live_session.turn_complete_event.is_set()

  @pytest.mark.asyncio
  async def test_workflow_root_finish_task_does_not_swallow_next_turn(
      self, mocker
  ):
    from google.adk.workflow import Workflow

    # `finish_task` hands off to the next agent, so its following `turn_complete`
    # (the next agent's question) is a real end-of-turn and must not be swallowed
    # -- otherwise the harness hangs.
    mock_workflow = mocker.MagicMock(spec=Workflow)
    mock_runner = mocker.MagicMock()
    mock_runner.agent = mock_workflow

    finish_task_event = Event(
        author="greeter_agent",
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="finish_task", args={"result": "John Doe"}
                    )
                )
            ]
        ),
        invocation_id="unused",
    )
    # The next agent takes over and asks its first question, ending the turn.
    next_agent_turn = Event(
        author="dob_verifier_agent",
        content=types.Content(
            parts=[types.Part(text="What is your date of birth?")]
        ),
        invocation_id="unused",
        turn_complete=True,
    )

    async def mock_run_live(*args, **kwargs):
      yield finish_task_event
      yield next_agent_turn

    mock_runner.run_live.return_value = mock_run_live()

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="test_user",
        session_id="test_session",
    )
    mocker.patch.object(
        live_session,
        "_record_node_app_details",
        new=mocker.AsyncMock(return_value={}),
    )

    await live_session._consume_node_events()

    # The next agent's turn_complete must release the waiter.
    assert live_session.turn_complete_event.is_set()

  @pytest.mark.asyncio
  async def test_workflow_root_tolerates_normal_ws_closure(self, mocker):
    from google.adk.workflow import Workflow
    from google.genai import errors

    # The node runner unwraps the end-of-session `1000` closure and re-raises it
    # from `run_live`; the session must treat it as a normal end of stream
    # rather than aborting the eval case.
    mock_workflow = mocker.MagicMock(spec=Workflow)
    mock_runner = mocker.MagicMock()
    mock_runner.agent = mock_workflow

    async def mock_run_live(*args, **kwargs):
      raise errors.APIError(1000, {}, None)
      yield  # pragma: no cover - makes this an async generator

    mock_runner.run_live.return_value = mock_run_live()

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="test_user",
        session_id="test_session",
    )

    # Must not raise; the normal closure is swallowed.
    await live_session._consume_events()

    # The `finally` still flags the stream finished and unblocks waiters.
    assert live_session.live_finished.is_set()
    assert live_session.turn_complete_event.is_set()

  @pytest.mark.asyncio
  async def test_workflow_root_reraises_abnormal_ws_closure(self, mocker):
    from google.adk.workflow import Workflow
    from google.genai import errors

    # A non-1000 closure is a real failure and must propagate.
    mock_workflow = mocker.MagicMock(spec=Workflow)
    mock_runner = mocker.MagicMock()
    mock_runner.agent = mock_workflow

    async def mock_run_live(*args, **kwargs):
      raise errors.APIError(1011, {}, None)
      yield  # pragma: no cover - makes this an async generator

    mock_runner.run_live.return_value = mock_run_live()

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="test_user",
        session_id="test_session",
    )

    with pytest.raises(errors.APIError):
      await live_session._consume_events()

  @pytest.mark.asyncio
  async def test_workflow_fires_after_model_callback_by_author(self, mocker):
    from google.adk.workflow import Workflow

    mock_workflow = mocker.MagicMock(spec=Workflow)
    mock_runner = mocker.MagicMock()
    mock_runner.agent = mock_workflow
    mock_runner.plugin_manager.run_after_model_callback = mocker.AsyncMock()

    greeter_event = Event(author="greeter", invocation_id="x")
    other_event = Event(author="unrecorded_agent", invocation_id="x")

    async def mock_run_live(*args, **kwargs):
      yield greeter_event
      yield other_event

    mock_runner.run_live.return_value = mock_run_live()

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="u",
        session_id="s",
    )
    greeter_context = mocker.MagicMock()
    mocker.patch.object(
        live_session,
        "_record_node_app_details",
        new=mocker.AsyncMock(return_value={"greeter": greeter_context}),
    )

    await live_session._consume_node_events()

    # Only the recorded author's events replay after_model_callback, and with
    # that author's callback context.
    mock_runner.plugin_manager.run_after_model_callback.assert_called_once_with(
        callback_context=greeter_context, llm_response=greeter_event
    )


class TestLiveSessionNodeAppDetails:
  """Verifies the stop-gap that records autorater app details for node roots.

  ``_record_app_details_for_agent`` (the per-agent preprocess + callback firing)
  is exercised by ``TestLiveSessionCallbacks``; here we focus on the node graph
  enumeration/mapping/skip logic in ``_record_node_app_details``.
  """

  def _make_agent_node(self, mocker, name: str):
    from google.adk.agents.llm_agent import Agent

    agent = mocker.MagicMock(spec=Agent)
    agent.name = name
    return agent

  def _make_runner(self, mocker, nodes):
    mock_workflow = mocker.MagicMock()
    mock_workflow.graph.nodes = nodes

    mock_runner = mocker.MagicMock()
    mock_runner.agent = mock_workflow
    # `model_copy` carries the target agent onto the per-agent context so
    # `_record_app_details_for_agent` sees the right agent.
    base_ic = mock_runner._new_invocation_context.return_value
    base_ic.model_copy.side_effect = lambda update: mocker.MagicMock(
        agent=update["agent"]
    )
    return mock_runner

  @pytest.mark.asyncio
  async def test_record_node_app_details_maps_each_agent(self, mocker):
    greeter = self._make_agent_node(mocker, "greeter")
    verifier = self._make_agent_node(mocker, "verifier")
    mock_runner = self._make_runner(mocker, [greeter, verifier])

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="u",
        session_id="s",
    )

    # Return a distinct callback context per recorded agent.
    greeter_context = mocker.sentinel.greeter_context
    verifier_context = mocker.sentinel.verifier_context
    mocker.patch.object(
        live_session,
        "_record_app_details_for_agent",
        new=mocker.AsyncMock(side_effect=[greeter_context, verifier_context]),
    )

    callback_context_by_author = await live_session._record_node_app_details()

    assert callback_context_by_author == {
        "greeter": greeter_context,
        "verifier": verifier_context,
    }

  @pytest.mark.asyncio
  async def test_record_node_app_details_no_graph_returns_empty(self, mocker):
    mock_runner = mocker.MagicMock()
    mock_runner.agent = object()  # no `graph` attribute

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="u",
        session_id="s",
    )

    assert await live_session._record_node_app_details() == {}

  @pytest.mark.asyncio
  async def test_record_node_app_details_skips_failed_agent(self, mocker):
    good = self._make_agent_node(mocker, "good")
    bad = self._make_agent_node(mocker, "bad")
    mock_runner = self._make_runner(mocker, [bad, good])

    live_session = _LiveSession(
        runner=mock_runner,
        session=mocker.MagicMock(),
        user_id="u",
        session_id="s",
    )

    good_context = mocker.sentinel.good_context

    async def record(ic):
      if ic.agent.name == "bad":
        raise RuntimeError("boom")
      return good_context

    mocker.patch.object(
        live_session,
        "_record_app_details_for_agent",
        new=mocker.AsyncMock(side_effect=record),
    )

    # The failing agent is skipped; the healthy one is still recorded.
    callback_context_by_author = await live_session._record_node_app_details()
    assert callback_context_by_author == {"good": good_context}


def test_convert_events_preserves_tool_calls_when_skip_summarization():
  """Regression test for tool calls dropped from invocation_events.

  When an event has skip_summarization=True, is_final_response() returns True
  even if the event contains function calls.  Previously such an event was
  treated as final_event and excluded from invocation_events, causing
  get_all_tool_calls() to return an empty list and tool_trajectory_avg_score
  to always be 0.0 despite matching tool calls.
  """
  events = [
      Event(
          invocation_id="inv1",
          author="user",
          content=types.Content(
              parts=[types.Part(text="run a query")], role="user"
          ),
          timestamp=1000.0,
      ),
      Event(
          invocation_id="inv1",
          author="agent",
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          id="call_01",
                          name="execute_sql",
                          args={"project_id": "my-proj", "query": "SELECT 1"},
                      )
                  )
              ]
          ),
          actions=EventActions(skip_summarization=True),
      ),
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)
  assert len(invocations) == 1

  tool_calls = get_all_tool_calls(invocations[0].intermediate_data)
  assert len(tool_calls) == 1
  assert tool_calls[0].name == "execute_sql"
  assert tool_calls[0].args == {"project_id": "my-proj", "query": "SELECT 1"}


def _confirmation_session_events() -> list[Event]:
  """Events of one invocation where a tool needed confirmation.

  The user's reply to `adk_request_confirmation` is a user event in the same
  invocation, after the user's message, as a real session records it.
  """

  def function_call(call_id: str, name: str, args: dict) -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(id=call_id, name=name, args=args)
    )

  def function_response(call_id: str, name: str, response: dict) -> types.Part:
    return types.Part(
        function_response=types.FunctionResponse(
            id=call_id, name=name, response=response
        )
    )

  def event(author: str, part: types.Part, timestamp: float) -> Event:
    return Event(
        invocation_id="inv1",
        author=author,
        content=types.Content(
            parts=[part], role="user" if author == "user" else "model"
        ),
        timestamp=timestamp,
    )

  return [
      event("user", types.Part(text="Cancel order 42"), 1000.0),
      event(
          "agent",
          function_call("call_1", "cancel_order", {"order_id": "42"}),
          1001.0,
      ),
      event(
          "agent",
          function_call(
              "adk-confirm-1",
              "adk_request_confirmation",
              {"originalFunctionCall": {"id": "call_1"}},
          ),
          1002.0,
      ),
      event(
          "user",
          function_response(
              "adk-confirm-1", "adk_request_confirmation", {"confirmed": True}
          ),
          1010.0,
      ),
      event(
          "agent",
          function_response("call_1", "cancel_order", {"status": "cancelled"}),
          1011.0,
      ),
      event("agent", types.Part(text="Order 42 is cancelled."), 1012.0),
  ]


def test_convert_events_keeps_user_message_after_confirmation_reply():
  """The reply to a tool confirmation does not replace the user's message.

  Previously the reply, a later user event in the same invocation, became the
  invocation's `user_content`. An eval case saved from such a session then
  sent that function response as the first message of a new session, and
  running it failed with "Function call not found for function response ids".
  """
  invocations = EvaluationGenerator.convert_events_to_eval_invocations(
      _confirmation_session_events()
  )

  assert len(invocations) == 1
  invocation = invocations[0]
  assert invocation.user_content.parts[0].text == "Cancel order 42"
  assert invocation.creation_timestamp == 1000.0
  assert invocation.final_response.parts[0].text == "Order 42 is cancelled."
  tool_calls = get_all_tool_calls(invocation.intermediate_data)
  assert [call.name for call in tool_calls] == ["cancel_order"]


def test_convert_events_uses_function_response_when_it_is_the_only_user_event():
  """A function-response-only user event still counts when nothing precedes it.

  An invocation can start with the user answering a function call, for
  example a long-running tool's result sent in a later invocation. With no
  user message before it, that event stays the invocation's user content.
  """
  events = _confirmation_session_events()[3:]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert len(invocations) == 1
  user_part = invocations[0].user_content.parts[0]
  assert user_part.function_response.name == "adk_request_confirmation"
  assert invocations[0].creation_timestamp == 1010.0


class _SpyPlugin(BasePlugin):
  """A user-defined plugin used to assert merge behavior."""

  pass


class TestGenerateInferencesFromRootAgentWithApp:
  """Tests that App.plugins / configs are honored when an App is provided."""

  @pytest.fixture
  def runner_cls(self, mocker):
    """Patches Runner and returns the patched class for kwargs inspection."""
    mock_runner_cls = mocker.patch(
        "google.adk.evaluation.evaluation_generator.Runner"
    )
    mock_runner_instance = mocker.AsyncMock()
    mock_runner_instance.__aenter__.return_value = mock_runner_instance
    mock_runner_cls.return_value = mock_runner_instance
    yield mock_runner_cls

  @pytest.fixture
  def stop_immediately_simulator(self, mocker):
    """Returns a UserSimulator that stops on first call (no inference work)."""
    sim = mocker.MagicMock(spec=UserSimulator)
    sim.get_next_user_message = mocker.AsyncMock(
        return_value=NextUserMessage(
            status=UserSimulatorStatus.STOP_SIGNAL_DETECTED
        )
    )
    return sim

  @pytest.mark.asyncio
  async def test_runner_built_from_app_when_provided(
      self, runner_cls, mock_session_service, stop_immediately_simulator
  ):
    """When `app` is passed, Runner is built with `app=` (merged) instead of `agent=`."""
    root_agent = BaseAgent(name="root_agent")
    user_plugin = _SpyPlugin(name="user_plugin")
    app = App(name="my_app", root_agent=root_agent, plugins=[user_plugin])

    await EvaluationGenerator._generate_inferences_from_root_agent(
        root_agent=root_agent,
        user_simulator=stop_immediately_simulator,
        app=app,
    )

    runner_cls.assert_called_once()
    kwargs = runner_cls.call_args.kwargs
    assert "agent" not in kwargs, (
        "Runner must not receive `agent=` when `app=` is provided "
        "(would raise ValueError)."
    )
    assert "plugins" not in kwargs, (
        "Runner must not receive `plugins=` when `app=` is provided "
        "(would raise ValueError)."
    )
    runner_app = kwargs["app"]
    assert isinstance(runner_app, App)
    plugin_names = [p.name for p in runner_app.plugins]
    assert (
        "user_plugin" in plugin_names
    ), "User plugin must be preserved in the merged App passed to Runner."
    assert "request_intercepter_plugin" in plugin_names
    assert "ensure_retry_options" in plugin_names

  @pytest.mark.asyncio
  async def test_user_app_is_not_mutated(
      self, runner_cls, mock_session_service, stop_immediately_simulator
  ):
    """The user's App instance must not be mutated across eval runs."""
    root_agent = BaseAgent(name="root_agent")
    user_plugin = _SpyPlugin(name="user_plugin")
    app = App(name="my_app", root_agent=root_agent, plugins=[user_plugin])
    original_plugins_id = id(app.plugins)

    for _ in range(3):
      await EvaluationGenerator._generate_inferences_from_root_agent(
          root_agent=root_agent,
          user_simulator=stop_immediately_simulator,
          app=app,
      )

    # The user's App instance must still hold exactly its original plugin set,
    # regardless of how many eval runs reused it.
    assert app.plugins == [user_plugin]
    assert id(app.plugins) == original_plugins_id

  @pytest.mark.asyncio
  async def test_runner_wraps_bare_agent_in_app_when_no_app(
      self, runner_cls, mock_session_service, stop_immediately_simulator
  ):
    """Without an App, the bare agent is wrapped in an App with eval plugins."""
    root_agent = BaseAgent(name="root_agent")

    await EvaluationGenerator._generate_inferences_from_root_agent(
        root_agent=root_agent,
        user_simulator=stop_immediately_simulator,
    )

    runner_cls.assert_called_once()
    kwargs = runner_cls.call_args.kwargs
    assert "agent" not in kwargs
    assert "plugins" not in kwargs
    runner_app = kwargs["app"]
    assert isinstance(runner_app, App)
    assert runner_app.root_agent is root_agent
    plugin_names = [p.name for p in runner_app.plugins]
    assert plugin_names == [
        "request_intercepter_plugin",
        "ensure_retry_options",
    ]

  @pytest.mark.asyncio
  async def test_root_agent_override_propagates_to_merged_app(
      self, runner_cls, mock_session_service, stop_immediately_simulator
  ):
    """If a sub-agent is passed as root_agent, the merged App reflects that."""
    full_root = BaseAgent(name="full_root")
    sub_agent = BaseAgent(name="sub_agent")
    app = App(name="my_app", root_agent=full_root)

    await EvaluationGenerator._generate_inferences_from_root_agent(
        root_agent=sub_agent,
        user_simulator=stop_immediately_simulator,
        app=app,
    )

    runner_app = runner_cls.call_args.kwargs["app"]
    assert runner_app.root_agent is sub_agent
    # User's App must be untouched.
    assert app.root_agent is full_root


class TestBuildEvalRunnerKwargs:
  """Tests that the eval Runner kwargs build a real Runner without warnings."""

  @pytest.mark.parametrize(
      "app_name",
      # Eval app names come from the eval session (e.g. an eval case's
      # `session_input.app_name`) and are not always valid App names. The
      # legacy Runner path accepted them, so must this.
      ["my_app", "my-agent.evalset"],
  )
  def test_no_app_builds_runner_without_deprecation_warning(self, app_name):
    root_agent = BaseAgent(name="root_agent")
    eval_plugin = _SpyPlugin(name="eval_plugin")

    kwargs = evaluation_generator_module._build_eval_runner_kwargs(
        root_agent=root_agent,
        app_name=app_name,
        app=None,
        internal_eval_plugins=[eval_plugin],
    )
    with warnings.catch_warnings():
      warnings.simplefilter("error", DeprecationWarning)
      runner = Runner(**kwargs, session_service=InMemorySessionService())

    assert runner.app_name == app_name
    assert runner.agent is root_agent
    assert [p.name for p in runner.plugin_manager.plugins] == ["eval_plugin"]

  def test_no_app_empty_app_name_raises_value_error(self):
    """Empty app_name without an App raises ValueError, matching Runner."""
    root_agent = BaseAgent(name="root_agent")

    with pytest.raises(
        ValueError,
        match="app_name is required when agent is provided without app.",
    ):
      evaluation_generator_module._build_eval_runner_kwargs(
          root_agent=root_agent,
          app_name="",
          app=None,
          internal_eval_plugins=[],
      )


# -----------------------------------------------------------------------------
# `generate_responses_from_session` -- replays a recorded session file instead of
# invoking an agent, annotating each eval row with what the session actually did.
# -----------------------------------------------------------------------------


def _write_session_file(tmp_path, events: list[Event]) -> str:
  session = Session(
      id="recorded_session",
      app_name="test_app",
      user_id="test_user",
      events=events,
  )
  session_file = tmp_path / "session.json"
  session_file.write_text(session.model_dump_json())
  return str(session_file)


def _recorded_events() -> list[Event]:
  return [
      _build_event("user", [types.Part(text="Roll a 6 sided dice")], "inv1"),
      _build_event(
          "agent",
          [
              types.Part(
                  function_call=types.FunctionCall(
                      name="roll_die", args={"sides": 6}
                  )
              )
          ],
          "inv1",
      ),
      _build_event("agent", [types.Part(text="I rolled a 4.")], "inv1"),
      _build_event("user", [types.Part(text="Thanks")], "inv2"),
      _build_event("agent", [types.Part(text="You are welcome.")], "inv2"),
  ]


def test_generate_responses_from_session_annotates_rows_from_session(tmp_path):
  """Each eval row gains the tool calls and final text of its invocation."""
  session_path = _write_session_file(tmp_path, _recorded_events())
  eval_dataset = [[
      {"query": "Roll a 6 sided dice"},
      {"query": "Thanks"},
  ]]

  results = EvaluationGenerator.generate_responses_from_session(
      session_path, eval_dataset
  )

  # One result per entry in the eval dataset.
  assert len(results) == 1
  first, second = results[0]
  assert first["actual_tool_use"] == [
      {"tool_name": "roll_die", "tool_input": {"sides": 6}}
  ]
  assert first["response"] == "I rolled a 4."
  # The second invocation used no tools.
  assert second["actual_tool_use"] == []
  assert second["response"] == "You are welcome."


def test_generate_responses_from_session_matches_repeated_queries_in_order(
    tmp_path,
):
  """Each occurrence gets only its own answer and tool calls."""
  events = _recorded_events()
  query = "Roll a 6 sided dice"
  events.extend([
      _build_event("user", [types.Part(text=query)], "inv3"),
      _build_event("agent", [types.Part(text="I cannot roll again.")], "inv3"),
  ])
  session_path = _write_session_file(tmp_path, events)

  results = EvaluationGenerator.generate_responses_from_session(
      session_path, [[{"query": query} for _ in range(3)], [{"query": query}]]
  )

  first, second, missing = results[0]
  assert first["response"] == "I rolled a 4."
  assert first["actual_tool_use"] == [
      {"tool_name": "roll_die", "tool_input": {"sides": 6}}
  ]
  assert second["response"] == "I cannot roll again."
  assert second["actual_tool_use"] == []
  assert missing["response"] is None
  assert missing["actual_tool_use"] == []
  assert results[1] == [first]


def test_generate_responses_from_session_skips_rewound_query_occurrences(
    tmp_path,
):
  """A discarded turn does not consume the match for its replacement."""
  events = _recorded_events()
  events.extend([
      Event(
          invocation_id="rewind",
          author="user",
          actions=EventActions(rewind_before_invocation_id="inv1"),
      ),
      _build_event("user", [types.Part(text="Roll a 6 sided dice")], "inv3"),
      _build_event("agent", [types.Part(text="I rolled a 2.")], "inv3"),
  ])

  results = EvaluationGenerator.generate_responses_from_session(
      _write_session_file(tmp_path, events),
      [[{"query": "Roll a 6 sided dice"}]],
  )

  assert results[0][0]["response"] == "I rolled a 2."
  assert results[0][0]["actual_tool_use"] == []


def test_generate_responses_from_session_query_absent_from_session(tmp_path):
  """A query the session never saw yields no tool calls and no response."""
  session_path = _write_session_file(tmp_path, _recorded_events())

  results = EvaluationGenerator.generate_responses_from_session(
      session_path, [[{"query": "Roll a 20 sided dice"}]]
  )

  assert results[0][0]["actual_tool_use"] == []
  assert results[0][0]["response"] is None


def test_generate_responses_from_session_scopes_by_invocation_id(tmp_path):
  """Only events sharing the matched user event's invocation id are used."""
  events = [
      _build_event("user", [types.Part(text="Roll a 6 sided dice")], "inv1"),
      _build_event("agent", [types.Part(text="I rolled a 4.")], "inv1"),
      # A different invocation whose tool call must not leak into inv1.
      _build_event("user", [types.Part(text="Book a flight")], "inv2"),
      _build_event(
          "agent",
          [
              types.Part(
                  function_call=types.FunctionCall(
                      name="book_flight", args={"to": "LAX"}
                  )
              )
          ],
          "inv2",
      ),
  ]
  session_path = _write_session_file(tmp_path, events)

  results = EvaluationGenerator.generate_responses_from_session(
      session_path, [[{"query": "Roll a 6 sided dice"}]]
  )

  assert results[0][0]["actual_tool_use"] == []
  assert results[0][0]["response"] == "I rolled a 4."


_real_open = builtins.open


def _non_utf8_default_open(file, mode="r", *args, **kwargs):
  """Emulates a platform whose default text encoding is not UTF-8.

  Falls back to ASCII when a text-mode open does not specify an encoding, so a
  missing `encoding="utf-8"` argument raises instead of silently depending on
  the host locale (for example cp1252 on Windows).
  """
  if "b" not in mode and "encoding" not in kwargs:
    kwargs["encoding"] = "ascii"
  return _real_open(file, mode, *args, **kwargs)


def test_generate_responses_from_session_reads_non_ascii_with_non_utf8_default(
    tmp_path, mocker
):
  """The session file must be read as UTF-8 regardless of platform locale.

  Session files serialized via `model_dump_json` contain raw (unescaped)
  non-ASCII characters, so reading them without an explicit UTF-8 encoding
  fails on platforms whose default encoding is not UTF-8.
  """
  non_ascii_text = "😀 你好 café"
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      events=[
          Event(
              author="user",
              invocation_id="inv1",
              content=types.Content(
                  role="user", parts=[types.Part(text=non_ascii_text)]
              ),
          ),
          Event(
              author="agent",
              invocation_id="inv1",
              content=types.Content(
                  role="model",
                  parts=[types.Part(text="response " + non_ascii_text)],
              ),
          ),
      ],
  )
  session_path = tmp_path / "session.json"
  session_path.write_text(session.model_dump_json(), encoding="utf-8")

  mocker.patch.object(
      evaluation_generator_module, "open", _non_utf8_default_open, create=True
  )

  results = EvaluationGenerator.generate_responses_from_session(
      str(session_path), [[{"query": non_ascii_text}]]
  )

  assert results[0][0]["query"] == non_ascii_text
  assert results[0][0]["response"] == "response " + non_ascii_text


def test_convert_events_records_invocation_events_including_final_response():
  """Invocation events capture metadata (usage/model) for efficiency.

  This includes the final response event, whose metadata is preserved on
  InvocationEvent while its text content is omitted to prevent duplication.
  """
  events = [
      Event(
          invocation_id="inv1",
          author="user",
          content=types.Content(parts=[types.Part(text="Hi")], role="user"),
          timestamp=1000.0,
      ),
      Event(
          invocation_id="inv1",
          author="agent",
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(name="tool1", args={})
                  )
              ]
          ),
          model_version="gemini-2.5-flash",
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=10,
              candidates_token_count=5,
              total_token_count=15,
          ),
      ),
      # Tool-result event: framework produced, no model usage metadata.
      Event(
          invocation_id="inv1",
          author="agent",
          content=types.Content(
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name="tool1", response={"result": "ok"}
                      )
                  )
              ]
          ),
      ),
      # Final response event: metadata is captured on InvocationEvent even
      # though plain text content is omitted from intermediate events.
      Event(
          invocation_id="inv1",
          author="agent",
          content=types.Content(parts=[types.Part(text="All done.")]),
          model_version="gemini-2.5-flash",
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=20,
              candidates_token_count=8,
              total_token_count=28,
          ),
      ),
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert len(invocations) == 1
  invocation = invocations[0]
  assert invocation.final_response == types.Content(
      parts=[types.Part(text="All done.")]
  )
  invocation_events = invocation.intermediate_data.invocation_events
  assert len(invocation_events) == 3
  # First event: function call
  assert invocation_events[0].content is not None
  assert invocation_events[0].usage_metadata.total_token_count == 15
  assert invocation_events[0].model_version == "gemini-2.5-flash"
  # Second event: tool response
  assert invocation_events[1].content is not None
  assert invocation_events[1].usage_metadata is None
  # Third event: final response (content omitted to prevent judge duplication)
  assert invocation_events[2].content is None
  assert invocation_events[2].usage_metadata.total_token_count == 28
  assert invocation_events[2].model_version == "gemini-2.5-flash"


def test_convert_events_empty_invocation_events_when_no_agent_events():
  """invocation_events is empty for an invocation with no agent events."""
  events = [
      Event(
          invocation_id="inv1",
          author="user",
          content=types.Content(parts=[types.Part(text="Hi")], role="user"),
          timestamp=1000.0,
      ),
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert len(invocations) == 1
  assert invocations[0].intermediate_data.invocation_events == []


@pytest.mark.parametrize("state_invocation_id", ["p-state-update", ""])
def test_convert_events_skips_state_only_events(state_invocation_id):
  """A state-only event does not become an invocation with no user content."""
  events = [
      _build_event("user", [types.Part(text="Hello")], "inv1"),
      _build_event("agent", [types.Part(text="Hi there!")], "inv1"),
      Event(
          invocation_id=state_invocation_id,
          author="user",
          actions=EventActions(state_delta={"status": "completed"}),
      ),
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert len(invocations) == 1
  assert invocations[0].invocation_id == "inv1"
  assert invocations[0].user_content.parts[0].text == "Hello"
  assert invocations[0].final_response.parts[0].text == "Hi there!"


def test_convert_events_drops_rewound_invocations():
  """A rewound turn and its rewind marker do not become invocations."""
  events = [
      _build_event("user", [types.Part(text="Hello")], "inv1"),
      _build_event("agent", [types.Part(text="Hi there!")], "inv1"),
      _build_event("user", [types.Part(text="Undo me")], "inv2"),
      _build_event("agent", [types.Part(text="Undone")], "inv2"),
      Event(
          invocation_id="e-rewind",
          author="user",
          actions=EventActions(rewind_before_invocation_id="inv2"),
      ),
      _build_event("user", [types.Part(text="Again")], "inv3"),
      _build_event("agent", [types.Part(text="Sure")], "inv3"),
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert [i.invocation_id for i in invocations] == ["inv1", "inv3"]


def test_convert_events_keeps_agent_turn_without_user_message():
  """An agent turn with no user message is still converted."""
  events = [
      _build_event("agent", [types.Part(text="Resumed.")], "inv1"),
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert len(invocations) == 1
  assert invocations[0].final_response.parts[0].text == "Resumed."


@pytest.mark.parametrize(
    "chunks", [["Hello"], ["Hel", "lo"], ["H", "el", "lo"]]
)
@pytest.mark.parametrize(
    "usage_position", ["before", "after", "combined", "absent"]
)
async def test_live_usage_preserved_without_extra_model_calls(
    chunks, usage_position
):
  """Exercise real Live response conversion, including consolidated final text."""
  messages = [
      types.LiveServerMessage(
          server_content=types.LiveServerContent(
              model_turn=types.Content(
                  role="model", parts=[types.Part(text=text)]
              )
          )
      )
      for text in chunks
  ]
  usage = types.UsageMetadata(
      prompt_token_count=10, response_token_count=5, total_token_count=15
  )
  if usage_position == "before":
    messages.insert(0, types.LiveServerMessage(usage_metadata=usage))
  elif usage_position == "after":
    messages.append(types.LiveServerMessage(usage_metadata=usage))
  elif usage_position == "combined":
    messages[0].usage_metadata = usage
  messages.append(
      types.LiveServerMessage(
          server_content=types.LiveServerContent(turn_complete=True)
      )
  )

  class LocalTransport:
    session_id = "test-session"

    async def receive(self):
      for message in messages:
        yield message

  connection = GeminiLlmConnection(
      LocalTransport(), model_version="gemini-live-test"
  )
  events = [_build_event("user", [types.Part(text="Hi")], "inv1")]
  async for response in connection.receive():
    events.append(
        Event(
            author="agent",
            invocation_id="inv1",
            **response.model_dump(exclude_none=True),
        )
    )
  original_events = [event.model_copy(deep=True) for event in events]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  expected_tokens = None if usage_position == "absent" else 15
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == expected_tokens
  )
  # Transport chunks and standalone usage reports belong to one generation.
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert invocations[0].final_response.parts[0].text == "Hello"
  assert events == original_events


@pytest.mark.parametrize("content", [None, types.Content(parts=[])])
def test_standalone_usage_preserved_without_model_event(content):
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          content=content,
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=10,
              candidates_token_count=5,
              total_token_count=15,
          ),
      )
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 15
  )
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )


@pytest.mark.parametrize("usage_first", [False, True])
def test_standalone_usage_keeps_separate_model_calls_and_invocations(
    usage_first,
):
  events = []
  for invocation_id in ["inv1", "inv2"]:
    for tokens in [15, 28]:
      model_event = Event(
          author="agent",
          invocation_id=invocation_id,
          model_version="gemini-test",
          content=types.Content(parts=[types.Part(text="response")]),
      )
      usage_event = Event(
          author="agent",
          invocation_id=invocation_id,
          model_version="gemini-test",
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=tokens, total_token_count=tokens
          ),
      )
      events.extend(
          [usage_event, model_event]
          if usage_first
          else [model_event, usage_event]
      )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  for invocation in invocations:
    assert [
        e.usage_metadata.total_token_count
        for e in invocation.intermediate_data.invocation_events
    ] == [15, 28]
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 43
  )
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


@pytest.mark.parametrize("different_field", ["author", "model_version"])
def test_standalone_usage_does_not_merge_into_different_model(different_field):
  model_event = Event(
      author="agent",
      invocation_id="inv1",
      model_version="gemini-test",
      content=types.Content(parts=[types.Part(text="response")]),
  )
  usage_event = Event(
      author="agent",
      invocation_id="inv1",
      model_version="gemini-test",
      usage_metadata=types.GenerateContentResponseUsageMetadata(
          prompt_token_count=15, total_token_count=15
      ),
  )
  setattr(usage_event, different_field, "different")

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(
      [model_event, usage_event]
  )

  assert len(invocations[0].intermediate_data.invocation_events) == 2
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 15
  )
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


async def _live_count_events(
    messages,
    *,
    author="agent",
    invocation_id="inv1",
    model_version="gemini-live-test",
    session_id="count-test",
):
  """Convert deterministic transport messages through the real Live adapter."""

  class LocalTransport:

    def __init__(self):
      self.session_id = session_id

    async def receive(self):
      for message in messages:
        yield message

  connection = GeminiLlmConnection(
      LocalTransport(), model_version=model_version
  )
  return [
      Event(
          author=author,
          invocation_id=invocation_id,
          **response.model_dump(exclude_none=True),
      )
      async for response in connection.receive()
  ]


def _live_text(text, *, thought=False):
  return types.LiveServerMessage(
      server_content=types.LiveServerContent(
          model_turn=types.Content(
              role="model", parts=[types.Part(text=text, thought=thought)]
          )
      )
  )


def _live_complete():
  return types.LiveServerMessage(
      server_content=types.LiveServerContent(turn_complete=True)
  )


@pytest.mark.parametrize("session_id", ["count-test", None])
@pytest.mark.parametrize(
    "shape, expected_tools, expected_text",
    [
        ("thought_split", 0, "Answer"),
        ("thought_combined", 0, "Answer"),
        ("text_tool", 1, "Checking"),
        ("tool_only", 1, None),
        ("parallel_tools", 2, None),
        ("interrupted", 0, "Hello world"),
    ],
)
async def test_live_response_segments_count_as_one_inference(
    session_id, shape, expected_tools, expected_text
):
  """Thought, text, and tools within a Live response are one inference."""
  calls = [types.FunctionCall(id="call1", name="lookup", args={})]
  if shape == "parallel_tools":
    calls.append(types.FunctionCall(id="call2", name="other", args={}))
  tool_message = types.LiveServerMessage(
      tool_call=types.LiveServerToolCall(function_calls=calls)
  )
  if shape == "thought_split":
    messages = [_live_text("Reasoning", thought=True), _live_text("Answer")]
  elif shape == "thought_combined":
    messages = [
        types.LiveServerMessage(
            server_content=types.LiveServerContent(
                model_turn=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="Reasoning", thought=True),
                        types.Part(text="Answer", thought=False),
                    ],
                )
            )
        )
    ]
  elif shape == "text_tool":
    messages = [_live_text("Checking"), tool_message]
  elif shape in ("tool_only", "parallel_tools"):
    messages = [tool_message]
  else:
    messages = [_live_text("Hello "), _live_text("world")]
  if shape == "interrupted":
    messages.append(
        types.LiveServerMessage(
            server_content=types.LiveServerContent(interrupted=True)
        )
    )
  else:
    messages.append(_live_complete())
  events = await _live_count_events(messages, session_id=session_id)
  original = [event.model_copy(deep=True) for event in events]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert (
      len(get_all_tool_calls(invocations[0].intermediate_data))
      == expected_tools
  )
  if expected_text is not None:
    assert invocations[0].final_response.parts[0].text == expected_text
  assert events == original


@pytest.mark.parametrize("session_id", ["count-test", None])
async def test_live_count_keeps_turns_and_interleaved_authors_separate(
    session_id,
):
  """An author's completion does not close another author's in-flight call."""
  first = await _live_count_events(
      [_live_text("First"), _live_complete()],
      author="child1",
      session_id=session_id,
  )
  second = await _live_count_events(
      [_live_text("Second "), _live_text("answer"), _live_complete()],
      author="child2",
      session_id=session_id,
  )
  third = await _live_count_events(
      [_live_text("Third"), _live_complete()],
      author="child1",
      session_id=session_id,
  )
  events = first[:-1] + second[:1] + first[-1:] + second[1:] + third

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 3
  )


@pytest.mark.parametrize("session_id", ["count-test", None])
async def test_typed_user_message_separates_live_generations_mid_turn(
    session_id,
):
  """A new client message closes the generation that has not completed."""
  events = await _live_count_events(
      [_live_text("First")], session_id=session_id
  )
  events.append(
      Event(
          author="user",
          invocation_id="inv1",
          content=types.Content(
              role="user", parts=[types.Part(text="New question")]
          ),
      )
  )
  events.extend(
      await _live_count_events(
          [_live_text("Second"), _live_complete()], session_id=session_id
      )
  )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )
  assert invocations[0].user_content.parts[0].text == "New question"
  assert invocations[0].final_response.parts[0].text == "Second"


@pytest.mark.parametrize("session_id", ["count-test", None])
@pytest.mark.parametrize(
    "chunks", [[b"abcdef"], [b"ab", b"cdef"], [b"ab", b"cd", b"ef"]]
)
@pytest.mark.parametrize("with_usage", [False, True])
async def test_live_audio_chunks_count_as_one_inference(
    session_id, chunks, with_usage
):
  """Audio chunk boundaries do not change the count for one generation."""
  messages = [
      types.LiveServerMessage(
          server_content=types.LiveServerContent(
              model_turn=types.Content(
                  role="model",
                  parts=[
                      types.Part(
                          inline_data=types.Blob(
                              mime_type="audio/pcm;rate=24000", data=chunk
                          )
                      )
                  ],
              )
          )
      )
      for chunk in chunks
  ]
  if with_usage:
    messages.append(
        types.LiveServerMessage(
            usage_metadata=types.UsageMetadata(
                prompt_token_count=10,
                response_token_count=5,
                total_token_count=15,
            )
        )
    )
  messages.append(_live_complete())
  events = await _live_count_events(messages, session_id=session_id)

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert TokenUsageV1Evaluator().evaluate_invocations(
      invocations
  ).overall_score == (15 if with_usage else None)
  contents = [
      event.content
      for event in invocations[0].intermediate_data.invocation_events
      if event.content is not None
  ] + [invocations[0].final_response]
  assert (
      b"".join(
          part.inline_data.data
          for content in contents
          for part in content.parts
          if part.inline_data is not None
      )
      == b"abcdef"
  )


@pytest.mark.parametrize("session_id", ["live", None])
def test_live_tool_response_closes_call_without_turn_complete(session_id):
  """Gemini 3.x tools separate two generations before turn_complete arrives."""
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id=session_id,
          model_version="model",
          content=types.Content(
              role="model",
              parts=[
                  types.Part(text="Checking"),
                  types.Part(
                      function_call=types.FunctionCall(
                          id="call1", name="lookup", args={}
                      )
                  ),
              ],
          ),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          content=types.Content(
              role="user",
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id="call1", name="lookup", response={"ok": True}
                      )
                  ),
              ],
          ),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id=session_id,
          partial=True,
          model_version="model",
          content=types.Content(
              role="model", parts=[types.Part(text="Answer")]
          ),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id=session_id,
          partial=False,
          model_version="model",
          content=types.Content(
              role="model", parts=[types.Part(text="Answer")]
          ),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id=session_id,
          turn_complete=True,
          model_version="model",
      ),
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )
  assert len(get_all_tool_calls(invocations[0].intermediate_data)) == 1
  assert invocations[0].final_response.parts[0].text == "Answer"


def test_partial_usage_is_preserved_through_serialization():
  """Usage reported on a partial chunk survives saving the invocation."""
  usage = types.GenerateContentResponseUsageMetadata(
      prompt_token_count=10, candidates_token_count=5, total_token_count=15
  )
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          partial=True,
          model_version="model",
          usage_metadata=usage,
          content=types.Content(parts=[types.Part(text="Hel")]),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          partial=False,
          model_version="model",
          content=types.Content(parts=[types.Part(text="Hello")]),
      ),
  ]
  original = [event.model_copy(deep=True) for event in events]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)
  restored = [Invocation.model_validate_json(invocations[0].model_dump_json())]

  assert (
      TokenUsageV1Evaluator().evaluate_invocations(restored).overall_score == 15
  )
  assert events == original


def test_generation_count_is_not_saved_with_the_invocation():
  """A reloaded invocation counts one call per model event.

  The generation count stays in memory so that ADK versions rejecting unknown
  fields can still read saved eval files. Rescoring a reloaded streamed run
  therefore falls back to counting its model events.
  """
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          partial=True,
          model_version="model",
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              total_token_count=15
          ),
          content=types.Content(parts=[types.Part(text="Hel")]),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          partial=False,
          model_version="model",
          content=types.Content(parts=[types.Part(text="Hello")]),
      ),
  ]
  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  restored = [Invocation.model_validate_json(invocations[0].model_dump_json())]

  evaluator = InferenceCallCountV1Evaluator()
  assert evaluator.evaluate_invocations(invocations).overall_score == 1
  assert evaluator.evaluate_invocations(restored).overall_score == 2


def test_non_live_streamed_calls_close_on_their_final_response():
  """Two SSE requests keep separate counts without Live completion markers."""
  events = []
  for answer in ["First", "Second"]:
    events.extend([
        Event(
            author="agent",
            invocation_id="inv1",
            model_version="model",
            partial=True,
            content=types.Content(parts=[types.Part(text=answer[:2])]),
        ),
        Event(
            author="agent",
            invocation_id="inv1",
            model_version="model",
            partial=False,
            content=types.Content(parts=[types.Part(text=answer)]),
        ),
    ])

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


@pytest.mark.parametrize("session_id", ["count-test", None])
async def test_live_persisted_text_without_usage_counts_a_call(session_id):
  """Persisted sessions omit partial chunks but retain one completed call."""
  events = await _live_count_events(
      [_live_text("Hel"), _live_text("lo"), _live_complete()],
      session_id=session_id,
  )
  persisted = [event for event in events if not event.partial]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(
      persisted
  )

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert invocations[0].final_response.parts[0].text == "Hello"


async def test_non_live_calls_remain_separate_from_a_live_author():
  """Grouping one author's Live stream must not deduplicate unary sub-agents."""
  events = await _live_count_events(
      [_live_text("Hel"), _live_text("lo"), _live_complete()]
  )
  events.extend([
      Event(
          author="unary_agent",
          invocation_id="inv1",
          model_version="model",
          content=types.Content(parts=[types.Part(text="First")]),
      ),
      Event(
          author="unary_agent",
          invocation_id="inv1",
          model_version="model",
          content=types.Content(parts=[types.Part(text="Second")]),
      ),
  ])

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 3
  )


@pytest.mark.parametrize("streamed", [False, True])
async def test_same_author_can_switch_from_live_to_other_requests(streamed):
  """Live grouping must not collapse later unary or SSE model requests."""
  events = await _live_count_events([_live_text("Live"), _live_complete()])
  for answer in ["First", "Second"]:
    if streamed:
      events.append(
          Event(
              author="agent",
              invocation_id="inv1",
              model_version="model",
              partial=True,
              content=types.Content(parts=[types.Part(text=answer)]),
          )
      )
    events.append(
        Event(
            author="agent",
            invocation_id="inv1",
            model_version="model",
            content=types.Content(parts=[types.Part(text=answer)]),
        )
    )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 3
  )


@pytest.mark.parametrize("session_id", ["count-test", None])
async def test_interrupted_completion_grounding_does_not_start_another_call(
    session_id,
):
  """An interrupted text flush and its grounding completion share one call."""
  events = await _live_count_events(
      [
          _live_text("Answer"),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(
                  turn_complete=True,
                  interrupted=True,
                  grounding_metadata=types.GroundingMetadata(
                      web_search_queries=["query"]
                  ),
              )
          ),
      ],
      session_id=session_id,
  )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert invocations[0].final_response.parts[0].text == "Answer"


def test_new_live_session_separates_unfinished_requests():
  """Reconnects cannot merge requests that share an author but not a session."""
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id=session_id,
          partial=True,
          model_version="model",
          content=types.Content(parts=[types.Part(text="Answer")]),
      )
      for session_id in ["first", "second"]
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


@pytest.mark.parametrize("usage_first", [False, True])
async def test_live_grouping_keeps_unary_usage_merging(usage_first):
  """Reconstructing streamed boundaries must respect unary usage merging."""
  events = await _live_count_events([_live_text("Live"), _live_complete()])
  content = Event(
      author="agent",
      invocation_id="inv1",
      model_version="model",
      content=types.Content(parts=[types.Part(text="Unary")]),
  )
  usage = Event(
      author="agent",
      invocation_id="inv1",
      model_version="model",
      usage_metadata=types.GenerateContentResponseUsageMetadata(
          prompt_token_count=10, candidates_token_count=5, total_token_count=15
      ),
  )
  events.extend([usage, content] if usage_first else [content, usage])

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 15
  )


async def _live_receiver_count_events(messages, *, session_id="receiver-test"):
  """Run the real LLM Live receiver across successive adapter receives."""

  class LocalTransport:

    def __init__(self):
      self.session_id = session_id
      self.messages = iter(messages)

    async def receive(self):
      for message in self.messages:
        yield message

  context = InvocationContext(
      invocation_id="inv1",
      agent=LlmAgent(name="agent", model="gemini-2.0-flash"),
      session=Session(id="session", app_name="test", user_id="user"),
      session_service=InMemorySessionService(),
      live_request_queue=LiveRequestQueue(),
      run_config=RunConfig(),
  )
  flow = BaseLlmFlow()
  llm_request = LlmRequest()
  connection = GeminiLlmConnection(
      LocalTransport(), model_version="gemini-live-test"
  )
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  return [
      event
      async for event in _live_llm_flow.receive_from_model(
          flow, connection, context, llm_request, context_updater
      )
  ]


@pytest.mark.parametrize("session_id", ["receiver-test", None])
@pytest.mark.parametrize("finished", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
async def test_input_transcription_does_not_split_a_live_request(
    session_id, finished, normalized
):
  """Recognized user audio arriving mid-turn does not split a generation."""
  events = await _live_receiver_count_events(
      [
          _live_text("Hello "),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(
                  input_transcription=types.Transcription(
                      text="Question", finished=finished
                  )
              )
          ),
          _live_text("world"),
          _live_complete(),
      ],
      session_id=session_id,
  )
  if normalized:
    events = EvaluationGenerator._normalize_live_transcriptions(events)

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert invocations[0].final_response.parts[0].text == "Hello world"
  if normalized:
    assert invocations[0].user_content.parts[0].text == "Question"


@pytest.mark.parametrize("session_id", ["receiver-test", None])
@pytest.mark.parametrize("normalized", [False, True])
async def test_live_barge_in_counts_interrupted_and_new_generations(
    session_id, normalized
):
  """A transcribed interruption followed by a new answer counts twice."""
  events = await _live_receiver_count_events(
      [
          _live_text("First answer"),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(interrupted=True)
          ),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(
                  input_transcription=types.Transcription(
                      text="stop", finished=True
                  )
              )
          ),
          _live_text("Stopped"),
          _live_complete(),
      ],
      session_id=session_id,
  )
  if normalized:
    events = EvaluationGenerator._normalize_live_transcriptions(events)

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert len(invocations) == 1
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )
  assert invocations[0].final_response.parts[0].text == "Stopped"
  if normalized:
    assert invocations[0].user_content.parts[0].text == "stop"


@pytest.mark.parametrize("session_id", ["receiver-test", None])
async def test_late_live_usage_is_preserved_without_starting_another_call(
    session_id,
):
  """The receiver can surface usage on its next receive after completion."""
  events = await _live_receiver_count_events(
      [
          _live_text("Answer"),
          _live_complete(),
          types.LiveServerMessage(
              usage_metadata=types.UsageMetadata(
                  prompt_token_count=10,
                  response_token_count=5,
                  total_token_count=15,
              )
          ),
      ],
      session_id=session_id,
  )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 15
  )


@pytest.mark.parametrize("session_id", ["count-test", None])
async def test_gemini_3_interruption_then_completion_counts_one_call(
    session_id,
):
  """Gemini 3.x attaches empty grounding metadata to a completion marker."""
  events = await _live_count_events(
      [
          _live_text("Answer"),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(interrupted=True)
          ),
          _live_complete(),
      ],
      model_version="gemini-3.1-flash-live-preview",
      session_id=session_id,
  )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )


@pytest.mark.parametrize(
    "part",
    [
        types.Part(
            executable_code=types.ExecutableCode(
                language="PYTHON", code="print(1)"
            )
        ),
        types.Part(
            code_execution_result=types.CodeExecutionResult(
                outcome="OUTCOME_OK", output="1"
            )
        ),
        types.Part(thought_signature=b"signature"),
    ],
)
def test_usage_preserved_on_non_text_model_content(part):
  event = Event(
      author="agent",
      invocation_id="inv1",
      model_version="gemini-test",
      content=types.Content(parts=[part]),
      usage_metadata=types.GenerateContentResponseUsageMetadata(
          prompt_token_count=10,
          candidates_token_count=5,
          total_token_count=15,
      ),
  )
  original_event = event.model_copy(deep=True)

  invocations = EvaluationGenerator.convert_events_to_eval_invocations([event])

  assert len(invocations[0].intermediate_data.invocation_events) == 1
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 15
  )
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )
  assert event == original_event


def test_standalone_usage_does_not_merge_across_live_connections():
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id="first",
          model_version="gemini-test",
          content=types.Content(parts=[types.Part(text="response")]),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id="first",
          turn_complete=True,
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id="second",
          model_version="gemini-test",
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=15, total_token_count=15
          ),
      ),
      Event(
          author="agent",
          invocation_id="inv1",
          live_session_id="second",
          turn_complete=True,
      ),
  ]
  original_events = [event.model_copy(deep=True) for event in events]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  invocation_events = invocations[0].intermediate_data.invocation_events
  assert len(invocation_events) == 2
  assert invocation_events[0].usage_metadata is None
  assert invocation_events[1].usage_metadata.total_token_count == 15
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 15
  )
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )
  assert events == original_events


def test_usage_batched_after_content_keeps_totals_without_extra_calls():
  """Usage reported after all content keeps exact totals and adds no calls.

  Nothing in the payload identifies the originating call, so which model event
  carries each report is best effort and deliberately not asserted here.
  """
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          model_version="gemini-test",
          content=types.Content(parts=[types.Part(text="response")]),
      )
      for _ in range(2)
  ] + [
      Event(
          author="agent",
          invocation_id="inv1",
          model_version="gemini-test",
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=tokens, total_token_count=tokens
          ),
      )
      for tokens in [15, 28]
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 43
  )
  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


@pytest.mark.parametrize("complete_first", [False, True])
def test_interleaved_live_connections_keep_independent_call_state(
    complete_first,
):
  """Interleaved Live connections for one author count independently."""

  def chunk(session_id):
    return Event(
        author="agent",
        invocation_id="inv1",
        live_session_id=session_id,
        model_version="model",
        partial=True,
        content=types.Content(parts=[types.Part(text="chunk")]),
    )

  events = [chunk("first"), chunk("second")]
  if complete_first:
    events.extend([
        Event(
            author="agent",
            invocation_id="inv1",
            live_session_id="first",
            turn_complete=True,
        ),
        chunk("second"),
    ])
  else:
    events.extend([chunk("first"), chunk("second")])

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


@pytest.mark.parametrize("boundary", ["complete", "interrupted", "tool"])
def test_live_boundary_only_closes_its_own_connection(boundary):
  """A completion, interruption, or tool boundary only closes its session."""

  def chunk():
    return Event(
        author="agent",
        invocation_id="inv1",
        live_session_id="active",
        model_version="model",
        partial=True,
        content=types.Content(parts=[types.Part(text="chunk")]),
    )

  boundary_event = Event(
      author="agent", invocation_id="inv1", live_session_id="other"
  )
  if boundary == "complete":
    boundary_event.turn_complete = True
  elif boundary == "interrupted":
    boundary_event.interrupted = True
  else:
    boundary_event.content = types.Content(
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name="lookup", response={"ok": True}
                )
            )
        ]
    )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(
      [chunk(), boundary_event, chunk()]
  )

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )


@pytest.mark.parametrize("author", ["agent", "unary_agent"])
async def test_contentless_unary_calls_remain_separate_in_live_invocation(
    author,
):
  """Usage-only unary calls count individually alongside a Live turn."""
  events = await _live_count_events([_live_text("Live"), _live_complete()])
  events.extend([
      Event(
          author=author,
          invocation_id="inv1",
          model_version="model",
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=10,
              candidates_token_count=5,
              total_token_count=15,
          ),
      )
      for _ in range(2)
  ])

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 3
  )
  assert (
      TokenUsageV1Evaluator().evaluate_invocations(invocations).overall_score
      == 30
  )


def test_non_live_streamed_calls_close_on_contentless_final_usage():
  """A non-partial final usage chunk closes an SSE generation."""
  events = []
  for answer in ["First", "Second"]:
    usage = types.GenerateContentResponseUsageMetadata(total_token_count=15)
    events.extend([
        Event(
            author="agent",
            invocation_id="inv1",
            model_version="model",
            partial=True,
            content=types.Content(parts=[types.Part(text=answer)]),
            usage_metadata=usage,
        ),
        Event(
            author="agent",
            invocation_id="inv1",
            model_version="model",
            partial=False,
            usage_metadata=usage,
        ),
    ])

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


@pytest.mark.parametrize("session_id", ["receiver-test", None])
@pytest.mark.parametrize("normalized", [False, True])
async def test_live_audio_with_output_transcription_counts_as_one_inference(
    session_id, normalized
):
  """Interleaved audio chunks and output transcription count as one call."""

  def audio_chunk(data):
    return types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(
                role="model",
                parts=[
                    types.Part(
                        inline_data=types.Blob(
                            mime_type="audio/pcm;rate=24000", data=data
                        )
                    )
                ],
            )
        )
    )

  events = await _live_receiver_count_events(
      [
          audio_chunk(b"ab"),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(
                  output_transcription=types.Transcription(text="Hel")
              )
          ),
          audio_chunk(b"cd"),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(
                  output_transcription=types.Transcription(
                      text="lo", finished=True
                  )
              )
          ),
          audio_chunk(b"ef"),
          _live_complete(),
      ],
      session_id=session_id,
  )
  if normalized:
    events = EvaluationGenerator._normalize_live_transcriptions(events)

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )


async def test_interrupted_live_audio_without_session_id_counts_one_inference():
  """Audio chunks ended only by interruption count once without a session id."""

  def audio_chunk(data):
    return types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(
                role="model",
                parts=[
                    types.Part(
                        inline_data=types.Blob(
                            mime_type="audio/pcm;rate=24000", data=data
                        )
                    )
                ],
            )
        )
    )

  events = await _live_count_events(
      [
          audio_chunk(b"ab"),
          audio_chunk(b"cd"),
          types.LiveServerMessage(
              server_content=types.LiveServerContent(interrupted=True)
          ),
      ],
      session_id=None,
  )

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 1
  )


def test_unary_events_with_false_stream_flags_count_individually():
  """Unary events carrying explicit False stream flags still count separately."""
  events = [
      Event(
          author="agent",
          invocation_id="inv1",
          model_version="model",
          partial=False,
          turn_complete=False,
          interrupted=False,
          content=types.Content(parts=[types.Part(text=answer)]),
      )
      for answer in ["First", "Second"]
  ]

  invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

  assert (
      InferenceCallCountV1Evaluator()
      .evaluate_invocations(invocations)
      .overall_score
      == 2
  )


@pytest.mark.asyncio
async def test_tool_time_is_not_counted_as_model_time():
  """A tool the model asked for is the tool's time, not the model's.

  The flow runs that tool while the model's response stream is still open, so
  timing the enclosing inference block would bill the tool's runtime to the
  model and leave the tool at zero. Only an end-to-end run catches that -- the
  interval arithmetic is correct either way -- so the split is asserted here
  against costs planted in a fake model and a fake tool.

  The bounds are deliberately loose: what is being pinned is which bucket the
  sleep lands in, not how precisely it is measured.
  """
  tool_seconds = 0.2

  async def slow_tool() -> str:
    await asyncio.sleep(tool_seconds)
    return "ok"

  class _ToolThenAnswerModel(BaseLlm):
    """Asks for the tool, then answers. Costs no measurable time itself."""

    model: str = "fake"
    calls: int = 0

    @classmethod
    def supported_models(cls) -> list[str]:
      return ["fake"]

    async def generate_content_async(
        self, llm_request, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      self.calls += 1
      if self.calls == 1:
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name="slow_tool", args={}
                        )
                    )
                ],
            )
        )
      else:
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="done")])
        )

  class _OneTurnUser(UserSimulator):

    def __init__(self):
      super().__init__(
          config=BaseUserSimulatorConfig(),
          config_type=BaseUserSimulatorConfig,
      )
      self._sent = False

    async def get_next_user_message(self, events) -> NextUserMessage:
      if self._sent:
        return NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED)
      self._sent = True
      return NextUserMessage(
          status=UserSimulatorStatus.SUCCESS,
          user_message=types.Content(
              role="user", parts=[types.Part(text="go")]
          ),
      )

  invocations = await EvaluationGenerator._generate_inferences_from_root_agent(
      root_agent=LlmAgent(
          name="root", model=_ToolThenAnswerModel(), tools=[slow_tool]
      ),
      user_simulator=_OneTurnUser(),
  )

  (invocation,) = invocations
  assert invocation.tool_duration >= tool_seconds * 0.75
  # The whole point: the tool's sleep is absent from the model's figure.
  assert invocation.model_duration < tool_seconds * 0.75
  # Neither part may exceed the turn they are both drawn from. The three are
  # rounded to milliseconds independently, so when both parts round up and the
  # framework remainder is sub-millisecond they can land 1ms over the total;
  # that tolerance is the same rounding the framework share is clamped for.
  assert (
      invocation.model_duration + invocation.tool_duration
      <= invocation.duration + 0.001
  )


def _chunk(part: str | types.Part, *, usage=None, stop: bool = False):
  parts = [types.Part(text=part)] if isinstance(part, str) else [part]
  candidate = types.Candidate(
      content=types.Content(role="model", parts=parts),
      finish_reason=types.FinishReason.STOP if stop else None,
  )
  return types.GenerateContentResponse(
      candidates=[candidate], usage_metadata=usage, model_version="fake-gemini"
  )


class _ScriptedStreamingLlm(BaseLlm):
  model: str = "fake-gemini"
  calls: list = Field(default_factory=list)
  clock: object = None
  idx: int = 0
  seen_stream_flags: list[bool] = Field(default_factory=list)

  @classmethod
  def supported_models(cls) -> list[str]:
    return ["fake-gemini"]

  async def generate_content_async(self, llm_request, stream: bool = False):
    del llm_request
    call_idx, self.idx = self.idx, self.idx + 1
    self.seen_stream_flags.append(stream)
    step = self.calls[call_idx]
    if not stream or isinstance(step[0], LlmResponse):
      for resp in step:
        yield resp
      return
    aggregator, last_usage = StreamingResponseAggregator(), None
    for delay, chunk in step:
      if delay > 0 and self.clock is not None:
        for _ in range(4):
          await asyncio.sleep(0)
        self.clock.now += delay
      last_usage = chunk.usage_metadata or last_usage
      async for resp in aggregator.process_response(chunk):
        yield resp
    if (closed := aggregator.close()) is not None:
      closed.usage_metadata = last_usage or closed.usage_metadata
      yield closed


class _RecordingScriptedUser(UserSimulator):

  def __init__(self, msgs: list[str]):
    super().__init__(
        config=BaseUserSimulatorConfig(), config_type=BaseUserSimulatorConfig
    )
    self._msgs, self._idx, self.seen_events = list(msgs), 0, []

  async def get_next_user_message(self, events: list[Event]) -> NextUserMessage:
    self.seen_events.append(list(events))
    if self._idx >= len(self._msgs):
      return NextUserMessage(status=UserSimulatorStatus.STOP_SIGNAL_DETECTED)
    text, self._idx = self._msgs[self._idx], self._idx + 1
    content = types.Content(role="user", parts=[types.Part(text=text)])
    return NextUserMessage(
        status=UserSimulatorStatus.SUCCESS, user_message=content
    )


class _PartialStreamAgent(BaseAgent):
  closed: bool = False
  yielded: int = 0

  async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
    try:
      for text, is_partial in (("part", True), ("final", False)):
        self.yielded += 1
        ev = _build_event(self.name, [types.Part(text=text)], ctx.invocation_id)
        yield ev.model_copy(update={"partial": is_partial})
    finally:
      self.closed = True


def _patch_clock(monkeypatch, start: float = 100.0, fn=None):
  clock = SimpleNamespace(now=start)
  monkeypatch.setattr(
      evaluation_generator_module,
      "time",
      SimpleNamespace(monotonic=fn or (lambda: clock.now)),
  )
  return clock


async def _run_sse(agent: BaseAgent, msgs: list[str], *, sse: bool = True):
  sim = _RecordingScriptedUser(msgs)
  invs = await EvaluationGenerator._generate_inferences_from_root_agent(
      root_agent=agent, user_simulator=sim, enable_sse_streaming=sse
  )
  return invs, sim


def _no_partials(batches: list[list[Event]]) -> bool:
  return all(not ev.partial for batch in batches for ev in batch)


def _visible_texts(inv: Invocation) -> list[str]:
  return [p.text for p in inv.final_response.parts if p.text and not p.thought]


async def test_single_invocation_sse_run_config_and_validation(mocker):
  """Forwards SSE RunConfig and rejects invalid or non-progressive flags."""
  user_msg = types.Content(parts=[types.Part(text="User query")])
  single = EvaluationGenerator._generate_inferences_for_single_user_invocation

  async def collect(runner, val):
    stream = single(runner, "u1", "s1", user_msg, enable_sse_streaming=val)
    return [ev async for ev in stream]

  for sse, extra_kw in (
      (False, {}),
      (True, {"run_config": RunConfig(streaming_mode=StreamingMode.SSE)}),
  ):
    runner = mocker.MagicMock()

    async def _stream():
      yield _build_event("agent", [types.Part(text="Reply")], "inv_1")

    runner.run_async.return_value = _stream()
    assert len(await collect(runner, sse)) == 2
    runner.run_async.assert_called_once_with(
        user_id="u1", session_id="s1", new_message=user_msg, **extra_kw
    )

  for bad_val in ("sse", 1, 0):
    runner = mocker.MagicMock()
    with pytest.raises(ValueError, match="Unsupported enable_sse_streaming"):
      await collect(runner, bad_val)
    runner.run_async.assert_not_called()

  runner_cls = mocker.patch.object(evaluation_generator_module, "Runner")
  with temporary_feature_override(FeatureName.PROGRESSIVE_SSE_STREAMING, False):
    with pytest.raises(ValueError, match="PROGRESSIVE_SSE_STREAMING"):
      await _run_sse(LlmAgent(name="root", model="gemini-2.5-flash"), ["hi"])
  runner_cls.assert_not_called()


async def test_sse_records_turn_ttft_and_preserves_metric_parity(monkeypatch):
  """Records turn TTFT on first visible text while matching non-SSE metrics."""
  clock = _patch_clock(monkeypatch)

  def make_usage(prompt, cand, thoughts):
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        candidates_token_count=cand,
        thoughts_token_count=thoughts,
        total_token_count=prompt + cand + thoughts,
    )

  usage_1 = make_usage(100, 20, 10)
  usage_2 = make_usage(150, 15, 5)
  call_part = types.Part(
      function_call=types.FunctionCall(name="fetch", args={"k": "a"})
  )
  thought_1 = types.Part(text="T1", thought=True)
  thought_2 = types.Part(text="T2", thought=True)

  async def fetch(k: str) -> dict[str, str]:
    clock.now += 0.05
    return {"k": k, "v": "42"}

  async def _run(sse: bool):
    calls = (
        [
            [
                (0.05, _chunk(thought_1)),
                (0.0, _chunk(call_part, usage=usage_1, stop=True)),
            ],
            [
                (0.04, _chunk(thought_2)),
                (0.0, _chunk("Val: ")),
                (0.08, _chunk("42.", usage=usage_2, stop=True)),
            ],
        ]
        if sse
        else [
            [
                LlmResponse(
                    content=types.Content(role="model", parts=parts),
                    usage_metadata=usage,
                    model_version="fake-gemini",
                )
            ]
            for parts, usage in (
                ([thought_1, call_part], usage_1),
                ([thought_2, types.Part(text="Val: 42.")], usage_2),
            )
        ]
    )
    llm = _ScriptedStreamingLlm(clock=clock, calls=calls)
    invs, sim = await _run_sse(
        LlmAgent(name="root", model=llm, tools=[fetch]), ["Q"], sse=sse
    )
    return llm, invs, sim

  sse_llm, sse_invs, sse_user = await _run(True)
  plain_llm, plain_invs, plain_user = await _run(False)
  sse_inv, plain_inv = sse_invs[0], plain_invs[0]
  plain_json = plain_inv.model_dump_json()
  assert sse_llm.seen_stream_flags == [True, True]
  assert plain_llm.seen_stream_flags == [False, False]
  assert sse_inv.time_to_first_response_token == 0.14
  assert sse_inv.duration == 0.22
  assert plain_inv.time_to_first_response_token is None
  assert plain_inv._inference_call_count is None
  assert "time_to_first_response_token" not in plain_json
  assert "_inference_call_count" not in plain_json
  assert sse_inv.final_response.model_dump() == (
      plain_inv.final_response.model_dump()
  )
  assert _visible_texts(sse_inv) == ["Val: 42."]

  count_eval = InferenceCallCountV1Evaluator()
  tok = TokenUsageV1Evaluator().evaluate_invocations
  sse_tok, plain_tok = tok(sse_invs), tok(plain_invs)
  ttft_res = TimeToFirstResponseTokenV1Evaluator().evaluate_invocations(
      sse_invs
  )
  assert count_eval.evaluate_invocations(sse_invs).overall_score == 2.0
  assert count_eval.evaluate_invocations(plain_invs).overall_score == 2.0
  assert sse_tok.overall_score == plain_tok.overall_score == 300.0
  assert (
      sse_tok.overall_token_usage_details
      == plain_tok.overall_token_usage_details
  )
  assert len(sse_inv.intermediate_data.invocation_events) == 3
  assert len(plain_inv.intermediate_data.invocation_events) == 3
  tool_calls = get_all_tool_calls(sse_inv.intermediate_data)
  assert [call.name for call in tool_calls] == ["fetch"]
  assert _no_partials(sse_user.seen_events)
  sse_lens = [len(batch) for batch in sse_user.seen_events]
  assert sse_lens == [len(batch) for batch in plain_user.seen_events]
  assert ttft_res.overall_score == 0.14
  assert ttft_res.overall_eval_status == EvalStatus.INFORMATIONAL


async def test_sse_turns_without_visible_text_leave_ttft_none():
  """Leaves TTFT as None when SSE turns emit only thoughts or tool calls."""

  def finish(tool_context: ToolContext) -> dict[str, str]:
    tool_context.actions.skip_summarization = True
    return {"status": "ok"}

  for part in (
      types.Part(text="Thought only.", thought=True),
      types.Part(function_call=types.FunctionCall(name="finish", args={})),
  ):
    llm = _ScriptedStreamingLlm(calls=[[(0.0, _chunk(part, stop=True))]])
    invs, _ = await _run_sse(
        LlmAgent(name="root", model=llm, tools=[finish]), ["Run"]
    )
    result = TimeToFirstResponseTokenV1Evaluator().evaluate_invocations(invs)
    assert invs[0].time_to_first_response_token is None
    assert invs[0].duration is not None
    assert result.overall_score is None
    assert result.overall_eval_status == EvalStatus.INFORMATIONAL


async def test_sse_multi_turn_ttft_isolation_rounding_and_clean_history(
    monkeypatch,
):
  """Isolates per-turn TTFT, skips whitespace/thoughts, and drops partials."""
  clock = _patch_clock(monkeypatch)
  llm = _ScriptedStreamingLlm(
      clock=clock,
      calls=[
          [
              (0.0202, _chunk("")),
              (0.0302, _chunk(" \n\t ")),
              (0.0732, _chunk(types.Part(text="think", thought=True))),
              (0.0, _chunk("First ")),
              (0.4442, _chunk("reply.", stop=True)),
          ],
          [(0.10, _chunk("Second ")), (0.02, _chunk("reply.", stop=True))],
      ],
  )
  agent = LlmAgent(name="root", model=llm)
  (inv_1, inv_2), sim = await _run_sse(agent, ["t1", "t2"])
  assert inv_1.invocation_id != inv_2.invocation_id
  assert (inv_1.time_to_first_response_token, inv_1.duration) == (0.124, 0.568)
  assert (inv_2.time_to_first_response_token, inv_2.duration) == (0.1, 0.12)
  assert _visible_texts(inv_1) == [" \n\t ", "First reply."]
  assert _no_partials(sim.seen_events)
  history = [
      [(ev.author, ev.content.parts[-1].text) for ev in batch]
      for batch in sim.seen_events
  ]
  turn_1 = [("user", "t1"), ("root", "First reply.")]
  turn_2 = [("user", "t2"), ("root", "Second reply.")]
  assert history == [[], turn_1, [*turn_1, *turn_2]]


async def test_non_streaming_and_sse_aborted_or_error_streams(monkeypatch):
  """Keeps non-SSE partials, handles aborted streams, and closes on error."""
  (inv,), sim = await _run_sse(
      _PartialStreamAgent(name="p"), ["ping"], sse=False
  )
  assert inv.time_to_first_response_token is None
  assert any(ev.partial for ev in sim.seen_events[-1])

  ticks = iter([50.0, 50.0424, 50.2506])
  _patch_clock(monkeypatch, fn=lambda: next(ticks))
  raw = [
      LlmResponse(
          content=types.Content(role="model", parts=[types.Part(text=text)]),
          partial=True,
          model_version="fake-gemini",
      )
      for text in ("Partial ", "cutoff")
  ]
  (inv,), sim = await _run_sse(
      LlmAgent(name="root", model=_ScriptedStreamingLlm(calls=[raw])), ["story"]
  )
  assert (inv.time_to_first_response_token, inv.duration) == (0.042, 0.251)
  assert inv.final_response is None
  assert inv.intermediate_data.invocation_events == []
  assert _no_partials(sim.seen_events)
  assert next(ticks, None) is None

  fault_ticks = iter([10.0])

  def _faulty() -> float:
    if (val := next(fault_ticks, None)) is not None:
      return val
    raise RuntimeError("monotonic clock fault")

  _patch_clock(monkeypatch, fn=_faulty)
  agent = _PartialStreamAgent(name="t")
  with pytest.raises(RuntimeError, match="monotonic clock fault"):
    await _run_sse(agent, ["ping"])
  assert agent.yielded == 1 and agent.closed is True


def test_convert_events_preserves_ttft_and_streamed_inference_call_count():
  """Keeps TTFT and streamed inference call count separate in JSON output."""
  events = [
      _build_event("user", [types.Part(text="Hi")], "inv_1"),
      *(
          _build_event("root", [types.Part(text=t)], "inv_1").model_copy(
              update={"partial": p, "model_version": "fake-gemini"}
          )
          for t, p in (("Hel", True), ("lo", True), ("Hello", False))
      ),
  ]
  (inv,) = EvaluationGenerator.convert_events_to_eval_invocations(
      events, time_to_first_response_token_per_invocation={"inv_1": 0.125}
  )
  assert inv.time_to_first_response_token == 0.125
  ttft_ev = TimeToFirstResponseTokenV1Evaluator()
  assert ttft_ev.evaluate_invocations([inv]).overall_score == 0.125
  cnt_ev = InferenceCallCountV1Evaluator()
  assert cnt_ev.evaluate_invocations([inv]).overall_score == 1.0
  dumped = inv.model_dump_json()
  assert '"time_to_first_response_token":0.125' in dumped
  assert "_inference_call_count" not in dumped


async def test_sse_ttft_user_role_and_skip_summarization(monkeypatch):
  """Skips user-role events for TTFT unless skip_summarization is set."""
  clock = _patch_clock(monkeypatch)
  check = evaluation_generator_module._has_visible_text

  def ev(author, role, text, skip=None, inv_id="i"):
    c = types.Content(role=role, parts=[types.Part(text=text)])
    a = EventActions(skip_summarization=skip)
    return Event(author=author, invocation_id=inv_id, content=c, actions=a)

  class _RoleAgent(BaseAgent):
    steps: list[tuple[float, str | None, str, bool | None]]

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
      for dt, role, text, skip in self.steps:
        clock.now += dt
        yield ev(self.name, role, text, skip, ctx.invocation_id)

  s1 = [(0.05, "user", "tool", None), (0.03, "USER", "internal", None)]
  for steps, expected in (
      (s1 + [(0.07, "model", "ok", None)], (0.15, 0.15)),
      ([(0.05, "user", "tool", None)], (None, 0.05)),
      ([(0.04, None, "ok", None)], (0.04, 0.04)),
      ([(0.06, "user", "sub reply", True)], (0.06, 0.06)),
  ):
    (inv,), _ = await _run_sse(_RoleAgent(name="root", steps=steps), ["q"])
    assert (inv.time_to_first_response_token, inv.duration) == expected
  ev_u = ev("user", "user", "Hi", skip=True)
  assert (check(ev_u), check(ev_u)) == (False, False)
  assert check(ev("root", "UsEr", "hi")) is False
  assert check(ev("USER", "model", "hi")) is False
