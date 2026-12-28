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

from google.adk.evaluation import conversation_scenarios
from google.adk.evaluation.simulation.llm_backed_user_simulator import LlmBackedUserSimulator
from google.adk.evaluation.simulation.llm_backed_user_simulator import LlmBackedUserSimulatorConfig
from google.adk.evaluation.simulation.user_simulator import Status
from google.adk.evaluation.simulation.user_simulator_personas import UserBehavior
from google.adk.evaluation.simulation.user_simulator_personas import UserPersona
from google.adk.events.event import Event
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import ValidationError
import pytest

_INPUT_EVENTS = [
    Event(
        author="user",
        content=types.Content(
            parts=[types.Part(text="Can you help me?")], role="user"
        ),
        invocation_id="inv1",
    ),
    Event(
        author="helpful_assistant",
        content=types.Content(
            parts=[
                types.Part(
                    text="I'll get the user's name and greet them first.",
                    thought=True,
                ),
                types.Part(
                    function_call=types.FunctionCall(name="get_user_name")
                ),
                types.Part(
                    function_response=types.FunctionResponse(
                        name="get_user_name",
                        response={"name": "John Doe"},
                    )
                ),
                types.Part(text="Hi John, what can I do for you?"),
            ],
            role="model",
        ),
        invocation_id="inv1",
    ),
]

_INPUT_EVENTS_LONG = _INPUT_EVENTS + [
    Event(
        author="user",
        content=types.Content(
            parts=[types.Part(text="I need to book a flight.")], role="user"
        ),
        invocation_id="inv2",
    ),
    Event(
        author="helpful_assistant",
        content=types.Content(
            parts=[
                types.Part(
                    text="Sure, what is your departure date and destination?",
                ),
            ],
            role="model",
        ),
        invocation_id="inv2",
    ),
]

_EXPECTED_REWRITTEN_DIALOGUE = """user: Can you help me?

helpful_assistant: Hi John, what can I do for you?"""

_EXPECTED_REWRITTEN_DIALOGUE_LONG = _EXPECTED_REWRITTEN_DIALOGUE + """

user: I need to book a flight.

helpful_assistant: Sure, what is your departure date and destination?"""


def test_llm_backed_user_simulator_config_validation():
  """Tests for LlmBackedUserSimulatorConfig."""
  config = LlmBackedUserSimulatorConfig(custom_instructions=None)
  assert config.custom_instructions is None
  valid_instructions = (
      "{{ stop_signal }} {{ conversation_plan }} {{ conversation_history }}"
  )
  config = LlmBackedUserSimulatorConfig(custom_instructions=valid_instructions)
  assert config.custom_instructions == valid_instructions
  invalid_instructions = "Instructions with missing formatting placeholders"
  with pytest.raises(ValidationError):
    LlmBackedUserSimulatorConfig(custom_instructions=invalid_instructions)


class TestHelperMethods:
  """Test cases for LlmBackedUserSimulator helper methods."""

  def test_convert_conversation_to_user_sim_pov(self):
    """Tests _convert_conversation_to_user_sim_pov method."""
    rewritten_dialogue = LlmBackedUserSimulator._summarize_conversation(
        _INPUT_EVENTS
    )
    assert rewritten_dialogue == _EXPECTED_REWRITTEN_DIALOGUE
    rewritten_dialogue = LlmBackedUserSimulator._summarize_conversation(
        _INPUT_EVENTS_LONG
    )
    assert rewritten_dialogue == _EXPECTED_REWRITTEN_DIALOGUE_LONG

  def test_summarize_conversation_with_function_calls(self):
    """Tests _summarize_conversation with include_function_calls=True."""
    rewritten_dialogue = LlmBackedUserSimulator._summarize_conversation(
        _INPUT_EVENTS, include_function_calls=True
    )
    expected = (
        "user: Can you help me?\n\n"
        "helpful_assistant called tool 'get_user_name' with args: None\n\n"
        "Tool 'get_user_name' returned: {'name': 'John Doe'}\n\n"
        "helpful_assistant: Hi John, what can I do for you?"
    )
    assert rewritten_dialogue == expected


async def to_async_iter(items):
  for item in items:
    yield item


@pytest.fixture
def mock_llm_agent(mocker):
  """Provides a mock LLM agent."""
  mock_llm_registry_cls = mocker.patch(
      "google.adk.evaluation.simulation.llm_backed_user_simulator.LLMRegistry",
      autospec=True,
  )
  mock_llm_registry = mocker.MagicMock()
  mock_llm_registry_cls.return_value = mock_llm_registry
  mock_agent = mocker.MagicMock()
  mock_llm_registry.resolve.return_value.return_value = mock_agent
  return mock_agent


@pytest.fixture
def conversation_scenario():
  """Provides a test conversation scenario."""
  return conversation_scenarios.ConversationScenario(
      starting_prompt="Hello", conversation_plan="test plan"
  )


@pytest.fixture
def user_persona():
  """Provides a test user persona."""
  return UserPersona(
      id="test_persona",
      description="A test persona",
      behaviors=[
          UserBehavior(
              name="polite",
              description="is polite",
              behavior_instructions=["Always say please and thank you."],
              violation_rubrics=["is rude"],
          )
      ],
  )


@pytest.fixture
def conversation_scenario_with_persona(user_persona):
  """Provides a test conversation scenario with a user persona."""
  return conversation_scenarios.ConversationScenario(
      starting_prompt="Hello",
      conversation_plan="test plan with persona",
      user_persona=user_persona,
  )


@pytest.fixture
def simulator(mock_llm_agent, conversation_scenario):
  """Provides an LlmBackedUserSimulator instance for testing."""
  config = LlmBackedUserSimulatorConfig(
      model="test-model",
  )
  sim = LlmBackedUserSimulator(
      config=config, conversation_scenario=conversation_scenario
  )
  sim._invocation_count = 1  # Bypass starting prompt by default for tests
  return sim


@pytest.fixture
def simulator_with_persona(mock_llm_agent, conversation_scenario_with_persona):
  """Provides an LlmBackedUserSimulator instance for testing."""
  config = LlmBackedUserSimulatorConfig(
      model="test-model",
  )
  sim = LlmBackedUserSimulator(
      config=config, conversation_scenario=conversation_scenario_with_persona
  )
  sim._invocation_count = 1  # Bypass starting prompt by default for tests
  return sim


class TestLlmBackedUserSimulator:
  """Test cases for LlmBackedUserSimulator main methods."""

  @pytest.mark.asyncio
  async def test_get_llm_response_return_value(
      self, simulator, mock_llm_agent, mocker
  ):
    """Tests that _get_llm_response returns the full response correctly."""
    mock_llm_response = mocker.create_autospec(
        types.GenerateContentResponse, instance=True
    )
    mock_llm_response.error_code = None
    mock_llm_response.content = types.Content(
        parts=[
            types.Part(text="some thought", thought=True),
            types.Part(text="Hello world!"),
        ]
    )
    mock_llm_response.parts = mock_llm_response.content.parts
    mock_llm_agent.generate_content_async.return_value = to_async_iter(
        [mock_llm_response]
    )
    response, error_reason = await simulator._get_llm_response(
        rewritten_dialogue=""
    )
    assert response == "Hello world!"
    assert error_reason is None

  @pytest.mark.asyncio
  async def test_get_next_user_message_first_invocation(
      self, simulator, mock_llm_agent, conversation_scenario
  ):
    """Tests that the first invocation returns the starting prompt."""
    simulator._invocation_count = 0  # override testing default
    next_user_message = await simulator.get_next_user_message(events=[])

    expected_user_message = types.Content(
        parts=[types.Part(text=conversation_scenario.starting_prompt)],
        role="user",
    )
    assert next_user_message.status == Status.SUCCESS
    assert next_user_message.user_message == expected_user_message
    mock_llm_agent.generate_content_async.assert_not_called()

  @pytest.mark.asyncio
  async def test_turn_limit_reached(self, conversation_scenario):
    """Tests get_next_user_message when the turn limit is reached."""
    config = LlmBackedUserSimulatorConfig(
        max_allowed_invocations=1,
    )
    simulator = LlmBackedUserSimulator(
        config=config, conversation_scenario=conversation_scenario
    )
    simulator._invocation_count = 1

    next_user_message = await simulator.get_next_user_message(
        events=_INPUT_EVENTS
    )

    assert next_user_message.status == Status.TURN_LIMIT_REACHED
    assert next_user_message.user_message is None

  @pytest.mark.asyncio
  async def test_stop_signal_detected(self, simulator, mock_llm_agent, mocker):
    """Tests get_next_user_message when the stop signal is detected."""
    mock_llm_response = mocker.create_autospec(
        types.GenerateContentResponse, instance=True
    )
    mock_llm_response.error_code = None
    mock_llm_response.content = types.Content(
        parts=[types.Part(text="Thanks! Bye!</finished>")]
    )
    mock_llm_response.parts = mock_llm_response.content.parts
    mock_llm_agent.generate_content_async.return_value = to_async_iter(
        [mock_llm_response]
    )

    next_user_message = await simulator.get_next_user_message(
        events=_INPUT_EVENTS
    )

    assert next_user_message.status == Status.STOP_SIGNAL_DETECTED
    assert next_user_message.user_message is None

  @pytest.mark.asyncio
  async def test_no_message_generated_empty_response(
      self, simulator, mock_llm_agent
  ):
    """Tests get_next_user_message when no message is generated (empty stream)."""
    mock_llm_agent.generate_content_async.return_value = to_async_iter([])

    with pytest.raises(
        RuntimeError,
        match="Failed to generate a user message: LLM returned empty response",
    ):
      await simulator.get_next_user_message(events=_INPUT_EVENTS)

  @pytest.mark.asyncio
  async def test_get_next_user_message_safety_blocked(
      self, simulator, mock_llm_agent, mocker
  ):
    """Tests get_next_user_message when response is safety blocked."""
    mock_llm_response = mocker.create_autospec(
        types.GenerateContentResponse, instance=True
    )
    mock_llm_response.content = None
    mock_llm_response.error_code = "SAFETY"
    mock_llm_response.error_message = "Blocked by safety"
    mock_llm_response.parts = []
    mock_llm_agent.generate_content_async.return_value = to_async_iter(
        [mock_llm_response]
    )

    with pytest.raises(
        RuntimeError,
        match=(
            "Failed to generate a user message: safety filters or other error"
            " \\(code=SAFETY\\)"
        ),
    ):
      await simulator.get_next_user_message(events=_INPUT_EVENTS)

  @pytest.mark.asyncio
  async def test_get_next_user_message_thinking_only(
      self, simulator, mock_llm_agent, mocker
  ):
    """Tests get_next_user_message when response contains only thinking tokens."""
    mock_llm_response = mocker.create_autospec(
        types.GenerateContentResponse, instance=True
    )
    mock_llm_response.content = types.Content(
        parts=[
            types.Part(text="thinking...", thought=True),
        ]
    )
    mock_llm_response.error_code = None
    mock_llm_response.parts = mock_llm_response.content.parts
    mock_llm_agent.generate_content_async.return_value = to_async_iter(
        [mock_llm_response]
    )

    with pytest.raises(
        RuntimeError,
        match=(
            "Failed to generate a user message: LLM returned only thinking"
            " tokens"
        ),
    ):
      await simulator.get_next_user_message(events=_INPUT_EVENTS)

  @pytest.mark.asyncio
  async def test_get_next_user_message_success(
      self, simulator, mock_llm_agent, mocker
  ):
    """Tests get_next_user_message when the user message is generated successfully."""
    mock_llm_response = mocker.create_autospec(
        types.GenerateContentResponse, instance=True
    )
    mock_llm_response.error_code = None
    mock_llm_response.content = types.Content(
        parts=[types.Part(text="I need to book a flight.")]
    )
    mock_llm_response.parts = mock_llm_response.content.parts
    mock_llm_agent.generate_content_async.return_value = to_async_iter(
        [mock_llm_response]
    )

    next_user_message = await simulator.get_next_user_message(
        events=_INPUT_EVENTS
    )

    expected_user_message = types.Content(
        parts=[types.Part(text="I need to book a flight.")], role="user"
    )

    assert next_user_message.status == Status.SUCCESS
    assert next_user_message.user_message == expected_user_message

  @pytest.mark.asyncio
  async def test_get_next_user_message_with_persona_success(
      self, simulator_with_persona, mock_llm_agent, mocker
  ):
    """Tests get_next_user_message when the user message is generated successfully."""
    mock_llm_response = mocker.create_autospec(
        types.GenerateContentResponse, instance=True
    )
    mock_llm_response.error_code = None
    mock_llm_response.content = types.Content(
        parts=[types.Part(text="I need to book a flight.")]
    )
    mock_llm_response.parts = mock_llm_response.content.parts
    mock_llm_agent.generate_content_async.return_value = to_async_iter(
        [mock_llm_response]
    )

    next_user_message = await simulator_with_persona.get_next_user_message(
        events=_INPUT_EVENTS
    )

    expected_user_message = types.Content(
        parts=[types.Part(text="I need to book a flight.")], role="user"
    )

    assert next_user_message.status == Status.SUCCESS
    assert next_user_message.user_message == expected_user_message


@pytest.mark.parametrize(
    ("model", "expected_thinking_config"),
    [
        (
            "gemini-3.5-flash",
            types.ThinkingConfig(
                include_thoughts=True,
                thinking_level=types.ThinkingLevel.MEDIUM,
            ),
        ),
        (
            "gemini-4-hydrogen",
            types.ThinkingConfig(
                include_thoughts=True,
                thinking_level=types.ThinkingLevel.MEDIUM,
            ),
        ),
        (
            "gemini-2.5-pro",
            types.ThinkingConfig(include_thoughts=True, thinking_budget=10240),
        ),
        (
            "claude-sonnet-4-5",
            types.ThinkingConfig(include_thoughts=True, thinking_budget=10240),
        ),
    ],
)
async def test_default_thinking_config_follows_model(
    mock_llm_agent, conversation_scenario, model, expected_thinking_config
):
  """The default thinking budget is sent as level MEDIUM only to Gemini 3+."""
  mock_llm_agent.generate_content_async.return_value = to_async_iter(
      [LlmResponse(content=types.Content(parts=[types.Part(text="Hi")]))]
  )
  simulator = LlmBackedUserSimulator(
      config=LlmBackedUserSimulatorConfig(model=model),
      conversation_scenario=conversation_scenario,
  )

  await simulator.get_next_user_message(events=[])
  await simulator.get_next_user_message(events=_INPUT_EVENTS)

  request = mock_llm_agent.generate_content_async.call_args.args[0]
  assert request.config.thinking_config == expected_thinking_config


async def test_caller_thinking_config_is_sent_as_given_on_gemini_4(
    mock_llm_agent, conversation_scenario
):
  """A caller-set thinking config reaches a Gemini 4 model unchanged."""
  mock_llm_agent.generate_content_async.return_value = to_async_iter(
      [LlmResponse(content=types.Content(parts=[types.Part(text="Hi")]))]
  )
  thinking_config = types.ThinkingConfig(thinking_budget=2048)
  simulator = LlmBackedUserSimulator(
      config=LlmBackedUserSimulatorConfig(
          model="gemini-4-hydrogen",
          model_configuration=types.GenerateContentConfig(
              thinking_config=thinking_config
          ),
      ),
      conversation_scenario=conversation_scenario,
  )

  await simulator.get_next_user_message(events=[])
  await simulator.get_next_user_message(events=_INPUT_EVENTS)

  request = mock_llm_agent.generate_content_async.call_args.args[0]
  assert request.config.thinking_config == thinking_config
