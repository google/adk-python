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

import datetime
import decimal
import uuid

from google.adk.evaluation.app_details import AgentDetails
from google.adk.evaluation.app_details import AppDetails
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import InvocationEvent
from google.adk.evaluation.eval_case import InvocationEvents
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import EvalStatus
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import PrebuiltMetrics
from google.adk.evaluation.eval_metrics import RubricsBasedCriterion
from google.adk.evaluation.eval_rubrics import Rubric
from google.adk.evaluation.eval_rubrics import RubricContent
from google.adk.evaluation.evaluation_generator import EvaluationGenerator
from google.adk.evaluation.rubric_based_multi_turn_trajectory_evaluator import RubricBasedMultiTurnTrajectoryEvaluator
from google.adk.events.event import Event
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.tools.load_memory_tool import LoadMemoryResponse
from google.genai import types as genai_types
import pytest

_RUBRICS = [
    Rubric(
        rubric_id="1",
        rubric_content=RubricContent(
            text_property="The agent uses the correct tool."
        ),
        type="TOOL_USAGE",
    ),
    Rubric(
        rubric_id="2",
        rubric_content=RubricContent(
            text_property="The agent fulfills the user intent."
        ),
        type="FULFILL_USER_INTENT",
    ),
]


def _make_evaluator(
    rubrics: list[Rubric] | None = None,
) -> RubricBasedMultiTurnTrajectoryEvaluator:
  """Helper to build an evaluator with the given rubrics."""
  rubrics = rubrics or _RUBRICS
  criterion = RubricsBasedCriterion(
      threshold=0.5,
      rubrics=rubrics,
      judge_model_options=JudgeModelOptions(
          judge_model_config=None,
          num_samples=3,
      ),
  )
  metric = EvalMetric(
      metric_name=PrebuiltMetrics.RUBRIC_BASED_MULTI_TURN_TRAJECTORY_QUALITY_V1.value,
      threshold=0.5,
      criterion=criterion,
  )
  return RubricBasedMultiTurnTrajectoryEvaluator(metric)


def _make_invocation(
    user_text: str,
    agent_text: str | None = None,
    invocation_id: str = "",
    rubrics: list[Rubric] | None = None,
    app_details: AppDetails | None = None,
    intermediate_data: InvocationEvents | None = None,
) -> Invocation:
  """Helper to build an Invocation."""
  return Invocation(
      invocation_id=invocation_id,
      user_content=genai_types.Content(
          parts=[genai_types.Part(text=user_text)]
      ),
      final_response=(
          genai_types.Content(parts=[genai_types.Part(text=agent_text)])
          if agent_text
          else None
      ),
      rubrics=rubrics,
      app_details=app_details,
      intermediate_data=intermediate_data,
  )


class TestFormatAutoRaterPrompt:
  """Tests for format_auto_rater_prompt."""

  def test_basic_dialogue_and_rubrics_in_prompt(self):
    """Tests that user dialogue and rubrics appear in the generated prompt."""
    evaluator = _make_evaluator()
    invocation = _make_invocation(
        user_text="What is the balance?",
        agent_text="Your balance is $100.",
        rubrics=_RUBRICS,
    )
    # Simulate evaluate_invocations dialogue assembly by setting internal state.
    evaluator._formatted_dialogue = "USER TURN 1: What is the balance?"
    evaluator._formatted_instructions = ""
    evaluator._formatted_tools = ""

    prompt = evaluator.format_auto_rater_prompt(invocation, None)

    assert "USER TURN 1: What is the balance?" in prompt
    assert "The agent uses the correct tool." in prompt
    assert "The agent fulfills the user intent." in prompt
    assert "TOOL_USAGE" in prompt
    assert "FULFILL_USER_INTENT" in prompt

  def test_prompt_includes_agent_instructions_and_tools(self):
    """Tests that agent instructions and tools are inserted into the prompt."""
    evaluator = _make_evaluator()
    invocation = _make_invocation(
        user_text="Transfer funds",
        rubrics=_RUBRICS,
    )
    evaluator._formatted_dialogue = "USER TURN 1: Transfer funds"
    evaluator._formatted_instructions = (
        "Agent banking_agent Instructions:\nYou are a banking assistant."
    )
    evaluator._formatted_tools = (
        "Agent: banking_agent\n- transfer_funds: Transfer money between"
        " accounts."
    )

    prompt = evaluator.format_auto_rater_prompt(invocation, None)

    assert "You are a banking assistant." in prompt
    assert "transfer_funds" in prompt

  def test_non_ascii_rubric_text_is_not_escaped(self):
    """Tests that non-ASCII rubric text reaches the judge as written."""
    rubrics = [
        Rubric(
            rubric_id="1",
            rubric_content=RubricContent(text_property="エージェントは正しい"),
        )
    ]
    evaluator = _make_evaluator(rubrics)
    invocation = _make_invocation(user_text="こんにちは", rubrics=rubrics)
    evaluator._formatted_dialogue = "USER TURN 1: こんにちは"
    evaluator._formatted_instructions = ""
    evaluator._formatted_tools = ""

    prompt = evaluator.format_auto_rater_prompt(invocation, None)

    assert '"property": "エージェントは正しい"' in prompt


class TestDialogueAssembly:
  """Tests for the dialogue assembly logic in evaluate_invocations.

  These test the internal dialogue construction by calling evaluate_invocations
  and inspecting self._formatted_dialogue.
  """

  @pytest.fixture
  def evaluator(self):
    return _make_evaluator()

  @pytest.mark.asyncio
  async def test_empty_conversation_returns_not_evaluated(self, evaluator):
    result = await evaluator.evaluate_invocations([])

    assert result.overall_score is None
    assert result.overall_eval_status == EvalStatus.NOT_EVALUATED
    assert result.per_invocation_results == []

  @pytest.mark.asyncio
  async def test_single_turn_user_and_agent(self, evaluator):
    """Tests that a single turn assembles user and agent dialogue."""
    invocations = [
        _make_invocation(
            user_text="Hello",
            agent_text="Hi there!",
            invocation_id="agent1",
            rubrics=_RUBRICS,
        ),
    ]
    # We need to mock the super().evaluate_invocations call since it calls
    # the LLM. Instead, we just test the dialogue assembly part directly.
    evaluator._formatted_dialogue = None

    # Manually run the dialogue assembly portion
    evaluator._assemble_dialogue_history(invocations)

    assert "USER TURN 1: Hello" in evaluator._formatted_dialogue
    assert "AGENT (agent) TURN 1: Hi there!" in evaluator._formatted_dialogue

  @pytest.mark.asyncio
  async def test_multi_turn_dialogue(self, evaluator):
    """Tests dialogue assembly across multiple turns."""
    invocations = [
        _make_invocation(
            user_text="Check my balance",
            agent_text="Your balance is $100.",
            invocation_id="agent1",
            rubrics=_RUBRICS,
        ),
        _make_invocation(
            user_text="Transfer $50",
            agent_text="Transfer complete.",
            invocation_id="agent1",
            rubrics=_RUBRICS,
        ),
    ]
    evaluator._assemble_dialogue_history(invocations)

    assert "USER TURN 1: Check my balance" in evaluator._formatted_dialogue
    assert (
        "AGENT (agent) TURN 1: Your balance is $100."
        in evaluator._formatted_dialogue
    )
    assert "USER TURN 2: Transfer $50" in evaluator._formatted_dialogue
    assert (
        "AGENT (agent) TURN 2: Transfer complete."
        in evaluator._formatted_dialogue
    )

  @pytest.mark.asyncio
  async def test_intermediate_events_with_function_calls(self, evaluator):
    """Tests that intermediate function calls and responses appear in dialogue."""
    tool_call_part = genai_types.Part(
        function_call=genai_types.FunctionCall(
            name="get_balance", args={"account_id": "123"}
        )
    )
    tool_response_part = genai_types.Part(
        function_response=genai_types.FunctionResponse(
            name="get_balance", response={"balance": 100}
        )
    )
    intermediate_data = InvocationEvents(
        invocation_events=[
            InvocationEvent(
                author="banking_agent",
                content=genai_types.Content(parts=[tool_call_part]),
            ),
            InvocationEvent(
                author="banking_agent",
                content=genai_types.Content(parts=[tool_response_part]),
            ),
        ]
    )
    invocations = [
        _make_invocation(
            user_text="What is my balance?",
            agent_text="Your balance is $100.",
            invocation_id="banking_agent",
            rubrics=_RUBRICS,
            intermediate_data=intermediate_data,
        ),
    ]
    evaluator._assemble_dialogue_history(invocations)

    assert "get_balance" in evaluator._formatted_dialogue
    assert '"account_id": "123"' in evaluator._formatted_dialogue
    assert '"balance": 100' in evaluator._formatted_dialogue

  @pytest.mark.asyncio
  async def test_non_json_tool_values_are_serialized_as_json(self, evaluator):
    """Tests that non-JSON and non-ASCII tool values reach the judge as JSON."""
    tool_call_part = genai_types.Part(
        function_call=genai_types.FunctionCall(
            name="get_weather",
            args={
                "city": "東京",
                "date": datetime.date(2026, 10, 30),
                "request_id": uuid.UUID("12345678-1234-5678-1234-567812345678"),
            },
        )
    )
    tool_response_part = genai_types.Part(
        function_response=genai_types.FunctionResponse(
            name="get_weather",
            response={
                "forecast": "晴れ",
                "updated_at": datetime.datetime(2026, 10, 30, 9, 0),
                "rain_chance": decimal.Decimal("0.25"),
                "alerts": {"wind"},
                "memory": LoadMemoryResponse(
                    memories=[
                        MemoryEntry(
                            content=genai_types.Content(
                                role="user",
                                parts=[
                                    genai_types.Part(text="東京に住んでいます")
                                ],
                            ),
                            author="user",
                        )
                    ]
                ),
            },
        )
    )
    intermediate_data = InvocationEvents(
        invocation_events=[
            InvocationEvent(
                author="weather_agent",
                content=genai_types.Content(parts=[tool_call_part]),
            ),
            InvocationEvent(
                author="weather_agent",
                content=genai_types.Content(parts=[tool_response_part]),
            ),
        ]
    )
    invocations = [
        _make_invocation(
            user_text="What is the weather in Tokyo?",
            agent_text="It is sunny.",
            invocation_id="weather_agent",
            rubrics=_RUBRICS,
            intermediate_data=intermediate_data,
        ),
    ]
    evaluator._assemble_dialogue_history(invocations)

    assert evaluator._formatted_dialogue == (
        "USER TURN 1: What is the weather in Tokyo?\n"
        "AGENT (weather_agent) TURN 1 (tool call):"
        ' get_weather({"city": "東京", "date": "2026-10-30",'
        ' "request_id": "12345678-1234-5678-1234-567812345678"})\n'
        "AGENT (weather_agent) TURN 1 (tool output): get_weather ->"
        ' {"forecast": "晴れ", "updated_at": "2026-10-30T09:00:00",'
        ' "rain_chance": "0.25", "alerts": ["wind"], "memory": {"memories":'
        ' [{"content": {"parts": [{"text": "東京に住んでいます"}], "role":'
        ' "user"},'
        ' "custom_metadata": {}, "author": "user"}]}}\n'
        "AGENT (weather_agent) TURN 1: It is sunny."
    )

  @pytest.mark.asyncio
  async def test_app_details_instructions_and_tools(self, evaluator):
    """Tests that app_details instructions and tools are captured."""
    tool = genai_types.Tool(
        function_declarations=[
            genai_types.FunctionDeclaration(
                name="transfer_funds",
                description="Transfer money between accounts.",
            )
        ]
    )
    app_details = AppDetails(
        agent_details={
            "banking_agent": AgentDetails(
                name="banking_agent",
                instructions="You are a banking assistant.",
                tool_declarations=[tool],
            )
        },
    )
    invocations = [
        _make_invocation(
            user_text="Transfer $50",
            agent_text="Done.",
            invocation_id="banking_agent",
            rubrics=_RUBRICS,
            app_details=app_details,
        ),
    ]
    evaluator._assemble_dialogue_history(invocations)

    assert "You are a banking assistant." in evaluator._formatted_instructions
    assert "transfer_funds" in evaluator._formatted_tools
    assert "Transfer money between accounts." in evaluator._formatted_tools

  @pytest.mark.asyncio
  async def test_app_details_with_built_in_tool(self, evaluator):
    """Tests that built-in tools are named alongside function tools."""
    app_details = AppDetails(
        agent_details={
            "search_agent": AgentDetails(
                name="search_agent",
                instructions="You answer questions using search.",
                tool_declarations=[
                    genai_types.Tool(google_search=genai_types.GoogleSearch()),
                    genai_types.Tool(
                        function_declarations=[
                            genai_types.FunctionDeclaration(
                                name="get_weather",
                                description="Get the weather for a city.",
                            )
                        ]
                    ),
                ],
            )
        },
    )
    invocations = [
        _make_invocation(
            user_text="What is the weather in Paris?",
            agent_text="It is sunny.",
            invocation_id="search_agent",
            rubrics=_RUBRICS,
            app_details=app_details,
        ),
    ]
    evaluator._assemble_dialogue_history(invocations)

    assert "- google_search (built-in)" in evaluator._formatted_tools
    assert "get_weather" in evaluator._formatted_tools
    assert "Get the weather for a city." in evaluator._formatted_tools

  @pytest.mark.asyncio
  async def test_app_details_shared_built_in_tool_listed_per_agent(
      self, evaluator
  ):
    """Tests that agents sharing a built-in tool each list it."""
    app_details = AppDetails(
        agent_details={
            agent_id: AgentDetails(
                name=agent_id,
                instructions="You answer questions using search.",
                tool_declarations=[
                    genai_types.Tool(google_search=genai_types.GoogleSearch())
                ],
            )
            for agent_id in ("agent_a", "agent_b")
        },
    )
    invocations = [
        _make_invocation(
            user_text="What is the weather in Paris?",
            agent_text="It is sunny.",
            invocation_id="inv1",
            rubrics=_RUBRICS,
            app_details=app_details,
        ),
    ]
    evaluator._assemble_dialogue_history(invocations)

    assert evaluator._formatted_tools == (
        "Agent: agent_a\n"
        "- google_search (built-in)\n"
        "Agent: agent_b\n"
        "- google_search (built-in)"
    )

  @pytest.mark.asyncio
  async def test_invocation_without_user_content(self, evaluator):
    """Tests that invocations with no user text parts are handled gracefully."""
    invocations = [
        Invocation(
            user_content=genai_types.Content(parts=[]),
            final_response=genai_types.Content(
                parts=[genai_types.Part(text="Agent response.")]
            ),
            invocation_id="agent1",
            rubrics=_RUBRICS,
        ),
    ]
    evaluator._assemble_dialogue_history(invocations)

    # No user turn should appear, but agent turn should
    assert "USER TURN" not in evaluator._formatted_dialogue
    assert (
        "AGENT (agent) TURN 1: Agent response." in evaluator._formatted_dialogue
    )

  def test_final_reply_is_attributed_to_the_agent_that_wrote_it(
      self, evaluator
  ):
    """After a transfer, the reply is labelled with the sub-agent's name."""
    transfer_call = genai_types.Part(
        function_call=genai_types.FunctionCall(
            name="transfer_to_agent", args={"agent_name": "billing_agent"}
        )
    )
    transfer_response = genai_types.Part(
        function_response=genai_types.FunctionResponse(
            name="transfer_to_agent", response={"result": None}
        )
    )
    invocation = _make_invocation(
        user_text="How much do I owe?",
        agent_text="You owe $42.",
        intermediate_data=InvocationEvents(
            invocation_events=[
                InvocationEvent(
                    author="router",
                    content=genai_types.Content(parts=[transfer_call]),
                ),
                InvocationEvent(
                    author="router",
                    content=genai_types.Content(parts=[transfer_response]),
                ),
                # `convert_events_to_eval_invocations` keeps the final
                # response's event, with its content moved to
                # `final_response`.
                InvocationEvent(author="billing_agent"),
            ]
        ),
    )

    evaluator._assemble_dialogue_history([invocation])

    assert evaluator._formatted_dialogue == (
        "USER TURN 1: How much do I owe?\n"
        "AGENT (router) TURN 1 (tool call):"
        ' transfer_to_agent({"agent_name": "billing_agent"})\n'
        "AGENT (router) TURN 1 (tool output):"
        ' transfer_to_agent -> {"result": null}\n'
        "AGENT (billing_agent) TURN 1: You owe $42."
    )

  def test_final_reply_of_converted_session_events_is_attributed_to_its_agent(
      self, evaluator
  ):
    """The label holds for invocations built from session events.

    The label is read from the event that
    `convert_events_to_eval_invocations` leaves without content, so this goes
    through that conversion instead of building its output by hand. If the
    conversion stops keeping that event, this test fails.
    """
    events = [
        Event(
            invocation_id="inv1",
            author="user",
            content=genai_types.Content(
                parts=[genai_types.Part(text="How much do I owe?")]
            ),
        ),
        Event(
            invocation_id="inv1",
            author="router",
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        function_call=genai_types.FunctionCall(
                            name="transfer_to_agent",
                            args={"agent_name": "billing_agent"},
                        )
                    )
                ]
            ),
        ),
        Event(
            invocation_id="inv1",
            author="router",
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            name="transfer_to_agent", response={"result": None}
                        )
                    )
                ]
            ),
        ),
        Event(
            invocation_id="inv1",
            author="billing_agent",
            content=genai_types.Content(
                parts=[genai_types.Part(text="You owe $42.")]
            ),
        ),
    ]
    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    evaluator._assemble_dialogue_history(invocations)

    assert evaluator._formatted_dialogue == (
        "USER TURN 1: How much do I owe?\n"
        "AGENT (router) TURN 1 (tool call):"
        ' transfer_to_agent({"agent_name": "billing_agent"})\n'
        "AGENT (router) TURN 1 (tool output):"
        ' transfer_to_agent -> {"result": null}\n'
        "AGENT (billing_agent) TURN 1: You owe $42."
    )

  def test_thought_parts_are_left_out_of_dialogue(self, evaluator):
    """Agent thought parts are left out of the judge's dialogue."""
    invocation = Invocation(
        invocation_id="banking_agent",
        user_content=genai_types.Content(
            parts=[genai_types.Part(text="What is my balance?")]
        ),
        intermediate_data=InvocationEvents(
            invocation_events=[
                InvocationEvent(
                    author="banking_agent",
                    content=genai_types.Content(
                        parts=[
                            genai_types.Part(
                                text="I need the balance tool.", thought=True
                            ),
                            genai_types.Part(text="Let me check."),
                        ]
                    ),
                ),
            ]
        ),
        final_response=genai_types.Content(
            parts=[
                genai_types.Part(text="The tool said 100.", thought=True),
                genai_types.Part(text="Your balance is $100."),
            ]
        ),
    )

    evaluator._assemble_dialogue_history([invocation])

    assert evaluator._formatted_dialogue == (
        "USER TURN 1: What is my balance?\n"
        "AGENT (banking_agent) TURN 1: Let me check.\n"
        "AGENT (banking_agent) TURN 1: Your balance is $100."
    )
