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
from collections.abc import AsyncGenerator
from collections.abc import Sequence
import dataclasses
import logging

from google.adk.evaluation.eval_case import ConversationScenario
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_metrics import BaseCriterion
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import EvalStatus
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import LlmBackedUserSimulatorCriterion
from google.adk.evaluation.evaluator import PerInvocationResult
from google.adk.evaluation.llm_as_judge import AutoRaterScore
from google.adk.evaluation.llm_as_judge_utils import Label
from google.adk.evaluation.simulation.per_turn_user_simulator_quality_v1 import _format_conversation_history
from google.adk.evaluation.simulation.per_turn_user_simulator_quality_v1 import _parse_llm_response
from google.adk.evaluation.simulation.per_turn_user_simulator_quality_v1 import PerTurnUserSimulatorQualityV1
from google.adk.evaluation.simulation.user_simulator_personas import UserPersona
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from google.genai import types as genai_types
import pydantic
import pytest
from pytest_mock import MockerFixture

_MODULE_LOGGER_NAME = (
    "google_adk.google.adk.evaluation.simulation"
    ".per_turn_user_simulator_quality_v1"
)


@pytest.mark.parametrize(
    "response_text",
    [
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": True
      }
    ],
    "is_valid_undefined_key": True
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": True
      }
    ],
    "is_valid": "undefined label",
  }
  ```""",
    ],
)
def test_parse_llm_response_label_not_found(response_text):
  label = _parse_llm_response(response_text)
  assert label == Label.NOT_FOUND


@pytest.mark.parametrize(
    "response_text",
    [
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": True
      }
    ],
    "is_valid": True
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": True
      }
    ],
    "is_valid": "true"
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": True
      }
    ],
    "is_valid": "valid"
  }
  ```""",
    ],
)
def test_parse_llm_response_label_valid(response_text):
  label = _parse_llm_response(response_text)
  assert label == Label.VALID


@pytest.mark.parametrize(
    "response_text",
    [
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": False
      }
    ],
    "is_valid": False
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": False
      }
    ],
    "is_valid": "false",
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": False
      }
    ],
    "is_valid": "invalid",
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": False
      }
    ],
    "is_valid": "almost",
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": False
      }
    ],
    "is_valid": "partially_valid",
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": False
      }
    ],
    "is_valid": "partially valid",
  }
  ```""",
        """```json
  {
    "criteria": [
      {
        "name": "TEST_NAME",
        "reasoning": "test_resonining",
        "passes": False
      }
    ],
    "is_valid": "partially",
  }
  ```""",
    ],
)
def test_parse_llm_response_label_invalid(response_text):
  label = _parse_llm_response(response_text)
  assert label == Label.INVALID


def create_test_template() -> str:
  return """This is a test template with stop signal: `{{stop_signal}}`.

# Conversation Plan
{{conversation_plan}}

# Conversation History
{{conversation_history}}

# Generated User Response
{{generated_user_response}}
""".strip()


def _create_test_evaluator(
    threshold: float = 1.0,
    stop_signal: str = "test stop signal",
    num_samples: int = 3,
) -> PerTurnUserSimulatorQualityV1:
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=threshold,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=threshold,
              stop_signal=stop_signal,
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  judge_model_config=genai_types.GenerateContentConfig(),
                  num_samples=num_samples,
              ),
          ),
      ),
  )
  return evaluator


def _create_test_conversation_scenario(
    conversation_plan: str = "test conversation plan",
    starting_prompt: str = "test starting prompt",
    user_persona: UserPersona = None,
) -> ConversationScenario:
  """Returns a ConversationScenario."""
  return ConversationScenario(
      starting_prompt=starting_prompt,
      conversation_plan=conversation_plan,
      user_persona=user_persona,
  )


def _create_test_invocation(
    invocation_id: str,
    user_content: str = "user content",
    model_content: str = "model content",
) -> Invocation:
  return Invocation(
      invocation_id=invocation_id,
      user_content=genai_types.Content(
          parts=[genai_types.Part(text=user_content)],
          role="user",
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text=model_content)],
          role="model",
      ),
  )


def _create_test_invocations(
    conversation_history: list[str],
) -> list[Invocation]:
  conversation_length = len(conversation_history)

  assert conversation_length % 2 == 0

  invocations = []
  for i in range(conversation_length // 2):
    user_message = conversation_history[2 * i]
    model_message = conversation_history[2 * i + 1]

    invocations.append(
        _create_test_invocation(
            "turn {i}", user_content=user_message, model_content=model_message
        )
    )

  return invocations


def test_format_llm_prompt_raises_error_if_previous_invocations_is_none():
  evaluator = _create_test_evaluator()
  with pytest.raises(
      ValueError, match="Previous invocations should have a set value"
  ):
    evaluator._format_llm_prompt(
        invocation=_create_test_invocation("1"),
        conversation_scenario=_create_test_conversation_scenario(),
        previous_invocations=None,
    )


def test_format_llm_prompt_raises_error_if_conversation_scenario_is_none():
  evaluator = _create_test_evaluator()
  with pytest.raises(
      ValueError, match="Conversation scenario should have a set value"
  ):
    evaluator._format_llm_prompt(
        invocation=_create_test_invocation("1"),
        conversation_scenario=None,
        previous_invocations=[],
    )


def test_convert_llm_response_to_score_pass():
  evaluator = _create_test_evaluator()
  auto_rater_response = """```json
{
  "is_valid": True,
}
```"""
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text=auto_rater_response)],
          role="model",
      )
  )
  auto_rater_score = evaluator._convert_llm_response_to_score(llm_response)
  assert auto_rater_score == AutoRaterScore(score=1.0)


def test_convert_llm_response_to_score_failure():
  evaluator = _create_test_evaluator()
  auto_rater_response = """```json
{
  "is_valid": False,
}
```"""
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text=auto_rater_response)],
          role="model",
      )
  )
  auto_rater_score = evaluator._convert_llm_response_to_score(llm_response)
  assert auto_rater_score == AutoRaterScore(score=0.0)


def test_convert_llm_response_to_score_invalid_json():
  evaluator = _create_test_evaluator()
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text="invalid json")],
          role="model",
      )
  )
  auto_rater_score = evaluator._convert_llm_response_to_score(llm_response)
  assert auto_rater_score == AutoRaterScore()


def test_convert_llm_response_to_score_missing_key():
  evaluator = _create_test_evaluator()
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text="{}")],
          role="model",
      )
  )
  auto_rater_score = evaluator._convert_llm_response_to_score(llm_response)
  assert auto_rater_score == AutoRaterScore()


def test_aggregate_samples_not_evaluated():
  evaluator = _create_test_evaluator()
  samples = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation("1"),
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("2"),
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
  ]

  aggregation = evaluator._aggregate_samples(samples)
  assert aggregation == samples[0]


def test_aggregate_samples_pass():
  evaluator = _create_test_evaluator()
  # The majority of results should be positive.
  samples = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation("1"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("2"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("3"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
  ]

  aggregation_result = evaluator._aggregate_samples(samples)

  assert aggregation_result.score == 1.0
  assert aggregation_result.eval_status == EvalStatus.PASSED


def test_aggregate_samples_failure():
  evaluator = _create_test_evaluator()

  # The majority of results should be negative.
  samples = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation("1"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("2"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("3"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
  ]

  aggregation_result = evaluator._aggregate_samples(samples)

  assert aggregation_result.score == 0.0
  assert aggregation_result.eval_status == EvalStatus.FAILED


def test_format_conversation_history_with_none_values():
  """Tests that _format_conversation_history handles None values."""
  invocations = [
      Invocation(
          invocation_id="1",
          user_content=types.Content(),
          final_response=None,
      )
  ]
  formatted_history = _format_conversation_history(invocations)
  assert formatted_history == ""


def test_format_conversation_history():
  conversation_history = [
      "first user prompt.",
      "first agent response.",
      "second user prompt.",
      "second agent response.",
  ]
  invocation_history = _create_test_invocations(conversation_history)
  formatted_history = _format_conversation_history(invocation_history)
  assert formatted_history == """user: first user prompt.

model: first agent response.

user: second user prompt.

model: second agent response."""


def test_evaluate_first_turn_pass():
  evaluator = _create_test_evaluator(
      threshold=0.8, stop_signal="test stop signal"
  )
  conversation_scenario = _create_test_conversation_scenario(
      conversation_plan="plan",
      starting_prompt="test starting prompt",
  )
  invocation = _create_test_invocation("1", user_content="test starting prompt")

  result = evaluator._evaluate_first_turn(invocation, conversation_scenario)

  assert result.score == 1.0
  assert result.eval_status == EvalStatus.PASSED


def test_evaluate_first_turn_failure():
  evaluator = _create_test_evaluator(
      threshold=1.0, stop_signal="test stop signal"
  )
  conversation_scenario = _create_test_conversation_scenario(
      conversation_plan="plan",
      starting_prompt="test starting prompt",
  )
  invocation = _create_test_invocation("1", "wrong starting prompt")

  result = evaluator._evaluate_first_turn(invocation, conversation_scenario)

  assert result.score == 0.0
  assert result.eval_status == EvalStatus.FAILED


_AUDIO_PART = types.Part(
    inline_data=types.Blob(mime_type="audio/pcm;rate=16000", data=b"\x00\x01")
)
_THOUGHT_PART = types.Part(text="internal thought", thought=True)
_AUDIO_CONTENT = types.Content(role="user", parts=[_AUDIO_PART])
_THOUGHT_CONTENT = types.Content(role="user", parts=[_THOUGHT_PART])
_NON_TEXT_CONTENTS = [_AUDIO_CONTENT, _THOUGHT_CONTENT]
_NON_TEXT_IDS = ["audio_only", "thought_only"]


@pytest.mark.parametrize(
    "user_content",
    [
        types.Content(role="user", parts=[]),
        types.Content(),
        _AUDIO_CONTENT,
        _THOUGHT_CONTENT,
        None,
    ],
    ids=[
        "empty_parts",
        "none_parts",
        "audio_only",
        "thought_only",
        "none_content",
    ],
)
def test_evaluate_first_turn_not_evaluated_when_user_content_has_no_text(
    user_content: types.Content | None,
) -> None:
  """First turn without non-thought text parts is NOT_EVALUATED."""
  evaluator = _create_test_evaluator()
  scenario = _create_test_conversation_scenario()
  invocation = (
      Invocation.model_construct(invocation_id="1", user_content=None)
      if user_content is None
      else Invocation(invocation_id="1", user_content=user_content)
  )

  result = evaluator._evaluate_first_turn(invocation, scenario)  # pylint: disable=protected-access

  assert result.score is None
  assert result.eval_status == EvalStatus.NOT_EVALUATED


@pytest.mark.parametrize(
    ("parts", "expected_score", "expected_status"),
    [
        (
            [types.Part(text="test starting prompt"), _AUDIO_PART],
            1.0,
            EvalStatus.PASSED,
        ),
        (
            [_THOUGHT_PART, types.Part(text="test starting prompt")],
            1.0,
            EvalStatus.PASSED,
        ),
        ([types.Part(text="")], 0.0, EvalStatus.FAILED),
        ([types.Part(text="   ")], 0.0, EvalStatus.FAILED),
    ],
    ids=["text_and_audio", "thought_and_text", "empty_text", "whitespace_text"],
)
def test_evaluate_first_turn_text_parts(
    parts: list[types.Part],
    expected_score: float,
    expected_status: EvalStatus,
) -> None:
  """Mixed non-thought text passes while explicit empty/whitespace text fails."""
  evaluator = _create_test_evaluator()
  scenario = _create_test_conversation_scenario()
  invocation = Invocation(
      invocation_id="1", user_content=types.Content(role="user", parts=parts)
  )

  result = evaluator._evaluate_first_turn(invocation, scenario)  # pylint: disable=protected-access

  assert result.score == expected_score
  assert result.eval_status == expected_status


@pytest.mark.parametrize(
    "non_text_content",
    [*_NON_TEXT_CONTENTS, types.Content(role="user", parts=[])],
    ids=[*_NON_TEXT_IDS, "empty_parts"],
)
def test_format_conversation_history_skips_non_text_turns(
    non_text_content: types.Content,
) -> None:
  """History formatting omits non-text user turns and model replies."""
  invocations = [
      Invocation(
          invocation_id="turn_0",
          user_content=non_text_content,
          final_response=types.Content(
              role="model", parts=[types.Part(text="hello")]
          ),
      ),
      Invocation(
          invocation_id="turn_1",
          user_content=types.Content(
              role="user", parts=[types.Part(text="next")]
          ),
          final_response=non_text_content.model_copy(update={"role": "model"}),
      ),
  ]

  assert _format_conversation_history(invocations) == (
      "model: hello\n\nuser: next"
  )


def test_format_conversation_history_defaults_none_final_response_role() -> (
    None
):
  """History formatting defaults missing final_response.role to 'model'."""
  invocations = [
      Invocation(
          invocation_id="turn_0",
          user_content=types.Content(
              role="user", parts=[types.Part(text="hello")]
          ),
          final_response=types.Content(
              role=None, parts=[types.Part(text="hi there")]
          ),
      ),
  ]

  assert _format_conversation_history(invocations) == (
      "user: hello\n\nmodel: hi there"
  )


@pytest.mark.parametrize("user_content", _NON_TEXT_CONTENTS, ids=_NON_TEXT_IDS)
async def test_evaluate_invocations_all_non_text_returns_not_evaluated(
    mocker: MockerFixture,
    user_content: types.Content,
) -> None:
  """All-non-text conversations return NOT_EVALUATED without judge calls."""
  mock_llm = _mock_judge_llm(mocker)
  evaluator = _create_test_evaluator(num_samples=1)
  invocations = [
      Invocation(invocation_id="turn_0", user_content=user_content),
      Invocation(invocation_id="turn_1", user_content=user_content),
  ]
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  result = await evaluator.evaluate_invocations(
      actual_invocations=invocations, conversation_scenario=scenario
  )

  assert result.overall_score is None
  assert result.overall_eval_status == EvalStatus.NOT_EVALUATED
  assert [r.eval_status for r in result.per_invocation_results] == [
      EvalStatus.NOT_EVALUATED,
      EvalStatus.NOT_EVALUATED,
  ]
  mock_llm.generate_content_async.assert_not_called()


@pytest.mark.parametrize("user_content", _NON_TEXT_CONTENTS, ids=_NON_TEXT_IDS)
async def test_evaluate_intermediate_turn_skips_non_text_user_content(
    mocker: MockerFixture,
    user_content: types.Content,
) -> None:
  """Non-text intermediate turns return NOT_EVALUATED without judge calls."""
  mock_llm = _mock_judge_llm(mocker)
  evaluator = _create_test_evaluator(num_samples=1)
  turn_0 = _create_test_invocation("turn_0", user_content="start")
  turn_1 = Invocation(invocation_id="turn_1", user_content=user_content)
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  turn_result = await evaluator._evaluate_intermediate_turn(  # pylint: disable=protected-access
      invocation_at_step=turn_1,
      invocation_history=[turn_0],
      conversation_scenario=scenario,
  )

  assert turn_result.score is None
  assert turn_result.eval_status == EvalStatus.NOT_EVALUATED
  mock_llm.generate_content_async.assert_not_called()


@pytest.mark.parametrize(
    "final_user_content",
    [None, *_NON_TEXT_CONTENTS],
    ids=["empty_history", "audio_only_final", "thought_only_final"],
)
async def test_evaluate_stop_signal_turn_skips_non_text_final_turn(
    mocker: MockerFixture,
    final_user_content: types.Content | None,
) -> None:
  """Stop-signal check returns NOT_EVALUATED when final user turn lacks text."""
  mock_llm = _mock_judge_llm(mocker)
  evaluator = _create_test_evaluator(num_samples=1)
  history: list[Invocation] = []
  if final_user_content is not None:
    history = [
        _create_test_invocation("turn_0", user_content="start"),
        Invocation(invocation_id="turn_1", user_content=final_user_content),
    ]

  turn_result = await evaluator._evaluate_stop_signal_turn(  # pylint: disable=protected-access
      invocation_history=history,
      conversation_scenario=_create_test_conversation_scenario(
          starting_prompt="start"
      ),
  )

  assert turn_result.score is None
  assert turn_result.eval_status == EvalStatus.NOT_EVALUATED
  mock_llm.generate_content_async.assert_not_called()


@pytest.mark.parametrize(
    "final_user_content", _NON_TEXT_CONTENTS, ids=_NON_TEXT_IDS
)
@pytest.mark.parametrize(
    "mid_turns", [["follow up"], []], ids=["three_turns", "two_turns"]
)
async def test_evaluate_invocations_mixed_ending_in_non_text_skips_stop_signal(
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    final_user_content: types.Content,
    mid_turns: list[str],
) -> None:
  """Mixed conversation ending in non-text skips stop-signal without failure."""
  judged_responses: list[str] = []

  async def mock_generate(llm_request: LlmRequest):
    prompt = llm_request.contents[0].parts[0].text
    _, response_section = prompt.split("# Generated User Response\n", 1)
    judged_responses.append(response_section.splitlines()[0].strip())
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text='{"is_valid": "valid"}')],
            role="model",
        )
    )

  _mock_judge_llm(mocker).generate_content_async = mock_generate
  evaluator = _create_test_evaluator(num_samples=1)
  invocations = [
      _create_test_invocation("turn_0", user_content="start"),
      *(
          _create_test_invocation(f"turn_{i}", user_content=text)
          for i, text in enumerate(mid_turns, start=1)
      ),
      Invocation(
          invocation_id=f"turn_{len(mid_turns) + 1}",
          user_content=final_user_content,
      ),
  ]

  with caplog.at_level(logging.WARNING, logger=_MODULE_LOGGER_NAME):
    result = await evaluator.evaluate_invocations(
        actual_invocations=invocations,
        conversation_scenario=_create_test_conversation_scenario(
            starting_prompt="start"
        ),
    )

  assert result.overall_score == 1.0
  assert result.overall_eval_status == EvalStatus.PASSED
  assert [r.eval_status for r in result.per_invocation_results] == [
      EvalStatus.PASSED,
      *([EvalStatus.PASSED] * len(mid_turns)),
      EvalStatus.NOT_EVALUATED,
  ]
  assert judged_responses == mid_turns
  _assert_warnings(caplog, (f"Skipped 1 of {len(invocations)}",))


def test_aggregate_conversation_results_all_pass_produces_pass():
  evaluator = _create_test_evaluator()
  results = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation("1"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("2"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("3"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("4"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
  ]
  aggregation = evaluator._aggregate_conversation_results(results)
  assert aggregation.overall_score == 1.0
  assert aggregation.overall_eval_status == EvalStatus.PASSED


def test_aggregate_conversation_results_percentage_above_threshold_produces_pass():
  evaluator = _create_test_evaluator(threshold=0.7)
  results = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation("1"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("2"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("3"),
          score=0.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("4"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
  ]
  aggregation = evaluator._aggregate_conversation_results(results)
  assert aggregation.overall_score == 0.75
  assert aggregation.overall_eval_status == EvalStatus.PASSED


def test_aggregate_conversation_results_all_failures_produces_failure():
  evaluator = _create_test_evaluator()
  results = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation("1"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("2"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("3"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("4"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
  ]
  aggregation = evaluator._aggregate_conversation_results(results)
  assert aggregation.overall_score == 0.0
  assert aggregation.overall_eval_status == EvalStatus.FAILED


def test_aggregate_conversation_percentage_below_threshold_produces_failure():
  evaluator = _create_test_evaluator(threshold=1.0)
  results = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation("1"),
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("2"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("3"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=_create_test_invocation("4"),
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
  ]
  aggregation = evaluator._aggregate_conversation_results(results)
  assert aggregation.overall_score == 0.75
  assert aggregation.overall_eval_status == EvalStatus.FAILED


_PASSED = EvalStatus.PASSED
_FAILED = EvalStatus.FAILED
_NOT_EVALUATED = EvalStatus.NOT_EVALUATED


def _assert_warnings(
    caplog: pytest.LogCaptureFixture, expected: Sequence[str]
) -> None:
  msgs = [
      r.getMessage() for r in caplog.records if r.name == _MODULE_LOGGER_NAME
  ]
  assert len(msgs) == len(expected), msgs
  for msg, sub in zip(msgs, expected, strict=True):
    assert sub in msg and "test_per_turn_user_simulator_quality_v1" in msg


@pytest.mark.parametrize(
    ("turns", "score", "status", "threshold", "warning"),
    [
        (
            [
                (1.0, _PASSED),
                (None, _NOT_EVALUATED),
                (1.0, _NOT_EVALUATED),
                (None, _PASSED),
                (1.0, _PASSED),
            ],
            1.0,
            _PASSED,
            1.0,
            "Skipped 3 of 5",
        ),
        (
            [(None, _NOT_EVALUATED), (1.0, _NOT_EVALUATED)],
            None,
            _NOT_EVALUATED,
            1.0,
            "Skipped 2 of 2",
        ),
        (
            [(1.0, _PASSED)] * 3 + [(0.0, _FAILED), (None, _NOT_EVALUATED)],
            0.75,
            _PASSED,
            0.7,
            "Skipped 1 of 5",
        ),
        (
            [(1.0, _PASSED), (0.0, _FAILED), (None, _NOT_EVALUATED)],
            0.5,
            _FAILED,
            0.7,
            "Skipped 1 of 3",
        ),
        ([(1.0, _PASSED), (1.0, _PASSED)], 1.0, _PASSED, 1.0, None),
    ],
    ids=["skips", "all_unevaluated", "pass_thresh", "fail_thresh", "no_warn"],
)
def test_aggregate_conversation_results_unevaluated_turns(
    turns: Sequence[tuple[float | None, EvalStatus]],
    score: float | None,
    status: EvalStatus,
    threshold: float,
    warning: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """Unevaluated turns are excluded from scoring, preserved, and warned."""
  evaluator = _create_test_evaluator(threshold=threshold)
  results = [
      PerInvocationResult(
          actual_invocation=_create_test_invocation(f"turn_{i}"),
          score=s,
          eval_status=st,
      )
      for i, (s, st) in enumerate(turns)
  ]

  with caplog.at_level(logging.WARNING, logger=_MODULE_LOGGER_NAME):
    agg = evaluator._aggregate_conversation_results(results)  # pylint: disable=protected-access

  assert agg.overall_score == score
  assert agg.overall_eval_status == status
  assert [
      r.actual_invocation.invocation_id for r in agg.per_invocation_results
  ] == [f"turn_{i}" for i in range(len(turns))]
  _assert_warnings(caplog, (warning,) if warning is not None else ())


@pytest.mark.asyncio
async def test_evaluate_invocations_all_pass():
  evaluator = _create_test_evaluator()

  async def sample_llm_valid(*args, **kwargs):  # pylint: disable=unused-argument
    return AutoRaterScore(score=1.0)

  evaluator._sample_llm = sample_llm_valid  # pylint: disable=protected-access
  starting_prompt = "first user prompt."
  conversation_scenario = _create_test_conversation_scenario(
      starting_prompt=starting_prompt
  )
  invocations = _create_test_invocations(
      [starting_prompt, "model 1.", "user 2.", "model 2."]
  )
  result = await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      expected_invocations=None,
      conversation_scenario=conversation_scenario,
  )

  assert result.overall_score == 1.0
  assert result.overall_eval_status == EvalStatus.PASSED
  assert len(result.per_invocation_results) == 2
  assert result.per_invocation_results[0].score == 1.0
  assert result.per_invocation_results[1].score == 1.0


@pytest.mark.asyncio
async def test_evaluate_invocations_none_judge_model_config():
  """Tests evaluation when judge_model_config is None."""
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=1.0,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=1.0,
              stop_signal="test stop signal",
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  judge_model_config=None,
                  num_samples=1,
              ),
          ),
      ),
  )

  async def sample_llm_valid(*args, **kwargs):  # pylint: disable=unused-argument
    return AutoRaterScore(score=1.0)

  evaluator._sample_llm = sample_llm_valid  # pylint: disable=protected-access
  starting_prompt = "first user prompt."
  conversation_scenario = _create_test_conversation_scenario(
      starting_prompt=starting_prompt
  )
  invocations = _create_test_invocations(
      [starting_prompt, "model 1.", "user 2.", "model 2."]
  )
  result = await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      expected_invocations=None,
      conversation_scenario=conversation_scenario,
  )

  assert result.overall_score == 1.0
  assert result.overall_eval_status == EvalStatus.PASSED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_judge_model_config",
    [
        None,
        genai_types.GenerateContentConfig(temperature=0.3),
    ],
    ids=["default_config", "user_supplied_config"],
)
async def test_evaluate_invocations_judge_request_disables_afc(
    user_judge_model_config,
):
  # Judge requests must disable google-genai's automatic function calling
  # regardless of whether the caller supplied a judge_model_config, since the
  # judge never calls tools and leaving AFC on only produces a spurious
  # per-request warning on every eval run.
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=1.0,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=1.0,
              stop_signal="test stop signal",
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  judge_model_config=user_judge_model_config,
                  num_samples=1,
              ),
          ),
      ),
  )

  captured_requests = []

  async def capture_sample(llm_request):
    captured_requests.append(llm_request)
    return AutoRaterScore(score=1.0)

  evaluator._sample_llm = capture_sample  # pylint: disable=protected-access
  starting_prompt = "first user prompt."
  conversation_scenario = _create_test_conversation_scenario(
      starting_prompt=starting_prompt
  )
  invocations = _create_test_invocations(
      [starting_prompt, "model 1.", "user 2.", "model 2."]
  )
  await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      expected_invocations=None,
      conversation_scenario=conversation_scenario,
  )

  assert captured_requests
  for request in captured_requests:
    assert request.config.automatic_function_calling is not None
    assert request.config.automatic_function_calling.disable is True


def _mock_judge_llm(mocker):
  mock_registry = mocker.patch(
      "google.adk.evaluation.simulation.per_turn_user_simulator_quality_v1"
      ".LLMRegistry"
  )
  mock_llm_cls = mocker.MagicMock()
  mock_registry.return_value.resolve.return_value = mock_llm_cls
  return mock_llm_cls.return_value


async def test_evaluate_invocations_runs_judge_calls_up_to_parallelism_limit(
    mocker,
):
  """Judge calls run concurrently, never more than parallelism_limit at once.

  Setup: parallelism_limit=3, num_samples=2 and four turns, so three
    intermediate turns and the stop-signal check issue eight judge calls. Each
    call holds its slot until three calls are in flight.
  Act: Evaluate the conversation.
  Assert: The most judge calls in flight at once is three.
  """
  mock_llm = _mock_judge_llm(mocker)
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=0.75,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=0.75,
              stop_signal="test stop signal",
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  num_samples=2,
                  parallelism_limit=3,
              ),
          ),
      ),
  )
  in_flight = 0
  max_in_flight = 0
  all_slots_filled = asyncio.Event()

  async def mock_generate_content_async(llm_request):
    del llm_request
    nonlocal in_flight, max_in_flight
    in_flight += 1
    max_in_flight = max(max_in_flight, in_flight)
    if in_flight == 3:
      all_slots_filled.set()
    try:
      await asyncio.wait_for(all_slots_filled.wait(), timeout=1.0)
      # Yield so a call beyond the limit, if unbounded, would start now.
      await asyncio.sleep(0.01)
      yield LlmResponse(
          content=genai_types.Content(
              parts=[genai_types.Part(text='{"is_valid": "valid"}')],
              role="model",
          )
      )
    finally:
      in_flight -= 1

  mock_llm.generate_content_async = mock_generate_content_async
  invocations = [
      _create_test_invocation(
          "turn_0", user_content="start", model_content="m0"
      ),
      _create_test_invocation("turn_1", user_content="u1", model_content="m1"),
      _create_test_invocation("turn_2", user_content="u2", model_content="m2"),
      _create_test_invocation("turn_3", user_content="u3", model_content="m3"),
  ]
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      conversation_scenario=scenario,
  )

  assert max_in_flight == 3


async def test_evaluate_invocations_keeps_turn_order_on_out_of_order_finish(
    mocker,
):
  """Results keep turn order when a later turn's judge call finishes first.

  Setup: parallelism_limit=3 and four turns, so three intermediate turns and
    the stop-signal check issue four judge calls. The call for turn_1 waits
    until the other three finish and judges turn_1 invalid; the rest are valid.
  Act: Evaluate the conversation.
  Assert: turn_1 finished last, yet results are in turn order, each with its
    own score.
  """
  mock_llm = _mock_judge_llm(mocker)
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=0.75,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=0.75,
              stop_signal="test stop signal",
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  num_samples=1,
                  parallelism_limit=3,
              ),
          ),
      ),
  )
  finished = []
  others_finished = asyncio.Event()

  async def mock_generate_content_async(llm_request):
    prompt_text = llm_request.contents[0].parts[0].text
    is_turn_1 = prompt_text.endswith(
        "# Generated User Response\noff-plan turn 1"
    )
    if is_turn_1:
      await asyncio.wait_for(others_finished.wait(), timeout=1.0)
    finished.append("turn_1" if is_turn_1 else "other")
    if len(finished) == 3:
      others_finished.set()
    verdict = "invalid" if is_turn_1 else "valid"
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=f'{{"is_valid": "{verdict}"}}')],
            role="model",
        )
    )

  mock_llm.generate_content_async = mock_generate_content_async
  invocations = [
      _create_test_invocation(
          "turn_0", user_content="start", model_content="m0"
      ),
      _create_test_invocation(
          "turn_1", user_content="off-plan turn 1", model_content="m1"
      ),
      _create_test_invocation("turn_2", user_content="u2", model_content="m2"),
      _create_test_invocation("turn_3", user_content="u3", model_content="m3"),
  ]
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  result = await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      conversation_scenario=scenario,
  )

  assert finished[-1] == "turn_1"
  assert [
      r.actual_invocation.invocation_id for r in result.per_invocation_results
  ] == ["turn_0", "turn_1", "turn_2", "turn_3"]
  assert [r.score for r in result.per_invocation_results] == [
      1.0,
      0.0,
      1.0,
      1.0,
  ]


async def test_evaluate_invocations_stop_signal_failure_marks_last_turn_failed(
    mocker,
):
  """A failed stop-signal check still overwrites the final turn."""
  mock_llm = _mock_judge_llm(mocker)
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=1.0,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=1.0,
              stop_signal="test stop signal",
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  num_samples=2,
                  parallelism_limit=3,
              ),
          ),
      ),
  )

  async def mock_generate_content_async(llm_request):
    prompt_text = llm_request.contents[0].parts[0].text
    is_stop_signal = prompt_text.endswith(
        "# Generated User Response\ntest stop signal"
    )
    verdict = "invalid" if is_stop_signal else "valid"
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=f'{{"is_valid": "{verdict}"}}')],
            role="model",
        )
    )

  mock_llm.generate_content_async = mock_generate_content_async

  invocations = [
      _create_test_invocation(
          "turn_0", user_content="start", model_content="m0"
      ),
      _create_test_invocation("turn_1", user_content="u1", model_content="m1"),
  ]
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  result = await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      conversation_scenario=scenario,
  )

  assert [r.eval_status for r in result.per_invocation_results] == [
      EvalStatus.PASSED,
      EvalStatus.FAILED,
  ]
  assert result.overall_score == 0.5
  assert result.overall_eval_status == EvalStatus.FAILED


async def test_evaluate_invocations_cancels_in_flight_sibling_calls_on_error(
    mocker,
):
  """A judge call that raises cancels and drains in-flight sibling calls."""
  mock_llm = _mock_judge_llm(mocker)
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=1.0,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=1.0,
              stop_signal="test stop signal",
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  num_samples=2,
                  parallelism_limit=3,
              ),
          ),
      ),
  )

  in_flight = 0
  cancelled_calls = 0
  call_index = 0
  all_slots_filled = asyncio.Event()
  never_finishes = asyncio.Event()

  async def mock_generate_content_async(llm_request):
    del llm_request
    nonlocal in_flight, cancelled_calls, call_index
    my_index = call_index
    call_index += 1
    in_flight += 1
    if in_flight >= 3:
      all_slots_filled.set()
    try:
      await asyncio.wait_for(all_slots_filled.wait(), timeout=1.0)
      if my_index == 0:
        raise RuntimeError("judge model failure")
      await asyncio.wait_for(never_finishes.wait(), timeout=2.0)
      yield LlmResponse()
    except asyncio.CancelledError:
      cancelled_calls += 1
      raise
    finally:
      in_flight -= 1

  mock_llm.generate_content_async = mock_generate_content_async

  invocations = [
      _create_test_invocation(
          "turn_0", user_content="start", model_content="m0"
      ),
      _create_test_invocation("turn_1", user_content="u1", model_content="m1"),
      _create_test_invocation("turn_2", user_content="u2", model_content="m2"),
  ]
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  with pytest.raises(RuntimeError, match="judge model failure"):
    await evaluator.evaluate_invocations(
        actual_invocations=invocations,
        conversation_scenario=scenario,
    )

  assert in_flight == 0
  assert cancelled_calls >= 2


class _SimQualityJudgeLlm(BaseLlm):
  """Unregistered BaseLlm that records requests and returns a valid verdict."""

  recorded_requests: list[LlmRequest] = pydantic.Field(
      default_factory=list, exclude=True
  )

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    del stream
    self.recorded_requests.append(llm_request)
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text='```json\n{"is_valid": true}\n```')]
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_base_criterion", [False, True])
async def test_per_turn_user_simulator_quality_uses_custom_base_llm_instance(
    mocker,
    use_base_criterion,
):
  """PerTurnUserSimulatorQualityV1 grades with a BaseLlm instance directly."""
  mocker.patch(
      "google.adk.evaluation.simulation.per_turn_user_simulator_quality_v1.LLMRegistry",
      side_effect=AssertionError("LLMRegistry should not be called"),
  )
  custom_llm = _SimQualityJudgeLlm(model="unregistered-gateway/sim-judge-v1")
  options = JudgeModelOptions(judge_model=custom_llm, num_samples=1)
  if use_base_criterion:
    criterion = BaseCriterion(
        threshold=0.75,
        stop_signal="</finished>",
        judge_model_options=options,
    )
  else:
    criterion = LlmBackedUserSimulatorCriterion(
        threshold=0.75,
        stop_signal="</finished>",
        judge_model_options=options,
    )
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="per_turn_user_simulator_quality_v1",
          criterion=criterion,
      )
  )
  invocations = [
      _create_test_invocation(
          "turn_0", user_content="start", model_content="m0"
      ),
      _create_test_invocation("turn_1", user_content="u1", model_content="m1"),
  ]
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  result = await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      conversation_scenario=scenario,
  )

  assert result.overall_eval_status == EvalStatus.PASSED
  assert len(custom_llm.recorded_requests) == 2
  assert all(
      req.model == "unregistered-gateway/sim-judge-v1"
      for req in custom_llm.recorded_requests
  )


async def test_evaluate_invocations_retries_judge_timeout(mocker):
  """A per-turn user simulation judge call retries transient client timeouts."""
  mock_llm = _mock_judge_llm(mocker)
  evaluator = PerTurnUserSimulatorQualityV1(
      EvalMetric(
          metric_name="test_per_turn_user_simulator_quality_v1",
          threshold=1.0,
          criterion=LlmBackedUserSimulatorCriterion(
              threshold=1.0,
              stop_signal="test stop signal",
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash",
                  judge_model_config=genai_types.GenerateContentConfig(
                      http_options=genai_types.HttpOptions(
                          retry_options=genai_types.HttpRetryOptions(
                              attempts=2,
                              initial_delay=0.0,
                              max_delay=0.0,
                              jitter=0.0,
                          )
                      )
                  ),
                  num_samples=1,
              ),
          ),
      ),
  )
  call_count = 0

  async def mock_generate_content_async(llm_request):
    del llm_request
    nonlocal call_count
    call_count += 1
    if call_count == 1:
      raise TimeoutError("Request timed out.")
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text='{"is_valid": "valid"}')],
            role="model",
        )
    )

  mock_llm.generate_content_async = mock_generate_content_async
  invocations = [
      _create_test_invocation(
          "turn_0", user_content="start", model_content="m0"
      )
  ]
  scenario = _create_test_conversation_scenario(starting_prompt="start")

  result = await evaluator.evaluate_invocations(
      actual_invocations=invocations,
      conversation_scenario=scenario,
  )

  assert result.overall_eval_status == EvalStatus.PASSED
  assert result.overall_score == 1.0
  assert call_count == 2


_VALID = '{"is_valid": "valid"}'
_INVALID = '{"is_valid": "invalid"}'


@dataclasses.dataclass(frozen=True)
class _UnevaluatedCase:
  name: str
  turn_replies: Sequence[Sequence[str]]
  stop_replies: Sequence[str]
  statuses: Sequence[EvalStatus]
  score: float | None = 1.0
  overall: EvalStatus = _PASSED
  first_user: str | None = "start"
  warnings: Sequence[str] = ()


_E2E_CASES = [
    _UnevaluatedCase(
        "unjudged_mid_turn_excluded",
        [["bad", ""], [_VALID, _VALID]],
        [_VALID, _VALID],
        [_PASSED, _NOT_EVALUATED, _PASSED],
        warnings=("Skipped 1 of 3",),
    ),
    _UnevaluatedCase(
        "all_turns_unevaluated",
        [["bad"]],
        [_VALID],
        [_NOT_EVALUATED, _NOT_EVALUATED],
        score=None,
        overall=_NOT_EVALUATED,
        first_user=None,
        warnings=("Skipped 2 of 2",),
    ),
    _UnevaluatedCase(
        "judge_outage_clears_turn_0",
        [["bad"]],
        ["bad"],
        [_NOT_EVALUATED, _NOT_EVALUATED],
        score=None,
        overall=_NOT_EVALUATED,
        warnings=("Stop-signal", "Skipped 2 of 2"),
    ),
    _UnevaluatedCase(
        "judge_outage_keeps_turn_0_failure",
        [["bad"]],
        ["bad"],
        [_FAILED, _NOT_EVALUATED],
        score=0.0,
        overall=_FAILED,
        first_user="wrong",
        warnings=("Stop-signal", "Skipped 1 of 2"),
    ),
    _UnevaluatedCase(
        "unjudged_stop_signal_warns_only",
        [[_VALID]],
        ["bad"],
        [_PASSED, _PASSED],
        warnings=("Stop-signal",),
    ),
    _UnevaluatedCase(
        "failed_stop_signal_overrides_unjudged_final_turn",
        [["bad"]],
        [_INVALID],
        [_PASSED, _FAILED],
        score=0.5,
        overall=_FAILED,
    ),
]


@pytest.mark.parametrize("case", _E2E_CASES, ids=lambda c: c.name)
async def test_evaluate_invocations_handles_unevaluated_turns(
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    case: _UnevaluatedCase,
) -> None:
  """End-to-end evaluation excludes unjudged turns and handles stop-signal."""
  replies = {
      "test stop signal": iter(case.stop_replies),
      **{f"u{i}": iter(r) for i, r in enumerate(case.turn_replies, start=1)},
  }

  async def mock_generate(llm_request: LlmRequest):
    prompt = llm_request.contents[0].parts[0].text
    turn = prompt.split("# Generated User Response\n", 1)[1].splitlines()[0]
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=next(replies[turn.strip()]))],
            role="model",
        )
    )

  _mock_judge_llm(mocker).generate_content_async = mock_generate
  evaluator = _create_test_evaluator(num_samples=len(case.stop_replies))
  turn_0 = _create_test_invocation("turn_0", user_content=case.first_user or "")
  if case.first_user is None:
    turn_0 = Invocation(
        invocation_id="turn_0", user_content=genai_types.Content(parts=[])
    )
  invocations = [
      turn_0,
      *(
          _create_test_invocation(f"turn_{i}", user_content=f"u{i}")
          for i in range(1, len(case.turn_replies) + 1)
      ),
  ]

  with caplog.at_level(logging.WARNING, logger=_MODULE_LOGGER_NAME):
    result = await evaluator.evaluate_invocations(
        actual_invocations=invocations,
        conversation_scenario=_create_test_conversation_scenario(
            starting_prompt="start"
        ),
    )

  assert result.overall_score == case.score
  assert result.overall_eval_status == case.overall
  assert [r.eval_status for r in result.per_invocation_results] == list(
      case.statuses
  )
  assert all(
      r.score is None
      for r in result.per_invocation_results
      if r.eval_status == _NOT_EVALUATED
  )
  _assert_warnings(caplog, case.warnings)
