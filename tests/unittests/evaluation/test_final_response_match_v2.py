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

from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import InvocationEvent
from google.adk.evaluation.eval_case import InvocationEvents
from google.adk.evaluation.eval_metrics import BaseCriterion
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import EvalStatus
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import PrebuiltMetrics
from google.adk.evaluation.evaluator import PerInvocationResult
from google.adk.evaluation.final_response_match_v2 import _parse_critique
from google.adk.evaluation.final_response_match_v2 import _parse_reasoning
from google.adk.evaluation.final_response_match_v2 import FinalResponseMatchV2Evaluator
from google.adk.evaluation.llm_as_judge import AutoRaterScore
from google.adk.evaluation.llm_as_judge_utils import Label
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
import pytest

from .. import testing_utils


@pytest.mark.parametrize(
    "response_text",
    [
        """```json
  {
    "is_the_agent_response_valid_or_invalid": "valid",
    "reasoning": "The response is valid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": "undefined label",
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": "not valid",
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": "va,lid",
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": ",True",
  }
  ```""",
    ],
)
def test_parse_critique_label_not_found(response_text):
  label = _parse_critique(response_text)
  assert label == Label.NOT_FOUND


@pytest.mark.parametrize(
    "response_text",
    [
        """```json
  {
    "is_the_agent_response_valid": "valid",
    "reasoning": "The response is valid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": ["valid"],
    "reasoning": "The response is valid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid":\n    [ "valid\n"],
    "reasoning": "The response is valid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": "Valid",
    "reasoning": "The response is valid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": ["VALID"],
    "reasoning": "The response is valid."
  }
  ```""",
    ],
)
def test_parse_critique(response_text):
  label = _parse_critique(response_text)
  assert label == Label.VALID


@pytest.mark.parametrize(
    "response_text",
    [
        """```json
  {
    "is_the_agent_response_invalid": "invalid",
    "reasoning": "The response is invalid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_invalid": ["invalid"],
    "reasoning": "The response is invalid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_invalid":\n    [ "invalid\n"],
    "reasoning": "The response is invalid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": "Invalid",
    "reasoning": "The response is invalid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": "partially valid",
    "reasoning": "The response is partially valid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_invalid": "True",
    "reasoning": "The response is invalid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_invalid": "Invalid",
    "reasoning": "The response is invalid."
  }
  ```""",
        """```json
  {
    "is_the_agent_response_valid": "not valid",
    "is_the_agent_response_invalid": true
  }
  ```""",
        """```json
  {
    "is_the_agent_response_invalid": true,
    "is_the_agent_response_valid": "not valid"
  }
  ```""",
    ],
)
def test_parse_critique_invalid(response_text):
  label = _parse_critique(response_text)
  assert label == Label.INVALID


@pytest.mark.parametrize(
    "response_text, expected_reasoning",
    [
        (
            """```json
  {
    "reasoning": "The agent says Lyon; the reference says Paris.",
    "is_the_agent_response_valid": "invalid",
  }
  ```""",
            "The agent says Lyon; the reference says Paris.",
        ),
        (
            (
                '{"reasoning": ["Wrapped in a list."],'
                ' "is_the_agent_response_valid": ["valid"]}'
            ),
            "Wrapped in a list.",
        ),
        (
            (
                '{"reasoning": ["First point.", "Second point."],'
                ' "is_the_agent_response_valid": "invalid"}'
            ),
            "First point. Second point.",
        ),
        (
            (
                '{"reasoning": ["", "Second point.",],'
                ' "is_the_agent_response_valid": "invalid"}'
            ),
            "Second point.",
        ),
        (
            r'{"reasoning": "It says \"Lyon\".\nNot Paris.",'
            ' "is_the_agent_response_valid": "invalid"}',
            'It says "Lyon".\nNot Paris.',
        ),
        (
            (
                '{"reasoning": "Spans\ntwo lines.",'
                ' "is_the_agent_response_valid": "invalid"}'
            ),
            "Spans\ntwo lines.",
        ),
    ],
    ids=[
        "fenced_json",
        "list_value",
        "multi_item_list",
        "list_leading_empty_trailing_comma",
        "escaped_characters",
        "raw_newline",
    ],
)
def test_parse_reasoning(response_text, expected_reasoning):
  """The judge's reasoning is extracted from the shapes its critique takes."""
  assert _parse_reasoning(response_text) == expected_reasoning


@pytest.mark.parametrize(
    "response_text",
    [
        '{"is_the_agent_response_valid": "valid"}',
        '{"reasoning": "", "is_the_agent_response_valid": "valid"}',
        '{"reasoning": [], "is_the_agent_response_valid": "valid"}',
        '{"reasoning": ["", "   "], "is_the_agent_response_valid": "valid"}',
        "invalid json",
    ],
    ids=["missing", "empty", "empty_list", "blank_list_items", "not_json"],
)
def test_parse_reasoning_not_found(response_text):
  """A critique without usable reasoning yields None."""
  assert _parse_reasoning(response_text) is None


def create_test_template() -> str:
  return """
This is a test template.

{{
  "User prompt": {prompt},
  "Agent response": {response},
  "Reference response": {golden_response},
}}

The answer should be a json alone which follows the json structure below:
{{
  "is_the_agent_response_valid": [valid or invalid],
  "reasoning":
}}
"""


def _create_test_evaluator_gemini(
    threshold: float,
    *,
    include_intermediate_responses_in_final: bool = False,
) -> FinalResponseMatchV2Evaluator:
  evaluator = FinalResponseMatchV2Evaluator(
      EvalMetric(
          metric_name="final_response_match_v2",
          threshold=threshold,
          criterion=BaseCriterion(
              threshold=0.5,
              include_intermediate_responses_in_final=(
                  include_intermediate_responses_in_final
              ),
          ),
      ),
  )
  evaluator._auto_rater_prompt_template = create_test_template()
  return evaluator


def _create_test_invocations(
    candidate: str, reference: str
) -> tuple[Invocation, Invocation]:
  """Returns tuple of (actual_invocation, expected_invocation)."""
  actual_invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="This is a test query.")],
          role="user",
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text=candidate)],
          role="model",
      ),
  )
  expected_invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="This is a test query.")],
          role="user",
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text=reference)],
          role="model",
      ),
  )
  return actual_invocation, expected_invocation


def _add_intermediate_text(invocation: Invocation, text: str) -> Invocation:
  invocation.intermediate_data = InvocationEvents(
      invocation_events=[
          InvocationEvent(
              author="agent",
              content=genai_types.Content(
                  parts=[genai_types.Part(text=text)],
                  role="model",
              ),
          ),
      ]
  )
  return invocation


def test_format_auto_rater_prompt():
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )
  prompt = evaluator.format_auto_rater_prompt(
      actual_invocation, expected_invocation
  )
  assert prompt == """
This is a test template.

{
  "User prompt": This is a test query.,
  "Agent response": candidate text,
  "Reference response": reference text,
}

The answer should be a json alone which follows the json structure below:
{
  "is_the_agent_response_valid": [valid or invalid],
  "reasoning":
}
"""


def test_format_auto_rater_prompt_uses_empty_text_for_missing_final_response():
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )
  actual_invocation.final_response = None
  expected_invocation.final_response = None

  prompt = evaluator.format_auto_rater_prompt(
      actual_invocation, expected_invocation
  )

  assert "None" not in prompt
  assert '"Agent response": ,' in prompt
  assert '"Reference response": ,' in prompt


def test_format_auto_rater_prompt_ignores_intermediate_by_default():
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate final", "reference final"
  )
  _add_intermediate_text(actual_invocation, "candidate intro")
  _add_intermediate_text(expected_invocation, "reference intro")

  prompt = evaluator.format_auto_rater_prompt(
      actual_invocation, expected_invocation
  )

  assert "candidate final" in prompt
  assert "reference final" in prompt
  assert "candidate intro" not in prompt
  assert "reference intro" not in prompt


def test_format_auto_rater_prompt_includes_intermediate_when_enabled():
  evaluator = _create_test_evaluator_gemini(
      threshold=0.8, include_intermediate_responses_in_final=True
  )
  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate final", "reference final"
  )
  _add_intermediate_text(actual_invocation, "candidate intro")
  _add_intermediate_text(expected_invocation, "reference intro")

  prompt = evaluator.format_auto_rater_prompt(
      actual_invocation, expected_invocation
  )

  assert "candidate intro\ncandidate final" in prompt
  assert "reference intro\nreference final" in prompt


def test_format_auto_rater_prompt_excludes_thought_parts():
  """Thought parts of either response are not shown to the judge."""
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )
  actual_invocation.final_response.parts.insert(
      0, genai_types.Part(text="candidate thought", thought=True)
  )
  expected_invocation.final_response.parts.insert(
      0, genai_types.Part(text="reference thought", thought=True)
  )

  prompt = evaluator.format_auto_rater_prompt(
      actual_invocation, expected_invocation
  )

  assert '"Agent response": candidate text,' in prompt
  assert '"Reference response": reference text,' in prompt


def test_convert_auto_rater_response_to_score_valid():
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  auto_rater_response = """```json
{
  "is_the_agent_response_valid": "valid",
  "reasoning": "The response is valid."
}
```"""
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text=auto_rater_response)],
          role="model",
      )
  )
  auto_rater_score = evaluator.convert_auto_rater_response_to_score(
      llm_response
  )
  assert auto_rater_score == AutoRaterScore(
      score=1.0,
      rationale="The response is valid.",
  )


def test_convert_auto_rater_response_to_score_ignores_judge_thoughts():
  """A verdict drafted in the judge's thoughts does not override its answer."""
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[
              genai_types.Part(
                  text='Draft: {"is_the_agent_response_valid": "invalid",',
                  thought=True,
              ),
              genai_types.Part(
                  text=(
                      '{"is_the_agent_response_valid": "valid", "reasoning":'
                      ' "It matches."}'
                  )
              ),
          ],
          role="model",
      )
  )

  auto_rater_score = evaluator.convert_auto_rater_response_to_score(
      llm_response
  )

  assert auto_rater_score == AutoRaterScore(
      score=1.0,
      rationale="It matches.",
  )


def test_convert_auto_rater_response_to_score_invalid():
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  auto_rater_response = """```json
{
  "is_the_agent_response_valid": "invalid",
  "reasoning": "The response is invalid."
}
```"""
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text=auto_rater_response)],
          role="model",
      )
  )
  auto_rater_score = evaluator.convert_auto_rater_response_to_score(
      llm_response
  )
  assert auto_rater_score == AutoRaterScore(
      score=0.0,
      rationale="The response is invalid.",
  )


def test_convert_auto_rater_response_to_score_invalid_json():
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text="invalid json")],
          role="model",
      )
  )
  auto_rater_score = evaluator.convert_auto_rater_response_to_score(
      llm_response
  )
  assert auto_rater_score == AutoRaterScore()


def test_convert_auto_rater_response_to_score_missing_key():
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[genai_types.Part(text="{}")],
          role="model",
      )
  )
  auto_rater_score = evaluator.convert_auto_rater_response_to_score(
      llm_response
  )
  assert auto_rater_score == AutoRaterScore()


@pytest.mark.parametrize(
    "label, expected_score",
    [
        ("unknown", None),
        ("true", 0.0),
        ("invalid", 0.0),
        ("false", 1.0),
        ("valid", 1.0),
        ("almost", 0.0),
        ("partially_valid", 0.0),
        ("partially", 0.0),
    ],
)
def test_alternate_invalidity_label_maps_to_score(label, expected_score):
  """Alternate judge labels map to inverted scores; unknowns are unscored."""
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  response = LlmResponse(
      content=genai_types.Content(
          role="model",
          parts=[
              genai_types.Part(
                  text=f'{{"is_the_agent_response_invalid": "{label}"}}'
              )
          ],
      )
  )

  result = evaluator.convert_auto_rater_response_to_score(response)

  assert result.score == expected_score


@pytest.mark.parametrize(
    "judge_responses",
    [
        [
            '{"is_the_agent_response_valid": "valid"}',
            '{"is_the_agent_response_valid": "Invalid"}',
            '{"is_the_agent_response_valid": "INVALID"}',
        ],
        [
            '{"is_the_agent_response_valid": "invalid"}',
            '{"is_the_agent_response_valid": "va,lid"}',
            '{"is_the_agent_response_valid": ",true"}',
        ],
        [
            '{"is_the_agent_response_valid": "valid"}',
            (
                '{"is_the_agent_response_valid": "not valid",'
                ' "is_the_agent_response_invalid": true}'
            ),
            (
                '{"is_the_agent_response_invalid": true,'
                ' "is_the_agent_response_valid": "not valid"}'
            ),
        ],
    ],
)
async def test_evaluate_invocations_majority_vote_over_judge_labels(
    judge_responses,
):
  """Capitalized verdicts vote; labels that are not verdicts still do not."""
  evaluator = FinalResponseMatchV2Evaluator(
      EvalMetric(
          metric_name="final_response_match_v2",
          criterion=BaseCriterion(
              threshold=0.5,
              judge_model_options=JudgeModelOptions(num_samples=3),
          ),
      ),
  )
  evaluator._judge_model = testing_utils.MockModel.create(
      responses=judge_responses
  )
  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )

  result = await evaluator.evaluate_invocations(
      [actual_invocation], [expected_invocation]
  )

  assert result.overall_score == 0.0
  assert result.overall_eval_status == EvalStatus.FAILED


def test_convert_auto_rater_response_to_score_keeps_reasoning_without_label():
  """Reasoning is kept, unscored, when the judge's label cannot be parsed."""
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  llm_response = LlmResponse(
      content=genai_types.Content(
          parts=[
              genai_types.Part(
                  text=(
                      '{"reasoning": "The reference is ambiguous.",'
                      ' "is_the_agent_response_valid": "unsure"}'
                  )
              )
          ],
          role="model",
      )
  )

  auto_rater_score = evaluator.convert_auto_rater_response_to_score(
      llm_response
  )

  assert auto_rater_score == AutoRaterScore(
      score=None,
      rationale="The reference is ambiguous.",
  )


def test_aggregate_per_invocation_samples_none_evaluated():
  evaluator = _create_test_evaluator_gemini(threshold=0.5)

  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )

  per_invocation_result_samples = [
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
  ]

  assert (
      evaluator.aggregate_per_invocation_samples(per_invocation_result_samples)
      == per_invocation_result_samples[0]
  )


def test_aggregate_per_invocation_samples_valid():
  evaluator = _create_test_evaluator_gemini(threshold=0.5)

  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )

  per_invocation_result_samples = [
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
  ]

  per_invocation_result = evaluator.aggregate_per_invocation_samples(
      per_invocation_result_samples
  )

  assert per_invocation_result.score == 1.0
  assert per_invocation_result.eval_status == EvalStatus.PASSED


def test_aggregate_per_invocation_samples_invalid():
  evaluator = _create_test_evaluator_gemini(threshold=0.5)

  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )

  per_invocation_result_samples = [
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
  ]

  per_invocation_result = evaluator.aggregate_per_invocation_samples(
      per_invocation_result_samples
  )

  assert per_invocation_result.score == 0.0
  assert per_invocation_result.eval_status == EvalStatus.FAILED


def test_aggregate_invocation_results():
  evaluator = _create_test_evaluator_gemini(threshold=0.5)

  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )

  per_invocation_results = [
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=None,
          eval_status=EvalStatus.PASSED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=100.0,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
  ]

  aggregated_result = evaluator.aggregate_invocation_results(
      per_invocation_results
  )

  # 4 / 7 invocations are evaluated (2 valid). With the 3 unscored ones counted
  # as valid the case would score 5 / 7, above the 0.5 threshold, so the
  # outcome is unknown rather than a PASS on the scored 4.
  assert aggregated_result.overall_score is None
  assert aggregated_result.overall_eval_status == EvalStatus.NOT_EVALUATED


def test_aggregate_invocation_results_none_evaluated():
  evaluator = _create_test_evaluator_gemini(threshold=0.5)

  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )

  per_invocation_results = [
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=1.0,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
  ]

  aggregated_result = evaluator.aggregate_invocation_results(
      per_invocation_results
  )

  assert aggregated_result.overall_score is None
  assert aggregated_result.overall_eval_status == EvalStatus.NOT_EVALUATED
  assert aggregated_result.per_invocation_results == per_invocation_results


def _unscored_and_scored_results(scores: list[float | None]):
  actual_invocation, expected_invocation = _create_test_invocations(
      "candidate text", "reference text"
  )
  return [
      PerInvocationResult(
          actual_invocation=actual_invocation,
          expected_invocation=expected_invocation,
          score=score,
          eval_status=EvalStatus.NOT_EVALUATED
          if score is None
          else EvalStatus.PASSED
          if score == 1.0
          else EvalStatus.FAILED,
      )
      for score in scores
  ]


def test_aggregate_invocation_results_unscored_invocation_does_not_pass():
  """A judge failure on one invocation must not turn the case into a PASS."""
  evaluator = _create_test_evaluator_gemini(threshold=0.8)

  aggregated_result = evaluator.aggregate_invocation_results(
      _unscored_and_scored_results([1.0, None])
  )

  # Before: the unscored invocation dropped out and the case passed at 1.0.
  assert aggregated_result.overall_score is None
  assert aggregated_result.overall_eval_status == EvalStatus.NOT_EVALUATED


class _JudgeFailingOnOneInvocation(BaseLlm):
  """Judge that rates every response valid but errors on one invocation."""

  model: str = "fake-judge"

  async def generate_content_async(self, llm_request, stream=False):
    if "unreachable answer" in llm_request.contents[0].parts[0].text:
      raise RuntimeError("judge backend error")
    yield LlmResponse(
        content=genai_types.Content(
            parts=[
                genai_types.Part(
                    text='{"is_the_agent_response_valid": "valid"}'
                )
            ]
        )
    )


async def test_evaluate_invocations_judge_error_does_not_pass_case():
  """Setup: two invocations; the judge rates one valid and errors on the other.

  Act: evaluate both at threshold 0.8.
  Assert: the case is NOT_EVALUATED, not PASSED at 1.0 on the scored one.
  """
  evaluator = _create_test_evaluator_gemini(threshold=0.8)
  evaluator._judge_model = _JudgeFailingOnOneInvocation()
  actual_a, expected_a = _create_test_invocations("Paris.", "Paris.")
  actual_b, expected_b = _create_test_invocations(
      "Lyon, the unreachable answer.", "Paris."
  )

  result = await evaluator.evaluate_invocations(
      [actual_a, actual_b], [expected_a, expected_b]
  )

  assert [r.eval_status for r in result.per_invocation_results] == [
      EvalStatus.PASSED,
      EvalStatus.NOT_EVALUATED,
  ]
  assert result.overall_score is None
  assert result.overall_eval_status == EvalStatus.NOT_EVALUATED


def test_aggregate_invocation_results_fails_even_at_best_case():
  """The case still fails when it would fail with every unscored one valid."""
  evaluator = _create_test_evaluator_gemini(threshold=0.8)

  aggregated_result = evaluator.aggregate_invocation_results(
      _unscored_and_scored_results([0.0, 0.0, None])
  )

  assert aggregated_result.overall_score == pytest.approx(1 / 3)
  assert aggregated_result.overall_eval_status == EvalStatus.FAILED


def test_aggregate_invocation_results_all_scored_is_unchanged():
  evaluator = _create_test_evaluator_gemini(threshold=0.5)

  aggregated_result = evaluator.aggregate_invocation_results(
      _unscored_and_scored_results([1.0, 0.0, 1.0, 0.0])
  )

  assert aggregated_result.overall_score == 0.5
  assert aggregated_result.overall_eval_status == EvalStatus.PASSED


async def test_evaluate_invocations_returns_reasoning_of_majority_verdict():
  """Each invocation carries the reasoning of a sample that agrees with it.

  Setup: three judge samples for one invocation, one valid and two invalid.
  Act: evaluate the invocation.
  Assert: the invocation fails, and its rationale holds the reasoning of
    the first invalid sample rather than the outvoted valid one.
  """
  evaluator = FinalResponseMatchV2Evaluator(
      EvalMetric(
          metric_name="final_response_match_v2",
          criterion=BaseCriterion(
              threshold=0.5,
              judge_model_options=JudgeModelOptions(num_samples=3),
          ),
      ),
  )
  evaluator._judge_model = testing_utils.MockModel.create(
      responses=[
          (
              '{"reasoning": "Both name a city.",'
              ' "is_the_agent_response_valid": "valid"}'
          ),
          (
              '{"reasoning": "The agent says Lyon; the reference says Paris.",'
              ' "is_the_agent_response_valid": "invalid"}'
          ),
          (
              '{"reasoning": "Lyon is not the capital.",'
              ' "is_the_agent_response_valid": "invalid"}'
          ),
      ]
  )
  actual_invocation, expected_invocation = _create_test_invocations(
      "The capital of France is Lyon.", "The capital of France is Paris."
  )

  result = await evaluator.evaluate_invocations(
      [actual_invocation], [expected_invocation]
  )

  assert result.overall_eval_status == EvalStatus.FAILED
  assert (
      result.per_invocation_results[0].rationale
      == "The agent says Lyon; the reference says Paris."
  )
  assert result.per_invocation_results[0].rubric_scores is None
