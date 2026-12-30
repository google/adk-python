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

import logging
from unittest import mock

from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import PrebuiltMetrics
from google.adk.evaluation.eval_metrics import RubricsBasedCriterion
from google.adk.evaluation.eval_rubrics import Rubric
from google.adk.evaluation.eval_rubrics import RubricContent
from google.adk.evaluation.eval_rubrics import RubricScore
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.evaluator import EvaluationResult
from google.adk.evaluation.evaluator import PerInvocationResult
from google.adk.evaluation.llm_as_judge_utils import get_average_rubric_score
from google.adk.evaluation.rubric_based_evaluator import AutoRaterResponseParser
from google.adk.evaluation.rubric_based_evaluator import DefaultAutoRaterResponseParser
from google.adk.evaluation.rubric_based_evaluator import InvocationResultsSummarizer
from google.adk.evaluation.rubric_based_evaluator import MajorityVotePerInvocationResultsAggregator
from google.adk.evaluation.rubric_based_evaluator import MeanInvocationResultsSummarizer
from google.adk.evaluation.rubric_based_evaluator import PerInvocationResultsAggregator
from google.adk.evaluation.rubric_based_evaluator import RubricBasedEvaluator
from google.adk.evaluation.rubric_based_evaluator import RubricResponse
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
import pytest


class FakeRubricBasedEvaluator(RubricBasedEvaluator):
  """A fake implementation of RubricBasedEvaluator intended for testing."""

  def __init__(
      self,
      eval_metric: EvalMetric,
      rubric_type: str | None = None,
  ):
    super().__init__(
        eval_metric,
        criterion_type=RubricsBasedCriterion,
        rubric_type=rubric_type,
    )

  def format_auto_rater_prompt(
      self, actual: Invocation, expected: Invocation
  ) -> str:
    return "fake response"


def _create_per_invocation_result(
    rubric_scores: list[RubricScore],
) -> PerInvocationResult:
  """Helper to create a PerInvocationResult."""
  return PerInvocationResult(
      actual_invocation=Invocation(
          user_content=genai_types.Content(
              parts=[genai_types.Part(text="part_1")]
          )
      ),
      expected_invocation=Invocation(
          user_content=genai_types.Content(
              parts=[genai_types.Part(text="part_2")]
          )
      ),
      score=get_average_rubric_score(rubric_scores),
      rubric_scores=rubric_scores,
      eval_status=EvalStatus.NOT_EVALUATED,
  )


class TestDefaultAutoRaterResponseParser:
  """Test cases for DefaultAutoRaterResponseParser."""

  def test_parse_auto_rater_response_with_empty_string(self):
    """Tests _parse_auto_rater_response with an empty string."""
    assert DefaultAutoRaterResponseParser().parse("") == []

  def test_parse_auto_rater_response_with_malformed_string(self):
    """Tests _parse_auto_rater_response with a malformed string."""
    response = "This is just some random text without the expected format."
    assert DefaultAutoRaterResponseParser().parse(response) == []

  def test_parse_auto_rater_response_with_single_yes_verdict(self):
    """Tests _parse_auto_rater_response with a single 'yes' verdict."""
    response = """
      Property: Is the response good?
      Rationale: It was good.
      Verdict: yes
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 1
    assert parsed[0].property_text == "Is the response good?"
    assert parsed[0].rationale == "It was good."
    assert parsed[0].score == 1.0

  def test_parse_auto_rater_response_with_single_no_verdict(self):
    """Tests _parse_auto_rater_response with a single 'no' verdict."""
    response = """
      Property: Is the response bad?
      Rationale: It was bad.
      Verdict: no
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 1
    assert parsed[0].property_text == "Is the response bad?"
    assert parsed[0].rationale == "It was bad."
    assert parsed[0].score == 0.0

  def test_parse_auto_rater_response_with_invalid_verdict(self):
    """Tests _parse_auto_rater_response with an invalid verdict."""
    response = """
      Property: Is it unclear?
      Rationale: I cannot tell.
      Verdict: maybe
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 1
    assert parsed[0].property_text == "Is it unclear?"
    assert parsed[0].rationale == "I cannot tell."
    assert parsed[0].score is None

  def test_parse_auto_rater_response_with_multiple_verdicts(self):
    """Tests _parse_auto_rater_response with multiple verdicts."""
    response = """
      Property: Is the response good?
      Rationale: It was good.
      Verdict: yes

      Property: Is the response bad?
      Rationale: It was not bad.
      Verdict: no
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 2
    assert parsed[0].property_text == "Is the response good?"
    assert parsed[0].rationale == "It was good."
    assert parsed[0].score == 1.0
    assert parsed[1].property_text == "Is the response bad?"
    assert parsed[1].rationale == "It was not bad."
    assert parsed[1].score == 0.0

  def test_parse_auto_rater_response_with_incomplete_entry(self):
    """Tests _parse_auto_rater_response with an incomplete entry."""
    response = """
      Property: Is the response good?
      Rationale: It was good.
      Verdict: yes

      Property: Is the response bad?
      Rationale: It was not bad.
      """  # Missing Verdict
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert parsed == []

  def test_parse_auto_rater_response_with_id(self):
    """Tests the parser captures a rubric id echoed by the auto-rater."""
    response = """
      ID: 1
      Property: Is the response good?
      Rationale: It was good.
      Verdict: yes
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 1
    assert parsed[0].rubric_id == "1"
    assert parsed[0].property_text == "Is the response good?"
    assert parsed[0].score == 1.0

  def test_parse_auto_rater_response_without_id_leaves_id_none(self):
    """Tests that a response with no ID line leaves rubric_id as None."""
    response = """
      Property: Is the response good?
      Rationale: It was good.
      Verdict: yes
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 1
    assert parsed[0].rubric_id is None
    assert parsed[0].property_text == "Is the response good?"

  def test_parse_auto_rater_response_with_first_id_present_second_absent(self):
    """An id stays with its own property when a later property omits its id."""
    response = """
      ID: 1
      Property: Is the response good?
      Rationale: It was good.
      Verdict: yes

      Property: Is the response bad?
      Rationale: It was not bad.
      Verdict: no
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 2
    assert parsed[0].rubric_id == "1"
    assert parsed[0].property_text == "Is the response good?"
    assert parsed[1].rubric_id is None
    assert parsed[1].property_text == "Is the response bad?"

  def test_parse_auto_rater_response_with_first_id_omitted_second_present(self):
    """A later id is not shifted onto an earlier property that omitted its id."""
    response = """
      Property: Is the response good?
      Rationale: It was good.
      Verdict: yes

      ID: 2
      Property: Is the response bad?
      Rationale: It was not bad.
      Verdict: no
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 2
    assert parsed[0].rubric_id is None
    assert parsed[0].property_text == "Is the response good?"
    assert parsed[1].rubric_id == "2"
    assert parsed[1].property_text == "Is the response bad?"

  def test_parse_auto_rater_response_ignores_mid_line_id_substring(self):
    """A mid-line 'ID: ' (e.g. inside 'UUID: ') is not captured as an id."""
    response = """
      Property: Is the response good?
      Rationale: The session UUID: abc-123 was fine.
      Verdict: yes
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 1
    assert parsed[0].rubric_id is None
    assert parsed[0].property_text == "Is the response good?"

  @pytest.mark.parametrize(
      ("verdict", "expected_score"),
      [
          ("yes", 1.0),
          ("no", 0.0),
          ("Yes", 1.0),
          ("NO", 0.0),
          ("**no**", 0.0),
          ("**Yes**", 1.0),
          ("`yes`", 1.0),
          ("_no_", 0.0),
          ('"yes"', 1.0),
          ("'no'", 0.0),
          ("yes.", 1.0),
          ("[yes]", 1.0),
          ("[[no]]", 0.0),
          ("(yes)", 1.0),
          ("\u201cyes\u201d", 1.0),
          ("\u2018no\u2019", 0.0),
          ("- no", 0.0),
          ("\u2013 yes", 1.0),
          ("\u2022 yes", 1.0),
          ("# No", 0.0),
          ("> yes", 1.0),
          ("no - the agent did not say yes", 0.0),
          ("yes, but it did not say no", 1.0),
          ("[yes|no]", None),
          ("[[yes|no]]", None),
          ("yes|no", None),
          ("yes/no", None),
          ("[yes/no]", None),
          ("not applicable", None),
          ("unknown", None),
          ("none", None),
          ("nobody", None),
          ("yesterday", None),
          ("maybe yes", None),
      ],
  )
  def test_parse_auto_rater_response_verdict_uses_first_token(
      self, verdict, expected_score
  ):
    """The verdict is decided by its first token, not by a substring match."""
    response = f"""
      Property: Is the response good?
      Rationale: Some rationale.
      Verdict: {verdict}
      """
    parsed = DefaultAutoRaterResponseParser().parse(response)
    assert len(parsed) == 1
    assert parsed[0].score == expected_score


class TestMajorityVotePerInvocationResultsAggregator:

  def test_aggregate_per_invocation_samples_with_no_rubric_scores(
      self,
  ):
    """Tests aggregation when samples have no rubric scores."""
    samples = [
        _create_per_invocation_result([]),
        _create_per_invocation_result([]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score is None
    assert result.rubric_scores == []

  def test_aggregate_per_invocation_samples_with_majority_positive(
      self,
  ):
    """Tests aggregation with a majority of positive scores."""
    samples = [
        _create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=0.0)]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score == 1.0
    assert len(result.rubric_scores) == 1
    assert result.rubric_scores[0].rubric_id == "1"
    assert result.rubric_scores[0].score == 1.0

  def test_aggregate_per_invocation_samples_with_majority_negative(
      self,
  ):
    """Tests aggregation with a majority of negative scores."""
    samples = [
        _create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=0.0)]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=0.0)]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score == 0.0
    assert len(result.rubric_scores) == 1
    assert result.rubric_scores[0].rubric_id == "1"
    assert result.rubric_scores[0].score == 0.0

  def test_aggregate_per_invocation_samples_with_tie_verdicts(
      self,
  ):
    """Tests aggregation with a tie, where negative should win."""
    samples = [
        _create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=0.0)]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score == 0.0
    assert len(result.rubric_scores) == 1
    assert result.rubric_scores[0].rubric_id == "1"
    assert result.rubric_scores[0].score == 0.0

  def test_aggregate_per_invocation_samples_with_all_none_scores(
      self,
  ):
    """Tests aggregation when all samples have a score of None."""
    samples = [
        _create_per_invocation_result(
            [RubricScore(rubric_id="1", score=None, rationale="r1")]
        ),
        _create_per_invocation_result(
            [RubricScore(rubric_id="1", score=None, rationale="r2")]
        ),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score is None
    assert len(result.rubric_scores) == 1
    assert result.rubric_scores[0].rubric_id == "1"
    assert result.rubric_scores[0].score is None
    assert result.rubric_scores[0].rationale == "r1"

  def test_aggregate_per_invocation_samples_with_multiple_rubrics(
      self,
  ):
    """Tests aggregation with multiple rubrics."""
    samples = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=0.0),
            RubricScore(rubric_id="2", score=1.0),
        ]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score == 0.5
    assert len(result.rubric_scores) == 2
    rubric1_score = next(
        (s for s in result.rubric_scores if s.rubric_id == "1"), None
    )
    rubric2_score = next(
        (s for s in result.rubric_scores if s.rubric_id == "2"), None
    )
    assert rubric1_score is not None
    assert rubric1_score.score == 1.0
    assert rubric2_score is not None
    assert rubric2_score.score == 0.0


class TestMeanInvocationResultsSummarizer:
  """Test cases for MeanInvocationResultsSummarizer."""

  def test_summarize_with_empty_list(
      self,
  ):
    """Tests aggregate_invocation_results with an empty list."""
    result = MeanInvocationResultsSummarizer().summarize([], threshold=0.5)
    assert result.overall_score is None
    assert result.overall_rubric_scores == []
    assert result.per_invocation_results == []

  def test_summarize_with_no_rubric_scores(
      self,
  ):
    """Tests aggregate_invocation_results with samples that have no rubric scores."""
    invocations = [
        _create_per_invocation_result([]),
        _create_per_invocation_result([]),
    ]
    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )
    assert result.overall_score is None
    assert result.overall_rubric_scores == []
    assert result.per_invocation_results == invocations

  def test_summarize_with_single_invocation(
      self,
  ):
    """Tests aggregate_invocation_results with a single invocation result."""
    invocations = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ])
    ]
    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )
    assert result.overall_score == 0.5
    assert len(result.overall_rubric_scores) == 2
    rubric1_score = next(
        s for s in result.overall_rubric_scores if s.rubric_id == "1"
    )
    rubric2_score = next(
        s for s in result.overall_rubric_scores if s.rubric_id == "2"
    )
    assert rubric1_score.score == 1.0
    assert rubric2_score.score == 0.0

  def test_summarize_with_multiple_invocations_single_rubric(
      self,
  ):
    """Tests aggregate_invocation_results with multiple invocations for a single rubric."""
    invocations = [
        _create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=0.0)]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)]),
    ]
    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )
    assert result.overall_score == pytest.approx(2 / 3)
    assert len(result.overall_rubric_scores) == 1
    assert result.overall_rubric_scores[0].rubric_id == "1"
    assert result.overall_rubric_scores[0].score == pytest.approx(2 / 3)

  def test_summarize_with_multiple_invocations_and_rubrics(
      self,
  ):
    """Tests aggregate_invocation_results with multiple invocations and rubrics."""
    invocations = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=0.0),
            RubricScore(rubric_id="2", score=1.0),
        ]),
    ]
    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )
    assert result.overall_score == 0.5
    assert len(result.overall_rubric_scores) == 2
    rubric1_score = next(
        s for s in result.overall_rubric_scores if s.rubric_id == "1"
    )
    rubric2_score = next(
        s for s in result.overall_rubric_scores if s.rubric_id == "2"
    )
    assert rubric1_score.score == 0.5
    assert rubric2_score.score == 0.5

  def test_summarize_with_none_scores(
      self,
  ):
    """Tests aggregate_invocation_results with some None scores."""
    invocations = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=None),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=0.0),
            RubricScore(rubric_id="2", score=1.0),
        ]),
    ]
    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )
    assert result.overall_score == pytest.approx(2 / 3)
    assert len(result.overall_rubric_scores) == 2
    rubric1_score = next(
        s for s in result.overall_rubric_scores if s.rubric_id == "1"
    )
    rubric2_score = next(
        s for s in result.overall_rubric_scores if s.rubric_id == "2"
    )
    assert rubric1_score.score == 0.5
    assert rubric2_score.score == 1.0


class TestRubricBasedEvaluator:
  """Tests for RubricBasedEvaluator."""

  @pytest.fixture
  def evaluator(self) -> FakeRubricBasedEvaluator:
    """Returns a RubricBasedFinalResponseQualityV1Evaluator."""
    rubrics = [
        Rubric(
            rubric_id="1",
            rubric_content=RubricContent(text_property="Is the response good?"),
        ),
        Rubric(
            rubric_id="2",
            rubric_content=RubricContent(text_property="Is the response bad?"),
        ),
    ]
    judge_model_options = JudgeModelOptions(
        judge_model_config=None,
        num_samples=3,
    )
    criterion = RubricsBasedCriterion(
        threshold=0.5, rubrics=rubrics, judge_model_options=judge_model_options
    )
    metric = EvalMetric(
        metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
        threshold=0.5,
        criterion=criterion,
    )
    return FakeRubricBasedEvaluator(metric)

  def test_convert_auto_rater_response_to_score_with_empty_response(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """Tests convert_auto_rater_response_to_score with an empty response."""
    evaluator.create_effective_rubrics_list(None)
    response = LlmResponse(
        content=genai_types.Content(parts=[genai_types.Part(text="")])
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert auto_rater_score.score is None
    assert auto_rater_score.rubric_scores == []

  def test_convert_auto_rater_response_to_score_with_malformed_response(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """Tests convert_auto_rater_response_to_score with a malformed response."""
    evaluator.create_effective_rubrics_list(None)
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text="This is not a valid format.")]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert auto_rater_score.score is None
    assert auto_rater_score.rubric_scores == []

  def test_convert_auto_rater_response_to_score_with_none_content(
      self,
      evaluator: RubricBasedEvaluator,
      caplog: pytest.LogCaptureFixture,
  ):
    """An empty auto-rater response is scored as empty, not crashed on."""
    evaluator.create_effective_rubrics_list(None)
    response = LlmResponse(content=None)
    with caplog.at_level(logging.WARNING):
      auto_rater_score = evaluator.convert_auto_rater_response_to_score(
          response
      )
    assert auto_rater_score.score is None
    assert auto_rater_score.rubric_scores == []
    assert "empty response" in caplog.text

  def test_convert_auto_rater_response_to_score_warns_on_unparseable(
      self,
      evaluator: RubricBasedEvaluator,
      caplog: pytest.LogCaptureFixture,
  ):
    """Auto-rater output that misses the expected format logs a diagnostic."""
    evaluator.create_effective_rubrics_list(None)
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text="**Verdict**: Yes")]
        )
    )
    with caplog.at_level(logging.WARNING):
      auto_rater_score = evaluator.convert_auto_rater_response_to_score(
          response
      )
    assert auto_rater_score.rubric_scores == []
    assert "did not match the expected" in caplog.text

  def test_convert_auto_rater_response_to_score_with_mixed_verdicts(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """Tests convert_auto_rater_response_to_score with mixed verdicts."""
    evaluator.create_effective_rubrics_list(None)
    response_text = """
    Property: Is the response good?
    Rationale: It was good.
    Verdict: yes
    Property: Is the response bad?
    Rationale: It was bad.
    Verdict: no
    """
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert auto_rater_score.score == 0.5
    assert len(auto_rater_score.rubric_scores) == 2
    assert auto_rater_score.rubric_scores[0].score == 1.0
    assert auto_rater_score.rubric_scores[1].score == 0.0

  def test_convert_auto_rater_response_to_score_with_invalid_verdict(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """Tests convert_auto_rater_response_to_score with an invalid verdict."""
    evaluator.create_effective_rubrics_list(None)
    response_text = """
    Property: Is the response good?
    Rationale: It was good.
    Verdict: yes
    Property: Is the response bad?
    Rationale: I cannot tell.
    Verdict: invalid
    """
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    # Averaging over the one valid verdict would report 1.0.
    assert auto_rater_score.score is None
    assert auto_rater_score.rubric_scores == []

  def test_convert_auto_rater_response_to_score_with_unknown_property(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """Tests convert_auto_rater_response_to_score with an unknown property."""
    evaluator.create_effective_rubrics_list(None)
    response_text = """
    Property: Is the response amazing?
    Rationale: It was amazing.
    Verdict: yes
    """
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert auto_rater_score.score is None
    assert auto_rater_score.rubric_scores == []

  @pytest.mark.parametrize(
      "property_text",
      [
          "\u2022 Is the response good?",
          "- Is the response good?",
          "* **Is the response good?**",
          "**Is the response good?**",
          "### Is the response good?",
          "```Is the response good?```",
          "> Is the response good?",
          "\u201cIs the response good?\u201d",
          "\u2014 Is the response good?",
          "Is  the   response  good?",
      ],
  )
  def test_convert_auto_rater_response_to_score_with_decorated_property(
      self,
      evaluator: RubricBasedEvaluator,
      property_text: str,
  ):
    """Markdown and typographic decoration still resolves to its rubric."""
    evaluator.create_effective_rubrics_list(None)
    response = LlmResponse(
        content=genai_types.Content(
            parts=[
                genai_types.Part(
                    text=(
                        f"Property: {property_text}\n"
                        "Rationale: It was good.\n"
                        "Verdict: yes\n"
                        "Property: Is the response bad?\n"
                        "Rationale: It was not.\n"
                        "Verdict: no\n"
                    )
                )
            ]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert [s.rubric_id for s in auto_rater_score.rubric_scores] == ["1", "2"]
    assert auto_rater_score.score == 0.5

  def test_convert_auto_rater_response_to_score_keeps_non_ascii_rubric(self):
    """Normalization must not drop accented characters from rubric text."""
    criterion = RubricsBasedCriterion(
        threshold=0.5,
        rubrics=[
            Rubric(
                rubric_id="1",
                rubric_content=RubricContent(
                    text_property="La réponse utilise l'outil"
                ),
            )
        ],
        judge_model_options=JudgeModelOptions(
            judge_model_config=None, num_samples=1
        ),
    )
    evaluator = FakeRubricBasedEvaluator(
        EvalMetric(
            metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
            threshold=0.5,
            criterion=criterion,
        )
    )
    evaluator.create_effective_rubrics_list(None)
    response = LlmResponse(
        content=genai_types.Content(
            parts=[
                genai_types.Part(
                    text=(
                        "Property: **La réponse utilise l\u2019outil**\n"
                        "Rationale: Oui.\n"
                        "Verdict: yes\n"
                    )
                )
            ]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert [s.rubric_id for s in auto_rater_score.rubric_scores] == ["1"]

  def test_create_effective_rubrics_list_with_invocation_rubrics(
      self, evaluator: RubricBasedEvaluator
  ):
    invocation_rubrics = [
        Rubric(
            rubric_id="3",
            rubric_content=RubricContent(text_property="Invocation rubric"),
        )
    ]
    evaluator.create_effective_rubrics_list(invocation_rubrics)
    effective_rubrics = evaluator.get_effective_rubrics_list()
    assert len(effective_rubrics) == 3
    assert {r.rubric_id for r in effective_rubrics} == {"1", "2", "3"}

  def test_create_effective_rubrics_list_with_duplicate_invocation_rubric_id(
      self, evaluator: RubricBasedEvaluator
  ):
    invocation_rubrics = [
        Rubric(
            rubric_id="1",
            rubric_content=RubricContent(text_property="Invocation rubric"),
        )
    ]
    with pytest.raises(
        ValueError, match="Rubric with rubric_id '1' already exists."
    ):
      evaluator.create_effective_rubrics_list(invocation_rubrics)

  def test_create_effective_rubrics_list_with_no_invocation_rubrics(
      self, evaluator: RubricBasedEvaluator
  ):
    evaluator.create_effective_rubrics_list(None)
    effective_rubrics = evaluator.get_effective_rubrics_list()
    assert len(effective_rubrics) == 2
    assert {r.rubric_id for r in effective_rubrics} == {"1", "2"}

  def test_create_effective_rubrics_list_with_no_rubrics_raises_error(self):
    judge_model_options = JudgeModelOptions(
        judge_model_config=None,
        num_samples=3,
    )
    criterion = RubricsBasedCriterion(
        threshold=0.5, judge_model_options=judge_model_options
    )
    metric = EvalMetric(
        metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
        threshold=0.5,
        criterion=criterion,
    )
    evaluator = FakeRubricBasedEvaluator(metric)

    with pytest.raises(ValueError, match="Rubrics are required."):
      evaluator.create_effective_rubrics_list(None)

  def test_get_effective_rubrics_list_before_creation_raises_error(
      self, evaluator: RubricBasedEvaluator
  ):
    with pytest.raises(
        ValueError, match="Effective rubrics list not initialized."
    ):
      evaluator.get_effective_rubrics_list()

  def test_create_effective_rubrics_list_multiple_calls(
      self, evaluator: RubricBasedEvaluator
  ):
    invocation_rubrics1 = [
        Rubric(
            rubric_id="3",
            rubric_content=RubricContent(text_property="Invocation rubric 1"),
        )
    ]
    evaluator.create_effective_rubrics_list(invocation_rubrics1)
    effective_rubrics1 = evaluator.get_effective_rubrics_list()
    assert len(effective_rubrics1) == 3
    assert {r.rubric_id for r in effective_rubrics1} == {"1", "2", "3"}

    invocation_rubrics2 = [
        Rubric(
            rubric_id="4",
            rubric_content=RubricContent(text_property="Invocation rubric 2"),
        )
    ]
    evaluator.create_effective_rubrics_list(invocation_rubrics2)
    effective_rubrics2 = evaluator.get_effective_rubrics_list()
    assert len(effective_rubrics2) == 3
    assert {r.rubric_id for r in effective_rubrics2} == {"1", "2", "4"}

  def test_create_effective_rubrics_filters_by_rubric_type(
      self, evaluator: RubricBasedEvaluator
  ):
    evaluator_with_type = FakeRubricBasedEvaluator(
        evaluator._eval_metric, rubric_type="TEST_TYPE"
    )
    invocation_rubrics = [
        Rubric(
            rubric_id="test_type_rubric",
            rubric_content=RubricContent(text_property="Invocation rubric 1"),
            type="TEST_TYPE",
        ),
        Rubric(
            rubric_id="other_type_rubric",
            rubric_content=RubricContent(text_property="Invocation rubric 2"),
            type="OTHER_TYPE",
        ),
    ]
    evaluator_with_type.create_effective_rubrics_list(invocation_rubrics)
    effective_rubrics = evaluator_with_type.get_effective_rubrics_list()
    assert len(effective_rubrics) == 3
    assert {r.rubric_id for r in effective_rubrics} == {
        "1",
        "2",
        "test_type_rubric",
    }

  def test_create_effective_rubrics_filters_to_empty_raises_error(self):
    judge_model_options = JudgeModelOptions(
        judge_model_config=None,
        num_samples=3,
    )
    criterion = RubricsBasedCriterion(
        threshold=0.5, judge_model_options=judge_model_options
    )
    metric = EvalMetric(
        metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
        threshold=0.5,
        criterion=criterion,
    )
    evaluator = FakeRubricBasedEvaluator(metric, rubric_type="EXPECTED_TYPE")
    invocation_rubrics = [
        Rubric(
            rubric_id="wrong_type_rubric",
            rubric_content=RubricContent(text_property="Invocation rubric"),
            type="WRONG_TYPE",
        )
    ]

    with pytest.raises(ValueError, match="Rubrics are required."):
      evaluator.create_effective_rubrics_list(invocation_rubrics)

  def test_convert_matches_by_id_when_text_paraphrased(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """A rubric is matched by echoed id even when its text is paraphrased."""
    evaluator.create_effective_rubrics_list(None)
    response_text = """
    ID: 1
    Property: Is the reply excellent?
    Rationale: It was good.
    Verdict: yes

    ID: 2
    Property: Is the reply awful?
    Rationale: It was not.
    Verdict: no
    """
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert [(s.rubric_id, s.score) for s in auto_rater_score.rubric_scores] == [
        ("1", 1.0),
        ("2", 0.0),
    ]

  def test_convert_does_not_misattribute_when_first_id_omitted(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """An omitted leading id must not shift a later id onto an earlier property."""
    evaluator.create_effective_rubrics_list(None)
    response_text = """
    Property: Is the reply excellent?
    Rationale: It was good.
    Verdict: yes

    ID: 2
    Property: Is the reply awful?
    Rationale: It was not bad.
    Verdict: no

    ID: 1
    Property: Is the response good?
    Rationale: It was good.
    Verdict: yes
    """
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    # The first (paraphrased, id-less) property matches no rubric; the second is
    # matched to rubric "2" by its id and keeps its own "no" verdict.
    assert [(s.rubric_id, s.score) for s in auto_rater_score.rubric_scores] == [
        ("2", 0.0),
        ("1", 1.0),
    ]

  def test_convert_falls_back_to_text_when_id_absent(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """Without an id, matching falls back to normalized property text."""
    evaluator.create_effective_rubrics_list(None)
    response_text = """
    Property: Is the response good?
    Rationale: It was good.
    Verdict: yes
    Property: Is the response bad?
    Rationale: It was not.
    Verdict: no
    """
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert [s.rubric_id for s in auto_rater_score.rubric_scores] == ["1", "2"]

  @pytest.mark.parametrize(
      "invocation_rubrics, response_text, missing_rubric_id",
      [
          pytest.param(
              None,
              """
              Property: Is the response good?
              Rationale: It was good.
              Verdict: yes
              """,
              "2",
              id="criterion_rubric",
          ),
          pytest.param(
              [
                  Rubric(
                      rubric_id="3",
                      rubric_content=RubricContent(
                          text_property="Is the response short?"
                      ),
                  )
              ],
              """
              Property: Is the response good?
              Rationale: It was good.
              Verdict: yes
              Property: Is the response bad?
              Rationale: It was not.
              Verdict: no
              """,
              "3",
              id="invocation_rubric",
          ),
      ],
  )
  def test_convert_does_not_score_a_response_missing_a_rubric(
      self,
      evaluator: RubricBasedEvaluator,
      caplog: pytest.LogCaptureFixture,
      invocation_rubrics: list[Rubric] | None,
      response_text: str,
      missing_rubric_id: str,
  ):
    """A rubric without a verdict must not drop out of the average."""
    evaluator.create_effective_rubrics_list(invocation_rubrics)
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    with caplog.at_level(logging.WARNING):
      auto_rater_score = evaluator.convert_auto_rater_response_to_score(
          response
      )
    # Averaging over the answered rubrics alone would report a score.
    assert auto_rater_score.score is None
    assert auto_rater_score.rubric_scores == []
    assert f"no verdict for rubric(s) ['{missing_rubric_id}']" in caplog.text

  def test_convert_does_not_score_a_verdict_matching_no_rubric(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """A verdict whose id and text match no rubric leaves that rubric unscored.

    Rubric 1 is still matched by its exact text, but rubric 2's verdict has an
    unknown id and a reworded property, so rubric 2 has no verdict.
    """
    evaluator.create_effective_rubrics_list(None)
    response_text = """
    ID: one
    Property: Is the response good?
    Rationale: It was good.
    Verdict: yes

    ID: two
    Property: Was the response bad?
    Rationale: It was.
    Verdict: no
    """
    response = LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text=response_text)]
        )
    )
    auto_rater_score = evaluator.convert_auto_rater_response_to_score(response)
    assert auto_rater_score.score is None
    assert auto_rater_score.rubric_scores == []

  def test_aggregate_lets_scored_sample_decide_over_unscored_one(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """An unscored sample does not vote, so the scored sample decides."""
    evaluator.create_effective_rubrics_list(None)
    unscored_text = """
    Property: Is the response good?
    Rationale: It was not.
    Verdict: no
    """
    scored_text = """
    Property: Is the response good?
    Rationale: It was good.
    Verdict: yes
    Property: Is the response bad?
    Rationale: It was.
    Verdict: yes
    """
    samples = []
    for text in (unscored_text, scored_text):
      auto_rater_score = evaluator.convert_auto_rater_response_to_score(
          LlmResponse(
              content=genai_types.Content(parts=[genai_types.Part(text=text)])
          )
      )
      samples.append(
          _create_per_invocation_result(auto_rater_score.rubric_scores)
      )
    assert samples[0].rubric_scores == []

    result = evaluator.aggregate_per_invocation_samples(samples)

    assert [(s.rubric_id, s.score) for s in result.rubric_scores] == [
        ("1", 1.0),
        ("2", 1.0),
    ]
    assert result.score == 1.0
    assert result.eval_status == EvalStatus.PASSED

  async def test_evaluate_scores_invocations_with_different_rubrics(
      self,
      evaluator: RubricBasedEvaluator,
  ):
    """An invocation is scored on its own rubrics, not on a later one's."""

    def _format_prompt(actual: Invocation, expected: Invocation | None) -> str:
      evaluator.create_effective_rubrics_list(actual.rubrics)
      return actual.invocation_id

    def _invocation(invocation_id: str, rubric_id: str) -> Invocation:
      return Invocation(
          invocation_id=invocation_id,
          user_content=genai_types.Content(parts=[genai_types.Part(text="hi")]),
          rubrics=[
              Rubric(
                  rubric_id=rubric_id,
                  rubric_content=RubricContent(
                      text_property=f"Rubric {rubric_id}?"
                  ),
              )
          ],
      )

    # Given invocations "a" and "b" that each add one rubric to the criterion's
    # two, and a judge that answers no to the rubric of "a" and yes to the rest.
    async def _generate(llm_request):
      if llm_request.contents[0].parts[0].text == "a":
        rubric_id, verdict = "3", "no"
      else:
        rubric_id, verdict = "4", "yes"
      yield LlmResponse(
          content=genai_types.Content(parts=[genai_types.Part(text=f"""
                      Property: Is the response good?
                      Rationale: Yes.
                      Verdict: yes
                      Property: Is the response bad?
                      Rationale: Yes.
                      Verdict: yes
                      Property: Rubric {rubric_id}?
                      Rationale: {verdict}.
                      Verdict: {verdict}
                      """)])
      )

    evaluator.format_auto_rater_prompt = _format_prompt
    evaluator._judge_model = mock.MagicMock()
    evaluator._judge_model.generate_content_async = _generate

    # When both invocations are evaluated together
    result = await evaluator.evaluate_invocations(
        [_invocation("a", "3"), _invocation("b", "4")]
    )

    # Then "a" keeps the no on its own rubric, and "b" is scored on rubric 4
    assert [
        [(s.rubric_id, s.score) for s in r.rubric_scores]
        for r in result.per_invocation_results
    ] == [
        [("1", 1.0), ("2", 1.0), ("3", 0.0)],
        [("1", 1.0), ("2", 1.0), ("4", 1.0)],
    ]


class TestMajorityVoteAggregatorEvalStatus:
  """Threshold-boundary behavior of the aggregated per-invocation verdict."""

  def _split_verdict_samples(self) -> list[PerInvocationResult]:
    """Returns samples where rubric "1" wins yes 2-1 and rubric "2" wins no 2-1.

    Majority vote therefore settles on 1.0 for rubric "1" and 0.0 for rubric
    "2", making the aggregated score mean(1.0, 0.0) == 0.5.
    """
    return [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=0.0),
            RubricScore(rubric_id="2", score=1.0),
        ]),
    ]

  def test_aggregated_score_equal_to_threshold_passes(self):
    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        self._split_verdict_samples(), threshold=0.5
    )

    assert result.score == 0.5
    # The threshold is inclusive, so a score sitting exactly on it passes.
    assert result.eval_status == EvalStatus.PASSED

  def test_aggregated_score_just_short_of_threshold_fails(self):
    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        self._split_verdict_samples(), threshold=0.5000001
    )

    assert result.score == 0.5
    assert result.eval_status == EvalStatus.FAILED

  def test_every_rubric_voted_down_scores_zero_and_fails(self):
    samples = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=0.0),
            RubricScore(rubric_id="2", score=0.0),
        ])
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score == 0.0
    assert [s.score for s in result.rubric_scores] == [0.0, 0.0]
    assert result.eval_status == EvalStatus.FAILED

  def test_unscored_rubrics_are_reported_as_not_evaluated(self):
    samples = [
        _create_per_invocation_result(
            [RubricScore(rubric_id="1", score=None, rationale="r1")]
        )
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.0
    )

    # A threshold of 0.0 clears every real score, but nothing was scored here,
    # so the invocation must come back unevaluated rather than passed.
    assert result.score is None
    assert result.eval_status == EvalStatus.NOT_EVALUATED


class TestMeanSummarizerScoreAndStatus:
  """Score arithmetic and pass/fail verdict of the invocation summarizer."""

  def test_overall_score_weights_every_rubric_observation_equally(self):
    # The first invocation scores rubric "1" 1.0 and rubric "2" 0.0; the second
    # only scores rubric "1" 1.0. The overall score is the mean over all three
    # observations (2/3), not the mean of the two per-rubric means (0.5).
    invocations = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
        _create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)]),
    ]

    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )

    assert result.overall_score == pytest.approx(2 / 3)
    assert {s.rubric_id: s.score for s in result.overall_rubric_scores} == {
        "1": 1.0,
        "2": 0.0,
    }

  def test_overall_score_equal_to_threshold_passes(self):
    invocations = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
        ])
    ]

    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )

    assert result.overall_score == 0.5
    assert result.overall_eval_status == EvalStatus.PASSED

  def test_overall_score_below_threshold_fails(self):
    # mean(1.0, 0.0, 0.0) is 1/3, which is under the 0.5 bar.
    invocations = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=1.0),
            RubricScore(rubric_id="2", score=0.0),
            RubricScore(rubric_id="3", score=0.0),
        ])
    ]

    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )

    assert result.overall_score == pytest.approx(1 / 3)
    assert result.overall_eval_status == EvalStatus.FAILED

  def test_every_rubric_failing_in_every_invocation_scores_zero(self):
    invocations = [
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=0.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="1", score=0.0),
            RubricScore(rubric_id="2", score=0.0),
        ]),
    ]

    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )

    assert result.overall_score == 0.0
    assert {s.rubric_id: s.score for s in result.overall_rubric_scores} == {
        "1": 0.0,
        "2": 0.0,
    }
    assert result.overall_eval_status == EvalStatus.FAILED

  def test_no_results_are_reported_as_not_evaluated(self):
    result = MeanInvocationResultsSummarizer().summarize([], threshold=0.0)

    # As above: an empty run must not be read as clearing a 0.0 threshold.
    assert result.overall_score is None
    assert result.overall_eval_status == EvalStatus.NOT_EVALUATED

  def test_aggregated_rubric_score_does_not_reuse_a_sample_rationale(self):
    # A per-rubric mean has no model rationale behind it, so the summarizer
    # must say so rather than promote one sample's rationale to the whole set.
    invocations = [
        _create_per_invocation_result(
            [RubricScore(rubric_id="1", score=1.0, rationale="looked great")]
        ),
        _create_per_invocation_result(
            [RubricScore(rubric_id="1", score=0.0, rationale="looked awful")]
        ),
    ]

    result = MeanInvocationResultsSummarizer().summarize(
        invocations, threshold=0.5
    )

    rationale = result.overall_rubric_scores[0].rationale
    assert "looked great" not in rationale
    assert "looked awful" not in rationale
    assert "aggregated score" in rationale


class ConfigurableFakeRubricBasedEvaluator(RubricBasedEvaluator):
  """A fake evaluator that exposes RubricBasedEvaluator's injectable pieces."""

  def __init__(self, eval_metric: EvalMetric, **kwargs):
    super().__init__(
        eval_metric, criterion_type=RubricsBasedCriterion, **kwargs
    )

  def format_auto_rater_prompt(
      self, actual: Invocation, expected: Invocation
  ) -> str:
    return "fake prompt"


class _RecordingAggregator(PerInvocationResultsAggregator):
  """Records the threshold it is handed and returns a fixed result."""

  def __init__(self, result: PerInvocationResult):
    self.thresholds: list[float] = []
    self.received_samples: list[list[PerInvocationResult]] = []
    self._result = result

  def aggregate(
      self,
      per_invocation_samples: list[PerInvocationResult],
      threshold: float,
  ) -> PerInvocationResult:
    self.thresholds.append(threshold)
    self.received_samples.append(per_invocation_samples)
    return self._result


class _RecordingSummarizer(InvocationResultsSummarizer):
  """Records the threshold it is handed and returns a fixed result."""

  def __init__(self, result: EvaluationResult):
    self.thresholds: list[float] = []
    self._result = result

  def summarize(
      self, per_invocation_results: list[PerInvocationResult], threshold: float
  ) -> EvaluationResult:
    self.thresholds.append(threshold)
    return self._result


class _FixedResponseParser(AutoRaterResponseParser):
  """Returns a fixed list of RubricResponse, ignoring the raw text."""

  def __init__(self, rubric_responses: list[RubricResponse]):
    self._rubric_responses = rubric_responses

  def parse(self, auto_rater_response: str) -> list[RubricResponse]:
    return list(self._rubric_responses)


def _metric_with_thresholds(
    metric_threshold: float | None, criterion_threshold: float
) -> EvalMetric:
  """Returns a metric whose own threshold differs from its criterion's."""
  rubrics = [
      Rubric(
          rubric_id="1",
          rubric_content=RubricContent(text_property="Is the response good?"),
      ),
      Rubric(
          rubric_id="2",
          rubric_content=RubricContent(text_property="Is the response bad?"),
      ),
  ]
  criterion = RubricsBasedCriterion(
      threshold=criterion_threshold,
      rubrics=rubrics,
      judge_model_options=JudgeModelOptions(
          judge_model_config=None, num_samples=3
      ),
  )
  return EvalMetric(
      metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
      threshold=metric_threshold,
      criterion=criterion,
  )


class TestRubricBasedEvaluatorCollaborators:
  """RubricBasedEvaluator must defer to the collaborators it is given."""

  def test_per_invocation_aggregation_uses_the_criterion_threshold(self):
    sentinel = _create_per_invocation_result(
        [RubricScore(rubric_id="1", score=1.0)]
    )
    aggregator = _RecordingAggregator(sentinel)
    evaluator = ConfigurableFakeRubricBasedEvaluator(
        _metric_with_thresholds(metric_threshold=0.9, criterion_threshold=0.1),
        per_invocation_results_aggregator=aggregator,
    )
    samples = [_create_per_invocation_result([])]

    assert evaluator.aggregate_per_invocation_samples(samples) is sentinel
    assert aggregator.received_samples == [samples]
    # The criterion's threshold reaches the aggregator, not the deprecated one.
    assert aggregator.thresholds == [0.1]

  def test_invocation_summarization_uses_the_criterion_threshold(self):
    sentinel = EvaluationResult(overall_score=0.25)
    summarizer = _RecordingSummarizer(sentinel)
    evaluator = ConfigurableFakeRubricBasedEvaluator(
        _metric_with_thresholds(metric_threshold=0.9, criterion_threshold=0.1),
        invocation_results_summarizer=summarizer,
    )

    assert evaluator.aggregate_invocation_results([]) is sentinel
    assert summarizer.thresholds == [0.1]

  def test_criterion_only_metric_still_grades(self):
    # A metric configured with just a criterion carries no deprecated
    # threshold, and must still produce a real verdict.
    evaluator = FakeRubricBasedEvaluator(
        _metric_with_thresholds(metric_threshold=None, criterion_threshold=0.5)
    )

    passing = evaluator.aggregate_per_invocation_samples(
        [_create_per_invocation_result([RubricScore(rubric_id="1", score=1.0)])]
    )
    assert passing.eval_status == EvalStatus.PASSED
    assert (
        evaluator.aggregate_invocation_results([passing]).overall_eval_status
        == EvalStatus.PASSED
    )

    failing = evaluator.aggregate_per_invocation_samples(
        [_create_per_invocation_result([RubricScore(rubric_id="1", score=0.0)])]
    )
    assert failing.eval_status == EvalStatus.FAILED
    assert (
        evaluator.aggregate_invocation_results([failing]).overall_eval_status
        == EvalStatus.FAILED
    )

  def test_scoring_uses_the_injected_response_parser(self):
    # The parser is the only thing that reads the auto-rater's raw text, so a
    # parser that ignores that text entirely still drives the scoring.
    parser = _FixedResponseParser([
        RubricResponse(
            rubric_id="1",
            property_text="a paraphrase no rubric contains",
            rationale="fine",
            score=1.0,
        ),
        RubricResponse(
            rubric_id="2",
            property_text="another paraphrase",
            rationale="fine",
            score=0.0,
        ),
        RubricResponse(
            rubric_id="not_a_rubric",
            property_text="also unknown",
            rationale="fine",
            score=0.0,
        ),
    ])
    evaluator = ConfigurableFakeRubricBasedEvaluator(
        _metric_with_thresholds(metric_threshold=0.5, criterion_threshold=0.5),
        auto_rater_response_parser=parser,
    )
    evaluator.create_effective_rubrics_list(None)

    auto_rater_score = evaluator.convert_auto_rater_response_to_score(
        LlmResponse(
            content=genai_types.Content(
                parts=[genai_types.Part(text="text the parser ignores")]
            )
        )
    )

    # Only responses naming a known rubric id survive; the unknown one is
    # dropped rather than averaged in.
    assert [(s.rubric_id, s.score) for s in auto_rater_score.rubric_scores] == [
        ("1", 1.0),
        ("2", 0.0),
    ]
    assert auto_rater_score.score == 0.5


class TestRubricVoteMetadata:
  """Tests per-rubric vote counts exposed on PerInvocationResult.metadata."""

  def test_aggregator_records_yes_no_and_invalid_counts_per_rubric(self):
    samples = [
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=1.0),
            RubricScore(rubric_id="b", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=1.0),
            RubricScore(rubric_id="b", score=1.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=0.0),
            RubricScore(rubric_id="b", score=None),
        ]),
        _create_per_invocation_result([]),
        _create_per_invocation_result([]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.metadata == {
        "rubric_votes": {
            "a": {
                "requested": 5,
                "valid": 3,
                "yes": 2,
                "no": 1,
                "invalid": 2,
            },
            "b": {
                "requested": 5,
                "valid": 2,
                "yes": 1,
                "no": 1,
                "invalid": 3,
            },
        }
    }

  def test_aggregator_leaves_metadata_none_when_no_rubric_scores_exist(self):
    samples = [
        _create_per_invocation_result([]),
        _create_per_invocation_result([]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.metadata is None

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "valid_samples,expected_status,expected_score",
      [
          (5, EvalStatus.PASSED, 1.0),
          (1, EvalStatus.PASSED, 1.0),
          (0, EvalStatus.NOT_EVALUATED, None),
      ],
  )
  async def test_evaluate_invocations_exposes_rubric_votes_for_malformed_samples(
      self, valid_samples, expected_status, expected_score
  ):
    eval_metric = EvalMetric(
        metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
        criterion=RubricsBasedCriterion(
            threshold=1.0,
            rubrics=[
                Rubric(
                    rubric_id="a",
                    rubric_content=RubricContent(text_property="Correct sum."),
                )
            ],
            judge_model_options=JudgeModelOptions(
                judge_model_config=None, num_samples=5
            ),
        ),
    )
    replies = [
        "ID: a\nProperty: Correct sum.\nRationale: OK\nVerdict: yes"
    ] * valid_samples + ["malformed"] * (5 - valid_samples)

    async def fake_generate(*args, **kwargs):
      del args, kwargs
      yield LlmResponse(
          content=genai_types.Content(
              parts=[genai_types.Part(text=replies.pop())]
          )
      )

    with mock.patch.object(
        FakeRubricBasedEvaluator, "_setup_auto_rater"
    ) as setup_mock:
      setup_mock.return_value.generate_content_async = fake_generate
      evaluator = FakeRubricBasedEvaluator(eval_metric)
      invocation = Invocation(
          user_content=genai_types.Content(
              role="user", parts=[genai_types.Part(text="2 + 2?")]
          ),
          final_response=genai_types.Content(
              role="model", parts=[genai_types.Part(text="4")]
          ),
      )
      result = await evaluator.evaluate_invocations([invocation])

    assert not replies
    assert result.overall_eval_status == expected_status
    assert result.overall_score == expected_score
    assert result.per_invocation_results[0].metadata == {
        "rubric_votes": {
            "a": {
                "requested": 5,
                "valid": valid_samples,
                "yes": valid_samples,
                "no": 0,
                "invalid": 5 - valid_samples,
            }
        }
    }

  @pytest.mark.asyncio
  async def test_evaluate_invocations_counts_partial_parse_and_invocation_rubrics(
      self,
  ):
    eval_metric = EvalMetric(
        metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
        criterion=RubricsBasedCriterion(
            threshold=0.5,
            rubrics=[
                Rubric(
                    rubric_id="a",
                    rubric_content=RubricContent(text_property="First check."),
                )
            ],
            judge_model_options=JudgeModelOptions(
                judge_model_config=None, num_samples=3
            ),
        ),
    )
    replies = [
        (
            "ID: a\nProperty: First check.\nRationale: OK\nVerdict: yes\n"
            "ID: b\nProperty: Second check.\nRationale: No\nVerdict: no"
        ),
        # Omits rubric b, so the whole sample is rejected as invalid.
        "ID: a\nProperty: First check.\nRationale: OK\nVerdict: yes",
        (
            "ID: a\nProperty: First check.\nRationale: Bad\nVerdict: no\n"
            "ID: b\nProperty: Second check.\nRationale: No\nVerdict: no"
        ),
    ]

    async def fake_generate(*args, **kwargs):
      del args, kwargs
      yield LlmResponse(
          content=genai_types.Content(
              parts=[genai_types.Part(text=replies.pop())]
          )
      )

    with mock.patch.object(
        FakeRubricBasedEvaluator, "_setup_auto_rater"
    ) as setup_mock:
      setup_mock.return_value.generate_content_async = fake_generate
      evaluator = FakeRubricBasedEvaluator(eval_metric)
      invocation = Invocation(
          user_content=genai_types.Content(
              role="user", parts=[genai_types.Part(text="q")]
          ),
          final_response=genai_types.Content(
              role="model", parts=[genai_types.Part(text="a")]
          ),
          rubrics=[
              Rubric(
                  rubric_id="b",
                  rubric_content=RubricContent(text_property="Second check."),
              )
          ],
      )
      result = await evaluator.evaluate_invocations([invocation])

    assert not replies
    assert result.per_invocation_results[0].metadata == {
        "rubric_votes": {
            "a": {"requested": 3, "valid": 2, "yes": 1, "no": 1, "invalid": 1},
            "b": {"requested": 3, "valid": 2, "yes": 0, "no": 2, "invalid": 1},
        }
    }

  def test_aggregator_deduplicates_repeated_rubric_scores_within_a_sample(self):
    samples = [
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=1.0),
            RubricScore(rubric_id="a", score=1.0),
            RubricScore(rubric_id="a", score=1.0),
            RubricScore(rubric_id="b", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=0.0),
            RubricScore(rubric_id="b", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=0.0),
            RubricScore(rubric_id="b", score=0.0),
        ]),
        _create_per_invocation_result([]),
        _create_per_invocation_result([]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score == 0.0
    assert result.eval_status == EvalStatus.FAILED
    assert result.metadata == {
        "rubric_votes": {
            "a": {"requested": 5, "valid": 3, "yes": 1, "no": 2, "invalid": 2},
            "b": {"requested": 5, "valid": 3, "yes": 0, "no": 3, "invalid": 2},
        }
    }

  def test_aggregator_ignores_sample_with_conflicting_rubric_scores(self):
    samples = [
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=1.0),
            RubricScore(rubric_id="a", score=0.0),
            RubricScore(rubric_id="b", score=1.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=0.0),
            RubricScore(rubric_id="b", score=0.0),
        ]),
        _create_per_invocation_result([
            RubricScore(rubric_id="a", score=0.0),
            RubricScore(rubric_id="b", score=0.0),
        ]),
    ]

    result = MajorityVotePerInvocationResultsAggregator().aggregate(
        samples, threshold=0.5
    )

    assert result.score == 0.0
    assert result.eval_status == EvalStatus.FAILED
    assert result.metadata == {
        "rubric_votes": {
            "a": {"requested": 3, "valid": 2, "yes": 0, "no": 2, "invalid": 1},
            "b": {"requested": 3, "valid": 2, "yes": 0, "no": 2, "invalid": 1},
        }
    }

  async def _evaluate_single_rubric_replies(self, replies: list[str]):
    eval_metric = EvalMetric(
        metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
        criterion=RubricsBasedCriterion(
            threshold=1.0,
            rubrics=[
                Rubric(
                    rubric_id="a",
                    rubric_content=RubricContent(text_property="Correct sum."),
                )
            ],
            judge_model_options=JudgeModelOptions(
                judge_model_config=None, num_samples=len(replies)
            ),
        ),
    )
    remaining = list(replies)

    async def fake_generate(*args, **kwargs):
      del args, kwargs
      yield LlmResponse(
          content=genai_types.Content(
              parts=[genai_types.Part(text=remaining.pop())]
          )
      )

    with mock.patch.object(
        FakeRubricBasedEvaluator, "_setup_auto_rater"
    ) as setup_mock:
      setup_mock.return_value.generate_content_async = fake_generate
      evaluator = FakeRubricBasedEvaluator(eval_metric)
      invocation = Invocation(
          user_content=genai_types.Content(
              role="user", parts=[genai_types.Part(text="2 + 2?")]
          ),
          final_response=genai_types.Content(
              role="model", parts=[genai_types.Part(text="4")]
          ),
      )
      result = await evaluator.evaluate_invocations([invocation])

    assert not remaining
    return result

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "repeated_reply",
      [
          "ID: a\nProperty: Correct sum.\nRationale: OK\nVerdict: yes\n" * 3,
          (
              "ID: a\nProperty: Correct sum.\nRationale: OK\nVerdict: yes\n"
              "ID: unknown\nProperty: **CORRECT   SUM.**\n"
              "Rationale: Alias\nVerdict: yes\n"
              "ID: \nProperty: Correct sum.\nRationale: Again\nVerdict: yes\n"
          ),
      ],
  )
  async def test_evaluate_invocations_counts_repeated_rubric_in_single_reply_once(
      self, repeated_reply
  ):
    result = await self._evaluate_single_rubric_replies(
        [repeated_reply] + ["malformed"] * 4
    )

    assert result.overall_eval_status == EvalStatus.PASSED
    assert result.overall_score == 1.0
    assert result.per_invocation_results[0].metadata == {
        "rubric_votes": {
            "a": {"requested": 5, "valid": 1, "yes": 1, "no": 0, "invalid": 4}
        }
    }

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "conflicting_reply",
      [
          (
              "ID: a\nProperty: Correct sum.\nRationale: OK\nVerdict: yes\n"
              "ID: a\nProperty: Correct sum.\nRationale: Nope\nVerdict: no\n"
          ),
          (
              "ID: a\nProperty: Correct sum.\nRationale: Bad\nVerdict: maybe\n"
              "ID: a\nProperty: Correct sum.\nRationale: OK\nVerdict: yes\n"
          ),
      ],
  )
  async def test_evaluate_invocations_treats_conflicting_reply_as_invalid(
      self, conflicting_reply
  ):
    result = await self._evaluate_single_rubric_replies(
        [conflicting_reply] + ["malformed"] * 4
    )

    assert result.overall_eval_status == EvalStatus.NOT_EVALUATED
    assert result.overall_score is None
    assert result.per_invocation_results[0].metadata == {
        "rubric_votes": {
            "a": {"requested": 5, "valid": 0, "yes": 0, "no": 0, "invalid": 5}
        }
    }
