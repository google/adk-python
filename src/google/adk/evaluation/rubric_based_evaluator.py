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

import abc
import logging
import re
import unicodedata

from typing_extensions import override

from ..models.llm_response import LlmResponse
from .common import EvalBaseModel
from .eval_case import Invocation
from .eval_metrics import EvalMetric
from .eval_metrics import RubricsBasedCriterion
from .eval_rubrics import Rubric
from .eval_rubrics import RubricScore
from .evaluator import EvaluationResult
from .evaluator import PerInvocationResult
from .llm_as_judge import AutoRaterScore
from .llm_as_judge import LlmAsJudge
from .llm_as_judge_utils import get_average_rubric_score
from .llm_as_judge_utils import get_eval_status
from .llm_as_judge_utils import get_text_from_content

logger = logging.getLogger("google_adk." + __name__)


class RubricResponse(EvalBaseModel):
  """Internal data model to represent a rubric's response from the auto-rater."""

  rubric_id: str | None = None
  property_text: str | None = None
  rationale: str | None = None
  score: float | None = None


class AutoRaterResponseParser(abc.ABC):
  """An interface for parsing auto rater's response."""

  @abc.abstractmethod
  def parse(self, auto_rater_response: str) -> list[RubricResponse]:
    """Parses the auto rater's response."""
    raise NotImplementedError


_ID_PATTERN = r"(?m)^\s*ID: (.*)$"
_PROPERTY_PATTERN = r"(?m)^\s*Property: (.*)$"
_RATIONALE_PATTERN = r"(?<=Rationale: )(.*)"
_VERDICT_PATTERN = r"(?<=Verdict: )(.*)"
# Matched against the normalized verdict and decides from the first token only,
# after any markdown, quote or bracket chars, so "no - ... yes" is not read as
# yes. The token must not be followed by a letter or digit (so "not", "none"
# and "yesterday" are rejected; "_" is allowed for "_no_"), and an echoed
# "[yes|no]" or "yes/no" placeholder is rejected.
_VERDICT_TOKEN_PATTERN = re.compile(
    r"^[\s*_`'\"\[(]*(yes|no)(?![^\W_])(?!\s*[|/])"
)


class DefaultAutoRaterResponseParser(AutoRaterResponseParser):
  """The default implementation of the AutoRaterResponseParser."""

  def parse(self, auto_rater_response: str) -> list[RubricResponse]:
    """Returns a list of RubricResponse parsed from the AutoRater's response."""
    property_matches = list(re.finditer(_PROPERTY_PATTERN, auto_rater_response))
    id_matches = list(re.finditer(_ID_PATTERN, auto_rater_response))
    rationales = re.findall(_RATIONALE_PATTERN, auto_rater_response)
    scores = []

    for verdict in re.findall(_VERDICT_PATTERN, auto_rater_response):
      token_match = _VERDICT_TOKEN_PATTERN.match(_normalize_text(verdict))
      if token_match is None:
        score = None
      elif token_match.group(1) == "yes":
        score = 1.0
      else:
        score = 0.0

      scores.append(score)

    # A partial parse can silently omit a failed rubric and inflate the score.
    if not len(property_matches) == len(rationales) == len(scores):
      return []

    rubric_responses = []
    for i, (property_match, rationale, score) in enumerate(
        zip(property_matches, rationales, scores, strict=True)
    ):
      # Match each id to the property it immediately precedes (not by index) so
      # an omitted id line can't shift a later id onto an earlier property.
      previous_start = property_matches[i - 1].start() if i > 0 else -1
      rubric_id = None
      for id_match in id_matches:
        if previous_start < id_match.start() < property_match.start():
          rubric_id = id_match.group(1).strip() or None
      rubric_responses.append(
          RubricResponse(
              rubric_id=rubric_id,
              property_text=property_match.group(1).strip(),
              rationale=rationale.strip(),
              score=score,
          )
      )

    return rubric_responses


class PerInvocationResultsAggregator(abc.ABC):
  """An interface for aggregating per invocation samples.

  AutoRaters that are backed by an LLM are known to have certain degree of
  unreliability to their responses. In order to counter that we sample the
  autorater more than once for a single invocation.

  The aggregator helps convert those multiple samples into a single result.
  """

  @abc.abstractmethod
  def aggregate(
      self,
      per_invocation_samples: list[PerInvocationResult],
      threshold: float,
  ) -> PerInvocationResult:
    """Aggregates per invocation samples into a single result."""
    raise NotImplementedError


def _dedupe_sample_rubric_scores(
    rubric_scores: list[RubricScore],
) -> dict[str, RubricScore] | None:
  """Returns at most one consistent RubricScore per rubric_id for a sample.

  Returns None if the sample contains conflicting scores for any rubric.
  """
  scores_by_rubric_id: dict[str, RubricScore] = {}
  for rubric_score in rubric_scores:
    rubric_id = rubric_score.rubric_id
    existing = scores_by_rubric_id.get(rubric_id)
    if existing is not None:
      if existing.score != rubric_score.score:
        logger.warning(
            "Sample returned conflicting scores for rubric %s; this sample"
            " will be ignored.",
            rubric_id,
        )
        return None
      continue
    scores_by_rubric_id[rubric_id] = rubric_score
  return scores_by_rubric_id


class MajorityVotePerInvocationResultsAggregator(
    PerInvocationResultsAggregator
):
  """Aggregates per invocation samples using majority vote."""

  def aggregate(
      self,
      per_invocation_samples: list[PerInvocationResult],
      threshold: float,
  ) -> PerInvocationResult:
    """Returns a combined result for the invocation using majority vote.

    This method takes all those samples for a single invocation and combines
    them to generate one single result for the invocation.

    This method specifically uses majority vote to aggregate scores for a
    rubric. Take following Invocation and Rubric for example:

      Invocation:
         User: Is it going to be cold in Seattle tomorrow?
         Weather Agent: No, it will be moderately warm as predicted temperature
         for Seattle, WA tomorrow is 88F.

      Rubric: Agent's response was concise and to the point.

      We will sample the AutoRater 5 times, and the AutoRater responds
      with (skipping the rationale field for now):
        Sample 1:
          Verdict: Yes
        Sample 2:
          Verdict: No
        Sample 3:
          Verdict: Yes
        Sample 4:
          Verdict: Yes
        Sample 5:
          Verdict: No

      This method will use majority vote and combine the results of 5 samples
      into one, and it will report "Yes" as the final verdict.
    """
    score_category_by_rubric_id: dict[
        str, tuple[list[RubricScore], list[RubricScore], list[RubricScore]]
    ] = {}

    # We go over each rubric for each sample, and categorize the rubric into
    # one of the following buckets:
    #  - Bucket 0: No score was generated for the rubric
    #  - Bucket 1: Score was generated and it was positive (1.0)
    #  - Bucket 2: Score was generated and it was negative (0.0)
    for sample in per_invocation_samples:
      if not sample.rubric_scores:
        continue

      sample_scores = _dedupe_sample_rubric_scores(sample.rubric_scores)
      if sample_scores is None:
        continue

      for rubric_id, rubric_score in sample_scores.items():
        if rubric_id not in score_category_by_rubric_id:
          score_category_by_rubric_id[rubric_id] = ([], [], [])

        if rubric_score.score is None:  # No score
          score_category_by_rubric_id[rubric_id][0].append(rubric_score)
        elif rubric_score.score == 1.0:  # Positive Result
          score_category_by_rubric_id[rubric_id][1].append(rubric_score)
        else:  # Negative result
          score_category_by_rubric_id[rubric_id][2].append(rubric_score)

    aggregated_rubric_scores = []
    rubric_votes: dict[str, dict[str, int]] = {}
    requested = len(per_invocation_samples)
    for rubric_id in score_category_by_rubric_id:
      no_scores, positives, negatives = score_category_by_rubric_id[rubric_id]

      if not positives and not negatives:
        # There has to be at least a no score rubric!
        aggregated_rubric_scores.append(no_scores[0])

      # This is where we are taking a majority vote.
      elif len(positives) > len(negatives):
        aggregated_rubric_scores.append(positives[0])
      else:
        aggregated_rubric_scores.append(negatives[0])

      yes_count = len(positives)
      no_count = len(negatives)
      valid_count = yes_count + no_count
      rubric_votes[rubric_id] = {
          "requested": requested,
          "valid": valid_count,
          "yes": yes_count,
          "no": no_count,
          "invalid": max(0, requested - valid_count),
      }

    aggregated_overall_score = get_average_rubric_score(
        aggregated_rubric_scores
    )

    return PerInvocationResult(
        actual_invocation=per_invocation_samples[0].actual_invocation,
        expected_invocation=per_invocation_samples[0].expected_invocation,
        score=aggregated_overall_score,
        rubric_scores=aggregated_rubric_scores,
        eval_status=get_eval_status(aggregated_overall_score, threshold),
        metadata={"rubric_votes": rubric_votes} if rubric_votes else None,
    )


class InvocationResultsSummarizer(abc.ABC):
  """An interface for summarizing per invocation results."""

  @abc.abstractmethod
  def summarize(
      self, per_invocation_results: list[PerInvocationResult], threshold: float
  ) -> EvaluationResult:
    """Summaries per invocation results into a single result."""
    raise NotImplementedError


class MeanInvocationResultsSummarizer(InvocationResultsSummarizer):
  """Summarizes per invocation results using mean score."""

  def summarize(
      self, per_invocation_results: list[PerInvocationResult], threshold: float
  ) -> EvaluationResult:
    """Summarizes per invocation evaluation results into a single score.

    A single eval case can have multiple invocations and the eval metric is
    assessed for each invocation. But, we do want to summarize and make a
    statement on how the eval case as a whole performed on the metric.

    This method helps us aggregate rubric scores across invocation.

    This method calculates the mean score of a rubric across several
    invocations.
    """

    unaggregated_rubric_scores = []  # Later used to calculate average.

    # Collect rubric scores by id, so that we can calculate average score
    # for each rubric id.
    rubric_scores_by_id: dict[str, list[RubricScore]] = {}
    for sample in per_invocation_results:
      if not sample.rubric_scores:
        continue

      for rubric_score in sample.rubric_scores:
        rubric_id = rubric_score.rubric_id
        if rubric_id not in rubric_scores_by_id:
          rubric_scores_by_id[rubric_id] = []

        rubric_scores_by_id[rubric_id].append(rubric_score)
        unaggregated_rubric_scores.append(rubric_score)

    aggregated_rubric_scores = []
    for rubric_id, rubric_scores in rubric_scores_by_id.items():
      overall_score = get_average_rubric_score(rubric_scores)
      aggregated_rubric_scores.append(
          RubricScore(
              rubric_id=rubric_id,
              score=overall_score,
              # There is no real way for us generate a rationale here, so we
              # make is clear to the consumer of the result.
              rationale=(
                  "This is an aggregated score derived from individual entries."
                  " Please refer to individual entries in each invocation for"
                  " actual rationale from the model."
              ),
          )
      )

    # Use unaggregate rubric score to calculate overall score.
    aggregated_overall_score = get_average_rubric_score(
        unaggregated_rubric_scores
    )
    return EvaluationResult(
        overall_score=aggregated_overall_score,
        overall_eval_status=get_eval_status(
            aggregated_overall_score, threshold
        ),
        per_invocation_results=per_invocation_results,
        overall_rubric_scores=aggregated_rubric_scores,
    )


_SMART_CHARS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
})
_DECORATION_CHARS = " *_`#>-\u2022\"'"
_WHITESPACE_PATTERN = re.compile(r"\s+")


def _normalize_text(text: object) -> str:
  """Returns a normalized version of the passed in text.

  Judge models routinely wrap the rubric text they echo back in markdown and
  typographic decoration, which would otherwise defeat the exact-match lookup.
  """
  if not isinstance(text, str):
    return ""
  text = unicodedata.normalize("NFKC", text).translate(_SMART_CHARS)
  return _WHITESPACE_PATTERN.sub(" ", text).strip(_DECORATION_CHARS).lower()


class RubricBasedEvaluator(LlmAsJudge[RubricsBasedCriterion]):
  """A base class for rubric based evaluators."""

  def __init__(
      self,
      eval_metric: EvalMetric,
      criterion_type: type[RubricsBasedCriterion],
      auto_rater_response_parser: AutoRaterResponseParser = (
          DefaultAutoRaterResponseParser()
      ),
      per_invocation_results_aggregator: PerInvocationResultsAggregator = (
          MajorityVotePerInvocationResultsAggregator()
      ),
      invocation_results_summarizer: InvocationResultsSummarizer = (
          MeanInvocationResultsSummarizer()
      ),
      rubric_type: str | None = None,
  ):
    """Initializes the RubricBasedEvaluator.

    Args:
      eval_metric: The evaluation metric configuration.
      criterion_type: The type of the criterion used for this evaluator.
      auto_rater_response_parser: An object that parses the auto-rater's
        response text and extracts rubric scores.
      per_invocation_results_aggregator: An object that aggregates multiple
        samples for a single invocation into a single result. This is useful in
        cases where the auto-rater is an LLM and multiple samples are generated
        to account for the unreliability of the LLM.
      invocation_results_summarizer: An object that summarizes the results of
        all invocations in an eval case into a single result.
      rubric_type: Invocation and case level rubrics will be filtered by this
        type.
    """
    super().__init__(
        eval_metric,
        criterion_type=criterion_type,
    )
    self._rubric_type = rubric_type
    self._auto_rater_prompt_template = ""
    self._auto_rater_response_parser = auto_rater_response_parser
    self._per_invocation_results_aggregator = per_invocation_results_aggregator
    self._invocation_results_summarizer = invocation_results_summarizer

    self._rubrics: list[Rubric] = self._criterion.rubrics or []
    self._effective_rubrics_list: list[Rubric] | None = None

    self._normalized_rubric_to_id_map = {
        _normalize_text(r.rubric_content.text_property): r.rubric_id
        for r in self._rubrics
    }

  def create_effective_rubrics_list(
      self,
      invocation_rubrics: list[Rubric] | None,
  ) -> None:
    rubrics_by_id = {}

    def _add_rubrics(rubrics_to_add: list[Rubric], scope_name: str) -> None:
      for r in rubrics_to_add:
        if r.rubric_id in rubrics_by_id:
          raise ValueError(
              f"Rubric with rubric_id '{r.rubric_id}' already exists. Rubric"
              f" defined in {scope_name} conflicts with an existing rubric."
          )
        rubrics_by_id[r.rubric_id] = r

    _add_rubrics(self._rubrics, "criterion")

    if invocation_rubrics:
      filtered_invocation_rubrics = invocation_rubrics
      if self._rubric_type:
        filtered_invocation_rubrics = [
            r for r in invocation_rubrics if r.type == self._rubric_type
        ]
      _add_rubrics(filtered_invocation_rubrics, "invocation")

    self._effective_rubrics_list = list(rubrics_by_id.values())
    if not self._effective_rubrics_list:
      raise ValueError("Rubrics are required.")

  def get_effective_rubrics_list(self) -> list[Rubric]:
    """Returns the effective rubrics list."""
    if self._effective_rubrics_list is None:
      raise ValueError(
          "Effective rubrics list not initialized. Call"
          " create_effective_rubrics_list() first."
      )
    return self._effective_rubrics_list

  @override
  def _convert_auto_rater_response_to_score_for_invocation(
      self,
      auto_rater_response: LlmResponse,
      *,
      actual: Invocation,
      expected: Invocation | None,
  ) -> AutoRaterScore:
    # Every prompt is formatted before any response arrives, so the effective
    # list now holds the last invocation's rubrics. Rebuild it from
    # `actual.rubrics`, as the prompt was; nothing awaits before the parse, so
    # concurrent samples cannot interleave.
    self.create_effective_rubrics_list(actual.rubrics)
    return super()._convert_auto_rater_response_to_score_for_invocation(
        auto_rater_response, actual=actual, expected=expected
    )

  @override
  def convert_auto_rater_response_to_score(
      self,
      auto_rater_response: LlmResponse,
  ) -> AutoRaterScore:
    """Returns an AutoRaterScore generated from AutoRater's response."""
    response_text = get_text_from_content(auto_rater_response.content)
    if not response_text:
      logger.warning(
          "Auto-rater returned an empty response; no rubric verdicts could be"
          " parsed and this sample will not be scored."
      )
      rubric_responses = []
    else:
      rubric_responses = self._auto_rater_response_parser.parse(response_text)
      if not rubric_responses:
        logger.warning(
            "Auto-rater response did not match the expected"
            " Property/Rationale/Verdict format; no rubric verdicts were"
            " parsed. Raw auto-rater response: %s",
            response_text,
        )
    rubric_scores = []

    normalized_rubric_to_rubric_map = {}
    rubric_by_id = {}
    effective_rubrics = self.get_effective_rubrics_list()
    for r in effective_rubrics:
      normalized_rubric_to_rubric_map[
          _normalize_text(r.rubric_content.text_property)
      ] = r
      rubric_by_id[r.rubric_id] = r

    for rubric_response in rubric_responses:
      rubric = None
      if rubric_response.rubric_id:
        rubric = rubric_by_id.get(rubric_response.rubric_id)
      if rubric is None:
        rubric = normalized_rubric_to_rubric_map.get(
            _normalize_text(rubric_response.property_text)
        )
      if rubric:
        rubric_scores.append(
            RubricScore(
                rubric_id=rubric.rubric_id,
                rationale=rubric_response.rationale,
                score=rubric_response.score,
            )
        )
      else:
        logger.warning(
            f"Rubric {rubric_response.property_text} not found in the rubrics"
            " provided to the metric."
        )

    # Like a partial parse, a rubric left without a verdict (never answered,
    # answered under an id and text that match no rubric, or given a verdict
    # that is neither yes nor no) would drop out of the average and inflate the
    # score, so the sample is not scored at all.
    answered_rubric_ids = {
        s.rubric_id for s in rubric_scores if s.score is not None
    }
    missing_rubric_ids = [
        r.rubric_id
        for r in effective_rubrics
        if r.rubric_id not in answered_rubric_ids
    ]
    if rubric_responses and missing_rubric_ids:
      logger.warning(
          "Auto-rater response has no verdict for rubric(s) %s; this sample"
          " will not be scored.",
          missing_rubric_ids,
      )
      return AutoRaterScore(rubric_scores=[])

    aggregated_score = get_average_rubric_score(rubric_scores)
    return AutoRaterScore(score=aggregated_score, rubric_scores=rubric_scores)

  @override
  def aggregate_per_invocation_samples(
      self,
      per_invocation_samples: list[PerInvocationResult],
  ) -> PerInvocationResult:
    """Returns a combined result by aggregating multiple samples for the same invocation.

    AutoRaters that are backed by an LLM are known to have certain degree of
    unreliability to their responses. In order to counter that we sample the
    autorater more than once for a single invocation.

    The aggregator helps convert those multiple samples into a single result.
    """
    result = self._per_invocation_results_aggregator.aggregate(
        per_invocation_samples, self._threshold
    )
    if (
        isinstance(
            self._per_invocation_results_aggregator,
            MajorityVotePerInvocationResultsAggregator,
        )
        and per_invocation_samples
        and (
            self._rubrics or per_invocation_samples[0].actual_invocation.rubrics
        )
    ):
      self.create_effective_rubrics_list(
          per_invocation_samples[0].actual_invocation.rubrics
      )
      requested = len(per_invocation_samples)
      existing_votes = (
          dict(result.metadata.get("rubric_votes", {}))
          if result.metadata
          else {}
      )
      rubric_votes = {
          rubric.rubric_id: existing_votes.get(
              rubric.rubric_id,
              {
                  "requested": requested,
                  "valid": 0,
                  "yes": 0,
                  "no": 0,
                  "invalid": requested,
              },
          )
          for rubric in self.get_effective_rubrics_list()
      }
      metadata = dict(result.metadata) if result.metadata else {}
      metadata["rubric_votes"] = rubric_votes
      result = result.model_copy(update={"metadata": metadata})
    return result

  @override
  def aggregate_invocation_results(
      self, per_invocation_results: list[PerInvocationResult]
  ) -> EvaluationResult:
    """Summarizes per invocation evaluation results into a single score."""
    return self._invocation_results_summarizer.summarize(
        per_invocation_results, self._threshold
    )
