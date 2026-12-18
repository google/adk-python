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

"""Run-scoped grounding results for opt-in evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
import threading
from typing import TYPE_CHECKING

from typing_extensions import override

from ..integrations.discovery_engine._types import GroundingResult
from ..integrations.discovery_engine._types import GroundingStatus
from .eval_case import ConversationScenario
from .eval_case import Invocation
from .eval_metrics import EvalMetric
from .eval_metrics import Interval
from .eval_metrics import MetricInfo
from .eval_metrics import MetricValueInfo
from .evaluator import EvalStatus
from .evaluator import EvaluationResult
from .evaluator import Evaluator
from .evaluator import PerInvocationResult

if TYPE_CHECKING:
  from ..agents.context import Context
  from ..models.llm_response import LlmResponse
  from .metric_evaluator_registry import MetricEvaluatorRegistry

_SUPPORT_METRIC = "grounding_support_score_v1"
_SUCCESS_METRIC = "grounding_verification_success_rate_v1"


@dataclass(frozen=True)
class _GroundingRecord:
  agent_name: str
  status: GroundingStatus
  support_score: float | None
  num_claims: int | None


class _GroundingEvaluationCollector:
  """Records only aggregate signals for one evaluation run.

  Pass on_result to GroundingPlugin and register_metrics to the registry used
  by LocalEvalService before inference. Use a fresh collector per eval run;
  invocation IDs must be unique within the run. No evidence text, citations,
  response content or backend error message is retained.
  """

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._records: dict[str, list[_GroundingRecord]] = {}

  def on_result(
      self,
      *,
      callback_context: Context,
      llm_response: LlmResponse,
      grounding_result: GroundingResult,
  ) -> None:
    del llm_response
    score = grounding_result.support_score
    if score is not None and (
        not math.isfinite(score) or not 0.0 <= score <= 1.0
    ):
      score = None
    record = _GroundingRecord(
        agent_name=callback_context.agent_name,
        status=grounding_result.status,
        support_score=score,
        num_claims=grounding_result.num_claims,
    )
    with self._lock:
      self._records.setdefault(callback_context.invocation_id, []).append(
          record
      )

  def _score(self, invocation_id: str, metric: str) -> float | None:
    with self._lock:
      records = tuple(self._records.get(invocation_id, ()))
    if not records:
      return None
    if metric == _SUCCESS_METRIC:
      return sum(r.status == GroundingStatus.OK for r in records) / len(
          records
      )
    # Every check must have run successfully. Missing or claim-free checks
    # do not count as evidence of high factual support.
    if any(r.status != GroundingStatus.OK for r in records):
      return None
    scores = [
        r.support_score for r in records if r.num_claims != 0
    ]
    if not scores or any(score is None for score in scores):
      return None
    return statistics.mean(score for score in scores if score is not None)

  def register_metrics(self, registry: MetricEvaluatorRegistry) -> None:
    """Registers two evaluator factories scoped to this collector."""
    collector = self

    class _GroundingEvaluator(Evaluator):

      def __init__(self, *, eval_metric: EvalMetric):
        self._metric = str(eval_metric.metric_name)
        self._threshold = (
            eval_metric.criterion.threshold
            if eval_metric.criterion is not None
            else eval_metric.threshold
        )
        if self._threshold is not None and not (
            0 <= self._threshold <= 1
        ):
          raise ValueError("Grounding threshold must be in [0, 1].")

      @override
      def evaluate_invocations(
          self,
          actual_invocations: list[Invocation],
          expected_invocations: list[Invocation] | None = None,
          conversation_scenario: ConversationScenario | None = None,
      ) -> EvaluationResult:
        del expected_invocations, conversation_scenario
        results = []
        scores = []
        for actual in actual_invocations:
          score = collector._score(actual.invocation_id, self._metric)
          if score is not None:
            scores.append(score)
          results.append(
              PerInvocationResult(
                  actual_invocation=actual,
                  score=score,
                  eval_status=self._status(score),
              )
          )
        # Do not silently average away missing verification data.
        overall = (
            statistics.mean(scores)
            if scores and len(scores) == len(actual_invocations)
            else None
        )
        return EvaluationResult(
            overall_score=overall,
            overall_eval_status=self._status(overall),
            per_invocation_results=results,
        )

      def _status(self, score: float | None) -> EvalStatus:
        if self._threshold is None:
          return EvalStatus.INFORMATIONAL
        if score is None or score < self._threshold:
          return EvalStatus.FAILED
        return EvalStatus.PASSED

    for name, description in (
        (_SUPPORT_METRIC, "Mean support score across completed checks."),
        (_SUCCESS_METRIC, "Fraction of checks returning OK."),
    ):
      registry.register_evaluator(
          MetricInfo(
              metric_name=name,
              description=description,
              metric_value_info=MetricValueInfo(
                  interval=Interval(min_value=0.0, max_value=1.0)
              ),
          ),
          _GroundingEvaluator,
      )
