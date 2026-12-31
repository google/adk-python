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

from types import SimpleNamespace

from google.adk.evaluation._grounding_evaluation import _GroundingEvaluationCollector
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.metric_evaluator_registry import MetricEvaluatorRegistry
from google.adk.integrations.discovery_engine import GroundingResult
from google.adk.integrations.discovery_engine import GroundingStatus
from google.genai import types
import pytest


def _invocation(invocation_id):
  return Invocation(
      invocation_id=invocation_id,
      user_content=types.Content(parts=[types.Part(text="question")]),
  )


def _record(collector, invocation_id, status, score=None, num_claims=1):
  collector.on_result(
      callback_context=SimpleNamespace(
          invocation_id=invocation_id, agent_name="agent"
      ),
      llm_response=None,
      grounding_result=GroundingResult(
          status=status, num_facts_evaluated=1,
          support_score=score, num_claims=num_claims,
      ),
  )


def _evaluate(collector, metric, ids, threshold=0.8):
  registry = MetricEvaluatorRegistry()
  collector.register_metrics(registry)
  evaluator = registry.get_evaluator(
      EvalMetric(metric_name=metric, threshold=threshold)
  )
  return evaluator.evaluate_invocations([_invocation(i) for i in ids])


def test_support_score_uses_registered_invocation_evidence():
  collector = _GroundingEvaluationCollector()
  _record(collector, "a", GroundingStatus.OK, 0.8)
  _record(collector, "a", GroundingStatus.OK, 1.0)
  result = _evaluate(collector, "grounding_support_score_v1", ["a"])
  assert result.overall_score == pytest.approx(0.9)
  assert result.overall_eval_status == EvalStatus.PASSED


@pytest.mark.parametrize("status", [
    GroundingStatus.API_ERROR, GroundingStatus.SKIPPED_NO_FACTS,
    GroundingStatus.REJECTED_TOO_LONG,
])
def test_unsuccessful_verification_is_not_treated_as_success(status):
  collector = _GroundingEvaluationCollector()
  _record(collector, "a", GroundingStatus.OK, 1.0)
  _record(collector, "a", status)
  support = _evaluate(collector, "grounding_support_score_v1", ["a"])
  success = _evaluate(
      collector, "grounding_verification_success_rate_v1", ["a"]
  )
  assert support.overall_score is None
  assert support.overall_eval_status == EvalStatus.FAILED
  assert success.overall_score == 0.5
  assert success.overall_eval_status == EvalStatus.FAILED


def test_missing_evidence_does_not_disappear_from_aggregate():
  collector = _GroundingEvaluationCollector()
  _record(collector, "a", GroundingStatus.OK, 1.0)
  result = _evaluate(
      collector, "grounding_support_score_v1", ["a", "missing"]
  )
  assert result.overall_score is None
  assert result.overall_eval_status == EvalStatus.FAILED
  assert result.per_invocation_results[1].score is None


def test_claim_free_response_is_not_a_support_score():
  collector = _GroundingEvaluationCollector()
  _record(collector, "a", GroundingStatus.OK, 1.0, num_claims=0)
  result = _evaluate(collector, "grounding_support_score_v1", ["a"])
  assert result.overall_score is None


def test_collectors_are_isolated():
  a = _GroundingEvaluationCollector()
  b = _GroundingEvaluationCollector()
  _record(a, "same-id", GroundingStatus.OK, 1.0)
  result = _evaluate(b, "grounding_support_score_v1", ["same-id"])
  assert result.overall_score is None
