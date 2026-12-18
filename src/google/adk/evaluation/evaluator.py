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

from abc import ABC
from collections.abc import Awaitable
from typing import Any
from typing import ClassVar

from pydantic import BaseModel

from .conversation_termination import ConversationTerminationReason
from .eval_case import ConversationScenario
from .eval_case import Invocation
from .eval_metrics import BaseCriterion
from .eval_metrics import DurationDetails
from .eval_metrics import EvalStatus as EvalStatus
from .eval_metrics import TokenUsageDetails
from .eval_rubrics import RubricScore


def _validate_invocation_lengths(
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None,
) -> None:
  """Rejects invocation lists that cannot be paired without truncation."""
  if expected_invocations is not None and len(actual_invocations) != len(
      expected_invocations
  ):
    raise ValueError(
        "actual_invocations and expected_invocations must have the same"
        f" length; got {len(actual_invocations)} and"
        f" {len(expected_invocations)}."
    )


class PerInvocationResult(BaseModel):
  """Metric evaluation score per invocation."""

  actual_invocation: Invocation
  expected_invocation: Invocation | None = None
  score: float | None = None
  eval_status: EvalStatus = EvalStatus.NOT_EVALUATED
  rationale: str | None = None
  """Judge reasoning behind the score for this invocation."""

  rubric_scores: list[RubricScore] | None = None
  token_usage_details: TokenUsageDetails | None = None
  """Per-type token counts, reported by the token usage metric."""

  duration_details: DurationDetails | None = None
  """Where the seconds went, reported by the invocation duration metric."""

  metadata: dict[str, Any] | None = None
  """Optional metric-specific structured breakdown (JSON-serializable)."""


class EvaluationResult(BaseModel):
  overall_score: float | None = None
  """Overall score, based on each invocation."""

  overall_eval_status: EvalStatus = EvalStatus.NOT_EVALUATED
  """Overall status, based on each invocation."""

  per_invocation_results: list[PerInvocationResult] = []
  """Detailed results per invocation."""

  overall_rubric_scores: list[RubricScore] | None = None
  """Overall rubric, based on each invocation."""

  overall_token_usage_details: TokenUsageDetails | None = None
  """Per-type token counts, averaged over invocations."""

  overall_duration_details: DurationDetails | None = None
  """Where the seconds went, averaged over invocations."""


class Evaluator(ABC):
  """A metrics evaluator interface."""

  criterion_type: ClassVar[type[BaseCriterion]] = BaseCriterion

  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
      termination_reason: ConversationTerminationReason | None = None,
  ) -> EvaluationResult | Awaitable[EvaluationResult]:
    """Returns EvaluationResult after performing evaluations using actual and expected invocations.

    `LocalEvalService` awaits an async implementation on the event loop and
    runs a synchronous one on a worker thread, several at once when
    `EvaluateConfig.parallelism` is above 1. A synchronous implementation
    must not mutate unsynchronized shared state, and has no running event
    loop: `asyncio.get_running_loop()` and `asyncio.ensure_future` raise
    `RuntimeError` there, so it cannot return a `Task` or `Future` tied to
    the loop.

    Args:
      actual_invocations: These are the invocations that are obtained from the
        agent under test.
      expected_invocations: An optional list of invocations, if specified,
        usually act as a benchmark/golden response. If these are specified
        usually the expectation is that the length of this list and actual
        invocation is the same.
      conversation_scenario: An optional conversation scenario for multi-turn
        conversations.
      termination_reason: Optional reason the user simulator stopped producing
        turns. Implementations that do not declare this parameter are not
        passed it by `LocalEvalService`.
    """
    raise NotImplementedError()
