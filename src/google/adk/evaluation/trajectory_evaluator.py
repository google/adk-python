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
from collections import defaultdict
import logging
import statistics
from typing import ClassVar

from google.genai import types as genai_types
from pydantic import ValidationError
from typing_extensions import override

from ..utils._json_utils import json_values_equal
from ._tool_parameter_match_evaluator import max_score_assignment
from .eval_case import ConversationScenario
from .eval_case import get_all_tool_calls
from .eval_case import Invocation
from .eval_metrics import _get_metric_threshold
from .eval_metrics import EvalMetric
from .eval_metrics import ToolTrajectoryCriterion
from .eval_metrics import ToolTrajectoryF1Criterion
from .evaluator import _validate_invocation_lengths
from .evaluator import EvalStatus
from .evaluator import EvaluationResult
from .evaluator import Evaluator
from .evaluator import PerInvocationResult

logger = logging.getLogger("google_adk." + __name__)


class TrajectoryEvaluator(Evaluator):
  """Evaluates tool use trajectories for accuracy.

  This evaluator compares the sequence of tools called by the agent against a
  list of expected calls and computes an average score based on one of the match
  types: `EXACT`, `IN_ORDER`, or `ANY_ORDER`.

  For each invocation being evaluated, this evaluator compares the list of
  tool calls produced by the agent with the list of expected tool calls using
  one of three match types. If the tool calls match based on the selected match
  type, a score of 1.0 is awarded for that invocation, otherwise the score is
  0.0. The final value is the average of these scores across all
  invocations in the eval case.

  The comparison can be done using one of following match types:
    - `EXACT`: Requires a perfect match between the actual and expected tool
      calls, with no extra or missing tool calls.
    - `IN_ORDER`: Requires all tool calls from the expected list to be present
      in the actual list, in the same order, but allows for other tool calls
      to appear in between.
    - `ANY_ORDER`: Requires all tool calls from the expected list to be
      present in the actual list, in any order, and allows for other tool
      calls to appear in between.
  """

  criterion_type: ClassVar[type[ToolTrajectoryCriterion]] = (
      ToolTrajectoryCriterion
  )

  def __init__(
      self,
      threshold: float | None = None,
      eval_metric: EvalMetric | None = None,
  ):
    if threshold is not None and eval_metric:
      raise ValueError(
          "Either eval_metric should be specified or threshold should be"
          " specified."
      )

    if eval_metric and eval_metric.criterion:
      try:
        criterion = TrajectoryEvaluator.criterion_type.model_validate(
            eval_metric.criterion.model_dump()
        )
        self._threshold = criterion.threshold
        self._match_type = criterion.match_type
        self._ignore_args = criterion.ignore_args
      except ValidationError as e:
        expected_criterion_type_error = ValueError(
            f"`{eval_metric.metric_name}` metric expects a criterion of type"
            f" `{TrajectoryEvaluator.criterion_type}`."
        )
        raise expected_criterion_type_error from e
    elif eval_metric:
      self._threshold = _get_metric_threshold(eval_metric)
      self._match_type = ToolTrajectoryCriterion.MatchType.EXACT
      self._ignore_args = False
    else:
      if threshold is None:
        raise ValueError("A trajectory evaluation threshold is required.")
      self._threshold = threshold
      self._match_type = ToolTrajectoryCriterion.MatchType.EXACT
      self._ignore_args = False

  @override
  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    """Returns EvaluationResult after performing evaluations using actual and expected invocations."""
    if expected_invocations is None:
      raise ValueError("expected_invocations is needed by this metric.")
    _validate_invocation_lengths(actual_invocations, expected_invocations)
    del conversation_scenario  # not supported for per-invocation evaluation.

    total_tool_use_accuracy = 0.0
    num_invocations = 0
    per_invocation_results = []

    for actual, expected in zip(
        actual_invocations, expected_invocations, strict=True
    ):
      tool_use_accuracy = self._calculate_tool_use_accuracy(actual, expected)
      per_invocation_results.append(
          PerInvocationResult(
              actual_invocation=actual,
              expected_invocation=expected,
              score=tool_use_accuracy,
              eval_status=self._get_eval_status(tool_use_accuracy),
          )
      )
      total_tool_use_accuracy += tool_use_accuracy
      num_invocations += 1

    if per_invocation_results:
      overall_score = total_tool_use_accuracy / num_invocations
      return EvaluationResult(
          overall_score=overall_score,
          overall_eval_status=self._get_eval_status(overall_score),
          per_invocation_results=per_invocation_results,
      )

    return EvaluationResult()

  def _calculate_tool_use_accuracy(
      self,
      actual_invocation: Invocation,
      expected_invocation: Invocation,
  ) -> float:
    """Calculates tool use accuracy for a single invocation."""
    actual_tool_uses = get_all_tool_calls(actual_invocation.intermediate_data)
    expected_tool_uses = get_all_tool_calls(
        expected_invocation.intermediate_data
    )

    tool_use_match_status = False
    if self._match_type == ToolTrajectoryCriterion.MatchType.EXACT:
      tool_use_match_status = self._are_tool_calls_exact_match(
          actual_tool_uses, expected_tool_uses
      )
    elif self._match_type == ToolTrajectoryCriterion.MatchType.IN_ORDER:
      tool_use_match_status = self._are_tool_calls_in_order_match(
          actual_tool_uses, expected_tool_uses
      )
    elif self._match_type == ToolTrajectoryCriterion.MatchType.ANY_ORDER:
      tool_use_match_status = self._are_tool_calls_any_order_match(
          actual_tool_uses, expected_tool_uses
      )
    else:
      raise ValueError(f"Unsupported match type {self._match_type}")

    return 1.0 if tool_use_match_status else 0.0

  def _are_tool_calls_in_order_match(
      self,
      actual_tool_calls: list[genai_types.FunctionCall],
      expected_tool_calls: list[genai_types.FunctionCall],
  ) -> bool:
    """Checks if expected tool calls appear in actual tool calls in order.

    This method implements IN_ORDER match type. It allows for additional
    tool calls in actual_tool_calls, as long as all expected tool calls are
    present in the same order.

    Args:
      actual_tool_calls: A list of tool calls that actually happened.
      expected_tool_calls: A list of tool calls that were expected to happen.

    Returns:
      True if actual tool calls match expected tool calls in order,
      False otherwise.
    """
    if not expected_tool_calls:
      return True
    if not actual_tool_calls and expected_tool_calls:
      return False

    expected_it = iter(expected_tool_calls)
    try:
      current_expected = next(expected_it)
      for actual in actual_tool_calls:
        if self._are_tool_calls_equal(actual, current_expected):
          current_expected = next(expected_it)
    except StopIteration:
      return True

    return False

  def _are_tool_calls_any_order_match(
      self,
      actual_tool_calls: list[genai_types.FunctionCall],
      expected_tool_calls: list[genai_types.FunctionCall],
  ) -> bool:
    """Checks if expected tool calls appear in actual tool calls in any order.

    This method implements ANY_ORDER match type. It allows for additional
    tool calls in actual_tool_calls, as long as all expected tool calls are
    present.

    Args:
      actual_tool_calls: A list of tool calls that actually happened.
      expected_tool_calls: A list of tool calls that were expected to happen.

    Returns:
      True if actual tool calls contain all expected tool calls,
      False otherwise.
    """
    if not expected_tool_calls:
      return True
    if not actual_tool_calls and expected_tool_calls:
      return False

    actual_tool_calls_copy = list(actual_tool_calls)
    for expected in expected_tool_calls:
      found = False
      for i, actual in enumerate(actual_tool_calls_copy):
        if self._are_tool_calls_equal(actual, expected):
          actual_tool_calls_copy.pop(i)
          found = True
          break
      if not found:
        return False
    return True

  def _are_tool_calls_exact_match(
      self,
      actual_tool_calls: list[genai_types.FunctionCall],
      expected_tool_calls: list[genai_types.FunctionCall],
  ) -> bool:
    """Checks if actual tool calls exactly match expected tool calls.

    This method implements EXACT match type. It requires that
    actual_tool_calls and expected_tool_calls have the same tool calls in
    the same order, with no extra or missing tool calls.

    Args:
      actual_tool_calls: A list of tool calls that actually happened.
      expected_tool_calls: A list of tool calls that were expected to happen.

    Returns:
      True if actual tool calls exactly match expected tool calls,
      False otherwise.
    """
    if len(actual_tool_calls) != len(expected_tool_calls):
      return False

    for actual, expected in zip(
        actual_tool_calls, expected_tool_calls, strict=True
    ):
      if not self._are_tool_calls_equal(actual, expected):
        return False

    return True

  def _are_tool_calls_equal(
      self,
      actual_tool_call: genai_types.FunctionCall,
      expected_tool_call: genai_types.FunctionCall,
  ) -> bool:
    """Checks if two tool calls have the same name and, unless ignored, args.

    A call without arguments can have `args` set to None or to an empty dict,
    depending on the model integration and on how the eval case was written,
    so the two compare equal.
    """
    if actual_tool_call.name != expected_tool_call.name:
      return False
    return self._ignore_args or (actual_tool_call.args or {}) == (
        expected_tool_call.args or {}
    )

  def _get_eval_status(self, score: float) -> EvalStatus:
    return EvalStatus.PASSED if score >= self._threshold else EvalStatus.FAILED


class ToolTrajectoryF1Evaluator(Evaluator):
  """Scores each invocation by the F1 of one-to-one tool call matches."""

  criterion_type: ClassVar[type[ToolTrajectoryF1Criterion]] = (
      ToolTrajectoryF1Criterion
  )

  def __init__(self, *, eval_metric: EvalMetric):
    self._criterion = (
        self.criterion_type.model_validate(eval_metric.criterion.model_dump())
        if eval_metric.criterion is not None
        else self.criterion_type(threshold=_get_metric_threshold(eval_metric))
    )

  @override
  async def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    """Returns the mean F1 across turns, or no score without references."""
    del conversation_scenario
    if not expected_invocations:
      return EvaluationResult(
          per_invocation_results=[
              PerInvocationResult(actual_invocation=turn)
              for turn in actual_invocations
          ]
      )
    _validate_invocation_lengths(actual_invocations, expected_invocations)

    results = []
    scores = []
    for actual, expected in zip(
        actual_invocations, expected_invocations, strict=True
    ):
      score = await asyncio.to_thread(
          self._score,
          get_all_tool_calls(actual.intermediate_data),
          get_all_tool_calls(expected.intermediate_data),
      )
      scores.append(score)
      results.append(
          PerInvocationResult(
              actual_invocation=actual,
              expected_invocation=expected,
              score=score,
              eval_status=self._status(score),
          )
      )

    mean = statistics.mean(scores)
    return EvaluationResult(
        overall_score=mean,
        overall_eval_status=self._status(mean),
        per_invocation_results=results,
    )

  def _status(self, score: float) -> EvalStatus:
    if score >= self._criterion.threshold:
      return EvalStatus.PASSED
    return EvalStatus.FAILED

  def _matches(
      self, actual: genai_types.FunctionCall, expected: genai_types.FunctionCall
  ) -> bool:
    if actual.name != expected.name:
      return False
    if self._criterion.match_mode == "name_only":
      return True
    actual_args = actual.args or {}
    expected_args = expected.args or {}
    if self._criterion.match_mode == "name_and_args":
      return json_values_equal(actual_args, expected_args)
    return all(
        key in actual_args and json_values_equal(actual_args[key], value)
        for key, value in expected_args.items()
    )

  def _score(
      self,
      actual: list[genai_types.FunctionCall],
      expected: list[genai_types.FunctionCall],
  ) -> float:
    if not actual or not expected:
      return 1.0 if not actual and not expected else 0.0
    matches = (
        self._ordered_matches(actual, expected)
        if self._criterion.ordered
        else self._unordered_matches(actual, expected)
    )
    return 2 * matches / (len(actual) + len(expected))

  def _ordered_matches(
      self,
      actual: list[genai_types.FunctionCall],
      expected: list[genai_types.FunctionCall],
  ) -> int:
    """Counts the longest common subsequence using one previous row."""
    previous = [0] * (len(expected) + 1)
    for call in actual:
      current = [0]
      for j, reference in enumerate(expected):
        if self._matches(call, reference):
          current.append(previous[j] + 1)
        else:
          current.append(max(current[-1], previous[j + 1]))
      previous = current
    return previous[-1]

  def _unordered_matches(
      self,
      actual: list[genai_types.FunctionCall],
      expected: list[genai_types.FunctionCall],
  ) -> int:
    """Finds the most disjoint matching pairs within each tool name."""
    actual_by_name = defaultdict(list)
    expected_by_name = defaultdict(list)
    for call in actual:
      actual_by_name[call.name].append(call)
    for call in expected:
      expected_by_name[call.name].append(call)

    matches = 0
    for name in actual_by_name.keys() & expected_by_name.keys():
      calls = actual_by_name[name]
      references = expected_by_name[name]
      if self._criterion.match_mode == "name_only":
        matches += min(len(calls), len(references))
        continue
      # A call may match several references with different required arguments.
      # Assign the pairs together so an early choice cannot block a later match.
      scores = [
          [float(self._matches(call, ref)) for ref in references]
          for call in calls
      ]
      matches += sum(1 for i, j in max_score_assignment(scores) if scores[i][j])
    return matches
