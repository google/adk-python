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

"""Tests for the built-in tool trajectory F1 metric."""

from google.adk.evaluation.eval_case import IntermediateData
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import InvocationEvent
from google.adk.evaluation.eval_case import InvocationEvents
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import EvalStatus
from google.adk.evaluation.evaluator import EvaluationResult
from google.adk.evaluation.metric_evaluator_registry import MetricEvaluatorRegistry
from google.genai import types
import pytest

_METRIC = "tool_trajectory_f1"
_USER = types.Content(parts=[types.Part(text="test")])


def _turn(*calls: types.FunctionCall) -> Invocation:
  return Invocation(
      user_content=_USER,
      intermediate_data=IntermediateData(tool_uses=list(calls)),
  )


def _calls(*names: str) -> Invocation:
  return _turn(*(types.FunctionCall(name=name) for name in names))


async def _evaluate(
    actual: list[Invocation],
    expected: list[Invocation] | None,
    **options: object,
) -> EvaluationResult:
  metric = EvalMetric.model_validate({
      "metricName": _METRIC,
      "criterion": {"threshold": 0.5, **options},
  })
  evaluator = MetricEvaluatorRegistry().get_evaluator(metric)
  return await evaluator.evaluate_invocations(actual, expected)


@pytest.mark.parametrize(
    ("actual", "expected", "score"),
    [
        ((), (), 1.0),
        ((), ("a",), 0.0),
        (("a",), (), 0.0),
        (("a",), ("b",), 0.0),
        (("a",), ("a", "a"), 2 / 3),
        (("a", "a"), ("a",), 2 / 3),
        (("a", "b", "c"), ("c", "a", "b"), 2 / 3),
    ],
)
async def test_default_score_counts_each_call_once_in_order(
    actual, expected, score
):
  """A late match for c must not hide the longer ordered match a, b."""
  result = await _evaluate([_calls(*actual)], [_calls(*expected)])

  assert result.overall_score == pytest.approx(score)


@pytest.mark.parametrize(
    ("options", "score"),
    [
        ({}, 1.0),
        ({"matchMode": "name_and_args"}, 0.0),
        ({"match_mode": "name_and_required_args"}, 1.0),
    ],
)
async def test_match_mode_controls_extra_arguments(options, score):
  actual = types.FunctionCall(name="book", args={"city": "Rome", "rooms": 2})
  expected = types.FunctionCall(name="book", args={"city": "Rome"})

  result = await _evaluate([_turn(actual)], [_turn(expected)], **options)

  assert result.overall_score == score


@pytest.mark.parametrize("mode", ["name_and_args", "name_and_required_args"])
@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize(
    ("actual", "expected", "score"),
    [
        (1, True, 0.0),
        (False, 0, 0.0),
        ([1], [True], 0.0),
        ({"flags": [False]}, {"flags": [0]}, 0.0),
        (1, 1.0, 1.0),
        (True, True, 1.0),
    ],
)
async def test_argument_modes_use_json_equality(
    mode, ordered, actual, expected, score
):
  """Booleans and numbers are distinct even in nested tool arguments."""
  call = types.FunctionCall(name="search", args={"available": actual})
  reference = types.FunctionCall(name="search", args={"available": expected})

  result = await _evaluate(
      [_turn(call)], [_turn(reference)], matchMode=mode, ordered=ordered
  )

  assert result.overall_score == score


async def test_exact_arguments_can_match_only_some_calls():
  """Only the first booking has the expected parameters."""
  rome = types.FunctionCall(name="book", args={"city": "Rome"})
  paris = types.FunctionCall(name="book", args={"city": "Paris"})

  result = await _evaluate(
      [_turn(rome, paris)],
      [_turn(rome, rome)],
      matchMode="name_and_args",
      threshold=0.75,
  )

  assert result.overall_score == 0.5
  assert result.overall_eval_status == EvalStatus.FAILED


@pytest.mark.parametrize("args", [{}, {"city": "Paris"}])
async def test_required_arguments_must_be_present_and_equal(args):
  actual = types.FunctionCall(name="book", args=args)
  expected = types.FunctionCall(name="book", args={"city": "Rome"})

  result = await _evaluate(
      [_turn(actual)], [_turn(expected)], matchMode="name_and_required_args"
  )

  assert result.overall_score == 0.0


@pytest.mark.parametrize(
    ("args", "score"),
    [
        ({"filters": {"city": "Rome"}, "limit": 2}, 1.0),
        ({"filters": {"city": "Rome", "rooms": 2}}, 0.0),
    ],
)
async def test_required_arguments_allow_extra_keys_only_at_top_level(
    args, score
):
  """Nested argument values must match the reference in full."""
  actual = types.FunctionCall(name="search", args=args)
  expected = types.FunctionCall(
      name="search", args={"filters": {"city": "Rome"}}
  )

  result = await _evaluate(
      [_turn(actual)], [_turn(expected)], matchMode="name_and_required_args"
  )

  assert result.overall_score == score


@pytest.mark.parametrize(("ordered", "score"), [(True, 0.5), (False, 1.0)])
async def test_unordered_matching_can_reassign_a_repeated_call(ordered, score):
  """Only the first actual call can satisfy the second reference."""
  rome = types.FunctionCall(name="book", args={"city": "Rome"})
  paris = types.FunctionCall(name="book", args={"city": "Paris"})
  any_city = types.FunctionCall(name="book", args={})

  result = await _evaluate(
      [_turn(rome, paris)],
      [_turn(any_city, rome)],
      matchMode="name_and_required_args",
      ordered=ordered,
  )

  assert result.overall_score == score


async def test_threshold_applies_to_each_turn_and_their_mean():
  """Different trajectory lengths do not weight the case score."""
  metric = EvalMetric(metric_name=_METRIC, threshold=0.5)
  evaluator = MetricEvaluatorRegistry().get_evaluator(metric)

  result = await evaluator.evaluate_invocations(
      [_calls("a", "b"), _calls("c")],
      [_calls("a", "b"), _calls("d")],
  )

  first, second = result.per_invocation_results
  assert (first.score, first.eval_status) == (1.0, EvalStatus.PASSED)
  assert (second.score, second.eval_status) == (0.0, EvalStatus.FAILED)
  assert result.overall_score == 0.5
  assert result.overall_eval_status == EvalStatus.PASSED


async def test_event_trace_ignores_framework_confirmation_calls():
  """A confirmation request is not an additional model-selected tool."""
  event = InvocationEvent(
      author="agent",
      content=types.Content(
          parts=[
              types.Part.from_function_call(name="book", args={}),
              types.Part.from_function_call(
                  name="adk_request_confirmation", args={}
              ),
          ]
      ),
  )
  actual = Invocation(
      user_content=_USER,
      intermediate_data=InvocationEvents(invocation_events=[event]),
  )

  result = await _evaluate([actual], [_calls("book")])

  assert result.overall_score == 1.0


@pytest.mark.parametrize("expected", [None, []])
async def test_missing_references_leave_turns_unevaluated(expected):
  result = await _evaluate([_calls("a")], expected)

  assert result.overall_score is None
  assert result.overall_eval_status == EvalStatus.NOT_EVALUATED
  (turn,) = result.per_invocation_results
  assert turn.score is None
  assert turn.eval_status == EvalStatus.NOT_EVALUATED


async def test_mismatched_turn_counts_cannot_silently_drop_a_turn():
  with pytest.raises(ValueError, match="same length"):
    await _evaluate([_calls("a"), _calls("b")], [_calls("a")])


async def test_repeated_scores_at_threshold_pass_the_case():
  """Adding six scores of 0.8 naively can round the mean below 0.8."""
  result = await _evaluate(
      [_calls("search", "search", "book") for _ in range(6)],
      [_calls("search", "book") for _ in range(6)],
      threshold=0.8,
  )

  assert result.overall_score == 0.8
  assert result.overall_eval_status == EvalStatus.PASSED


@pytest.mark.parametrize(
    ("mode", "score"), [("name_only", 0.8), ("name_and_args", 0.4)]
)
async def test_unordered_pairs_count_only_compatible_calls(mode, score):
  """Reorder two names and leave a repeated call unpaired."""
  rome = types.FunctionCall(name="book", args={"city": "Rome"})
  paris = types.FunctionCall(name="book", args={"city": "Paris"})
  search = types.FunctionCall(name="search")

  result = await _evaluate(
      [_turn(rome, rome, search)],
      [_turn(search, paris)],
      matchMode=mode,
      ordered=False,
  )

  assert result.overall_score == score
