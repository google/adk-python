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

"""Offline evaluation of static Choice and Binary classifier routes.

Calls only BaseClassifier.classify; no workflow nodes or tools are executed.
The report contains labels, case IDs, aggregate metrics and timings, but not
classifier inputs, provider exception messages or credentials.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import enum
import math
import statistics
import time
from typing import TypeAlias

from ._base_classifier import BaseClassifier
from ._types import Binary
from ._types import BinaryAnswer
from ._types import Choice
from ._types import ChoiceAnswer
from ._types import ClassifierInput
from ._types import RefusalAnswer

_Route: TypeAlias = str | bool
_QUESTION_NAME = 'route'


class _DecisionStatus(enum.StrEnum):
  SELECTED = 'selected'
  REFUSED = 'refused'
  MISSING = 'missing'
  INVALID = 'invalid'
  ERROR = 'error'


@dataclass(frozen=True)
class _RoutingCase:
  case_id: str
  classifier_input: ClassifierInput
  expected_route: _Route


@dataclass(frozen=True)
class _DecisionRecord:
  case_id: str
  expected_route: _Route
  selected_route: _Route | None
  status: _DecisionStatus
  latency_seconds: float


@dataclass(frozen=True)
class _RouteMetrics:
  support: int
  precision: float
  recall: float
  f1: float


@dataclass(frozen=True)
class _RoutingReport:
  records: tuple[_DecisionRecord, ...]
  accuracy: float
  macro_f1: float
  coverage: float
  refusal_rate: float
  status_counts: dict[_DecisionStatus, int]
  confusion_matrix: dict[_Route, dict[_Route, int]]
  per_route: dict[_Route, _RouteMetrics]
  mean_latency_seconds: float


def _valid_route(route: object, labels: tuple[_Route, ...]) -> bool:
  # bool is an int subclass; never accept 0/1 as Boolean routes.
  return any(type(route) is type(label) and route == label for label in labels)


def _labels(question: Choice | Binary) -> tuple[_Route, ...]:
  if isinstance(question, Choice):
    return tuple(question.criteria)
  if isinstance(question, Binary):
    return (False, True)
  raise TypeError('Only static Choice and Binary routes are supported.')


async def _classify_case(
    classifier: BaseClassifier,
    question: Choice | Binary,
    case: _RoutingCase,
    labels: tuple[_Route, ...],
    threshold: float,
) -> _DecisionRecord:
  start = time.perf_counter()
  selected = None
  try:
    response = await classifier.classify(
        input=case.classifier_input,
        questions={_QUESTION_NAME: question},
    )
  except Exception:
    # Do not store provider error strings, which may include input data.
    # Cancellation (a BaseException) intentionally propagates.
    status = _DecisionStatus.ERROR
  else:
    answer = response.answers.get(_QUESTION_NAME)
    if answer is None:
      status = _DecisionStatus.MISSING
    elif isinstance(answer, RefusalAnswer):
      status = _DecisionStatus.REFUSED
    elif isinstance(question, Choice) and isinstance(answer, ChoiceAnswer):
      # Match ClassifierNode: route to choice, not a recomputed argmax.
      if _valid_route(answer.choice, labels):
        selected = answer.choice
        status = _DecisionStatus.SELECTED
      else:
        status = _DecisionStatus.INVALID
    elif isinstance(question, Binary) and isinstance(answer, BinaryAnswer):
      selected = answer.probability >= threshold
      status = _DecisionStatus.SELECTED
    else:
      status = _DecisionStatus.INVALID
  return _DecisionRecord(
      case_id=case.case_id,
      expected_route=case.expected_route,
      selected_route=selected,
      status=status,
      latency_seconds=time.perf_counter() - start,
  )


def _summarize(
    labels: tuple[_Route, ...], records: tuple[_DecisionRecord, ...]
) -> _RoutingReport:
  """Scores all cases, including refusals and errors, in the denominator.

  The confusion matrix contains only valid predictions. Per-route support
  includes every expected label, so missing decisions count as false
  negatives. Macro-F1 averages over all declared labels; undefined precision
  or recall is zero, including labels absent from the dataset.
  """
  matrix = {expected: dict.fromkeys(labels, 0) for expected in labels}
  support = dict.fromkeys(labels, 0)
  status_counts = dict.fromkeys(_DecisionStatus, 0)
  for record in records:
    support[record.expected_route] += 1
    status_counts[record.status] += 1
    if record.selected_route is not None:
      matrix[record.expected_route][record.selected_route] += 1

  per_route = {}
  for label in labels:
    true_positive = matrix[label][label]
    predicted = sum(matrix[expected][label] for expected in labels)
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / support[label] if support[label] else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    per_route[label] = _RouteMetrics(support[label], precision, recall, f1)
  count = len(records)
  return _RoutingReport(
      records=records,
      accuracy=sum(matrix[label][label] for label in labels) / count,
      macro_f1=statistics.mean(metric.f1 for metric in per_route.values()),
      coverage=status_counts[_DecisionStatus.SELECTED] / count,
      refusal_rate=status_counts[_DecisionStatus.REFUSED] / count,
      status_counts=status_counts,
      confusion_matrix=matrix,
      per_route=per_route,
      mean_latency_seconds=statistics.mean(r.latency_seconds for r in records),
  )


async def _evaluate_routing(
    classifier: BaseClassifier,
    question: Choice | Binary,
    cases: Sequence[_RoutingCase],
    *,
    threshold: float = 0.5,
) -> _RoutingReport:
  """Evaluates a classifier against a labeled dataset without running a graph.

  Use authorized test inputs: the classifier may call its external provider.
  Calls are sequential, one per case, and no retries are added here. The
  reported latency includes the provider call, not downstream execution.
  The caller owns the classifier and remains responsible for closing it.
  """
  labels = _labels(question)
  if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
    raise ValueError('threshold must be in [0, 1].')
  if isinstance(question, Choice) and threshold != 0.5:
    raise ValueError('threshold applies only to Binary routes.')
  # Validate the entire dataset before sending any request.
  cases = tuple(cases)
  if not cases:
    raise ValueError('At least one routing case is required.')
  seen = set()
  for case in cases:
    if not case.case_id or case.case_id in seen:
      raise ValueError('Case IDs must be nonempty and unique.')
    seen.add(case.case_id)
    if not _valid_route(case.expected_route, labels):
      raise ValueError('Expected route must be one of the declared labels.')
  records = []
  for case in cases:
    records.append(
        await _classify_case(classifier, question, case, labels, threshold)
    )
  return _summarize(labels, tuple(records))
