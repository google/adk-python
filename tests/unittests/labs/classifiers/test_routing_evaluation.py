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

"""Tests for offline classifier routing evaluation."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

from google.adk.labs.classifiers import Answer
from google.adk.labs.classifiers import BaseClassifier
from google.adk.labs.classifiers import Binary
from google.adk.labs.classifiers import BinaryAnswer
from google.adk.labs.classifiers import Choice
from google.adk.labs.classifiers import ChoiceAnswer
from google.adk.labs.classifiers import ClassifierInput
from google.adk.labs.classifiers import ClassifierResponse
from google.adk.labs.classifiers import Question
from google.adk.labs.classifiers import RefusalAnswer
from google.adk.labs.classifiers._routing_evaluation import _DecisionStatus
from google.adk.labs.classifiers._routing_evaluation import _evaluate_routing
from google.adk.labs.classifiers._routing_evaluation import _RoutingCase
from pydantic import Field
import pytest


class _FakeClassifier(BaseClassifier):
  model: str = 'fake'
  answers: dict[str, Answer | None]
  calls: list[str] = Field(default_factory=list)

  async def classify(
      self,
      *,
      input: ClassifierInput,
      questions: Mapping[str, Question],
  ) -> ClassifierResponse:
    assert isinstance(input, str)
    self.calls.append(input)
    assert set(questions) == {'route'}
    if input == 'error':
      raise RuntimeError('private provider details')
    if input == 'cancel':
      raise asyncio.CancelledError()
    answer = self.answers[input]
    return ClassifierResponse(
        answers={} if answer is None else {'route': answer},
    )


def _choice(label):
  return ChoiceAnswer(
      choice=label, probabilities={'a': 0.2, 'b': 0.8}
  )


async def test_choice_metrics_include_unanswered_cases():
  question = Choice(criteria={'a': None, 'b': None})
  classifier = _FakeClassifier(answers={
      'correct': _choice('a'),
      'wrong': _choice('b'),
      'refusal': RefusalAnswer(),
      'missing': None,
      'invalid': _choice('other'),
      'wrong-type': BinaryAnswer(probability=0.8),
  })
  cases = [
      _RoutingCase('1', 'correct', 'a'),
      _RoutingCase('2', 'wrong', 'a'),
      _RoutingCase('3', 'refusal', 'b'),
      _RoutingCase('4', 'missing', 'b'),
      _RoutingCase('5', 'invalid', 'b'),
      _RoutingCase('6', 'wrong-type', 'b'),
      _RoutingCase('7', 'error', 'b'),
  ]
  report = await _evaluate_routing(classifier, question, cases)
  assert report.accuracy == pytest.approx(1 / 7)
  assert report.coverage == pytest.approx(2 / 7)
  assert report.refusal_rate == pytest.approx(1 / 7)
  assert report.macro_f1 == pytest.approx(1 / 3)
  assert report.confusion_matrix == {
      'a': {'a': 1, 'b': 1}, 'b': {'a': 0, 'b': 0},
  }
  assert report.per_route['a'].precision == 1.0
  assert report.per_route['a'].recall == 0.5
  assert report.per_route['b'].support == 5
  assert report.status_counts == {
      _DecisionStatus.SELECTED: 2,
      _DecisionStatus.REFUSED: 1,
      _DecisionStatus.MISSING: 1,
      _DecisionStatus.INVALID: 2,
      _DecisionStatus.ERROR: 1,
  }
  assert classifier.calls == [case.classifier_input for case in cases]
  assert 'private provider details' not in repr(report)
  assert report.mean_latency_seconds >= 0


async def test_binary_threshold_includes_equal_probability():
  classifier = _FakeClassifier(answers={
      'equal': BinaryAnswer(probability=0.6),
      'below': BinaryAnswer(probability=0.59),
  })
  report = await _evaluate_routing(
      classifier,
      Binary(),
      [
          _RoutingCase('1', 'equal', True),
          _RoutingCase('2', 'below', False),
      ],
      threshold=0.6,
  )
  assert report.accuracy == report.macro_f1 == report.coverage == 1.0
  assert [r.selected_route for r in report.records] == [True, False]


async def test_absent_label_has_zero_f1():
  classifier = _FakeClassifier(answers={'only': _choice('a')})
  report = await _evaluate_routing(
      classifier, Choice(criteria={'a': None, 'b': None}),
      [_RoutingCase('1', 'only', 'a')],
  )
  assert report.accuracy == 1.0
  assert report.macro_f1 == 0.5
  assert report.per_route['b'].support == 0


@pytest.mark.parametrize('cases', [
    [],
    [_RoutingCase('1', 'ok', 'a'), _RoutingCase('1', 'ok', 'b')],
    [_RoutingCase('1', 'ok', 'unknown')],
    [_RoutingCase('', 'ok', 'a')],
])
async def test_invalid_dataset_rejected_before_provider_call(cases):
  classifier = _FakeClassifier(answers={'ok': _choice('a')})
  with pytest.raises(ValueError):
    await _evaluate_routing(
        classifier, Choice(criteria={'a': None, 'b': None}), cases
    )
  assert not classifier.calls


@pytest.mark.parametrize('threshold', [-0.1, 1.1, float('nan')])
async def test_invalid_binary_threshold_rejected(threshold):
  classifier = _FakeClassifier(answers={})
  with pytest.raises(ValueError):
    await _evaluate_routing(
        classifier, Binary(), [_RoutingCase('1', 'x', True)],
        threshold=threshold,
    )
  assert not classifier.calls


async def test_numeric_boolean_route_rejected():
  classifier = _FakeClassifier(answers={})
  with pytest.raises(ValueError):
    await _evaluate_routing(
        classifier, Binary(), [_RoutingCase('1', 'x', 1)]
    )
  assert not classifier.calls


async def test_cancellation_propagates():
  classifier = _FakeClassifier(answers={})
  with pytest.raises(asyncio.CancelledError):
    await _evaluate_routing(
        classifier, Binary(), [_RoutingCase('1', 'cancel', True)]
    )
