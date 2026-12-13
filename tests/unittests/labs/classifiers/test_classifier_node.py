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

"""Tests for ClassifierNode."""

from __future__ import annotations

from collections.abc import Mapping
import datetime
import enum
import json
from typing import Any

from google.adk.events.event import Event
from google.adk.labs.classifiers import Answer
from google.adk.labs.classifiers import BaseClassifier
from google.adk.labs.classifiers import Binary
from google.adk.labs.classifiers import BinaryAnswer
from google.adk.labs.classifiers import Choice
from google.adk.labs.classifiers import ChoiceAnswer
from google.adk.labs.classifiers import ClassifierInput
from google.adk.labs.classifiers import ClassifierNode
from google.adk.labs.classifiers import ClassifierResponse
from google.adk.labs.classifiers import Question
from google.adk.labs.classifiers import RefusalAnswer
from google.adk.labs.classifiers import Score
from google.adk.labs.classifiers import ScoreAnswer
from google.adk.utils._client_labels_utils import classifier_client_label
from google.adk.utils._client_labels_utils import get_client_labels
from google.adk.workflow import BaseNode
from google.adk.workflow import DEFAULT_ROUTE
from google.adk.workflow import START
from google.adk.workflow import Workflow
from google.adk.workflow._errors import WorkflowDataError
from google.genai import types
from pydantic import BaseModel
from pydantic import Field
from pydantic import ValidationError
import pytest

from ...workflow.workflow_testing_utils import InputCapturingNode
from ...workflow.workflow_testing_utils import run_workflow
from ...workflow.workflow_testing_utils import TestingNode

_TRIAGE = Choice(
    instructions='Route this ticket.',
    criteria={'billing': 'Invoices or refunds', 'technical': 'Bugs'},
)


class _FixedClassifier(BaseClassifier):
  """Returns the same answer to every question and records each call."""

  model: str = 'fixed'
  answer: Answer | None
  calls: list[dict[str, Any]] = Field(default_factory=list)

  async def classify(
      self,
      *,
      input: ClassifierInput,
      questions: Mapping[str, Question],
  ) -> ClassifierResponse:
    self.calls.append({
        'input': input,
        'questions': dict(questions),
        'client_labels': get_client_labels(),
    })
    answers = {} if self.answer is None else {n: self.answer for n in questions}
    return ClassifierResponse(model_version=self.model, answers=answers)


def _choice(label: str) -> ChoiceAnswer:
  return ChoiceAnswer(
      choice=label,
      probabilities={'billing': 0.9, 'technical': 0.1}
      if label == 'billing'
      else {'billing': 0.1, 'technical': 0.9},
  )


def _triage_node(answer: Answer | None, **kwargs: Any) -> ClassifierNode:
  return ClassifierNode(
      name='triage',
      classifier=_FixedClassifier(answer=answer),
      question=_TRIAGE,
      **kwargs,
  )


def _workflow_from(source: TestingNode, node: ClassifierNode) -> Workflow:
  """START -> source -> node, with every route of node going to one sink."""
  return Workflow(
      name='wf',
      edges=[
          (START, source),
          (source, node),
          (node, InputCapturingNode(name='sink')),
      ],
  )


async def test_choice_routes_to_chosen_label_and_passes_input_through():
  """A Choice routes to the chosen label and forwards the unchanged input."""
  node = _triage_node(_choice('technical'))
  billing = InputCapturingNode(name='billing')
  technical = InputCapturingNode(name='technical')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': billing, 'technical': technical}),
      ],
  )

  await run_workflow(wf, message='The API returns 500')

  assert billing.received_inputs == []
  assert len(technical.received_inputs) == 1
  received = technical.received_inputs[0]
  assert isinstance(received, types.Content)
  assert received.parts[0].text == 'The API returns 500'
  call = node.classifier.calls[0]
  assert call['input'] == received
  assert call['questions'] == {'route': _TRIAGE}


@pytest.mark.parametrize(
    ('probability', 'expected_route'),
    [(0.7, True), (0.6, True), (0.59, False)],
)
async def test_binary_routes_on_threshold(probability, expected_route):
  """A Binary routes True at or above the threshold, False below it."""
  node = ClassifierNode(
      name='gate',
      classifier=_FixedClassifier(answer=BinaryAnswer(probability=probability)),
      question=Binary(instructions='Is this risky?'),
      threshold=0.6,
  )
  yes = InputCapturingNode(name='yes')
  no = InputCapturingNode(name='no')
  wf = Workflow(
      name='wf', edges=[(START, node), (node, {True: yes, False: no})]
  )

  await run_workflow(wf)

  assert len(yes.received_inputs) == expected_route
  assert len(no.received_inputs) == (not expected_route)


async def test_labels_classifier_calls_with_the_classifier_kind():
  """Requests a custom classifier sends carry the "custom" client label."""
  node = _triage_node(_choice('billing'))
  billing = InputCapturingNode(name='billing')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': billing, DEFAULT_ROUTE: billing}),
      ],
  )

  await run_workflow(wf)

  assert node.classifier.calls[0]['client_labels'][-1] == (
      classifier_client_label('custom')
  )
  assert classifier_client_label('custom') not in get_client_labels()


async def test_answer_key_stores_answer_in_state():
  """answer_key stores the full answer in session state."""
  node = _triage_node(_choice('billing'), answer_key='triage_answer')
  billing = InputCapturingNode(name='billing')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': billing, DEFAULT_ROUTE: billing}),
      ],
  )

  _, ss, session = await run_workflow(wf)

  stored = await ss.get_session(
      app_name=session.app_name, user_id=session.user_id, session_id=session.id
  )
  assert stored.state['triage_answer'] == _choice('billing').model_dump()


async def test_no_answer_key_leaves_state_untouched():
  """Without answer_key, the node writes nothing to state."""
  node = _triage_node(_choice('billing'))
  billing = InputCapturingNode(name='billing')
  technical = InputCapturingNode(name='technical')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': billing, 'technical': technical}),
      ],
  )

  _, ss, session = await run_workflow(wf)

  stored = await ss.get_session(
      app_name=session.app_name, user_id=session.user_id, session_id=session.id
  )
  assert stored.state == {}


class _Ticket(BaseModel):
  subject: str


async def test_model_input_is_classified_as_dict():
  """A model input is classified as a dict and forwarded as the model."""
  node = _triage_node(_choice('billing'))
  source = TestingNode(name='src', output=_Ticket(subject='x'))
  billing = InputCapturingNode(name='billing')
  wf = Workflow(
      name='wf',
      edges=[
          (START, source),
          (source, node),
          (node, {'billing': billing, DEFAULT_ROUTE: billing}),
      ],
  )

  await run_workflow(wf)

  assert node.classifier.calls[0]['input'] == {'subject': 'x'}
  assert billing.received_inputs == [_Ticket(subject='x')]


async def test_model_input_is_dumped_json_safe():
  """Enums and dates in a model input reach the classifier as JSON values."""

  class Kind(enum.Enum):
    BUG = 'bug'

  class Ticket(BaseModel):
    kind: Kind
    opened: datetime.date

  node = _triage_node(_choice('billing'))
  source = TestingNode(
      name='src',
      output=Ticket(kind=Kind.BUG, opened=datetime.date(2026, 1, 2)),
  )

  await run_workflow(_workflow_from(source, node))

  classifier_input = node.classifier.calls[0]['input']
  assert classifier_input == {'kind': 'bug', 'opened': '2026-01-02'}
  json.dumps(classifier_input)


def test_model_dump_keeps_classifier_subclass_fields():
  """model_dump keeps the fields of the classifier's subclass."""
  node = _triage_node(_choice('billing'))

  assert node.model_dump()['classifier']['answer'] == (
      _choice('billing').model_dump()
  )


@pytest.mark.parametrize(
    ('answer', 'match'),
    [
        (None, 'returned no answer'),
        (_choice('billing').model_copy(update={'choice': 'sales'}), 'sales'),
        (BinaryAnswer(probability=0.5), 'binary answer to a choice question'),
        (
            ScoreAnswer(score=1.0, probabilities={0: 0.0, 1: 1.0}),
            'score answer to a choice question',
        ),
        (RefusalAnswer(), 'declined to answer'),
    ],
)
async def test_unusable_answer_raises(answer, match):
  """An answer that cannot pick a route fails the run."""
  node = _triage_node(answer)
  source = TestingNode(name='src', output='x')

  with pytest.raises(WorkflowDataError, match=match):
    await run_workflow(_workflow_from(source, node))


async def test_missing_input_raises():
  """A node with no input to classify fails the run."""
  node = _triage_node(_choice('billing'))
  source = TestingNode(name='src', route='go')
  wf = Workflow(
      name='wf',
      edges=[
          (START, source),
          (source, {'go': node}),
          (node, InputCapturingNode(name='sink')),
      ],
  )

  with pytest.raises(WorkflowDataError, match='no input'):
    await run_workflow(wf)


def test_edge_for_unknown_route_fails_validation():
  """An edge for a route the node never emits fails graph validation."""
  node = _triage_node(_choice('billing'))
  a = InputCapturingNode(name='a')
  b = InputCapturingNode(name='b')

  with pytest.raises(ValidationError, match=r"never emits: \['biling'\]"):
    Workflow(
        name='wf',
        edges=[(START, node), (node, {'biling': a, 'technical': b})],
    )


def test_label_without_edge_fails_validation():
  """A label with no edge fails graph validation."""
  node = _triage_node(_choice('billing'))
  a = InputCapturingNode(name='a')

  with pytest.raises(
      ValidationError, match=r"no edge for routes \['technical'\]"
  ):
    Workflow(name='wf', edges=[(START, node), (node, {'billing': a})])


def test_binary_string_routes_fail_validation():
  """A Binary node's routes are bools, so string routes fail validation."""
  node = ClassifierNode(
      name='gate',
      classifier=_FixedClassifier(answer=BinaryAnswer(probability=1.0)),
      question=Binary(),
  )
  a = InputCapturingNode(name='a')
  b = InputCapturingNode(name='b')

  with pytest.raises(ValidationError, match='never emits'):
    Workflow(name='wf', edges=[(START, node), (node, {'true': a, 'false': b})])


def test_default_route_covers_missing_labels():
  """A DEFAULT_ROUTE edge covers labels without their own edge."""
  node = _triage_node(_choice('billing'))
  a = InputCapturingNode(name='a')
  b = InputCapturingNode(name='b')

  Workflow(
      name='wf', edges=[(START, node), (node, {'billing': a, DEFAULT_ROUTE: b})]
  )


def test_unrouted_edge_covers_missing_labels():
  """An unrouted edge covers labels without their own edge."""
  node = _triage_node(_choice('billing'))
  a = InputCapturingNode(name='a')
  b = InputCapturingNode(name='b')

  Workflow(
      name='wf',
      edges=[(START, node), (node, {'billing': a}), (node, b)],
  )


def test_unrouted_edges_skip_validation():
  """A node with only unrouted edges skips route validation."""
  node = _triage_node(_choice('billing'))
  a = InputCapturingNode(name='a')

  Workflow(name='wf', edges=[(START, node, a)])


def test_score_question_is_rejected():
  """A Score question cannot pick a route, so the node rejects it."""
  with pytest.raises(ValidationError):
    ClassifierNode(
        name='rate',
        classifier=_FixedClassifier(answer=None),
        question={'type': 'score', 'criteria': ['low', 'high']},
    )


def test_threshold_with_choice_question_is_rejected():
  """threshold has no effect on a Choice, so setting it is an error."""
  with pytest.raises(ValidationError, match='only applies to Binary'):
    _triage_node(_choice('billing'), threshold=0.8)


# --- Several questions in one call ---

_URGENT = Binary(instructions='Is this an outage?')
_FRUSTRATION = Score(
    instructions='How frustrated is the customer?',
    criteria=['Calm', 'Angry'],
)


class _MappedClassifier(BaseClassifier):
  """Answers each question with the answer under its name."""

  model: str = 'mapped'
  answers: dict[str, Answer]
  calls: list[dict[str, Question]] = Field(default_factory=list)

  async def classify(
      self,
      *,
      input: ClassifierInput,
      questions: Mapping[str, Question],
  ) -> ClassifierResponse:
    self.calls.append(dict(questions))
    return ClassifierResponse(
        answers={n: a for n, a in self.answers.items() if n in questions}
    )


def _urgent(probability: float) -> BinaryAnswer:
  return BinaryAnswer(probability=probability)


_TRIAGE_ANSWERS = {
    'department': _choice('technical'),
    'urgent': _urgent(0.9),
    'frustration': ScoreAnswer(score=1.0, probabilities={0: 0.0, 1: 1.0}),
}


def _triage_questions_node(**kwargs: Any) -> ClassifierNode:
  kwargs.setdefault('classifier', _MappedClassifier(answers=_TRIAGE_ANSWERS))
  return ClassifierNode(
      name='triage',
      questions={
          'department': _TRIAGE,
          'urgent': _URGENT,
          'frustration': _FRUSTRATION,
      },
      **kwargs,
  )


async def test_questions_share_one_call_and_route_question_routes():
  """All questions go in one call; route_question picks the route."""
  node = _triage_questions_node(
      route_question='department', answer_key='triage_answers'
  )
  billing = InputCapturingNode(name='billing')
  technical = InputCapturingNode(name='technical')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': billing, 'technical': technical}),
      ],
  )

  _, ss, session = await run_workflow(wf, message='The API is down')

  assert node.classifier.calls == [{
      'department': _TRIAGE,
      'urgent': _URGENT,
      'frustration': _FRUSTRATION,
  }]
  assert billing.received_inputs == []
  assert technical.received_inputs[0].parts[0].text == 'The API is down'
  stored = await ss.get_session(
      app_name=session.app_name, user_id=session.user_id, session_id=session.id
  )
  assert stored.state['triage_answers'] == {
      name: answer.model_dump(mode='json')
      for name, answer in _TRIAGE_ANSWERS.items()
  }
  assert (
      json.loads(json.dumps(stored.state['triage_answers']))
      == stored.state['triage_answers']
  )


async def test_binary_route_question_uses_threshold():
  """A Binary route question routes True at or above the threshold."""
  node = _triage_questions_node(
      classifier=_MappedClassifier(
          answers={**_TRIAGE_ANSWERS, 'urgent': _urgent(0.65)}
      ),
      route_question='urgent',
      threshold=0.7,
  )
  yes = InputCapturingNode(name='yes')
  no = InputCapturingNode(name='no')
  wf = Workflow(
      name='wf', edges=[(START, node), (node, {True: yes, False: no})]
  )

  await run_workflow(wf)

  assert yes.received_inputs == []
  assert len(no.received_inputs) == 1


async def test_questions_without_a_router_only_store_answers():
  """Without route_question or route_fn, the node only stores answers."""
  node = _triage_questions_node(answer_key='triage_answers')
  sink = InputCapturingNode(name='sink')
  wf = Workflow(name='wf', edges=[(START, node, sink)])

  _, ss, session = await run_workflow(wf)

  assert len(sink.received_inputs) == 1
  stored = await ss.get_session(
      app_name=session.app_name, user_id=session.user_id, session_id=session.id
  )
  assert set(stored.state['triage_answers']) == set(_TRIAGE_ANSWERS)


async def test_route_fn_combines_answers():
  """route_fn can route on several answers at once."""

  def pick(response: ClassifierResponse, ctx: Any) -> str:
    del ctx
    department = response.answers['department'].choice
    if department == 'technical' and (
        response.answers['urgent'].probability >= 0.7
    ):
      return 'page_oncall'
    return department

  node = _triage_questions_node(
      route_fn=pick, routes={'billing', 'technical', 'page_oncall'}
  )
  page = InputCapturingNode(name='page')
  rest = InputCapturingNode(name='rest')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'page_oncall': page, 'billing': rest, 'technical': rest}),
      ],
  )

  await run_workflow(wf)

  assert len(page.received_inputs) == 1
  assert rest.received_inputs == []


async def test_route_fn_none_takes_the_default_route():
  """route_fn returning None, e.g. on a refusal, takes DEFAULT_ROUTE."""
  node = _triage_questions_node(
      classifier=_MappedClassifier(
          answers={**_TRIAGE_ANSWERS, 'department': RefusalAnswer()}
      ),
      route_fn=lambda response, ctx: (
          None
          if isinstance(response.answers['department'], RefusalAnswer)
          else response.answers['department'].choice
      ),
  )
  billing = InputCapturingNode(name='billing')
  human = InputCapturingNode(name='human')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': billing, DEFAULT_ROUTE: human}),
      ],
  )

  await run_workflow(wf)

  assert billing.received_inputs == []
  assert len(human.received_inputs) == 1


async def test_async_route_fn_can_fan_out_to_several_routes():
  """An async route_fn can return a list of routes to follow."""

  class _Sink(BaseNode):
    """Records its input and produces no output, so two can be terminal."""

    received: list[Any] = Field(default_factory=list)

    async def _run_impl(self, *, ctx, node_input):
      self.received.append(node_input)
      return
      yield

  async def pick(response: ClassifierResponse, ctx: Any) -> list[str]:
    del response, ctx
    return ['billing', 'technical']

  node = _triage_questions_node(route_fn=pick, routes={'billing', 'technical'})
  billing = _Sink(name='billing')
  technical = _Sink(name='technical')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': billing, 'technical': technical}),
      ],
  )

  await run_workflow(wf)

  assert len(billing.received) == 1
  assert len(technical.received) == 1


@pytest.mark.parametrize(
    ('route', 'match'),
    [('sales', 'not one of its routes'), (1.5, 'a route is a bool')],
)
async def test_route_fn_bad_route_raises(route, match):
  """A route_fn route outside routes, or of a bad type, fails the run."""
  node = _triage_questions_node(
      route_fn=lambda response, ctx: route, routes={'billing', 'technical'}
  )
  wf = Workflow(
      name='wf',
      edges=[
          (START, node),
          (node, {'billing': InputCapturingNode(name='billing')}),
          (node, {'technical': InputCapturingNode(name='technical')}),
      ],
  )

  with pytest.raises(WorkflowDataError, match=match):
    await run_workflow(wf)


def _load_bookings(node_input: str):
  return Event(output=node_input, state={'bookings': ['FR1', 'FR2']})


async def _booking_questions(ctx: Any) -> dict[str, Question]:
  return {
      'booking': Choice(
          instructions='Which booking is the user asking about?',
          criteria={booking: None for booking in ctx.state['bookings']},
      ),
      'urgent': _URGENT,
  }


async def test_questions_callable_builds_questions_from_state():
  """A questions callable builds labels from session state on each run."""
  classifier = _MappedClassifier(
      answers={
          'booking': ChoiceAnswer(
              choice='FR2', probabilities={'FR1': 0.2, 'FR2': 0.8}
          ),
          'urgent': _urgent(0.1),
      }
  )
  node = ClassifierNode(
      name='which_booking',
      classifier=classifier,
      questions=_booking_questions,
      route_question='booking',
      routes={'FR1', 'FR2'},
  )
  fr1 = InputCapturingNode(name='fr1')
  fr2 = InputCapturingNode(name='fr2')
  wf = Workflow(
      name='wf',
      edges=[
          (START, _load_bookings, node),
          (node, {'FR1': fr1, 'FR2': fr2}),
      ],
  )

  await run_workflow(wf)

  assert list(classifier.calls[0]['booking'].criteria) == ['FR1', 'FR2']
  assert fr1.received_inputs == []
  assert len(fr2.received_inputs) == 1


async def test_route_question_outside_routes_raises():
  """A callable's route question label outside routes fails the run."""
  node = ClassifierNode(
      name='which_booking',
      classifier=_MappedClassifier(
          answers={
              'booking': ChoiceAnswer(
                  choice='FR2', probabilities={'FR1': 0.2, 'FR2': 0.8}
              )
          }
      ),
      questions=_booking_questions,
      route_question='booking',
      routes={'FR1'},
  )
  wf = Workflow(
      name='wf',
      edges=[
          (START, _load_bookings, node),
          (node, {'FR1': InputCapturingNode(name='fr1')}),
      ],
  )

  with pytest.raises(WorkflowDataError, match='not one of its routes'):
    await run_workflow(wf)


@pytest.mark.parametrize(
    ('built', 'route_question', 'match'),
    [
        ({}, None, 'returned no questions'),
        ({'q': 'nope'}, None, 'did not return'),
        ({'q': _FRUSTRATION}, 'q', 'cannot pick a route'),
        ({'q': _TRIAGE}, 'other', 'have no route_question'),
    ],
)
async def test_questions_callable_bad_result_raises(
    built, route_question, match
):
  """A questions callable must return questions the node can route on."""
  classifier = _MappedClassifier(answers={})
  node = ClassifierNode(
      name='triage',
      classifier=classifier,
      questions=lambda ctx: built,
      route_question=route_question,
  )
  source = TestingNode(name='src', output='x')

  with pytest.raises(WorkflowDataError, match=match):
    await run_workflow(_workflow_from(source, node))
  assert classifier.calls == []


async def test_questions_callable_binary_with_threshold_is_accepted():
  """A questions callable with route_question and threshold works."""
  node = ClassifierNode(
      name='gate',
      classifier=_MappedClassifier(answers={'urgent': _urgent(0.65)}),
      questions=lambda ctx: {'urgent': _URGENT},
      route_question='urgent',
      routes={True, False},
      threshold=0.7,
  )
  yes = InputCapturingNode(name='yes')
  no = InputCapturingNode(name='no')
  wf = Workflow(
      name='wf', edges=[(START, node), (node, {True: yes, False: no})]
  )

  await run_workflow(wf)

  assert yes.received_inputs == []
  assert len(no.received_inputs) == 1


async def test_questions_callable_choice_with_threshold_raises():
  """Setting threshold raises if a callable returns a Choice route."""
  classifier = _MappedClassifier(answers={'department': _choice('billing')})
  node = ClassifierNode(
      name='triage',
      classifier=classifier,
      questions=lambda ctx: {'department': _TRIAGE},
      route_question='department',
      threshold=0.7,
  )
  source = TestingNode(name='src', output='x')

  with pytest.raises(WorkflowDataError, match='only applies to Binary'):
    await run_workflow(_workflow_from(source, node))
  assert classifier.calls == []


def test_question_allows_empty_answer_key():
  """question keeps accepting answer_key='' for compatibility."""
  node = _triage_node(_choice('billing'), answer_key='')
  assert node.answer_key == ''


_FIXED = _MappedClassifier(answers={})


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({}, 'exactly one of question and questions'),
        (
            {'question': _TRIAGE, 'questions': {'q': _TRIAGE}},
            'exactly one of question and questions',
        ),
        ({'questions': {}}, 'at least one question'),
        (
            {'question': _TRIAGE, 'route_fn': lambda response, ctx: None},
            'route_fn only applies to questions',
        ),
        (
            {
                'questions': {'q': _TRIAGE},
                'route_fn': lambda response, ctx: None,
                'routes': set(),
            },
            'routes cannot be empty',
        ),
        (
            {'questions': {'q': _URGENT}, 'threshold': 0.7},
            'only applies to Binary',
        ),
        (
            {
                'questions': {'q': _TRIAGE},
                'route_question': 'q',
                'route_fn': lambda response, ctx: None,
            },
            'at most one of route_question and route_fn',
        ),
        (
            {'question': _TRIAGE, 'route_question': 'q'},
            'route_question only applies to questions',
        ),
        ({'question': _TRIAGE, 'routes': {'billing'}}, 'routes only applies'),
        (
            {'questions': {'q': _TRIAGE}, 'route_question': 'other'},
            'is not one of the questions',
        ),
        (
            {'questions': {'q': _FRUSTRATION}, 'route_question': 'q'},
            'cannot pick a route',
        ),
        (
            {
                'questions': {'q': _URGENT},
                'route_fn': lambda response, ctx: None,
                'threshold': 0.7,
            },
            'only applies to Binary',
        ),
        (
            {
                'questions': {'q': _TRIAGE},
                'route_question': 'q',
                'threshold': 0.7,
            },
            'only applies to Binary',
        ),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, match):
  """Conflicting or incomplete options fail at construction."""
  with pytest.raises(ValidationError, match=match):
    ClassifierNode(name='node', classifier=_FIXED, **kwargs)


@pytest.mark.parametrize(
    ('kwargs', 'targets', 'match'),
    [
        ({}, {'billing': 'a'}, 'emits no route'),
        (
            {'route_fn': lambda response, ctx: 'billing'},
            {'billing': 'a'},
            'picks its route at run time',
        ),
        (
            {
                'route_fn': lambda response, ctx: 'billing',
                'routes': {'billing', 'technical'},
            },
            {'billing': 'a'},
            r"no edge for routes \['technical'\]",
        ),
        (
            {'route_question': 'department'},
            {'billing': 'a', 'technical': 'b', 'sales': 'c'},
            r"never emits: \['sales'\]",
        ),
    ],
)
def test_edges_are_checked_against_the_routes(kwargs, targets, match):
  """Graph validation checks edges against the routes the node emits."""
  node = _triage_questions_node(**kwargs)
  sinks = {
      route: InputCapturingNode(name=name) for route, name in targets.items()
  }

  with pytest.raises(ValidationError, match=match):
    Workflow(name='wf', edges=[(START, node), (node, sinks)])


def _write_state(ctx: Any) -> None:
  ctx.state['leaked'] = True


@pytest.mark.parametrize(
    'kwargs',
    [
        {'questions': lambda ctx: _write_state(ctx)},
        {
            'questions': {'q': _TRIAGE},
            'route_fn': lambda response, ctx: _write_state(ctx),
        },
    ],
)
async def test_callables_get_a_read_only_context(kwargs):
  """The questions callable and route_fn cannot write session state."""
  node = ClassifierNode(
      name='triage', classifier=_MappedClassifier(answers={}), **kwargs
  )
  source = TestingNode(name='src', output='x')

  with pytest.raises(TypeError, match='does not support item assignment'):
    await run_workflow(_workflow_from(source, node))


def test_route_fn_with_a_default_route_needs_no_routes():
  """A DEFAULT_ROUTE edge covers route_fn routes that are not declared."""
  node = _triage_questions_node(route_fn=lambda response, ctx: 'billing')
  a = InputCapturingNode(name='a')
  b = InputCapturingNode(name='b')

  Workflow(
      name='wf', edges=[(START, node), (node, {'billing': a, DEFAULT_ROUTE: b})]
  )


def test_json_dump_leaves_out_callables():
  """A node with callable questions and route_fn still dumps to JSON."""
  node = ClassifierNode(
      name='which_booking',
      classifier=_FIXED,
      questions=_booking_questions,
      route_fn=lambda response, ctx: None,
  )

  dumped = node.model_dump(mode='json')

  assert dumped['questions'] is None
  assert 'route_fn' not in dumped
