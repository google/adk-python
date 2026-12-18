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

"""A workflow node that routes on a classifier's answers."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Mapping
import inspect
from typing import Annotated
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

from google.genai import types
from pydantic import BaseModel
from pydantic import Field
from pydantic import field_serializer
from pydantic import model_validator
from pydantic import SerializeAsAny
from pydantic import SerializerFunctionWrapHandler
from pydantic import TypeAdapter
from pydantic import ValidationError
from typing_extensions import override
from typing_extensions import TypeAlias

from ...agents.readonly_context import ReadonlyContext
from ...events.event import Event
from ...features import experimental
from ...features import FeatureName
from ...workflow._base_node import BaseNode
from ...workflow._errors import GraphValidationError
from ...workflow._errors import WorkflowDataError
from ...workflow._graph import RouteValue
from ._base_classifier import BaseClassifier
from ._types import Answer
from ._types import Binary
from ._types import BinaryAnswer
from ._types import Choice
from ._types import ChoiceAnswer
from ._types import ClassifierResponse
from ._types import Question
from ._types import RefusalAnswer

if TYPE_CHECKING:
  from ...agents.context import Context
  from ...workflow._graph import Edge

_QUESTION_NAME = 'route'


def _readonly(ctx: Context) -> ReadonlyContext:
  return ReadonlyContext(ctx.get_invocation_context())


QuestionsProvider: TypeAlias = Callable[
    [ReadonlyContext],
    Mapping[str, Question] | Awaitable[Mapping[str, Question]],
]
"""Builds the questions to ask for one run of a node, from its context."""

_EmittedRoute: TypeAlias = RouteValue | list[RouteValue] | None

RouteSelector: TypeAlias = Callable[
    [ClassifierResponse, ReadonlyContext],
    _EmittedRoute | Awaitable[_EmittedRoute],
]
"""Picks a node's route from every answer of one classifier call."""

_QUESTIONS_ADAPTER: TypeAdapter[dict[str, Question]] = TypeAdapter(
    dict[str, Question]
)


@experimental(FeatureName.CLASSIFIER)
class ClassifierNode(BaseNode):
  """Routes a workflow on a classifier's answers about its input.

  The node classifies its ``node_input`` and emits a route. With a single
  ``question``, the route is the chosen label for a :class:`Choice`, or
  ``True``/``False`` for a :class:`Binary`, like any other boolean routing
  node. With ``questions``, the node asks all of them in one classifier call,
  and the route comes from the answer to ``route_question``, from
  ``route_fn``, or is not set, when the node only records the answers under
  ``answer_key``. Its output is the unchanged input, so the routed-to node
  receives what the classifier saw.

  When the node has routed outgoing edges, graph validation checks that every
  route is a possible answer and that every possible answer has an edge, unless
  a ``DEFAULT_ROUTE`` or unrouted edge catches the rest.
  """

  classifier: SerializeAsAny[BaseClassifier]
  """The classifier that answers the questions."""

  question: Annotated[Choice | Binary, Field(discriminator='type')] | None = (
      None
  )
  """The one question whose answer picks the route. Set either this or
  :attr:`questions`."""

  questions: Mapping[str, Question] | QuestionsProvider | None = None
  """The questions to ask in one classifier call, keyed by name. Set either this
  or :attr:`question`.

  A callable builds them on each run from the node's context, for questions
  whose labels depend on session state. A :class:`Score` can be asked, but not
  route.
  """

  route_question: str | None = None
  """With :attr:`questions`, the name of the :class:`Choice` or :class:`Binary`
  question whose answer picks the route."""

  route_fn: RouteSelector | None = Field(default=None, exclude=True)
  """Picks the route from the classifier's response and the node's context.

  It can return one route, a list of routes to follow several edges, or
  ``None`` to follow only a ``DEFAULT_ROUTE`` or unrouted edge. Requires
  :attr:`questions`; set either this or :attr:`route_question`.
  """

  routes: set[RouteValue] | None = None
  """The routes the node can emit, when they are not the labels of a question
  known up front: with :attr:`route_fn`, or with :attr:`route_question` on
  questions built by a callable. Graph validation checks the edges against
  them, and a run that emits another route fails."""

  threshold: float = Field(default=0.5, ge=0.0, le=1.0)
  """For a :class:`Binary` route question, the probability at or above which
  the route is ``True``. Setting it for a :class:`Choice` is an error."""

  answer_key: str | None = None
  """If set, the state key the answers are stored under, including the
  probability of every label: the answer itself with :attr:`question`, or a
  dictionary of the answers by question name with :attr:`questions`."""

  @field_serializer('questions', mode='wrap')
  def _serialize_questions(
      self, value: Any, handler: SerializerFunctionWrapHandler
  ) -> Any:
    # A callable has no serialized form, so a node built with one dumps to
    # JSON with the questions left out.
    if callable(value):
      return None
    return handler(value)

  @model_validator(mode='after')
  def _check_configuration(self) -> ClassifierNode:
    if (self.question is None) == (self.questions is None):
      raise ValueError('Set exactly one of question and questions.')
    if self.questions is not None and not callable(self.questions):
      if not self.questions:
        raise ValueError('questions needs at least one question.')
    if self.route_question is not None and self.route_fn is not None:
      raise ValueError('Set at most one of route_question and route_fn.')
    if self.route_question is not None and self.question is not None:
      raise ValueError(
          'route_question only applies to questions. With question, the'
          ' question itself picks the route.'
      )
    if self.route_fn is not None and self.question is not None:
      raise ValueError(
          'route_fn only applies to questions. Use questions={...} so each'
          ' answer has a name.'
      )
    if self.routes is not None:
      if not self._routes_are_declared():
        raise ValueError(
            'routes only applies with route_fn, or with route_question on'
            ' questions built by a callable. Otherwise the routes are the'
            ' labels of the route question.'
        )
      if not self.routes:
        raise ValueError('routes cannot be empty.')
    route_question = self._static_route_question()
    if self.route_question is not None and isinstance(self.questions, Mapping):
      if route_question is None:
        raise ValueError(
            f'route_question {self.route_question!r} is not one of the'
            f' questions: {sorted(self.questions)}.'
        )
    if 'threshold' in self.model_fields_set and not self._threshold_applies(
        route_question
    ):
      raise ValueError(
          'threshold only applies to Binary questions that pick the route. A'
          ' Choice always routes to the label the classifier chose.'
      )
    return self

  def _routes_are_declared(self) -> bool:
    """Whether the routes come from routes rather than a known question."""
    return self.route_fn is not None or (
        self.route_question is not None and callable(self.questions)
    )

  def _static_route_question(self) -> Choice | Binary | None:
    """The route question when it is known up front, else None."""
    if self.route_fn is not None:
      return None
    if self.question is not None:
      return self.question
    if self.route_question is None or not isinstance(self.questions, Mapping):
      return None
    question = self.questions.get(self.route_question)
    if question is None:
      return None
    if not isinstance(question, (Choice, Binary)):
      raise ValueError(
          f'route_question {self.route_question!r} is a {question.type}'
          ' question, which cannot pick a route. Use a Choice or a Binary.'
      )
    return question

  def _threshold_applies(self, route_question: Choice | Binary | None) -> bool:
    if self.route_fn is not None:
      return False
    if route_question is not None:
      return isinstance(route_question, Binary)
    # The route question of a callable is only known at run time.
    return self.route_question is not None

  def _routes(self) -> set[RouteValue] | None:
    """The routes the node can emit, or None when they are not known."""
    if self._routes_are_declared():
      return self.routes
    route_question = self._static_route_question()
    if route_question is None:
      # questions without route_question or route_fn emit no route.
      return set()
    if isinstance(route_question, Choice):
      return set(route_question.criteria)
    return {True, False}

  def _route_for(self, answer: Answer, question: Question) -> RouteValue:
    if isinstance(answer, RefusalAnswer):
      raise WorkflowDataError(
          f'Classifier for node "{self.name}" declined to answer, so the node'
          ' has no route to take.'
      )
    if isinstance(question, Choice) and isinstance(answer, ChoiceAnswer):
      if answer.choice not in question.criteria:
        raise WorkflowDataError(
            f'Classifier for node "{self.name}" chose "{answer.choice}",'
            f' which is not one of its labels: {sorted(question.criteria)}.'
        )
      return answer.choice
    if isinstance(question, Binary) and isinstance(answer, BinaryAnswer):
      return answer.probability >= self.threshold
    raise WorkflowDataError(
        f'Classifier for node "{self.name}" returned a {answer.type} answer'
        f' to a {question.type} question.'
    )

  def _validate_outgoing_edges(self, edges: list[Edge]) -> None:
    from ...workflow._graph import DEFAULT_ROUTE

    edge_routes: set[Any] = set()
    has_unrouted_edge = False
    has_default_edge = False
    for edge in edges:
      if edge.route is None:
        has_unrouted_edge = True
        continue
      routes_of_edge = (
          edge.route if isinstance(edge.route, list) else [edge.route]
      )
      for route in routes_of_edge:
        if route == DEFAULT_ROUTE:
          has_default_edge = True
        else:
          edge_routes.add(route)
    if not edge_routes:
      return
    # An unrouted edge always fires, and a DEFAULT_ROUTE edge fires when no
    # other edge matches, so either one catches a route without its own edge.
    has_fallback = has_default_edge or has_unrouted_edge

    routes = self._routes()
    if routes is None:
      if not has_fallback:
        raise GraphValidationError(
            f'Graph validation failed. ClassifierNode "{self.name}" picks its'
            ' route at run time, so the graph cannot check that every route'
            ' it emits has an edge. Declare them in routes, or add a'
            ' DEFAULT_ROUTE or unrouted edge.'
        )
      return
    if not routes:
      raise GraphValidationError(
          f'Graph validation failed. ClassifierNode "{self.name}" emits no'
          f' route, so its edges for {sorted(map(str, edge_routes))} never'
          ' fire. Set route_question or route_fn, or use unrouted edges.'
      )
    unknown = edge_routes - routes
    if unknown:
      raise GraphValidationError(
          f'Graph validation failed. ClassifierNode "{self.name}" has edges'
          f' for routes it never emits: {sorted(map(str, unknown))}. Its'
          f' routes are {sorted(routes, key=str)}.'
      )
    missing = routes - edge_routes
    if missing and not has_fallback:
      raise GraphValidationError(
          f'Graph validation failed. ClassifierNode "{self.name}" has no edge'
          f' for routes {sorted(missing, key=str)}, so the branch would end'
          ' when the classifier picks one. Add an edge for each, or a'
          ' DEFAULT_ROUTE or unrouted edge.'
      )

  async def _questions_for(self, ctx: Context) -> dict[str, Question]:
    """The questions to ask on this run, keyed by name."""
    if self.question is not None:
      return {_QUESTION_NAME: self.question}
    if not callable(self.questions):
      return dict(self.questions or {})
    # A read-only view, so the callable cannot write state or the node's output
    # behind the node's back.
    built: Any = self.questions(_readonly(ctx))
    if inspect.isawaitable(built):
      built = await built
    try:
      questions = _QUESTIONS_ADAPTER.validate_python(built)
    except ValidationError as e:
      raise WorkflowDataError(
          f'The questions callable of node "{self.name}" did not return a'
          f' mapping of names to questions: {e}'
      ) from e
    if not questions:
      raise WorkflowDataError(
          f'The questions callable of node "{self.name}" returned no questions.'
      )
    if self.route_question is not None:
      route_q = questions.get(self.route_question)
      if route_q is None:
        raise WorkflowDataError(
            f'The questions of node "{self.name}" have no route_question'
            f' {self.route_question!r}: {sorted(questions)}.'
        )
      if not isinstance(route_q, (Choice, Binary)):
        raise WorkflowDataError(
            f'route_question {self.route_question!r} of node "{self.name}" is'
            f' a {route_q.type} question, which cannot pick a route.'
        )
      if 'threshold' in self.model_fields_set and not isinstance(
          route_q, Binary
      ):
        raise WorkflowDataError(
            'threshold only applies to Binary route questions. A Choice always'
            ' routes to the label the classifier chose.'
        )
    return questions

  async def _route(
      self,
      ctx: Context,
      response: ClassifierResponse,
      questions: Mapping[str, Question],
  ) -> _EmittedRoute:
    if self.route_fn is not None:
      route: Any = self.route_fn(response, _readonly(ctx))
      if inspect.isawaitable(route):
        route = await route
      self._check_emitted(route)
      return cast(_EmittedRoute, route)  # _check_emitted checked its type
    name = _QUESTION_NAME if self.question is not None else self.route_question
    if name is None:
      return None
    question = questions.get(name)
    if question is None:
      raise WorkflowDataError(
          f'The questions of node "{self.name}" have no route_question'
          f' {name!r}: {sorted(questions)}.'
      )
    if not isinstance(question, (Choice, Binary)):
      raise WorkflowDataError(
          f'route_question {name!r} of node "{self.name}" is a'
          f' {question.type} question, which cannot pick a route.'
      )
    answer = response.answers.get(name)
    if answer is None:
      raise WorkflowDataError(
          f'Classifier for node "{self.name}" returned no answer.'
      )
    route_value = self._route_for(answer, question)
    if self.routes is not None and route_value not in self.routes:
      raise WorkflowDataError(
          f'ClassifierNode "{self.name}" picked route {route_value!r}, which'
          f' is not one of its routes: {sorted(self.routes, key=str)}.'
      )
    return route_value

  def _check_emitted(self, route: Any) -> None:
    """Checks a route_fn result against the route types and routes."""
    if route is None:
      return
    values = route if isinstance(route, list) else [route]
    for value in values:
      if not isinstance(value, (bool, int, str)):
        raise WorkflowDataError(
            f'route_fn of node "{self.name}" returned {value!r}; a route is a'
            ' bool, int or str, a list of them, or None.'
        )
      if self.routes is not None and value not in self.routes:
        raise WorkflowDataError(
            f'route_fn of node "{self.name}" returned route {value!r}, which'
            f' is not one of its routes: {sorted(self.routes, key=str)}.'
        )

  @override
  async def _run_impl(
      self,
      *,
      ctx: Context,
      node_input: Any,
  ) -> AsyncGenerator[Any, None]:
    if node_input is None:
      raise WorkflowDataError(
          f'ClassifierNode "{self.name}" received no input to classify.'
      )
    classifier_input = node_input
    if isinstance(node_input, BaseModel) and not isinstance(
        node_input, types.Content
    ):
      classifier_input = node_input.model_dump(mode='json')
    questions = await self._questions_for(ctx)
    response = await self.classifier.classify(
        input=classifier_input, questions=questions
    )
    route = await self._route(ctx, response, questions)
    if self.answer_key is not None:
      if self.question is not None:
        ctx.state[self.answer_key] = response.answers[
            _QUESTION_NAME
        ].model_dump(mode='json')
      else:
        ctx.state[self.answer_key] = {
            name: answer.model_dump(mode='json')
            for name, answer in response.answers.items()
            if name in questions
        }
    yield Event(
        output=node_input,
        route=route,
        state=dict(ctx.actions.state_delta) or None,
    )
