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

"""Tests for Workflow error handling, graceful shutdown, and retry logic."""

import asyncio
import contextlib
import logging
from typing import Any
from typing import AsyncGenerator
from unittest import mock

from google.adk import platform as adk_platform
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events._interrupts import extract_event_interrupt_ids
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.plugins.base_plugin import BasePlugin
# Added for the moved test
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.workflow import BaseNode
from google.adk.workflow import Edge
from google.adk.workflow import FunctionNode
from google.adk.workflow import JoinNode
from google.adk.workflow import START
from google.adk.workflow._errors import NodeTimeoutError
from google.adk.workflow._graph import Graph
from google.adk.workflow._node import Node
from google.adk.workflow._node import node
from google.adk.workflow._node_status import NodeStatus
from google.adk.workflow._retry_config import RetryConfig
from google.adk.workflow._workflow import Workflow
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.genai import types
from pydantic import ConfigDict
from pydantic import Field
from pydantic import ValidationError
import pytest
from typing_extensions import override

from .. import testing_utils
from .workflow_testing_utils import create_parent_invocation_context
from .workflow_testing_utils import get_request_input_events
from .workflow_testing_utils import RequestInputNode
from .workflow_testing_utils import simplify_events_with_node
from .workflow_testing_utils import TestingNode


class CustomError(Exception):
  """A custom error for testing."""


class CustomRetryableError(Exception):
  """A custom error meant to be retried."""


class CustomNonRetryableError(Exception):
  """A custom error not meant to be retried."""


class _FlakyNode(BaseNode):
  model_config = ConfigDict(arbitrary_types_allowed=True)

  message: str = Field(default='')
  succeed_on_iteration: int = Field(default=0)
  tracker: dict[str, Any] = Field(default_factory=dict)
  exception_to_raise: Exception = Field(...)

  @override
  async def run(
      self,
      *,
      ctx: Context,
      node_input: Any,
  ) -> AsyncGenerator[Any, None]:
    iteration_count = self.tracker.get('iteration_count', 0) + 1
    self.tracker['iteration_count'] = iteration_count
    self.tracker.setdefault('attempt_counts', []).append(ctx.attempt_count)

    if iteration_count < self.succeed_on_iteration:
      raise self.exception_to_raise

    yield Event(
        output=self.message,
    )


from .._invariants import InvariantPlugin


async def _run_workflow(wf, message='start', *, check_invariants: bool = True):
  """Run a Workflow through Runner, return collected events."""
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  if check_invariants:
    runner.plugin_manager.plugins.insert(0, InvariantPlugin())
  session = await ss.create_session(app_name='test', user_id='u')
  msg = types.Content(parts=[types.Part(text=message)], role='user')
  events = []
  try:
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)
  except CustomError:
    pass
  return events, ss, session


# --- Tests originally in test_workflow_agent_failures.py ---


@pytest.mark.asyncio
async def test_retry_on_matching_exception(request: pytest.FixtureRequest):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=3,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Simulated failure'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=['CustomRetryableError'],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_retry',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  assert simplify_events_with_node(events) == [
      (
          'test_workflow_agent_retry@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retry@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
      (
          'test_workflow_agent_retry@1/NodeC@1',
          {'output': 'Executing C'},
      ),
  ]
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 3


@pytest.mark.asyncio
async def test_no_retry_on_non_matching_exception(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=CustomNonRetryableError('Unexpected failure'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=['CustomRetryableError'],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_no_retry',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)

  with pytest.raises(CustomNonRetryableError, match='Unexpected failure'):
    await runner.run_async(testing_utils.get_user_content('start'))

  events = runner.session.events

  assert simplify_events_with_node(events) == [
      ('user', 'start'),
      (
          'test_workflow_agent_no_retry@1/NodeA@1',
          {'output': 'Executing A'},
      ),
  ]


@pytest.mark.asyncio
async def test_retry_on_all_exceptions_if_not_specified(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=ValueError('Any failure'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=None,
      ),
  )
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_retry_all',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  assert simplify_events_with_node(events) == [
      (
          'test_workflow_agent_retry_all@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retry_all@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
  ]


@pytest.mark.asyncio
async def test_attempt_count_populated_correctly(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=3,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Simulated failure'),
      retry_config=RetryConfig(
          initial_delay=0.0, exceptions=['CustomRetryableError']
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_retry_count_populated_correctly',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  assert simplify_events_with_node(events) == [
      (
          'test_retry_count_populated_correctly@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_retry_count_populated_correctly@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
      (
          'test_retry_count_populated_correctly@1/NodeC@1',
          {'output': 'Executing C'},
      ),
  ]
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 3
  assert flaky_node_in_agent.tracker['attempt_counts'] == [1, 2, 3]


@pytest.mark.asyncio
async def test_retry_max_attempts_exceeded(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=5,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Persisted failure'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          max_attempts=3,
          exceptions=['CustomRetryableError'],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_max_attempts',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)

  with pytest.raises(CustomRetryableError, match='Persisted failure'):
    await runner.run_async(testing_utils.get_user_content('start'))

  events = runner.session.events

  assert simplify_events_with_node(events) == [
      ('user', 'start'),
      (
          'test_workflow_agent_max_attempts@1/NodeA@1',
          {'output': 'Executing A'},
      ),
  ]


@pytest.mark.asyncio
async def test_fails_without_retry_config(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=ValueError('Any failure'),
      retry_config=None,
  )
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_fails_without_retry_config',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(ValueError, match='Any failure'):
    await runner.run_async(testing_utils.get_user_content('start'))
  events = runner.session.events

  assert simplify_events_with_node(events) == [
      ('user', 'start'),
      (
          'test_workflow_agent_fails_without_retry_config@1/NodeA@1',
          {'output': 'Executing A'},
      ),
  ]


@pytest.mark.asyncio
async def test_retries_with_empty_retry_config(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=ValueError('Another failure'),
      retry_config=RetryConfig(),
  )
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_retries_with_empty_retry_config',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  assert simplify_events_with_node(events) == [
      (
          'test_workflow_agent_retries_with_empty_retry_config@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retries_with_empty_retry_config@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
  ]


@pytest.mark.asyncio
async def test_retry_with_delay(request: pytest.FixtureRequest):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Sleep test failure'),
      retry_config=RetryConfig(
          initial_delay=5.0,
          max_attempts=3,
          jitter=0.0,
          exceptions=['CustomRetryableError'],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_retry_delay',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)

  with mock.patch.object(
      asyncio, 'sleep', new_callable=mock.AsyncMock
  ) as mock_sleep:
    events = await runner.run_async(testing_utils.get_user_content('start'))
    mock_sleep.assert_any_await(5.0)

  assert simplify_events_with_node(events) == [
      (
          'test_workflow_agent_retry_delay@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retry_delay@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
      (
          'test_workflow_agent_retry_delay@1/NodeC@1',
          {'output': 'Executing C'},
      ),
  ]


@pytest.mark.asyncio
async def test_retry_with_backoff_and_jitter(request: pytest.FixtureRequest):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=4,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Backoff test failure'),
      retry_config=RetryConfig(
          initial_delay=2.0,
          max_attempts=5,
          backoff_factor=3.0,
          jitter=0.0,
          exceptions=['CustomRetryableError'],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_retry_backoff',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)

  with mock.patch('asyncio.sleep', new_callable=mock.AsyncMock) as mock_sleep:
    events = await runner.run_async(testing_utils.get_user_content('start'))
    mock_sleep.assert_has_awaits(
        [mock.call(2.0), mock.call(6.0), mock.call(18.0)]
    )

  assert simplify_events_with_node(events) == [
      (
          'test_workflow_agent_retry_backoff@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retry_backoff@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
      (
          'test_workflow_agent_retry_backoff@1/NodeC@1',
          {'output': 'Executing C'},
      ),
  ]


@pytest.mark.asyncio
async def test_retry_with_jitter(request: pytest.FixtureRequest):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Jitter test failure'),
      retry_config=RetryConfig(
          initial_delay=4.0,
          max_attempts=3,
          backoff_factor=1.0,
          jitter=0.5,
          exceptions=['CustomRetryableError'],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_workflow_agent_retry_jitter',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)

  mock_random = mock.Mock()
  mock_random.uniform = mock.Mock(return_value=-1.0)
  adk_platform.set_random_provider(lambda: mock_random)
  try:
    with mock.patch('asyncio.sleep', new_callable=mock.AsyncMock) as mock_sleep:
      events = await runner.run_async(testing_utils.get_user_content('start'))
      mock_sleep.assert_any_await(3.0)
      mock_random.uniform.assert_called_once_with(-2.0, 2.0)
  finally:
    adk_platform.reset_random_provider()

  assert simplify_events_with_node(events) == [
      (
          'test_workflow_agent_retry_jitter@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retry_jitter@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
      (
          'test_workflow_agent_retry_jitter@1/NodeC@1',
          {'output': 'Executing C'},
      ),
  ]


@pytest.mark.asyncio
async def test_retry_with_exception_classes(request: pytest.FixtureRequest):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=3,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Simulated failure'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=[CustomRetryableError],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_retry_exception_classes',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  assert simplify_events_with_node(events) == [
      (
          'test_retry_exception_classes@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_retry_exception_classes@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
      (
          'test_retry_exception_classes@1/NodeC@1',
          {'output': 'Executing C'},
      ),
  ]


@pytest.mark.asyncio
async def test_retry_with_mixed_exception_types(request: pytest.FixtureRequest):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Simulated failure'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=[CustomRetryableError, 'ValueError'],
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )
  agent = Workflow(
      name='test_retry_mixed_exceptions',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  assert simplify_events_with_node(events) == [
      (
          'test_retry_mixed_exceptions@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_retry_mixed_exceptions@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
      (
          'test_retry_mixed_exceptions@1/NodeC@1',
          {'output': 'Executing C'},
      ),
  ]


@pytest.mark.asyncio
async def test_retry_exception_class_no_match(request: pytest.FixtureRequest):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=3,
      tracker=tracker,
      exception_to_raise=CustomNonRetryableError('Unexpected failure'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=[CustomRetryableError],
      ),
  )
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )
  agent = Workflow(
      name='test_retry_exception_class_no_match',
      graph=graph,
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)

  with pytest.raises(CustomNonRetryableError, match='Unexpected failure'):
    await runner.run_async(testing_utils.get_user_content('start'))

  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 1


def test_retry_config_rejects_invalid_exception_types():
  with pytest.raises(ValueError, match='exception class names'):
    RetryConfig(exceptions=[42])


def test_retry_config_normalizes_classes_to_strings():
  config = RetryConfig(exceptions=[ValueError, 'KeyError'])
  assert config.exceptions == ['ValueError', 'KeyError']


@pytest.mark.parametrize('topology', ['static', 'nested', 'dynamic'])
@pytest.mark.parametrize('termination', ['sibling_failure', 'caller_cancel'])
async def test_cancellation_awaits_cleanup_without_retrying(
    topology: str, termination: str
) -> None:
  """Cancellation finishes asynchronous child cleanup before returning.

  Setup: a retry-enabled worker holds a resource inside a static branch,
    nested workflow, or dynamically scheduled child.
  Act: fail a sibling or cancel the caller while the worker is running;
    pause its asynchronous resource release until explicitly allowed.
  Assert: the invocation stays pending until release completes, preserves
    the original error/cancellation, and never retries the cancelled worker.
  """
  started = asyncio.Event()
  cleanup_started = asyncio.Event()
  release_cleanup = asyncio.Event()
  attempts: list[int] = []
  released: list[str] = []

  @node(retry_config=RetryConfig(max_attempts=3, initial_delay=0, jitter=0))
  async def worker(ctx: Context) -> str:
    attempts.append(ctx.attempt_count)
    started.set()
    try:
      await asyncio.Event().wait()
      return 'unreachable'
    finally:
      cleanup_started.set()
      await release_cleanup.wait()
      released.append('resource')

  @node(rerun_on_resume=True)
  async def parent(ctx: Context) -> Any:
    return await ctx.run_node(worker)

  if topology == 'nested':
    branch = Workflow(name='inner', edges=[(START, worker)])
  elif topology == 'dynamic':
    branch = parent
  else:
    branch = worker

  @node
  async def failing_sibling() -> str:
    await started.wait()
    raise ValueError('sibling failed')

  edges = [(START, branch)]
  if termination == 'sibling_failure':
    edges.append((START, failing_sibling))
  runner = testing_utils.InMemoryRunner(node=Workflow(name='wf', edges=edges))
  run_task = asyncio.create_task(runner.run_async('start'))

  try:
    await asyncio.wait_for(started.wait(), timeout=5)
    if termination == 'caller_cancel':
      run_task.cancel()
    await asyncio.wait_for(cleanup_started.wait(), timeout=5)

    # Keep cleanup blocked while giving an invocation that incorrectly skips
    # the cleanup wait an opportunity to finish. Unlike wait_for, wait does
    # not cancel the invocation when this observation window expires.
    done, _ = await asyncio.wait({run_task}, timeout=0.1)
    assert not done
    assert released == []
    release_cleanup.set()

    if termination == 'caller_cancel':
      with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=5)
    else:
      with pytest.raises(ValueError, match='sibling failed'):
        await asyncio.wait_for(run_task, timeout=5)

    assert released == ['resource']
    assert attempts == [1]
  finally:
    # Unblock and reap the invocation even when a contract assertion fails.
    release_cleanup.set()
    if not run_task.done():
      run_task.cancel()
    await asyncio.gather(run_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_node_cancellation_on_sibling_failure(
    request: pytest.FixtureRequest,
):
  slow_node_started = False
  slow_node_cancelled = False

  async def slow_node():
    nonlocal slow_node_started, slow_node_cancelled
    slow_node_started = True
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      slow_node_cancelled = True
      raise
    yield 'Slow'

  async def fail_node():
    await asyncio.sleep(0.1)
    raise ValueError('Fail')

  agent = Workflow(
      name='test_workflow_cancellation_sibling',
      edges=[
          (START, slow_node),
          (START, fail_node),
      ],
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(ValueError, match='Fail'):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert slow_node_started is True
  assert slow_node_cancelled is True


@pytest.mark.asyncio
async def test_parallel_worker_cancellation_on_sibling_failure(
    request: pytest.FixtureRequest,
):
  slow_node_started = False
  slow_node_cancelled = False

  async def slow_node_impl(ctx: Context, node_input: Any):
    nonlocal slow_node_started, slow_node_cancelled
    slow_node_started = True
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      slow_node_cancelled = True
      raise
    yield f'Slow {node_input}'

  async def fail_node():
    await asyncio.sleep(0.1)
    raise ValueError('Fail')

  node_parallel = node(
      slow_node_impl, name='node_parallel', parallel_worker=True
  )

  agent = Workflow(
      name='test_workflow_parallel_cancellation_sibling',
      edges=[
          (START, node_parallel),
          (START, fail_node),
      ],
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(ValueError, match='Fail'):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert slow_node_started is True
  assert slow_node_cancelled is True


@pytest.mark.asyncio
async def test_parallel_worker_cancellation_on_worker_failure(
    request: pytest.FixtureRequest,
):
  slow_worker_started = False
  slow_worker_cancelled = False

  async def worker_node_impl(ctx: Context, node_input: Any):
    nonlocal slow_worker_started, slow_worker_cancelled
    if node_input == 'fail':
      await asyncio.sleep(0.1)
      raise ValueError('Worker Fail')
    else:
      slow_worker_started = True
      try:
        await asyncio.sleep(10)
      except asyncio.CancelledError:
        slow_worker_cancelled = True
        raise
      yield f'Success {node_input}'

  from tests.unittests.workflow.workflow_testing_utils import TestingNode

  node_list = TestingNode(name='NodeList', output=['fail', 'slow'])
  node_parallel = node(
      worker_node_impl, name='node_parallel', parallel_worker=True
  )

  agent = Workflow(
      name='test_workflow_parallel_cancellation_worker',
      edges=[
          (START, node_list),
          (node_list, node_parallel),
      ],
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(ValueError, match='Worker Fail'):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert slow_worker_started is True
  assert slow_worker_cancelled is True


@pytest.mark.asyncio
async def test_nested_workflow_cancellation_on_sibling_failure(
    request: pytest.FixtureRequest,
):
  inner_node_started = False
  inner_node_cancelled = False

  async def inner_slow_node():
    nonlocal inner_node_started, inner_node_cancelled
    inner_node_started = True
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      inner_node_cancelled = True
      raise
    yield 'Inner Slow'

  inner_agent = Workflow(
      name='inner_workflow',
      edges=[
          (START, inner_slow_node),
      ],
  )

  async def fail_node():
    await asyncio.sleep(0.1)
    raise ValueError('Fail')

  outer_agent = Workflow(
      name='outer_workflow',
      edges=[
          (START, inner_agent),
          (START, fail_node),
      ],
  )

  app = App(name=request.function.__name__, root_agent=outer_agent)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(ValueError, match='Fail'):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert inner_node_started is True
  assert inner_node_cancelled is True


@pytest.mark.asyncio
async def test_error_event_emitted_on_failure(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=999,
      tracker=tracker,
      exception_to_raise=ValueError('Something went wrong'),
      retry_config=None,
  )
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )
  agent = Workflow(
      name='test_error_event',
      graph=graph,
  )

  ctx = await create_parent_invocation_context(
      request.function.__name__, agent, resumable=True
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(ValueError, match='Something went wrong'):
    await runner.run_async(testing_utils.get_user_content('start'))
  events = runner.session.events

  error_events = [
      e
      for e in events
      if isinstance(e, Event)
      and e.error_code is not None
      and e.node_name == 'FlakyNode'
  ]
  assert len(error_events) == 1
  assert error_events[0].error_code == 'ValueError'
  assert error_events[0].error_message == 'Something went wrong'


@pytest.mark.asyncio
async def test_error_event_emitted_on_each_retry(
    request: pytest.FixtureRequest,
):
  tracker = {'iteration_count': 0}

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Success',
      succeed_on_iteration=3,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Transient error'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=['CustomRetryableError'],
      ),
  )
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=flaky_node),
      ],
  )
  agent = Workflow(
      name='test_error_event_retry',
      graph=graph,
  )

  ctx = await create_parent_invocation_context(
      request.function.__name__, agent, resumable=True
  )

  app = App(name=request.function.__name__, root_agent=agent)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  error_events = [
      e
      for e in events
      if isinstance(e, Event)
      and e.error_code is not None
      and e.node_name == 'FlakyNode'
  ]
  assert len(error_events) == 2
  for err in error_events:
    assert err.error_code == 'CustomRetryableError'
    assert err.error_message == 'Transient error'

  assert simplify_events_with_node(events) == [
      (
          'test_error_event_retry@1/FlakyNode@1',
          {'output': 'Success'},
      ),
  ]


# --- Moved from test_workflow_failure.py ---


@pytest.mark.asyncio
async def test_workflow_returns_normally_on_node_failure():
  """Workflow returns normally when a node fails, without duplicate error events."""

  @node()
  def failing_node(ctx: Context):
    raise CustomError('Node failed')
    yield 'output'

  wf = Workflow(
      name='test_error_workflow',
      edges=[
          (START, failing_node),
      ],
  )

  events, ss, session = await _run_workflow(wf)

  error_events = [
      e
      for e in events
      if isinstance(e, Event) and e.error_code == 'CustomError'
  ]
  assert len(error_events) == 1
  assert error_events[0].error_message == 'Node failed'

  workflow_error_events = [
      e
      for e in events
      if isinstance(e, Event)
      and e.error_code is not None
      and e.node_info
      and e.node_info.path == 'test_error_workflow@1'
  ]
  assert len(workflow_error_events) == 0


@pytest.mark.asyncio
async def test_retry_config_on_nested_workflow_retries_failing_child():
  """A sub-workflow's retry_config re-runs a child node that raises.

  The child has no retry_config of its own, so it inherits the sub-workflow's
  policy and is retried in place.
  """
  attempts = 0
  downstream_input = None

  @node()
  def flaky_node(ctx: Context):
    nonlocal attempts
    attempts += 1
    if attempts < 3:
      raise CustomError('Node failed')
    yield 'recovered'

  @node()
  def downstream_node(ctx: Context, node_input: Any):
    nonlocal downstream_input
    downstream_input = node_input
    yield 'downstream'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, flaky_node)],
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )
  outer_wf = Workflow(
      name='outer_wf',
      edges=[(START, inner_wf, downstream_node)],
  )

  await _run_workflow(outer_wf)

  assert attempts == 3
  assert downstream_input == 'recovered'


@pytest.mark.asyncio
async def test_retry_config_on_nested_workflow_gives_up_after_max_attempts():
  """A child that keeps failing still fails the workflow once retries run out.

  The failure must keep propagating: it must not be replayed as a completed
  node and fast-forwarded into a false success.
  """
  attempts = 0
  downstream_ran = False

  @node()
  def failing_node(ctx: Context):
    nonlocal attempts
    attempts += 1
    raise CustomError('Node failed')
    yield 'output'

  @node()
  def downstream_node(ctx: Context):
    nonlocal downstream_ran
    downstream_ran = True
    yield 'downstream'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, failing_node)],
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )
  outer_wf = Workflow(
      name='outer_wf',
      edges=[(START, inner_wf, downstream_node)],
  )

  events, _, _ = await _run_workflow(outer_wf)

  assert attempts == 3
  assert not downstream_ran
  error_events = [
      e
      for e in events
      if isinstance(e, Event) and e.error_code == 'CustomError'
  ]
  assert error_events


@pytest.mark.asyncio
async def test_retry_config_on_nested_workflow_replays_completed_children():
  """A retried sub-workflow does not redo a child that already produced output."""
  completed_attempts = 0
  flaky_attempts = 0

  @node()
  def completed_node(ctx: Context):
    nonlocal completed_attempts
    completed_attempts += 1
    yield 'done'

  @node()
  def flaky_node(ctx: Context, node_input: Any):
    nonlocal flaky_attempts
    flaky_attempts += 1
    if flaky_attempts < 3:
      raise CustomError('Node failed')
    yield 'recovered'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, completed_node, flaky_node)],
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )
  outer_wf = Workflow(name='outer_wf', edges=[(START, inner_wf)])

  await _run_workflow(outer_wf)

  assert flaky_attempts == 3
  assert completed_attempts == 1


@pytest.mark.asyncio
async def test_retry_config_on_nested_workflow_replays_child_without_output():
  """A sub-workflow retried after its timeout does not redo a child that finished with no output."""
  side_effect_attempts = 0
  slow_attempts = 0

  @node()
  def side_effect_node(ctx: Context):
    nonlocal side_effect_attempts
    side_effect_attempts += 1

  @node()
  async def slow_once_node(ctx: Context, node_input: Any):
    nonlocal slow_attempts
    slow_attempts += 1
    if slow_attempts == 1:
      await asyncio.sleep(1.0)
    return 'done'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, side_effect_node, slow_once_node)],
      timeout=0.2,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  outer_wf = Workflow(name='outer_wf', edges=[(START, inner_wf)])

  await _run_workflow(outer_wf)

  assert slow_attempts == 2
  assert side_effect_attempts == 1


@pytest.mark.asyncio
async def test_retry_config_on_outer_workflow_retries_nested_failure():
  """A failure inside a sub-workflow is a failure of the outer workflow too."""
  attempts = 0

  @node()
  def flaky_node(ctx: Context):
    nonlocal attempts
    attempts += 1
    if attempts < 3:
      raise CustomError('Node failed')
    yield 'recovered'

  inner_wf = Workflow(name='inner_wf', edges=[(START, flaky_node)])
  outer_wf = Workflow(
      name='outer_wf',
      edges=[(START, inner_wf)],
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )

  await _run_workflow(outer_wf)

  assert attempts == 3


@pytest.mark.asyncio
async def test_retry_config_on_nested_workflow_honors_exceptions_filter():
  """The exceptions filter matches the child's error, not the workflow."""
  retryable_attempts = 0
  non_retryable_attempts = 0

  @node()
  def retryable_node(ctx: Context):
    nonlocal retryable_attempts
    retryable_attempts += 1
    raise CustomRetryableError('Node failed')
    yield 'output'

  @node()
  def non_retryable_node(ctx: Context):
    nonlocal non_retryable_attempts
    non_retryable_attempts += 1
    raise CustomNonRetryableError('Node failed')
    yield 'output'

  retry_config = RetryConfig(
      max_attempts=3,
      initial_delay=0.0,
      jitter=0.0,
      exceptions=[CustomRetryableError],
  )

  retryable_wf = Workflow(
      name='retryable_wf',
      edges=[(START, retryable_node)],
      retry_config=retry_config,
  )
  with pytest.raises(CustomRetryableError):
    await _run_workflow(Workflow(name='outer', edges=[(START, retryable_wf)]))

  non_retryable_wf = Workflow(
      name='non_retryable_wf',
      edges=[(START, non_retryable_node)],
      retry_config=retry_config,
  )
  with pytest.raises(CustomNonRetryableError):
    await _run_workflow(
        Workflow(name='outer2', edges=[(START, non_retryable_wf)])
    )

  assert retryable_attempts == 3
  assert non_retryable_attempts == 1


@pytest.mark.asyncio
async def test_retry_config_on_nested_workflow_retries_its_own_timeout():
  """A sub-workflow's retry_config also applies when it times out as a unit."""
  attempts = 0

  @node()
  async def slow_node():
    nonlocal attempts
    attempts += 1
    await asyncio.sleep(1.0)
    return 'done'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, slow_node)],
      timeout=0.05,
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )
  outer_wf = Workflow(name='outer_wf', edges=[(START, inner_wf)])

  with pytest.raises(NodeTimeoutError):
    await _run_workflow(outer_wf)

  assert attempts == 3


@pytest.mark.asyncio
async def test_fail_fast_preserves_completed_siblings(
    request: pytest.FixtureRequest,
):
  """Tests that when one node fails, other sibling nodes completed in the same tick still have their outputs preserved."""
  node_success_started = False
  node_success_completed = False

  @node()
  async def succeeding_node(ctx: Context):
    nonlocal node_success_started, node_success_completed
    node_success_started = True
    await asyncio.sleep(0)
    node_success_completed = True
    return 'success_output'

  @node()
  async def failing_node(ctx: Context):
    await asyncio.sleep(0)
    raise ValueError('Fail')

  wf = Workflow(
      name='test_fail_fast_workflow',
      edges=[
          (START, failing_node),
          (START, succeeding_node),
      ],
  )

  original_handle_completion = Workflow._handle_completion
  handle_completion_calls = []

  def spy_handle_completion(self, loop_state, node_name, child_ctx, ctx):
    handle_completion_calls.append(node_name)
    return original_handle_completion(
        self, loop_state, node_name, child_ctx, ctx
    )

  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)

  with mock.patch.object(
      Workflow, '_handle_completion', new=spy_handle_completion
  ):
    with pytest.raises(ValueError, match='Fail'):
      await runner.run_async(testing_utils.get_user_content('start'))

  # The succeeding_node should have successfully completed.
  assert node_success_started is True
  assert node_success_completed is True

  # Under the bug, succeeding_node's completion handler was skipped.
  # With the fix, succeeding_node's completion is handled after failing_node.
  assert handle_completion_calls == ['failing_node', 'succeeding_node']


@pytest.mark.asyncio
async def test_multiple_failures_first_error_wins(
    request: pytest.FixtureRequest,
):
  """Tests that when multiple parallel nodes fail in the same tick, the first error is preserved."""

  @node()
  async def failing_node_1(ctx: Context):
    await asyncio.sleep(0.1)
    raise ValueError('Fail 1')

  @node()
  async def failing_node_2(ctx: Context):
    await asyncio.sleep(0.1)
    raise ValueError('Fail 2')

  wf = Workflow(
      name='test_multiple_failures_workflow',
      edges=[
          (START, failing_node_1),
          (START, failing_node_2),
      ],
  )

  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)

  with pytest.raises(ValueError, match='Fail 1'):
    await runner.run_async(testing_utils.get_user_content('start'))


@pytest.mark.asyncio
async def test_workflow_halts_when_before_run_callback_returns_content():
  """Regression for #6013: a plugin before_run_callback returning Content must
  halt the workflow run with that content and skip node execution."""

  ran = {'node': False}

  class _RecordingNode(BaseNode):

    @override
    async def run(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      ran['node'] = True
      yield Event(output='should not run')

  class _HaltPlugin(BasePlugin):

    def __init__(self):
      super().__init__(name='halt_plugin')

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content:
      return types.Content(
          role='model', parts=[types.Part(text='halted by plugin')]
      )

  graph = Graph(edges=[Edge(from_node=START, to_node=_RecordingNode(name='A'))])
  wf = Workflow(name='halt_wf', graph=graph)

  ss = InMemorySessionService()
  app = App(name='test', root_agent=wf, plugins=[_HaltPlugin()])
  runner = Runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = [
      event
      async for event in runner.run_async(
          user_id='u', session_id=session.id, new_message=msg
      )
  ]

  # The run halts with the plugin's content and the node never executes.
  assert ran['node'] is False
  assert any(
      e.content
      and e.content.parts
      and e.content.parts[0].text == 'halted by plugin'
      for e in events
  )


@pytest.mark.asyncio
async def test_workflow_dispatches_after_run_callback_on_before_run_early_exit(
    monkeypatch: pytest.MonkeyPatch,
):
  """A plugin after_run_callback and post-invocation compaction must be dispatched even when before_run_callback early exits with Content."""

  ran = {'node': False, 'after_run': False, 'compaction': False}

  class _RecordingNode(BaseNode):

    @override
    async def run(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      ran['node'] = True
      yield Event(output='should not run')

  class _HaltWithAfterRunPlugin(BasePlugin):

    def __init__(self):
      super().__init__(name='halt_with_after_run_plugin')

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content:
      return types.Content(
          role='model', parts=[types.Part(text='halted by plugin')]
      )

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
      ran['after_run'] = True

  graph = Graph(edges=[Edge(from_node=START, to_node=_RecordingNode(name='A'))])
  wf = Workflow(name='halt_wf', graph=graph)

  ss = InMemorySessionService()
  app = App(name='test', root_agent=wf, plugins=[_HaltWithAfterRunPlugin()])
  runner = Runner(app=app, session_service=ss)

  original_compaction = runner._run_post_invocation_compaction

  async def _mock_compaction(*args, **kwargs):
    ran['compaction'] = True
    await original_compaction(*args, **kwargs)

  monkeypatch.setattr(
      runner, '_run_post_invocation_compaction', _mock_compaction
  )

  session = await ss.create_session(app_name='test', user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = [
      event
      async for event in runner.run_async(
          user_id='u', session_id=session.id, new_message=msg
      )
  ]

  assert ran['node'] is False
  assert ran['after_run'] is True
  assert ran['compaction'] is True


# --- Resuming an invocation that failed ---


def _resumable_runner(
    wf: Workflow, request: pytest.FixtureRequest
) -> testing_utils.InMemoryRunner:
  app = App(
      name=request.function.__name__,
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  return testing_utils.InMemoryRunner(app=app)


@pytest.mark.asyncio
async def test_failed_node_reruns_on_resume(request: pytest.FixtureRequest):
  """A node that raised is rerun on resume, and feeds its real output down."""
  upstream_runs = 0
  flaky_runs = 0
  downstream_inputs = []

  @node()
  async def upstream_node(ctx: Context):
    nonlocal upstream_runs
    upstream_runs += 1
    return 'upstream output'

  @node()
  async def flaky_node(ctx: Context, node_input: Any):
    nonlocal flaky_runs
    flaky_runs += 1
    if flaky_runs == 1:
      raise CustomError('Node failed')
    return 'flaky output'

  @node()
  async def downstream_node(ctx: Context, node_input: Any):
    downstream_inputs.append(node_input)
    return 'downstream output'

  wf = Workflow(
      name='test_resume_after_failure',
      edges=[
          (START, upstream_node),
          (upstream_node, flaky_node),
          (flaky_node, downstream_node),
      ],
  )
  runner = _resumable_runner(wf, request)

  with pytest.raises(CustomError, match='Node failed'):
    await runner.run_async(testing_utils.get_user_content('start'))
  invocation_id = runner.session.events[0].invocation_id

  assert downstream_inputs == []

  await runner.run_async(invocation_id=invocation_id)

  assert flaky_runs == 2
  # The downstream node sees the rerun's output, not the failure's None.
  assert downstream_inputs == ['flaky output']
  # The node that already succeeded is still fast-forwarded.
  assert upstream_runs == 1


@pytest.mark.asyncio
async def test_completed_node_fast_forwarded_on_resume(
    request: pytest.FixtureRequest,
):
  """A node that completed is replayed from history, output and all."""
  completed_runs = 0
  flaky_runs = 0
  flaky_inputs = []

  @node()
  async def completed_node(ctx: Context):
    nonlocal completed_runs
    completed_runs += 1
    return 'completed output'

  @node()
  async def flaky_node(ctx: Context, node_input: Any):
    nonlocal flaky_runs
    flaky_runs += 1
    flaky_inputs.append(node_input)
    if flaky_runs == 1:
      raise CustomError('Node failed')
    return 'flaky output'

  wf = Workflow(
      name='test_resume_fast_forward',
      edges=[
          (START, completed_node),
          (completed_node, flaky_node),
      ],
  )
  runner = _resumable_runner(wf, request)

  with pytest.raises(CustomError, match='Node failed'):
    await runner.run_async(testing_utils.get_user_content('start'))
  invocation_id = runner.session.events[0].invocation_id

  await runner.run_async(invocation_id=invocation_id)

  assert completed_runs == 1
  # The rerun is fed the fast-forwarded output rather than a fresh one.
  assert flaky_inputs == ['completed output', 'completed output']


@pytest.mark.asyncio
async def test_retried_node_not_rerun_on_resume(
    request: pytest.FixtureRequest,
):
  """A node that failed and then succeeded in the same turn is not rerun."""
  tracker = {'iteration_count': 0}
  flaky = _FlakyNode(
      name='FlakyNode',
      message='flaky output',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=CustomRetryableError('Transient error'),
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=['CustomRetryableError'],
      ),
  )
  pause = RequestInputNode(name='PauseNode', message='approve?')

  wf = Workflow(
      name='test_resume_after_retry',
      edges=[
          (START, flaky),
          (flaky, pause),
      ],
  )
  runner = _resumable_runner(wf, request)

  events = await runner.run_async(testing_utils.get_user_content('start'))
  flaky_in_graph = next(n for n in wf.graph.nodes if n.name == 'FlakyNode')
  # One failed attempt then one that produced output, both in this turn.
  assert flaky_in_graph.tracker['iteration_count'] == 2

  req_events = get_request_input_events(events)
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])
  user_input = create_request_input_response(interrupt_id, {'ok': True})
  await runner.run_async(
      new_message=testing_utils.UserContent(user_input),
      invocation_id=events[0].invocation_id,
  )

  assert flaky_in_graph.tracker['iteration_count'] == 2


@pytest.mark.parametrize(
    'retry_route',
    [None, 'r'],
    ids=['state_delta_retry', 'route_only_retry'],
)
async def test_resumed_retried_node_does_not_replay_failed_attempt_output(
    request: pytest.FixtureRequest,
    retry_route: str | None,
):
  """A retried node that succeeded without output replays None on resume.

  Attempt 1 emits 'stale' then raises; attempt 2 succeeds via a state delta
  or route-only event. Resuming must pass None to the downstream node.
  """
  attempts = 0
  received_inputs: list[Any] = []

  class _FlakyOutputNode(BaseNode):

    @override
    async def _run_impl(
        self,
        *,
        ctx: Context,
        node_input: Any,
    ) -> AsyncGenerator[Any, None]:
      nonlocal attempts
      attempts += 1
      if attempts == 1:
        yield Event(output='stale')
        raise CustomRetryableError('transient')
      if retry_route is not None:
        yield Event(route=retry_route)
      else:
        ctx.state['k'] = 'v'

  class _RecordingPauseNode(BaseNode):

    @override
    async def _run_impl(
        self,
        *,
        ctx: Context,
        node_input: Any,
    ) -> AsyncGenerator[Any, None]:
      received_inputs.append(node_input)
      if 'ask' not in ctx.resume_inputs:
        yield RequestInput(interrupt_id='ask', message='continue?')
        return
      yield Event(output='done')

  flaky = _FlakyOutputNode(
      name='flaky',
      retry_config=RetryConfig(
          initial_delay=0.0,
          exceptions=['CustomRetryableError'],
      ),
  )
  pause = _RecordingPauseNode(name='pause', rerun_on_resume=True)
  edge_to_pause = (
      Edge(from_node=flaky, to_node=pause, route=retry_route)
      if retry_route is not None
      else (flaky, pause)
  )
  wf = Workflow(
      name='test_resume_retried_no_stale_output',
      edges=[(START, flaky), edge_to_pause],
  )
  runner = _resumable_runner(wf, request)

  events = await runner.run_async(testing_utils.get_user_content('start'))
  assert attempts == 2
  assert received_inputs == [None]

  user_input = create_request_input_response('ask', {'ok': True})
  await runner.run_async(
      new_message=testing_utils.UserContent(user_input),
      invocation_id=events[0].invocation_id,
  )

  assert attempts == 2
  assert received_inputs == [None, None]


@pytest.mark.asyncio
async def test_failed_node_in_nested_workflow_reruns_on_resume(
    request: pytest.FixtureRequest,
):
  """A failure inside a nested workflow reruns that node, not its parent's."""
  inner_flaky_runs = 0
  inner_downstream_inputs = []

  @node()
  async def inner_flaky_node(ctx: Context):
    nonlocal inner_flaky_runs
    inner_flaky_runs += 1
    if inner_flaky_runs == 1:
      raise CustomError('Node failed')
    return 'inner output'

  @node()
  async def inner_downstream_node(ctx: Context, node_input: Any):
    inner_downstream_inputs.append(node_input)
    return 'inner downstream output'

  inner_wf = Workflow(
      name='inner_workflow',
      edges=[
          (START, inner_flaky_node),
          (inner_flaky_node, inner_downstream_node),
      ],
  )

  outer_upstream_runs = 0

  @node()
  async def outer_upstream_node(ctx: Context):
    nonlocal outer_upstream_runs
    outer_upstream_runs += 1
    return 'outer upstream output'

  wf = Workflow(
      name='outer_workflow',
      edges=[
          (START, outer_upstream_node),
          (outer_upstream_node, inner_wf),
      ],
  )
  runner = _resumable_runner(wf, request)

  with pytest.raises(CustomError, match='Node failed'):
    await runner.run_async(testing_utils.get_user_content('start'))
  invocation_id = runner.session.events[0].invocation_id

  await runner.run_async(invocation_id=invocation_id)

  assert inner_flaky_runs == 2
  assert inner_downstream_inputs == ['inner output']
  assert outer_upstream_runs == 1


@pytest.mark.asyncio
async def test_retry_replays_sibling_with_pending_event_persist() -> None:
  """A retried workflow does not re-run a sibling with a pending event append.

  The sibling's task completes its body but can still be blocked in
  _enqueue_event waiting for the runner to append its output event (slow
  plugin callbacks or a session service with awaited I/O). The retry's
  rescan must wait for those queued appends, otherwise the sibling is not
  recovered and its side effect happens twice.
  """
  sibling_attempts = 0
  flaky_attempts = 0
  plugin_events: list[Event] = []

  class SlowAppendPlugin(BasePlugin):
    """Simulates slow event persistence (plugin callbacks or DB I/O)."""

    @override
    async def on_event_callback(
        self, *, invocation_context: InvocationContext, event: Event
    ) -> Event | None:
      plugin_events.append(event)
      await asyncio.sleep(0.05)
      return None

  async def sibling_node(ctx: Context) -> AsyncGenerator[str, None]:
    nonlocal sibling_attempts
    sibling_attempts += 1
    yield 'side effect done'

  async def flaky_node(ctx: Context) -> AsyncGenerator[str, None]:
    nonlocal flaky_attempts
    flaky_attempts += 1
    if flaky_attempts == 1:
      raise CustomRetryableError('Node failed')
    yield 'recovered'

  sibling = FunctionNode(func=sibling_node, name='sibling')
  flaky = FunctionNode(func=flaky_node, name='flaky')
  join = JoinNode(name='join')
  wf = Workflow(
      name='body',
      edges=[
          (START, (flaky, sibling)),
          (flaky, join),
          (sibling, join),
      ],
      retry_config=RetryConfig(
          max_attempts=2,
          initial_delay=0.0,
          jitter=0.0,
          exceptions=[CustomRetryableError],
      ),
  )

  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  runner.plugin_manager.plugins.insert(0, InvariantPlugin())
  runner.plugin_manager.plugins.append(SlowAppendPlugin(name='slow_append'))
  session = await ss.create_session(app_name='test', user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  streamed_events = [
      event
      async for event in runner.run_async(
          user_id='u', session_id=session.id, new_message=msg
      )
  ]

  assert flaky_attempts == 2
  assert sibling_attempts == 1
  assert not any(e.partial for e in plugin_events)
  assert not any(e.partial for e in streamed_events)


@pytest.mark.asyncio
@pytest.mark.parametrize('nested', [False, True], ids=['flat', 'nested'])
@pytest.mark.parametrize(
    'sibling_finished',
    [False, True],
    ids=['sibling_running', 'sibling_finished'],
)
async def test_workflow_retry_reruns_only_failed_parallel_branch(
    nested: bool, sibling_finished: bool
) -> None:
  """A Workflow with retry_config retries only the failed parallel branch."""
  flaky_runs = sibling_runs = 0
  sibling_cancelled = False
  sibling_started = asyncio.Event()
  sibling_done = asyncio.Event()
  flaky_succeeded = asyncio.Event()
  joined_output = None

  @node()
  async def flaky(ctx: Context) -> str:
    nonlocal flaky_runs
    flaky_runs += 1
    await (sibling_done if sibling_finished else sibling_started).wait()
    if flaky_runs < 3:
      raise CustomError('flaky failed')
    flaky_succeeded.set()
    return 'flaky_ok'

  @node()
  async def sibling(ctx: Context) -> str | None:
    nonlocal sibling_runs, sibling_cancelled
    sibling_runs += 1
    sibling_started.set()
    if sibling_finished:
      sibling_done.set()
      return None
    try:
      await flaky_succeeded.wait()
    except asyncio.CancelledError:
      sibling_cancelled = True
      raise
    return 'sibling_ok'

  join = JoinNode(name='join')

  @node()
  async def collect(ctx: Context, node_input: Any) -> Any:
    nonlocal joined_output
    joined_output = node_input
    return node_input

  retry_config = RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0)
  branches = Workflow(
      name='branches',
      edges=[
          (START, (flaky, sibling)),
          ((flaky, sibling), join),
          (join, collect),
      ],
      retry_config=None if nested else retry_config,
  )
  wf = (
      Workflow(
          name='outer', edges=[(START, branches)], retry_config=retry_config
      )
      if nested
      else branches
  )

  await _run_workflow(wf)

  assert (sibling_cancelled, sibling_runs, flaky_runs) == (False, 1, 3)
  assert joined_output == {
      'flaky': 'flaky_ok',
      'sibling': None if sibling_finished else 'sibling_ok',
  }


def _retry(
    max_attempts: int, exceptions: list[type[Exception]] | None = None
) -> RetryConfig:
  """Returns a retry policy without backoff delays."""
  return RetryConfig(
      max_attempts=max_attempts,
      initial_delay=0.0,
      jitter=0.0,
      exceptions=exceptions,
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'child_retry,wf_retry,error_cls,expected_attempts',
    [
        (None, _retry(3), CustomRetryableError, [1, 2, 3]),
        (None, _retry(3, [CustomRetryableError]), CustomNonRetryableError, [1]),
        (_retry(2), _retry(4), CustomRetryableError, [1, 2]),
        (
            _retry(3, [CustomRetryableError]),
            _retry(3),
            CustomNonRetryableError,
            [1],
        ),
    ],
    ids=[
        'inherited_limit',
        'outside_exceptions',
        'child_own_limit',
        'child_own_exceptions',
    ],
)
async def test_workflow_retry_single_failing_child_attempts(
    child_retry: RetryConfig | None,
    wf_retry: RetryConfig,
    error_cls: type[Exception],
    expected_attempts: list[int],
) -> None:
  """A failing child uses its effective policy without workflow retry."""
  attempts: list[int] = []

  @node(retry_config=child_retry)
  async def failing(ctx: Context) -> str:
    attempts.append(ctx.attempt_count)
    raise error_cls('child failure')

  wf = Workflow(name='wf', edges=[(START, failing)], retry_config=wf_retry)
  with pytest.raises(error_cls, match='child failure'):
    await _run_workflow(wf)
  assert attempts == expected_attempts


@pytest.mark.asyncio
async def test_workflow_retry_does_not_retry_detached_dynamic_child() -> None:
  """A detached create_task(ctx.run_node(...)) failure is not retried."""
  runs = 0
  child_started = asyncio.Event()
  spawner_done = asyncio.Event()

  @node()
  async def detached_child(ctx: Context) -> str:
    nonlocal runs
    runs += 1
    child_started.set()
    await spawner_done.wait()
    raise CustomRetryableError('detached failure')

  @node(rerun_on_resume=True)
  async def spawner(ctx: Context) -> AsyncGenerator[str, None]:
    task = asyncio.create_task(ctx.run_node(detached_child))
    # Retrieve the task's exception so asyncio does not log it as unhandled.
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    await child_started.wait()
    yield 'spawned'
    spawner_done.set()

  wf = Workflow(
      name='wf',
      edges=[(START, spawner)],
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )
  with pytest.raises(CustomRetryableError, match='detached failure'):
    await asyncio.wait_for(_run_workflow(wf), timeout=5.0)
  assert runs == 1


@pytest.mark.asyncio
async def test_workflow_retry_retries_each_loop_turn_on_agent_copy() -> None:
  """Each loop turn retries a copy of the agent child, not the user's agent."""
  turn_attempts: dict[int, int] = {}
  completed_turns = 0
  seen_agents: list[BaseAgent] = []

  class _LoopAgent(BaseAgent):

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      nonlocal completed_turns
      seen_agents.append(self)
      turn = completed_turns + 1
      turn_attempts[turn] = turn_attempts.get(turn, 0) + 1
      if turn_attempts[turn] == 1:
        raise CustomRetryableError(f'transient failure on turn {turn}')
      completed_turns += 1
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          output=completed_turns,
      )

  @node()
  async def check_done(ctx: Context, node_input: int) -> None:
    ctx.route = 'again' if node_input < 2 else 'done'

  @node()
  async def finish(ctx: Context) -> str:
    return 'loop_complete'

  agent = _LoopAgent(name='loop_agent')
  wf = Workflow(
      name='wf',
      edges=[
          (START, agent),
          (agent, check_done, {'again': agent, 'done': finish}),
      ],
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )

  events, _, _ = await asyncio.wait_for(_run_workflow(wf), timeout=5.0)

  graph_agent = next(n for n in wf.graph.nodes if n.name == agent.name)
  assert agent.retry_config is None and graph_agent is not agent
  assert graph_agent.retry_config == wf.retry_config
  assert seen_agents[0] is seen_agents[1] and seen_agents[2] is seen_agents[3]
  assert turn_attempts == {1: 2, 2: 2}
  assert 'loop_complete' in [e.output for e in events if e.output is not None]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'update_kind', ['set_retry_config', 'clear_retry_config', 'replace_graph']
)
async def test_workflow_model_copy_updates_child_retry_config(
    update_kind: str,
) -> None:
  """Workflow.model_copy updates inherited child policies and keeps own ones."""
  workflow_policy = RetryConfig(max_attempts=4, initial_delay=0.0, jitter=0.0)
  own_policy = RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0)
  inherited_runs = 0

  @node()
  async def inherited_child(ctx: Context) -> str:
    nonlocal inherited_runs
    inherited_runs += 1
    if inherited_runs < 2:
      raise CustomRetryableError('inherited transient')
    return 'ok'

  @node(retry_config=own_policy)
  async def own_policy_child(ctx: Context) -> str:
    return 'done'

  def child_policies(workflow: Workflow) -> dict[str, RetryConfig | None]:
    return {
        n.name: n.retry_config
        for n in workflow.graph.nodes
        if n.name != START.name
    }

  edges = [(START, inherited_child, own_policy_child)]
  if update_kind == 'set_retry_config':
    wf = Workflow(name='wf', edges=edges)
    copied = node(wf, retry_config=workflow_policy)
  elif update_kind == 'clear_retry_config':
    wf = Workflow(name='wf', edges=edges, retry_config=workflow_policy)
    copied = wf.model_copy(update={'retry_config': None})
  else:
    wf = Workflow(
        name='wf',
        edges=[(START, own_policy_child)],
        retry_config=workflow_policy,
    )
    copied = wf.model_copy(
        update={'graph': Workflow(name='source', edges=edges).graph}
    )
  original_policies = child_policies(wf)
  inherits = update_kind != 'clear_retry_config'
  run_outcome = (
      contextlib.nullcontext()
      if inherits
      else pytest.raises(CustomRetryableError, match='inherited transient')
  )

  with run_outcome:
    await asyncio.wait_for(_run_workflow(copied), timeout=5.0)

  assert child_policies(copied) == {
      'inherited_child': workflow_policy if inherits else None,
      'own_policy_child': own_policy,
  }
  assert inherited_runs == (2 if inherits else 1)
  assert child_policies(wf) == original_policies


def test_workflow_without_retry_config_ignores_child_policies() -> None:
  """A Workflow without retry_config does not read its children's policies.

  Downstream tests build workflows from spec-constrained mock agents that
  have no retry_config attribute; those must not fail at construction.
  """
  agent = mock.MagicMock(spec=BaseAgent)
  agent.name = 'agent'

  wf = Workflow(name='wf', edges=[(START, agent)])

  assert any(n is agent for n in wf.graph.nodes)


@pytest.mark.parametrize(
    'expected,assigned',
    [(None, _retry(3)), (_retry(2), _retry(3)), (_retry(2), None)],
    ids=['set_after_build', 'replace_after_build', 'clear_after_build'],
)
def test_workflow_assigning_retry_config_after_construction_raises(
    expected: RetryConfig | None,
    assigned: RetryConfig | None,
) -> None:
  """Assigning retry_config on an existing Workflow raises ValidationError."""

  @node()
  async def step(ctx: Context) -> str:
    return 'ok'

  wf = Workflow(name='wf', edges=[(START, step)], retry_config=expected)
  with pytest.raises(ValidationError) as exc_info:
    wf.retry_config = assigned
  assert exc_info.value.errors()[0]['type'] == 'frozen_field'

  child = next(n for n in wf.graph.nodes if n.name == 'step')
  assert wf.retry_config == expected
  assert child.retry_config == expected


@pytest.mark.asyncio
async def test_in_place_retry_keeps_sibling_checkpoint_running(
    request: pytest.FixtureRequest,
) -> None:
  """A sibling completing in the same tick does not checkpoint FAILED."""
  branch_a_runs = 0
  branch_b_done = asyncio.Event()

  @node()
  async def branch_a(ctx: Context) -> str:
    nonlocal branch_a_runs
    branch_a_runs += 1
    if branch_a_runs == 1:
      raise CustomRetryableError('transient')
    await branch_b_done.wait()
    return 'a_ok'

  @node()
  async def branch_b(ctx: Context) -> str:
    branch_b_done.set()
    return 'b_ok'

  join = JoinNode(name='join')
  wf = Workflow(
      name='wf',
      edges=[(START, (branch_a, branch_b)), ((branch_a, branch_b), join)],
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  runner = _resumable_runner(wf, request)

  events = await runner.run_async(testing_utils.get_user_content('start'))

  checkpoints = [
      e.actions.agent_state['nodes']
      for e in events
      if e.actions and 'nodes' in (e.actions.agent_state or {})
  ]
  branch_a_statuses_after_b_completed = [
      nodes['branch_a']['status']
      for nodes in checkpoints
      if nodes.get('branch_b', {}).get('status') == NodeStatus.COMPLETED.value
  ]
  assert branch_a_statuses_after_b_completed[0] == NodeStatus.RUNNING.value
  assert set(branch_a_statuses_after_b_completed[1:]) == {
      NodeStatus.COMPLETED.value
  }


@pytest.mark.asyncio
async def test_workflow_retry_skips_parallel_worker_with_own_retry_config() -> (
    None
):
  """A worker with its own retry_config uses its own limit."""
  item_attempts: list[int] = []

  @node(
      parallel_worker=True,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  async def failing_worker(ctx: Context, node_input: str) -> str:
    item_attempts.append(ctx.attempt_count)
    raise CustomRetryableError('worker item exhausted its own budget')

  wf = Workflow(
      name='wf',
      edges=[(START, failing_worker)],
      retry_config=RetryConfig(max_attempts=4, initial_delay=0.0, jitter=0.0),
  )

  with pytest.raises(
      CustomRetryableError, match='worker item exhausted its own budget'
  ):
    await _run_workflow(wf)

  assert item_attempts == [1, 2]


@pytest.mark.asyncio
async def test_child_own_policy_keeps_workflow_budget_for_siblings() -> None:
  """A child's own retry_config leaves the workflow policy for siblings."""
  self_retrying_runs = workflow_retried_runs = 0
  workflow_retried_attempts: list[int] = []

  @node(retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0))
  async def self_retrying(ctx: Context) -> str:
    nonlocal self_retrying_runs
    self_retrying_runs += 1
    if self_retrying_runs < 3:
      raise CustomRetryableError('handled by child retry_config')
    return 'ok'

  @node()
  async def workflow_retried(ctx: Context) -> str:
    nonlocal workflow_retried_runs
    workflow_retried_runs += 1
    workflow_retried_attempts.append(ctx.attempt_count)
    if workflow_retried_runs == 1:
      raise CustomRetryableError('handled by workflow retry_config')
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, self_retrying), (self_retrying, workflow_retried)],
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )

  events, _, _ = await _run_workflow(wf)

  assert (self_retrying_runs, workflow_retried_runs) == (3, 2)
  assert workflow_retried_attempts == [1, 2]
  assert events[-1].output == 'done'


@pytest.mark.asyncio
async def test_in_place_retried_node_not_rerun_on_resume_after_later_failure(
    request: pytest.FixtureRequest,
) -> None:
  """An in-place-retried node is replayed when resuming a later failure.

  Setup: wf has RetryConfig(max_attempts=2) and runs first_node -> second_node.
    On the first invocation, first_node fails once (emitting an error event at
    wf@1/first_node@1) and succeeds on its in-place retry (emitting an output
    event at the same wf@1/first_node@1 path). second_node then exhausts its
    2 attempts, stopping the workflow before it finishes.
  Act: resume the stopped invocation.
  Assert: first_node is not rerun on resume (remains at 2 runs), and
    second_node receives first_node's recovered output and completes.
  """
  first_runs = 0
  second_runs = 0
  second_inputs: list[str] = []

  @node()
  async def first_node(ctx: Context) -> str:
    nonlocal first_runs
    first_runs += 1
    if first_runs == 1:
      raise CustomRetryableError('first_node transient failure')
    return 'first_ok'

  @node()
  async def second_node(ctx: Context, node_input: str) -> str:
    nonlocal second_runs
    second_runs += 1
    second_inputs.append(node_input)
    if second_runs <= 2:
      raise CustomRetryableError('second_node failed after budget spent')
    return f'{node_input}->second_ok'

  wf = Workflow(
      name='wf',
      edges=[
          (START, first_node),
          (first_node, second_node),
      ],
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  runner = _resumable_runner(wf, request)

  with pytest.raises(
      CustomRetryableError, match='second_node failed after budget spent'
  ):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert first_runs == 2
  assert second_runs == 2
  invocation_id = runner.session.events[0].invocation_id

  events = await runner.run_async(invocation_id=invocation_id)

  assert first_runs == 2
  assert second_runs == 3
  assert second_inputs == ['first_ok', 'first_ok', 'first_ok']
  assert (
      'wf@1/second_node@1',
      {'output': 'first_ok->second_ok'},
  ) in simplify_events_with_node(events)


@pytest.mark.asyncio
async def test_workflow_child_retry_runs_its_dynamic_children_again() -> None:
  """A child rejecting a ctx.run_node() result gets a new one on its retry."""
  generate_runs = 0

  @node()
  async def generate(ctx: Context) -> str:
    nonlocal generate_runs
    generate_runs += 1
    return f'draft_{generate_runs}'

  @node(rerun_on_resume=True)
  async def validate(ctx: Context) -> str:
    draft = await ctx.run_node(generate)
    if draft == 'draft_1':
      raise CustomRetryableError('draft_1 rejected')
    return draft

  wf = Workflow(
      name='wf',
      edges=[(START, validate)],
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )

  events, _, _ = await _run_workflow(wf)

  assert generate_runs == 2
  assert 'draft_2' in [e.output for e in events if e.output is not None]


@pytest.mark.asyncio
async def test_workflow_retry_retries_static_agent_child() -> None:
  """A static BaseAgent child is retried in place on a copy of the agent."""
  attempts = 0
  seen_agents: list[BaseAgent] = []
  seen_sub_parents: list[BaseAgent | None] = []
  seen_callback_counts: list[int] = []

  class _FlakyAgent(BaseAgent):
    callback_runs: int = 0

    def record_before_agent(self, callback_context: Any) -> None:
      self.callback_runs += 1

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      nonlocal attempts
      attempts += 1
      seen_agents.append(self)
      seen_callback_counts.append(self.callback_runs)
      sub = self.find_agent('sub_agent')
      seen_sub_parents.append(sub.parent_agent if sub is not None else None)
      if attempts < 3:
        raise CustomRetryableError('transient agent failure')
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          output='agent_ok',
      )

  agent = _FlakyAgent(
      name='flaky_agent',
      sub_agents=[BaseAgent(name='sub_agent')],
  )
  agent.before_agent_callback = agent.record_before_agent

  wf = Workflow(
      name='wf',
      edges=[(START, agent)],
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )

  events, _, _ = await asyncio.wait_for(_run_workflow(wf), timeout=5.0)

  assert attempts == 3
  assert agent.retry_config is None
  assert agent.callback_runs == 0
  assert seen_callback_counts == [1, 2, 3]
  assert len(seen_agents) == 3
  assert seen_agents[0] is not agent
  assert seen_agents[0] is seen_agents[1] is seen_agents[2]
  assert seen_agents[0].retry_config == wf.retry_config
  assert seen_sub_parents == seen_agents
  assert 'agent_ok' in [e.output for e in events if e.output is not None]
