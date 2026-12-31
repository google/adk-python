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

"""Tests for NodeRunner retry logic on failures."""

import asyncio
from typing import Any
from typing import AsyncGenerator
from unittest import mock

from google.adk import platform as adk_platform
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App
from google.adk.events.event import Event
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.workflow import BaseNode
from google.adk.workflow import Edge
from google.adk.workflow import FunctionNode
from google.adk.workflow import START
from google.adk.workflow._errors import DynamicNodeFailError
from google.adk.workflow._errors import NodeTimeoutError
from google.adk.workflow._graph import Graph
from google.adk.workflow._join_node import JoinNode
from google.adk.workflow._node import Node
from google.adk.workflow._node import node
from google.adk.workflow._node_runner import NodeRunner
from google.adk.workflow._node_status import NodeStatus
from google.adk.workflow._retry_config import RetryConfig
from google.adk.workflow._workflow import Workflow
from google.genai import types
from pydantic import ConfigDict
from pydantic import Field
from pydantic import ValidationError
import pytest
from typing_extensions import override

from tests.unittests import testing_utils

from .workflow_testing_utils import _FlakyNode
from .workflow_testing_utils import create_runner
from .workflow_testing_utils import CustomNonRetryableError
from .workflow_testing_utils import CustomRetryableError
from .workflow_testing_utils import run_workflow as _run_workflow
from .workflow_testing_utils import simplify_events_with_node
from .workflow_testing_utils import TestingNode


@pytest.mark.asyncio
async def test_node_retries_on_matched_exception_string(
    request: pytest.FixtureRequest,
):
  """A node retries when raised exception matches a string name in RetryConfig.exceptions.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. FlakyNode fails twice with CustomRetryableError.
  Act: Run the workflow.
  Assert: FlakyNode succeeds on 3rd attempt, full workflow completes.
  """

  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  # Node will fail 2 times, then succeed on 3rd attempt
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
  agent = Workflow(
      name='test_workflow_agent_retry',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  events, _, _ = await _run_workflow(agent)

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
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
async def test_node_fails_immediately_on_unmatched_exception_string(
    request: pytest.FixtureRequest,
):
  """A node fails immediately when raised exception does not match configured string names.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. FlakyNode fails with CustomNonRetryableError.
  Act: Run the workflow.
  Assert: Execution completes normally and emits CustomNonRetryableError event immediately without retry.
  """

  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  # Node will fail 1 time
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
  agent = Workflow(
      name='test_workflow_agent_no_retry',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = []

  # When the workflow is executed
  with pytest.raises(CustomNonRetryableError):
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)

  # Assert that the node error is persisted in session as an event
  error_events = [
      e
      for e in events
      if isinstance(e, Event) and e.error_code == 'CustomNonRetryableError'
  ]
  assert len(error_events) == 1
  assert error_events[0].error_message == 'Unexpected failure'

  assert simplify_events_with_node(events) == [
      (
          'test_workflow_agent_no_retry@1/NodeA@1',
          {'output': 'Executing A'},
      ),
  ]
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 1


@pytest.mark.asyncio
async def test_retry_occurs_for_any_exception_when_exceptions_not_specified(
    request: pytest.FixtureRequest,
):
  """A node retries on any exception when RetryConfig.exceptions is not specified.

  Setup: Workflow with NodeA -> FlakyNode. FlakyNode fails once with ValueError.
  Act: Run the workflow with exceptions=None in RetryConfig.
  Assert: FlakyNode succeeds on 2nd attempt, workflow completes.
  """
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  # Node will fail 1 time, then succeed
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
  agent = Workflow(
      name='test_workflow_agent_retry_all',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )

  events, _, _ = await _run_workflow(agent)

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
      (
          'test_workflow_agent_retry_all@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retry_all@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
  ]
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 2


@pytest.mark.asyncio
async def test_node_receives_incrementing_attempt_counts(
    request: pytest.FixtureRequest,
):
  """A node receives the current attempt count in its context for each attempt.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. FlakyNode fails twice before success.
  Act: Run the workflow.
  Assert: FlakyNode observes attempt_counts [1, 2, 3] in context across attempts.
  """
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  # Node will fail 2 times, then succeed on 3rd attempt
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
  agent = Workflow(
      name='test_retry_count_populated_correctly',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  events, _, _ = await _run_workflow(agent)

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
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
async def test_node_stops_retrying_after_max_attempts(
    request: pytest.FixtureRequest,
):
  """A node fails with the original exception after exceeding max_attempts.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. FlakyNode fails persistently, max_attempts=3.
  Act: Run the workflow.
  Assert: Execution completes normally and emits CustomRetryableError event after 3 total attempts.
  """
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  # Node will fail 4 times, but max_attempts is 3.
  # Total attempts = 3 (1 initial + 2 retries).
  # Attempt 1: retry_count = 0, fails.
  # Attempt 2: retry_count = 1, fails.
  # Attempt 3: retry_count = 2, fails. Now _should_retry_node returns False.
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
  agent = Workflow(
      name='test_workflow_agent_max_attempts',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = []

  # When the workflow is executed
  with pytest.raises(CustomRetryableError):
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)

  # Assert that the node error is persisted in session as an event after max attempts
  error_events = [
      e
      for e in events
      if isinstance(e, Event) and e.error_code == 'CustomRetryableError'
  ]
  assert len(error_events) == 3
  for err in error_events:
    assert err.error_message == 'Persisted failure'

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
      (
          'test_workflow_agent_max_attempts@1/NodeA@1',
          {'output': 'Executing A'},
      ),
  ]
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 3


@pytest.mark.asyncio
async def test_node_fails_immediately_without_retry_config(
    request: pytest.FixtureRequest,
):
  """A node fails immediately on exception when it has no retry configuration.

  Setup: Workflow with NodeA -> FlakyNode. FlakyNode has retry_config=None.
  Act: Run the workflow.
  Assert: Execution completes normally and emits ValueError event immediately on first failure.
  """
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  # Node will fail 1 time
  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=ValueError('Any failure'),
      retry_config=None,
  )
  agent = Workflow(
      name='test_workflow_agent_fails_without_retry_config',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = []

  # When the workflow is executed
  with pytest.raises(ValueError):
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)

  # Assert that the node error is persisted in session as an event
  error_events = [
      e for e in events if isinstance(e, Event) and e.error_code == 'ValueError'
  ]
  assert len(error_events) == 1
  assert error_events[0].error_message == 'Any failure'

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
      (
          'test_workflow_agent_fails_without_retry_config@1/NodeA@1',
          {'output': 'Executing A'},
      ),
  ]
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 1


@pytest.mark.asyncio
async def test_node_retries_with_default_config_when_empty(
    request: pytest.FixtureRequest,
):
  """A node uses default retry settings when provided with an empty RetryConfig.

  Setup: Workflow with NodeA -> FlakyNode. FlakyNode has empty RetryConfig().
  Act: Run the workflow.
  Assert: FlakyNode succeeds on 2nd attempt using default retry behavior.
  """
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  # Node will fail 1 time, then succeed
  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=2,
      tracker=tracker,
      exception_to_raise=ValueError('Another failure'),
      retry_config=RetryConfig(),
  )
  agent = Workflow(
      name='test_workflow_agent_retries_with_empty_retry_config',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )

  events, _, _ = await _run_workflow(agent)

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
      (
          'test_workflow_agent_retries_with_empty_retry_config@1/NodeA@1',
          {'output': 'Executing A'},
      ),
      (
          'test_workflow_agent_retries_with_empty_retry_config@1/FlakyNode@1',
          {'output': 'Executing B'},
      ),
  ]
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 2


@pytest.mark.asyncio
async def test_node_waits_for_initial_delay_before_retry(
    request: pytest.FixtureRequest,
):
  """A node sleeps for the specified initial delay before attempting a retry.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. FlakyNode has initial_delay=5.0.
  Act: Run the workflow, mocking asyncio.sleep.
  Assert: FlakyNode succeeds on 2nd attempt, sleep called with 5.0.
  """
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
  agent = Workflow(
      name='test_workflow_agent_retry_delay',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')

  with mock.patch.object(
      asyncio, 'sleep', new_callable=mock.AsyncMock
  ) as mock_sleep:
    events = []
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)
    mock_sleep.assert_any_await(5.0)

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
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
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 2


@pytest.mark.asyncio
async def test_retry_applies_backoff_strategy(request: pytest.FixtureRequest):
  """A node increases sleep delay on subsequent retries according to the backoff factor.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. initial_delay=2.0, backoff_factor=3.0.
  Act: Run the workflow, mocking asyncio.sleep.
  Assert: Sleep called with delays [2.0, 2.0, 6.0] matching backoff math.
  """
  tracker = {'iteration_count': 0}
  node_a = TestingNode(name='NodeA', output='Executing A')

  flaky_node = _FlakyNode(
      name='FlakyNode',
      message='Executing B',
      succeed_on_iteration=4,  # Fails 3 times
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
  agent = Workflow(
      name='test_workflow_agent_retry_backoff',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')

  with mock.patch('asyncio.sleep', new_callable=mock.AsyncMock) as mock_sleep:
    events = []
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)
    # Attempt 1 (First Retry): fails, delay = 2.0 * (3.0 ** 0) = 2.0
    # Attempt 2 (Second Retry): fails, delay = 2.0 * (3.0 ** 1) = 6.0
    # Attempt 3 (Third Retry): fails, delay = 2.0 * (3.0 ** 2) = 18.0
    mock_sleep.assert_has_awaits(
        [mock.call(2.0), mock.call(6.0), mock.call(18.0)]
    )

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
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
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 4


@pytest.mark.asyncio
async def test_retry_applies_random_jitter(request: pytest.FixtureRequest):
  """A node adjusts retry delay with random jitter when configured.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. jitter=0.5, initial_delay=4.0.
  Act: Run the workflow, mocking random.uniform to return -1.0.
  Assert: Sleep called with 3.0 (4.0 + -1.0).
  """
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
  agent = Workflow(
      name='test_workflow_agent_retry_jitter',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')

  mock_random = mock.Mock()
  mock_random.uniform = mock.Mock(return_value=-1.0)
  adk_platform.set_random_provider(lambda: mock_random)
  try:
    with mock.patch('asyncio.sleep', new_callable=mock.AsyncMock) as mock_sleep:
      events = []
      async for event in runner.run_async(
          user_id='u', session_id=session.id, new_message=msg
      ):
        events.append(event)

      # 4.0 + (-1.0) = 3.0
      mock_sleep.assert_any_await(3.0)
      # Called with -0.5 * 4.0, 0.5 * 4.0
      mock_random.uniform.assert_called_once_with(-2.0, 2.0)
  finally:
    adk_platform.reset_random_provider()

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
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
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 2


@pytest.mark.asyncio
async def test_node_retries_on_exception_class_match(
    request: pytest.FixtureRequest,
):
  """A node retries when raised exception matches a class type in RetryConfig.exceptions.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. exceptions=[CustomRetryableError] (class).
  Act: Run the workflow.
  Assert: FlakyNode succeeds on 3rd attempt after matching exception class.
  """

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
          exceptions=[CustomRetryableError],  # class, not string
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  agent = Workflow(
      name='test_retry_exception_classes',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  events, _, _ = await _run_workflow(agent)

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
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
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 3


@pytest.mark.asyncio
async def test_node_retries_on_mixed_exception_types(
    request: pytest.FixtureRequest,
):
  """A node retries when exception matches either string name or class type in config.

  Setup: Workflow with NodeA -> FlakyNode -> NodeC. exceptions=[CustomRetryableError, 'ValueError'].
  Act: Run the workflow.
  Assert: FlakyNode succeeds on 2nd attempt after matching mixed types.
  """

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
          exceptions=[CustomRetryableError, 'ValueError'],  # mixed
      ),
  )
  node_c = TestingNode(name='NodeC', output='Executing C')
  agent = Workflow(
      name='test_retry_mixed_exceptions',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
          Edge(from_node=flaky_node, to_node=node_c),
      ],
  )

  events, _, _ = await _run_workflow(agent)

  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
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
  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 2


@pytest.mark.asyncio
async def test_node_fails_immediately_on_unmatched_exception_class(
    request: pytest.FixtureRequest,
):
  """A node fails immediately when raised exception does not match configured class types.

  Setup: Workflow with NodeA -> FlakyNode. exceptions=[CustomRetryableError] (class).
  Act: Run the workflow. FlakyNode raises CustomNonRetryableError.
  Assert: Execution completes normally and emits CustomNonRetryableError event immediately.
  """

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
          exceptions=[CustomRetryableError],  # class, won't match
      ),
  )
  agent = Workflow(
      name='test_retry_exception_class_no_match',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = []

  # When the workflow is executed
  with pytest.raises(CustomNonRetryableError):
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)

  # Assert that the node error is persisted in session as an event
  error_events = [
      e
      for e in events
      if isinstance(e, Event) and e.error_code == 'CustomNonRetryableError'
  ]
  assert len(error_events) == 1
  assert error_events[0].error_message == 'Unexpected failure'

  flaky_node_in_agent = next(
      n for n in agent.graph.nodes if n.name == 'FlakyNode'
  )
  assert flaky_node_in_agent.tracker['iteration_count'] == 1


def test_retry_config_rejects_invalid_exception_types():
  """Tests that RetryConfig rejects non-string, non-class exception entries."""
  with pytest.raises(ValueError, match='exception class names'):
    RetryConfig(exceptions=[42])


def test_retry_config_normalizes_classes_to_strings():
  """Tests that exception classes are normalized to their names."""
  config = RetryConfig(exceptions=[ValueError, 'KeyError'])
  assert config.exceptions == ['ValueError', 'KeyError']


@pytest.mark.asyncio
async def test_error_event_emitted_on_failure(
    request: pytest.FixtureRequest,
):
  """Tests that an error event is emitted when a node raises an exception.

  Setup: Workflow with NodeA -> FlakyNode. FlakyNode fails with ValueError.
  Act: Run the workflow.
  Assert: Execution completes normally and emits ValueError event.
  """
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
  agent = Workflow(
      name='test_error_event',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=flaky_node),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = []

  # When the workflow is executed
  with pytest.raises(ValueError):
    async for event in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg
    ):
      events.append(event)

  # Find the error event emitted by the failed node.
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
  """Tests that an error event is emitted for each failed retry attempt."""
  tracker = {'iteration_count': 0}

  # Node will fail 2 times, then succeed on 3rd attempt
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
  agent = Workflow(
      name='test_error_event_retry',
      edges=[
          Edge(from_node=START, to_node=flaky_node),
      ],
  )

  ss = InMemorySessionService()
  runner = create_runner(app_name=agent.name, node=agent, session_service=ss)
  session = await ss.create_session(app_name=agent.name, user_id='u')
  msg = types.Content(parts=[types.Part(text='start')], role='user')
  events = []

  # When the workflow is executed
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg
  ):
    events.append(event)

  # Two failures before success → two error events.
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

  # The node should still produce its output after retries.
  results = simplify_events_with_node(events)
  filtered_results = [
      r
      for r in results
      if not (isinstance(r[1], str) and 'Retrying in' in r[1])
  ]
  assert filtered_results == [
      (
          'test_error_event_retry@1/FlakyNode@1',
          {'output': 'Success'},
      ),
  ]


@pytest.mark.asyncio
async def test_node_runner_timeout():
  async def slow_route(ctx, node_input):
    await asyncio.sleep(2)
    return 'done'

  node = TestingNode(name='SlowNode', route=slow_route, timeout=0.1)

  agent = Workflow(
      name='test_timeout',
      edges=[(START, node)],
  )

  # Workflow should yield a timeout error event
  with pytest.raises(NodeTimeoutError) as exc_info:
    await _run_workflow(agent)
  assert 'SlowNode' in str(exc_info.value)
  assert 'timed out' in str(exc_info.value)


@pytest.mark.asyncio
async def test_node_runner_prefers_api_status_for_error_code():
  """NodeRunner uses the exception's canonical `.status` string as the error code.

  A genai/Gatekeeper failure carries `.status` (e.g. "PERMISSION_DENIED") and
  the human-readable message in `str(e)`; both should reach the emitted event.
  """

  class ClientError(Exception):

    def __init__(self):
      self.status = 'PERMISSION_DENIED'
      self.code = 403
      super().__init__(
          '403 PERMISSION_DENIED. Egress request is not authorized'
      )

  async def failing_route(ctx, node_input):
    raise ClientError()

  err_node = TestingNode(name='ErrNode', route=failing_route)
  enqueued: list[Event] = []

  async def _capture(event):
    enqueued.append(event)

  ic = InvocationContext(
      invocation_id='status_inv',
      agent=mock.MagicMock(spec=BaseAgent),
      session=Session(
          id='test_session', app_name='test_app', user_id='test_user'
      ),
      session_service=InMemorySessionService(),
  )
  object.__setattr__(ic, '_enqueue_event', mock.AsyncMock(side_effect=_capture))
  parent_ctx = Context(invocation_context=ic, node_path='')

  ctx = await NodeRunner(node=err_node, parent_ctx=parent_ctx).run()

  assert isinstance(ctx.error, ClientError)
  error_events = [e for e in enqueued if e.error_code]
  assert error_events, 'expected an error event to be enqueued'
  assert error_events[0].error_code == 'PERMISSION_DENIED'
  assert 'Egress request is not authorized' in error_events[0].error_message


@pytest.mark.asyncio
async def test_node_runner_falls_back_to_class_name_without_status():
  """Without a string `.status`, the error code is the exception class name."""

  async def failing_route(ctx, node_input):
    raise ValueError('boom')

  err_node = TestingNode(name='ErrNode', route=failing_route)
  enqueued: list[Event] = []

  async def _capture(event):
    enqueued.append(event)

  ic = InvocationContext(
      invocation_id='fallback_inv',
      agent=mock.MagicMock(spec=BaseAgent),
      session=Session(
          id='test_session', app_name='test_app', user_id='test_user'
      ),
      session_service=InMemorySessionService(),
  )
  object.__setattr__(ic, '_enqueue_event', mock.AsyncMock(side_effect=_capture))
  parent_ctx = Context(invocation_context=ic, node_path='')

  await NodeRunner(node=err_node, parent_ctx=parent_ctx).run()

  error_events = [e for e in enqueued if e.error_code]
  assert error_events, 'expected an error event to be enqueued'
  assert error_events[0].error_code == 'ValueError'


def test_dynamic_node_fail_error_surfaces_wrapped_error_attrs():
  """DynamicNodeFailError reads status/details off the wrapped error generically."""

  # genai client exposes `.code` (not `.status_code`) and `.details`.
  class GenaiClientError(Exception):

    def __init__(self):
      self.code = 403
      self.details = 'Egress request is not authorized'
      super().__init__('403 PERMISSION_DENIED')

  genai_err = GenaiClientError()
  dynamic_err = DynamicNodeFailError(
      message='Dynamic node ChildNode failed',
      error=genai_err,
      error_node_path='parent/ChildNode',
  )
  assert dynamic_err.status_code == 403  # via `.code` fallback
  assert dynamic_err.details == 'Egress request is not authorized'
  assert dynamic_err.error is genai_err
  # `.cause` was removed; Python's own `__cause__` chaining covers it.
  assert not hasattr(dynamic_err, 'cause')

  # Raw httpx-style error: body lives on `.response.text`.
  class HttpxError(Exception):

    def __init__(self):
      self.status_code = 403

      class _Resp:
        text = 'forbidden body'

      self.response = _Resp()
      super().__init__('403 Forbidden')

  httpx_err = HttpxError()
  dynamic_err2 = DynamicNodeFailError(
      message='x', error=httpx_err, error_node_path='p'
  )
  assert dynamic_err2.status_code == 403
  assert (
      dynamic_err2.details == 'forbidden body'
  )  # via `.response.text` fallback


@pytest.mark.asyncio
async def test_parent_node_retries_on_dynamic_child_failure():
  """A parent node with retry_config retries when a dynamic child node fails.

  Earlier completed dynamic children under the parent are replayed from cache
  without re-running, while the failing dynamic child is retried.
  """
  completed_runs = 0
  flaky_runs = 0

  @node
  async def completed_child(ctx: Context):
    nonlocal completed_runs
    completed_runs += 1
    return 'step1_ok'

  @node
  async def flaky_child(ctx: Context):
    nonlocal flaky_runs
    flaky_runs += 1
    if flaky_runs < 3:
      raise CustomRetryableError('Dynamic child failed')
    return 'step2_recovered'

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(
          max_attempts=3,
          initial_delay=0.0,
          jitter=0.0,
          exceptions=[CustomRetryableError],
      ),
  )
  async def parent_node(ctx: Context):
    r1 = await ctx.run_node(completed_child)
    r2 = await ctx.run_node(flaky_child)
    return f'{r1}:{r2}'

  wf = Workflow(name='wf', edges=[(START, parent_node)])
  events, _, _ = await _run_workflow(wf)

  assert completed_runs == 1
  assert flaky_runs == 3
  outputs = [e.output for e in events if e.output is not None]
  assert 'step1_ok:step2_recovered' in outputs


@pytest.mark.asyncio
async def test_parent_node_waits_before_retrying_after_a_child_failure():
  """A parent node waits its retry delay before it runs a failed child again."""
  runs = 0

  @node
  async def flaky_child(ctx: Context):
    nonlocal runs
    runs += 1
    if runs == 1:
      raise CustomRetryableError('Dynamic child failed')
    return 'recovered'

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(max_attempts=2, initial_delay=5.0, jitter=0.0),
  )
  async def parent_node(ctx: Context):
    return await ctx.run_node(flaky_child)

  wf = Workflow(name='wf', edges=[(START, parent_node)])
  with mock.patch.object(
      asyncio, 'sleep', new_callable=mock.AsyncMock
  ) as mock_sleep:
    await _run_workflow(wf)

  mock_sleep.assert_any_await(5.0)
  assert runs == 2


@pytest.mark.asyncio
async def test_parent_node_retries_on_dynamic_sub_workflow_failure():
  """A parent node with retry_config retries when a dynamic Workflow child fails.

  Completed nodes inside the dynamic sub-workflow are fast-forwarded from
  session events while the failing child inside the sub-workflow re-executes.
  """
  inner_completed_runs = 0
  inner_flaky_runs = 0

  @node
  async def inner_ok(ctx: Context):
    nonlocal inner_completed_runs
    inner_completed_runs += 1
    return 'inner_ok'

  @node
  async def inner_flaky(ctx: Context, node_input: Any):
    nonlocal inner_flaky_runs
    inner_flaky_runs += 1
    if inner_flaky_runs < 3:
      raise CustomRetryableError('Inner sub-workflow node failed')
    return f'{node_input}+inner_recovered'

  sub_wf = Workflow(
      name='sub_wf',
      edges=[(START, inner_ok, inner_flaky)],
  )

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(
          max_attempts=3,
          initial_delay=0.0,
          jitter=0.0,
          exceptions=[CustomRetryableError],
      ),
  )
  async def parent_node(ctx: Context):
    return await ctx.run_node(sub_wf)

  wf = Workflow(name='wf', edges=[(START, parent_node)])
  events, _, _ = await _run_workflow(wf)

  assert inner_completed_runs == 1
  assert inner_flaky_runs == 3
  outputs = [e.output for e in events if e.output is not None]
  assert 'inner_ok+inner_recovered' in outputs


@pytest.mark.asyncio
async def test_parent_node_plain_exception_retry_reruns_dynamic_children():
  """A parent node retrying on its own exception re-runs its dynamic children."""
  child_runs = 0
  parent_runs = 0

  @node
  async def child_node(ctx: Context):
    nonlocal child_runs
    child_runs += 1
    return f'child_run_{child_runs}'

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(
          max_attempts=3,
          initial_delay=0.0,
          jitter=0.0,
          exceptions=[CustomRetryableError],
      ),
  )
  async def parent_node(ctx: Context):
    nonlocal parent_runs
    parent_runs += 1
    res = await ctx.run_node(child_node)
    if parent_runs < 3:
      raise CustomRetryableError('Parent failed after child completed')
    return res

  wf = Workflow(name='wf', edges=[(START, parent_node)])
  events, _, _ = await _run_workflow(wf)

  assert parent_runs == 3
  assert child_runs == 3
  outputs = [e.output for e in events if e.output is not None]
  assert 'child_run_3' in outputs


@pytest.mark.asyncio
async def test_parent_node_child_failure_retry_skips_rejected_child_result():
  """A retry after a child failure does not replay a result the parent rejected.

  Attempt 1 rejects the child's result by raising, attempt 2 fails inside the
  child, and attempt 3 must run the child again instead of replaying the
  result attempt 1 already rejected.
  """
  fetch_runs = 0

  @node
  async def fetch(ctx: Context):
    nonlocal fetch_runs
    fetch_runs += 1
    if fetch_runs == 2:
      raise CustomRetryableError('Fetch failed')
    return f'fetch_{fetch_runs}'

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(
          max_attempts=3,
          initial_delay=0.0,
          jitter=0.0,
          exceptions=[CustomRetryableError],
      ),
  )
  async def parent_node(ctx: Context):
    res = await ctx.run_node(fetch)
    if res == 'fetch_1':
      raise CustomRetryableError('Parent rejected the first result')
    return res

  wf = Workflow(name='wf', edges=[(START, parent_node)])
  events, _, _ = await _run_workflow(wf)

  assert fetch_runs == 3
  outputs = [e.output for e in events if e.output is not None]
  assert 'fetch_3' in outputs


@pytest.mark.asyncio
async def test_dynamic_function_node_retry_gets_fresh_arguments():
  """A retried dynamic FunctionNode does not see arguments mutated earlier."""
  seen = []

  def child(items: list[int]) -> int:
    seen.append(list(items))
    items.append(99)
    if len(seen) == 1:
      raise CustomRetryableError('Child failed after changing its input')
    return len(items)

  child_node = FunctionNode(
      func=child,
      parameter_binding='node_input',
      retry_config=RetryConfig(
          max_attempts=2,
          initial_delay=0.0,
          jitter=0.0,
          exceptions=[CustomRetryableError],
      ),
  )

  @node(rerun_on_resume=True)
  async def parent_node(ctx: Context):
    return await ctx.run_node(child_node, node_input={'items': [1, 2]})

  wf = Workflow(name='wf', edges=[(START, parent_node)])
  events, _, _ = await _run_workflow(wf)

  assert seen == [[1, 2], [1, 2]]
  outputs = [e.output for e in events if e.output is not None]
  assert 3 in outputs


@pytest.mark.asyncio
async def test_parent_retry_replays_work_of_a_child_that_failed() -> None:
  """A retried parent replays what a failed child had completed.

  The child has no retry_config of its own and fails with its own error after
  its grandchild finished. The parent's retry runs the child again, and the
  child's call replays the grandchild instead of running it a second time.
  """
  runs = {'grandchild': 0, 'child': 0}

  @node
  async def grandchild(ctx: Context):
    runs['grandchild'] += 1
    return 'grandchild_done'

  @node(rerun_on_resume=True)
  async def child(ctx: Context):
    runs['child'] += 1
    result = await ctx.run_node(grandchild)
    if runs['child'] == 1:
      raise CustomRetryableError('child fails once after its grandchild')
    return f'child:{result}'

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  async def parent(ctx: Context):
    return await ctx.run_node(child)

  wf = Workflow(name='wf', edges=[(START, parent)])
  events, _, _ = await _run_workflow(wf)

  assert runs == {'grandchild': 1, 'child': 2}
  outputs = [e.output for e in events if e.output is not None]
  assert 'child:grandchild_done' in outputs


@pytest.mark.asyncio
async def test_workflow_timeout_retry_replays_finished_branch() -> None:
  """A Workflow retried after its timeout runs a finished branch only once."""
  runs = {'branch_a': 0, 'branch_b': 0}

  @node()
  async def branch_a(ctx: Context) -> str:
    runs['branch_a'] += 1
    return 'a_out'

  @node()
  async def branch_b(ctx: Context) -> str:
    runs['branch_b'] += 1
    if runs['branch_b'] == 1:
      await asyncio.sleep(10)
    return 'b_out'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[
          (START, (branch_a, branch_b)),
          ((branch_a, branch_b), JoinNode(name='join')),
      ],
      timeout=0.5,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  outer_wf = Workflow(name='outer_wf', edges=[(START, inner_wf)])

  events, _, _ = await _run_workflow(outer_wf)

  assert runs == {'branch_a': 1, 'branch_b': 2}
  outputs = [e.output for e in events if e.output is not None]
  assert {'branch_a': 'a_out', 'branch_b': 'b_out'} in outputs


@pytest.mark.asyncio
async def test_workflow_retry_with_parallel_branches_runs_succeeded_branch_once() -> (
    None
):
  """A Workflow with retry_config runs a succeeded sibling branch only once.

  branch_a inherits the workflow's retry_config and retries in place after
  branch_b has finished, so branch_b is not rerun.
  """
  branch_a_runs = 0
  branch_b_runs = 0
  branch_b_done = asyncio.Event()

  @node()
  async def branch_a(ctx: Context) -> str:
    nonlocal branch_a_runs
    branch_a_runs += 1
    await branch_b_done.wait()
    if branch_a_runs == 1:
      await asyncio.sleep(0.01)
      raise CustomRetryableError('branch_a failed once')
    return 'a_out'

  @node()
  async def branch_b(ctx: Context) -> str:
    nonlocal branch_b_runs
    branch_b_runs += 1
    branch_b_done.set()
    return 'b_out'

  join = JoinNode(name='join')
  wf = Workflow(
      name='parallel_wf',
      edges=[
          (START, (branch_a, branch_b)),
          ((branch_a, branch_b), join),
      ],
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )

  events, _, _ = await _run_workflow(wf)

  assert branch_a_runs == 2
  assert branch_b_runs == 1
  outputs = {
      e.node_info.path: e.output
      for e in events
      if e.node_info and e.output is not None
  }
  assert outputs == {
      'parallel_wf@1/branch_b@1': 'b_out',
      'parallel_wf@1/branch_a@1': 'a_out',
      'parallel_wf@1/join@1': {'branch_a': 'a_out', 'branch_b': 'b_out'},
  }


@pytest.mark.asyncio
async def test_parallel_worker_never_reruns_the_batch_for_an_item_failure() -> (
    None
):
  """A parallel worker Node reports an item failure without rerunning the batch.

  A Node subclass with parallel_worker=True keeps retry_config on both the
  outer node and the inner item node. Once the item node exhausts its
  attempts, the outer node must not retry the batch again.
  """
  invocation_context = InvocationContext(
      invocation_id='retry_inv',
      agent=mock.MagicMock(spec=BaseAgent),
      session=Session(
          id='test_session', app_name='test_app', user_id='test_user'
      ),
      session_service=InMemorySessionService(),
  )
  object.__setattr__(invocation_context, '_enqueue_event', mock.AsyncMock())
  root_ctx = Context(invocation_context=invocation_context, node_path='')

  class _FlakyParallelWorker(Node):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    parallel_worker: bool = True
    tracker: dict[str, int] = Field(default_factory=dict)

    @override
    async def run_node_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      self.tracker['iteration_count'] = (
          self.tracker.get('iteration_count', 0) + 1
      )
      raise CustomRetryableError('item failed')
      yield

  worker = _FlakyParallelWorker(
      name='worker',
      retry_config=RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0),
  )

  ctx = await NodeRunner(node=worker, parent_ctx=root_ctx).run(
      node_input=['only_item']
  )

  assert isinstance(ctx.error, CustomRetryableError)
  assert ctx.attempt_count == 1
  assert worker.tracker['iteration_count'] == 3


async def test_parallel_worker_does_not_retry_batch_on_outer_failure() -> None:
  """A parallel worker Node does not retry outer worker failures."""
  runs: list[str] = []

  class _OuterParallelWorker(Node):

    @override
    async def run_node_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      runs.append(node_input)
      yield node_input

  rc = RetryConfig(max_attempts=3, initial_delay=0.0, jitter=0.0)
  # Each item passes output_schema=str; the collected list[str] fails outer
  # validation after both run. A concurrency cap of 1 fixes run order.
  worker = _OuterParallelWorker(
      name='worker',
      parallel_worker=True,
      max_parallel_workers=1,
      output_schema=str,
      retry_config=rc,
  )
  producer = node(lambda: ['first', 'second'], name='p')
  wf = Workflow(name='outer_retry_wf', edges=[(START, producer, worker)])
  runner = testing_utils.InMemoryRunner(app=App(name=wf.name, root_agent=wf))

  with pytest.raises(ValidationError):
    await runner.run_async('start')

  codes = [
      event.error_code
      for event in runner.session.events
      if event.error_code
      and event.node_info.path == 'outer_retry_wf@1/worker@1'
  ]
  assert codes == ['ValidationError']
  assert runs == ['first', 'second']
