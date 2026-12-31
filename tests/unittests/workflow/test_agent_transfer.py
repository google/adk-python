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

"""Integration tests for multi-agent dynamic transfers in ADK 2.0."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from collections.abc import Callable
from typing import Any

from google.adk import workflow
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import Agent
from google.adk.agents.loop_agent import LoopAgent
from google.adk.agents.loop_agent import LoopAgentState
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.agents.sequential_agent import SequentialAgentState
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.exit_loop_tool import exit_loop
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.adk.workflow._dynamic_node_scheduler import DynamicNodeScheduler
from google.adk.workflow._errors import WorkflowDataError
from google.genai import errors
from google.genai import types
from google.genai.types import Part
import pytest

from tests.unittests import testing_utils


def transfer_call_part(agent_name: str) -> Part:
  return Part.from_function_call(
      name='transfer_to_agent', args={'agent_name': agent_name}
  )


TRANSFER_RESPONSE_PART = Part.from_function_response(
    name='transfer_to_agent', response={'result': None}
)

FORCED_TRANSFER_CALL_PART = Part.from_function_call(
    name='force_transfer', args={}
)

FORCED_TRANSFER_RESPONSE_PART = Part.from_function_response(
    name='force_transfer', response={'status': 'ok'}
)


END_OF_AGENT = testing_utils.END_OF_AGENT


def force_transfer_tool(
    target_name: str,
) -> Callable[[ToolContext], dict[str, str]]:
  """Builds a tool that requests a transfer without going through the transfer tool."""

  def force_transfer(tool_context: ToolContext) -> dict[str, str]:
    tool_context.actions.transfer_to_agent = target_name
    return {'status': 'ok'}

  return force_transfer


@pytest.mark.parametrize('is_resumable', [True, False])
def test_transfer_parent_to_child(is_resumable: bool):
  """Verify direct Parent -> Child dynamic transfer and conversational resumption."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      'response1',
      'response2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(name='sub_agent_1', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert: Turn 1
  if not is_resumable:
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', 'response1'),
    ]

    # Turn 2: Conversation continues at sub_agent_1
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('sub_agent_1', 'response2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', 'response1'),
        ('sub_agent_1', END_OF_AGENT),
    ]

    # Turn 2: Resumed session continues at sub_agent_1
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('sub_agent_1', 'response2'),
        ('sub_agent_1', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_auto_to_single(is_resumable: bool):
  response = [
      transfer_call_part('sub_agent_1'),
      'response1',
      'response2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)
  # root (auto) - sub_agent_1 (single)
  sub_agent_1 = Agent(
      name='sub_agent_1',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  root_agent = Agent(
      name='root_agent', model=mock_model, sub_agents=[sub_agent_1]
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  if not is_resumable:
    # Asserts the responses.
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', 'response1'),
    ]

    # root_agent should still be the current agent, because sub_agent_1 is
    # single.
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('root_agent', 'response2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', 'response1'),
        ('sub_agent_1', END_OF_AGENT),
    ]
    # Same session, different invocation.
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('root_agent', 'response2'),
        ('root_agent', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_auto_to_auto_to_single(is_resumable: bool):
  response = [
      transfer_call_part('sub_agent_1'),
      # sub_agent_1 transfers to sub_agent_1_1.
      transfer_call_part('sub_agent_1_1'),
      'response1',
      'response2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)
  # root (auto) - sub_agent_1 (auto) - sub_agent_1_1 (single)
  sub_agent_1_1 = Agent(
      name='sub_agent_1_1',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  sub_agent_1 = Agent(
      name='sub_agent_1', model=mock_model, sub_agents=[sub_agent_1_1]
  )
  root_agent = Agent(
      name='root_agent', model=mock_model, sub_agents=[sub_agent_1]
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  if not is_resumable:
    # Asserts the responses.
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', transfer_call_part('sub_agent_1_1')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1_1', 'response1'),
    ]

    # sub_agent_1 should still be the current agent. sub_agent_1_1 is single so
    # it should not be the current agent; otherwise, the conversation will be
    # tied to sub_agent_1_1 forever.
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('sub_agent_1', 'response2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', transfer_call_part('sub_agent_1_1')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', END_OF_AGENT),
        ('sub_agent_1_1', 'response1'),
        ('sub_agent_1_1', END_OF_AGENT),
    ]
    # Same session, different invocation.
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('sub_agent_1', 'response2'),
        ('sub_agent_1', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_auto_to_sequential(is_resumable: bool):
  response = [
      transfer_call_part('sub_agent_1'),
      # sub_agent_1 responds directly instead of transferring.
      'response1',
      'response2',
      'response3',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)
  # root (auto) - sub_agent_1 (sequential) - sub_agent_1_1 (single)
  #                                   \ sub_agent_1_2 (single)
  sub_agent_1_1 = Agent(
      name='sub_agent_1_1',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  sub_agent_1_2 = Agent(
      name='sub_agent_1_2',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  sub_agent_1 = SequentialAgent(
      name='sub_agent_1',
      sub_agents=[sub_agent_1_1, sub_agent_1_2],
  )
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  if not is_resumable:
    # Asserts the transfer.
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1_1', 'response1'),
        ('sub_agent_1_2', 'response2'),
    ]

    # root_agent should still be the current agent because sub_agent_1 is
    # sequential.
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('root_agent', 'response3'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        (
            'sub_agent_1',
            SequentialAgentState(current_sub_agent='sub_agent_1_1').model_dump(
                mode='json'
            ),
        ),
        ('sub_agent_1_1', 'response1'),
        ('sub_agent_1_1', END_OF_AGENT),
        (
            'sub_agent_1',
            SequentialAgentState(current_sub_agent='sub_agent_1_2').model_dump(
                mode='json'
            ),
        ),
        ('sub_agent_1_2', 'response2'),
        ('sub_agent_1_2', END_OF_AGENT),
        ('sub_agent_1', END_OF_AGENT),
    ]
    # Same session, different invocation.
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('root_agent', 'response3'),
        ('root_agent', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_auto_to_sequential_with_parallel_keeps_merger_branch(
    is_resumable: bool,
):
  """A merger after a parallel step stays on its sequence's branch.

  After the transfer the pipeline runs as one node that relays the events of
  every agent inside it. The merger's reply belongs on the pipeline's branch,
  as when the same pipeline is the root agent, not on whichever parallel
  sub-branch spoke last; otherwise only that one worker sees the merger's
  reply on later turns.
  """
  # root (auto) - pipeline (seq) - fan_out (parallel) - worker_a (single)
  #                                                    \ worker_b (single)
  #                             \ merger (single)
  worker_a = Agent(
      name='worker_a',
      model=testing_utils.MockModel.create(responses=['from a']),
  )
  worker_b = Agent(
      name='worker_b',
      model=testing_utils.MockModel.create(responses=['from b']),
  )
  merger = Agent(
      name='merger',
      model=testing_utils.MockModel.create(responses=['merged']),
  )
  pipeline = SequentialAgent(
      name='pipeline',
      sub_agents=[
          ParallelAgent(name='fan_out', sub_agents=[worker_a, worker_b]),
          merger,
      ],
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part('pipeline')]
      ),
      sub_agents=[pipeline],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events = runner.run('test1')

  assert {
      event.author: event.branch
      for event in events
      if event.content and event.author != 'root_agent'
  } == {
      'worker_a': 'fan_out.worker_a',
      'worker_b': 'fan_out.worker_b',
      'merger': None,
  }


@pytest.mark.parametrize('is_resumable', [True, False])
def test_auto_to_sequential_to_auto(is_resumable: bool):
  response = [
      transfer_call_part('sub_agent_1'),
      # sub_agent_1 responds directly instead of transferring.
      'response1',
      transfer_call_part('sub_agent_1_2_1'),
      'response2',
      'response3',
      'response4',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)
  # root (auto) - sub_agent_1 (seq) - sub_agent_1_1 (single)
  #                            \ sub_agent_1_2 (auto) - sub_agent_1_2_1 (auto)
  #                            \ sub_agent_1_3 (single)
  sub_agent_1_1 = Agent(
      name='sub_agent_1_1',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  sub_agent_1_2_1 = Agent(name='sub_agent_1_2_1', model=mock_model)
  sub_agent_1_2 = Agent(
      name='sub_agent_1_2',
      model=mock_model,
      sub_agents=[sub_agent_1_2_1],
  )
  sub_agent_1_3 = Agent(
      name='sub_agent_1_3',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  sub_agent_1 = SequentialAgent(
      name='sub_agent_1',
      sub_agents=[sub_agent_1_1, sub_agent_1_2, sub_agent_1_3],
  )
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  if not is_resumable:
    # Asserts the transfer.
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1_1', 'response1'),
        ('sub_agent_1_2', transfer_call_part('sub_agent_1_2_1')),
        ('sub_agent_1_2', TRANSFER_RESPONSE_PART),
        ('sub_agent_1_2_1', 'response2'),
        ('sub_agent_1_3', 'response3'),
    ]

    # root_agent should still be the current agent because sub_agent_1 is
    # sequential.
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('root_agent', 'response4'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        (
            'sub_agent_1',
            SequentialAgentState(current_sub_agent='sub_agent_1_1').model_dump(
                mode='json'
            ),
        ),
        ('sub_agent_1_1', 'response1'),
        ('sub_agent_1_1', END_OF_AGENT),
        (
            'sub_agent_1',
            SequentialAgentState(current_sub_agent='sub_agent_1_2').model_dump(
                mode='json'
            ),
        ),
        ('sub_agent_1_2', transfer_call_part('sub_agent_1_2_1')),
        ('sub_agent_1_2', TRANSFER_RESPONSE_PART),
        ('sub_agent_1_2_1', 'response2'),
        ('sub_agent_1_2_1', END_OF_AGENT),
        ('sub_agent_1_2', END_OF_AGENT),
        (
            'sub_agent_1',
            SequentialAgentState(current_sub_agent='sub_agent_1_3').model_dump(
                mode='json'
            ),
        ),
        ('sub_agent_1_3', 'response3'),
        ('sub_agent_1_3', END_OF_AGENT),
        ('sub_agent_1', END_OF_AGENT),
    ]
    # Same session, different invocation.
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('root_agent', 'response4'),
        ('root_agent', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_auto_to_loop(is_resumable: bool):
  response = [
      transfer_call_part('sub_agent_1'),
      # sub_agent_1 responds directly instead of transferring.
      'response1',
      'response2',
      'response3',
      Part.from_function_call(name='exit_loop', args={}),
      'response4',
      'response5',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)
  # root (auto) - sub_agent_1 (loop) - sub_agent_1_1 (single)
  #                             \ sub_agent_1_2 (single)
  sub_agent_1_1 = Agent(
      name='sub_agent_1_1',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  sub_agent_1_2 = Agent(
      name='sub_agent_1_2',
      model=mock_model,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
      tools=[exit_loop],
  )
  sub_agent_1 = LoopAgent(
      name='sub_agent_1',
      sub_agents=[sub_agent_1_1, sub_agent_1_2],
  )
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  if not is_resumable:
    # Asserts the transfer.
    assert testing_utils.simplify_events(runner.run('test1')) == [
        # Transfers to sub_agent_1.
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        # Loops.
        ('sub_agent_1_1', 'response1'),
        ('sub_agent_1_2', 'response2'),
        ('sub_agent_1_1', 'response3'),
        # Exits.
        ('sub_agent_1_2', Part.from_function_call(name='exit_loop', args={})),
        (
            'sub_agent_1_2',
            Part.from_function_response(
                name='exit_loop', response={'result': None}
            ),
        ),
    ]

    # root_agent should still be the current agent because sub_agent_1 is loop.
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('root_agent', 'response4'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        # Transfers to sub_agent_1.
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        # Loops.
        (
            'sub_agent_1',
            LoopAgentState(current_sub_agent='sub_agent_1_1').model_dump(
                mode='json'
            ),
        ),
        ('sub_agent_1_1', 'response1'),
        ('sub_agent_1_1', END_OF_AGENT),
        (
            'sub_agent_1',
            LoopAgentState(current_sub_agent='sub_agent_1_2').model_dump(
                mode='json'
            ),
        ),
        ('sub_agent_1_2', 'response2'),
        ('sub_agent_1_2', END_OF_AGENT),
        (
            'sub_agent_1',
            LoopAgentState(
                current_sub_agent='sub_agent_1_1', times_looped=1
            ).model_dump(mode='json'),
        ),
        ('sub_agent_1_1', 'response3'),
        ('sub_agent_1_1', END_OF_AGENT),
        (
            'sub_agent_1',
            LoopAgentState(
                current_sub_agent='sub_agent_1_2', times_looped=1
            ).model_dump(mode='json'),
        ),
        # Exits.
        ('sub_agent_1_2', Part.from_function_call(name='exit_loop', args={})),
        (
            'sub_agent_1_2',
            Part.from_function_response(
                name='exit_loop', response={'result': None}
            ),
        ),
        ('sub_agent_1_2', END_OF_AGENT),
        ('sub_agent_1', END_OF_AGENT),
    ]
    # Same session, different invocation.
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('root_agent', 'response4'),
        ('root_agent', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_transfer_child_to_sibling(is_resumable: bool):
  """Verify Child A -> Sibling B peer dynamic transfer and conversational resumption."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      transfer_call_part('sub_agent_2'),
      'response1',
      'response2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(name='sub_agent_1', model=mock_model)
  sub_agent_2 = Agent(name='sub_agent_2', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1, sub_agent_2],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert: Turn 1
  if not is_resumable:
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', transfer_call_part('sub_agent_2')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_2', 'response1'),
    ]

    # Turn 2: Conversation continues at sibling sub_agent_2
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('sub_agent_2', 'response2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', transfer_call_part('sub_agent_2')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', END_OF_AGENT),
        ('sub_agent_2', 'response1'),
        ('sub_agent_2', END_OF_AGENT),
    ]

    # Turn 2: Resumed session continues at sub_agent_2
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('sub_agent_2', 'response2'),
        ('sub_agent_2', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_transfer_child_to_parent(is_resumable: bool):
  """Verify Child -> Parent dynamic climbing transfer and conversational resumption."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      transfer_call_part('root_agent'),
      'response_root',
      'response_root_2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(name='sub_agent_1', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert: Turn 1
  if not is_resumable:
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', transfer_call_part('root_agent')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('root_agent', 'response_root'),
    ]

    # Turn 2: Conversation continues back at root_agent coordinator
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('root_agent', 'response_root_2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', transfer_call_part('root_agent')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', END_OF_AGENT),
        ('root_agent', 'response_root'),
        ('root_agent', END_OF_AGENT),
    ]

    # Turn 2: Resumed session continues at root_agent
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('root_agent', 'response_root_2'),
        ('root_agent', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_transfer_child_to_grandchild(is_resumable: bool):
  """Verify deep 3-layer Child -> Grandchild nested dynamic transfers."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      transfer_call_part('sub_agent_1_1'),
      'response_grandchild',
      'response_grandchild_2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1_1 = Agent(name='sub_agent_1_1', model=mock_model)
  sub_agent_1 = Agent(
      name='sub_agent_1', model=mock_model, sub_agents=[sub_agent_1_1]
  )
  root_agent = Agent(
      name='root_agent', model=mock_model, sub_agents=[sub_agent_1]
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert: Turn 1
  if not is_resumable:
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', transfer_call_part('sub_agent_1_1')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1_1', 'response_grandchild'),
    ]

    # Turn 2: Conversation continues at grandchild
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('sub_agent_1_1', 'response_grandchild_2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', transfer_call_part('sub_agent_1_1')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', END_OF_AGENT),
        ('sub_agent_1_1', 'response_grandchild'),
        ('sub_agent_1_1', END_OF_AGENT),
    ]

    # Turn 2: Resumed session continues at sub_agent_1_1
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('sub_agent_1_1', 'response_grandchild_2'),
        ('sub_agent_1_1', END_OF_AGENT),
    ]


@pytest.mark.asyncio
async def test_transfer_to_self_raises_error():
  """Verify that an agent trying to transfer to itself raises a ValueError."""
  # Arrange

  response = [
      transfer_call_part('sub_agent_1'),
      transfer_call_part('sub_agent_1'),  # Transfer to self
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(name='sub_agent_1', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='test_user', session_id='test_session'
  )
  runner = Runner(
      app_name='test_app',
      agent=root_agent,
      session_service=session_service,
  )

  msg = testing_utils.types.Content(
      role='user', parts=[testing_utils.types.Part(text='start')]
  )

  # Act & Assert
  with pytest.raises(ValueError, match='cannot transfer to itself'):
    async for _ in runner.run_async(
        user_id='test_user',
        session_id='test_session',
        new_message=msg,
    ):
      pass


@pytest.mark.asyncio
async def test_transfer_to_unrelated_agent_raises_error():
  """Verify that an agent transferring to an unrelated agent raises a ValueError."""
  # Arrange

  response = [
      transfer_call_part('sub_agent_1'),
      transfer_call_part('sub_agent_1_1'),
      transfer_call_part(
          'sub_agent_2'
      ),  # Structurally unrelated to sub_agent_1_1!
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1_1 = Agent(name='sub_agent_1_1', model=mock_model)
  sub_agent_1 = Agent(
      name='sub_agent_1',
      model=mock_model,
      sub_agents=[sub_agent_1_1],
  )
  sub_agent_2 = Agent(name='sub_agent_2', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1, sub_agent_2],
  )

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='test_user', session_id='test_session'
  )
  runner = Runner(
      app_name='test_app',
      agent=root_agent,
      session_service=session_service,
  )

  msg = testing_utils.types.Content(
      role='user', parts=[testing_utils.types.Part(text='start')]
  )

  # Act & Assert
  with pytest.raises(
      ValueError,
      match=(
          "Cannot transfer from 'sub_agent_1_1' to unrelated agent"
          " 'sub_agent_2'"
      ),
  ):
    async for _ in runner.run_async(
        user_id='test_user',
        session_id='test_session',
        new_message=msg,
    ):
      pass


@pytest.mark.asyncio
async def test_tool_driven_transfer_to_parent_refused_when_disallowed():
  """A tool setting the transfer action cannot reach a disallowed parent."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      FORCED_TRANSFER_CALL_PART,
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(
      name='sub_agent_1',
      model=mock_model,
      disallow_transfer_to_parent=True,
      tools=[force_transfer_tool('root_agent')],
  )
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='test_user', session_id='test_session'
  )
  runner = Runner(
      app_name='test_app',
      agent=root_agent,
      session_service=session_service,
  )

  msg = testing_utils.types.Content(
      role='user', parts=[testing_utils.types.Part(text='start')]
  )

  # Act & Assert
  with pytest.raises(
      ValueError,
      match="Cannot transfer from 'sub_agent_1' to parent agent 'root_agent'",
  ):
    async for _ in runner.run_async(
        user_id='test_user',
        session_id='test_session',
        new_message=msg,
    ):
      pass


@pytest.mark.asyncio
async def test_tool_driven_transfer_to_peer_refused_when_disallowed():
  """A tool setting the transfer action cannot reach a disallowed peer."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      FORCED_TRANSFER_CALL_PART,
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(
      name='sub_agent_1',
      model=mock_model,
      disallow_transfer_to_peers=True,
      tools=[force_transfer_tool('sub_agent_2')],
  )
  sub_agent_2 = Agent(name='sub_agent_2', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1, sub_agent_2],
  )

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='test_user', session_id='test_session'
  )
  runner = Runner(
      app_name='test_app',
      agent=root_agent,
      session_service=session_service,
  )

  msg = testing_utils.types.Content(
      role='user', parts=[testing_utils.types.Part(text='start')]
  )

  # Act & Assert
  with pytest.raises(
      ValueError,
      match="Cannot transfer from 'sub_agent_1' to peer agent 'sub_agent_2'",
  ):
    async for _ in runner.run_async(
        user_id='test_user',
        session_id='test_session',
        new_message=msg,
    ):
      pass


def test_tool_driven_transfer_to_peer_runs_when_allowed():
  """A tool-driven transfer to a peer still runs when nothing forbids it."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      FORCED_TRANSFER_CALL_PART,
      'response1',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(
      name='sub_agent_1',
      model=mock_model,
      tools=[force_transfer_tool('sub_agent_2')],
  )
  sub_agent_2 = Agent(name='sub_agent_2', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1, sub_agent_2],
  )
  app = App(name='test_app', root_agent=root_agent)
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert
  assert testing_utils.simplify_events(runner.run('test1')) == [
      ('root_agent', transfer_call_part('sub_agent_1')),
      ('root_agent', TRANSFER_RESPONSE_PART),
      ('sub_agent_1', FORCED_TRANSFER_CALL_PART),
      ('sub_agent_1', FORCED_TRANSFER_RESPONSE_PART),
      ('sub_agent_2', 'response1'),
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['task', 'single_turn'])
async def test_transfer_to_delegated_task_child_refused(mode: str) -> None:
  """transfer_to_agent cannot bypass tool delegation to reach a task child."""
  delegated_model = testing_utils.MockModel.create(responses=['should not run'])
  chat_sub = Agent(
      name='chat_sub',
      model=testing_utils.MockModel.create(responses=['unused']),
  )
  delegated_sub = Agent(
      name='delegated_sub',
      model=delegated_model,
      mode=mode,
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part('delegated_sub')]
      ),
      sub_agents=[chat_sub, delegated_sub],
  )
  app = App(name='test_app', root_agent=root_agent)
  runner = testing_utils.InMemoryRunner(app=app)

  with pytest.raises(
      WorkflowDataError,
      match="Cannot transfer from 'root_agent' to sub-agent 'delegated_sub'",
  ):
    await runner.run_async('start')

  assert not delegated_model.requests


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['task', 'single_turn'])
async def test_transfer_to_delegated_task_peer_refused(mode: str) -> None:
  """transfer_to_agent cannot reach a delegated-task sibling."""
  delegated_model = testing_utils.MockModel.create(responses=['should not run'])
  chat_sub = Agent(
      name='chat_sub',
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part('delegated_peer')]
      ),
  )
  delegated_peer = Agent(
      name='delegated_peer',
      model=delegated_model,
      mode=mode,
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part('chat_sub')]
      ),
      sub_agents=[chat_sub, delegated_peer],
  )
  app = App(name='test_app', root_agent=root_agent)
  runner = testing_utils.InMemoryRunner(app=app)

  with pytest.raises(
      WorkflowDataError,
      match="Cannot transfer from 'chat_sub' to peer agent 'delegated_peer'",
  ):
    await runner.run_async('start')

  assert not delegated_model.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('target_name', 'expected_role'),
    [
        ('pipeline', 'parent agent'),
        ('step_2', 'peer agent'),
    ],
)
async def test_transfer_across_non_llm_parent_refused(
    target_name: str, expected_role: str
) -> None:
  """transfer_to_agent cannot route to a non-LLM parent or sibling under it."""
  own_child = Agent(
      name='own_child',
      model=testing_utils.MockModel.create(responses=['unused']),
  )
  step_2_model = testing_utils.MockModel.create(responses=['should not run'])
  step_1 = Agent(
      name='step_1',
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part(target_name)]
      ),
      sub_agents=[own_child],
  )
  step_2 = Agent(name='step_2', model=step_2_model)
  BaseAgent(name='pipeline', sub_agents=[step_1, step_2])

  @workflow.node(rerun_on_resume=True)
  async def run_step(
      *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    del node_input
    yield await ctx.run_node(step_1, node_input='go')

  wf = workflow.Workflow(name='wf', edges=[(workflow.START, run_step)])
  app = App(name='test_app', root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)

  with pytest.raises(
      WorkflowDataError,
      match=f"Cannot transfer from 'step_1' to {expected_role} '{target_name}'",
  ):
    await runner.run_async('start')

  assert not step_2_model.requests


@pytest.mark.parametrize('is_resumable', [True, False])
def test_transfer_cyclic_loop(is_resumable: bool):
  """Verify multi-stage cyclic loop transfer (Root -> SubA -> SubB -> Root) and resumption."""
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      transfer_call_part('sub_agent_2'),
      transfer_call_part('root_agent'),
      'response_from_root',
      'response_from_root_2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(name='sub_agent_1', model=mock_model)
  sub_agent_2 = Agent(name='sub_agent_2', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1, sub_agent_2],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert: Turn 1
  if not is_resumable:
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', transfer_call_part('sub_agent_2')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_2', transfer_call_part('root_agent')),
        ('sub_agent_2', TRANSFER_RESPONSE_PART),
        ('root_agent', 'response_from_root'),
    ]

    # Turn 2: Conversation continues at root coordinator
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('root_agent', 'response_from_root_2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', transfer_call_part('sub_agent_2')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', END_OF_AGENT),
        ('sub_agent_2', transfer_call_part('root_agent')),
        ('sub_agent_2', TRANSFER_RESPONSE_PART),
        ('sub_agent_2', END_OF_AGENT),
        ('root_agent', 'response_from_root'),
        ('root_agent', END_OF_AGENT),
    ]

    # Turn 2: Resumed session continues at root_agent
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('root_agent', 'response_from_root_2'),
        ('root_agent', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_transfer_to_parent_and_back_in_turn_started_by_sub_agent(
    is_resumable: bool,
):
  """Verify a turn started in a sub-agent can transfer to the parent and back.

  Turn 2 starts in sub_agent_1, which replied last. When root_agent transfers
  back to it, sub_agent_1 must run again instead of having its first run of the
  turn replayed.
  """
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      'response1',
      transfer_call_part('root_agent'),
      transfer_call_part('sub_agent_1'),
      'response2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  sub_agent_1 = Agent(name='sub_agent_1', model=mock_model)
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[sub_agent_1],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert
  if not is_resumable:
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', 'response1'),
    ]

    # Turn 2: starts at sub_agent_1, goes to root_agent and comes back
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('sub_agent_1', transfer_call_part('root_agent')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', 'response2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', 'response1'),
        ('sub_agent_1', END_OF_AGENT),
    ]

    # Turn 2: starts at sub_agent_1, goes to root_agent and comes back
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('sub_agent_1', transfer_call_part('root_agent')),
        ('sub_agent_1', TRANSFER_RESPONSE_PART),
        ('sub_agent_1', END_OF_AGENT),
        ('root_agent', transfer_call_part('sub_agent_1')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('sub_agent_1', 'response2'),
        ('sub_agent_1', END_OF_AGENT),
    ]


@pytest.mark.parametrize('is_resumable', [True, False])
def test_transfer_to_parent_and_back_in_turn_started_by_grandchild(
    is_resumable: bool,
):
  """Verify a turn that starts two levels down can transfer up and back.

  Turn 2 starts in leaf_agent, which replied last, transfers to mid_agent, and
  mid_agent transfers back. The transfer back is allocated under mid_agent's
  path, so leaf_agent must get a new run there instead of having its first run
  of the turn replayed.
  """
  # Arrange
  response = [
      transfer_call_part('mid_agent'),
      transfer_call_part('leaf_agent'),
      'response1',
      transfer_call_part('mid_agent'),
      transfer_call_part('leaf_agent'),
      'response2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)

  leaf_agent = Agent(name='leaf_agent', model=mock_model)
  mid_agent = Agent(name='mid_agent', model=mock_model, sub_agents=[leaf_agent])
  root_agent = Agent(
      name='root_agent', model=mock_model, sub_agents=[mid_agent]
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert
  if not is_resumable:
    assert testing_utils.simplify_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('mid_agent')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('mid_agent', transfer_call_part('leaf_agent')),
        ('mid_agent', TRANSFER_RESPONSE_PART),
        ('leaf_agent', 'response1'),
    ]

    # Turn 2: starts at leaf_agent, goes to mid_agent and comes back
    assert testing_utils.simplify_events(runner.run('test2')) == [
        ('leaf_agent', transfer_call_part('mid_agent')),
        ('leaf_agent', TRANSFER_RESPONSE_PART),
        ('mid_agent', transfer_call_part('leaf_agent')),
        ('mid_agent', TRANSFER_RESPONSE_PART),
        ('leaf_agent', 'response2'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(runner.run('test1')) == [
        ('root_agent', transfer_call_part('mid_agent')),
        ('root_agent', TRANSFER_RESPONSE_PART),
        ('root_agent', END_OF_AGENT),
        ('mid_agent', transfer_call_part('leaf_agent')),
        ('mid_agent', TRANSFER_RESPONSE_PART),
        ('mid_agent', END_OF_AGENT),
        ('leaf_agent', 'response1'),
        ('leaf_agent', END_OF_AGENT),
    ]

    # Turn 2: starts at leaf_agent, goes to mid_agent and comes back
    assert testing_utils.simplify_resumable_app_events(runner.run('test2')) == [
        ('leaf_agent', transfer_call_part('mid_agent')),
        ('leaf_agent', TRANSFER_RESPONSE_PART),
        ('leaf_agent', END_OF_AGENT),
        ('mid_agent', transfer_call_part('leaf_agent')),
        ('mid_agent', TRANSFER_RESPONSE_PART),
        ('mid_agent', END_OF_AGENT),
        ('leaf_agent', 'response2'),
        ('leaf_agent', END_OF_AGENT),
    ]


@pytest.mark.asyncio
async def test_three_level_nested_dynamic_node_transfer():
  """Verify parent relationship climbing in 3-level deep nested dynamic nodes.

  Setup:
    - root_agent with sub_agents=[mid_agent].
    - mid_agent with sub_agents=[leaf_agent, target_agent].
  Act:
    - Run root_agent. Model responses trigger transfers:
      Root -> Mid -> Leaf -> Target.
  Assert:
    - Events verify the full transfer chain and target response.
  """
  # Arrange
  target_agent = Agent(name='target_agent')
  leaf_agent = Agent(name='leaf_agent')
  mid_agent = Agent(name='mid_agent', sub_agents=[leaf_agent, target_agent])
  root_agent = Agent(name='root_agent', sub_agents=[mid_agent])

  root_agent.model = testing_utils.MockModel.create(
      responses=[transfer_call_part('mid_agent')]
  )
  mid_agent.model = testing_utils.MockModel.create(
      responses=[transfer_call_part('leaf_agent')]
  )
  leaf_agent.model = testing_utils.MockModel.create(
      responses=[transfer_call_part('target_agent')]
  )
  target_agent.model = testing_utils.MockModel.create(
      responses=['hello from target']
  )

  app = App(name='test_app', root_agent=root_agent)
  runner = testing_utils.InMemoryRunner(app=app)

  # Act
  events = runner.run('go')
  simple_events = testing_utils.simplify_events(events)

  # Assert
  assert ('root_agent', transfer_call_part('mid_agent')) in simple_events
  assert ('mid_agent', transfer_call_part('leaf_agent')) in simple_events
  assert ('leaf_agent', transfer_call_part('target_agent')) in simple_events
  assert ('target_agent', 'hello from target') in simple_events


@pytest.mark.parametrize(
    'in_workflow', [False, True], ids=['round_trip', 'chat_workflow']
)
async def test_transfer_resumes_confirmed_tool(in_workflow: bool):
  """A transferred chat agent resumes its pending tool exactly once."""
  calls = []

  def record(value: int) -> dict[str, int]:
    calls.append(value)
    return {'value': value}

  responses: list[Part | str] = [transfer_call_part('receiver')]
  if not in_workflow:
    responses += [transfer_call_part('other'), transfer_call_part('receiver')]
  responses += [
      Part.from_function_call(name='record', args={'value': 42}),
      'done',
  ]
  model = testing_utils.MockModel.create(responses=responses)
  receiver = Agent(
      name='receiver',
      model=model,
      tools=[FunctionTool(record, require_confirmation=True)],
  )
  root: BaseAgent = Agent(
      name='sender',
      mode='chat',
      model=model,
      sub_agents=[receiver, Agent(name='other', model=model)],
  )
  if in_workflow:
    root = workflow.Workflow(name='wf', edges=[(workflow.START, root)])
  runner = testing_utils.InMemoryRunner(root_agent=root)

  events = await runner.run_async('start')
  assert not calls
  [confirmation] = [
      call
      for event in events
      for call in event.get_function_calls()
      if call.name == 'adk_request_confirmation'
  ]
  resumed = await runner.run_async(
      Part(
          function_response=types.FunctionResponse(
              name=confirmation.name,
              id=confirmation.id,
              response={'confirmed': True},
          )
      )
  )

  assert calls == [42]
  assert ('receiver', 'done') in testing_utils.simplify_events(resumed)


@pytest.mark.parametrize(
    'transfer, explicit_wait, should_wait',
    [(False, False, True), (True, True, True), (True, False, False)],
)
async def test_chat_transfer_preserves_requested_output_wait(
    transfer: bool, explicit_wait: bool, should_wait: bool
):
  """Only the implicit wait on a transfer target lets the caller continue."""
  recipient = Agent(
      name='recipient',
      mode='chat',
      model=testing_utils.MockModel.create(responses=['reply']),
  )
  if explicit_wait:
    recipient.wait_for_output = True
  sender = Agent(
      name='sender',
      mode='chat',
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part('recipient')]
      ),
      sub_agents=[recipient],
  )
  completed = []

  @workflow.node(rerun_on_resume=True)
  async def step(*, ctx: Context, node_input: Any):
    await ctx.run_node(
        sender if transfer else recipient,
        node_input=node_input,
        raise_on_wait=True,
    )
    completed.append(True)

  wf = workflow.Workflow(name='wf', edges=[(workflow.START, step)])
  runner = testing_utils.InMemoryRunner(root_agent=wf)
  events = await runner.run_async('start')

  assert ('recipient', 'reply') in testing_utils.simplify_events(events)
  assert completed == ([] if should_wait else [True])


@pytest.mark.asyncio
async def test_agent_transfer_hitl_resume_rehydration():
  """Verify B's rehydration after transfer A -> B -> LRO confirmation on turn 2.

  Setup:
    - agent_a with sub_agents=[agent_b].
    - agent_b with a LongRunningFunctionTool.
  Act:
    - Turn 1: Run agent_a. Model transfers to agent_b, which calls LRO.
    - Turn 2: Resume with LRO function response.
  Assert:
    - Turn 1: Yields LRO interrupt.
    - Turn 2: agent_b successfully rehydrates and completes.
  """
  from google.adk.tools.long_running_tool import LongRunningFunctionTool

  # Arrange
  def confirm_tool() -> None:
    return None

  lro_tool = LongRunningFunctionTool(confirm_tool)
  agent_b = Agent(name='agent_b', tools=[lro_tool])
  agent_a = Agent(name='agent_a', sub_agents=[agent_b], tools=[lro_tool])

  agent_a.model = testing_utils.MockModel.create(
      responses=[transfer_call_part('agent_b')]
  )

  LRO_ID = 'adk-test-lro-123'
  agent_b.model = testing_utils.MockModel.create(
      responses=[
          testing_utils.types.Part(
              function_call=testing_utils.types.FunctionCall(
                  name='confirm_tool', args={}, id=LRO_ID
              )
          ),
          'B task finished',
      ]
  )

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='test_user', session_id='test_session'
  )
  runner = Runner(
      app_name='test_app',
      agent=agent_a,
      session_service=session_service,
  )

  # Act: Turn 1
  events1 = [
      e
      async for e in runner.run_async(
          user_id='test_user',
          session_id='test_session',
          new_message=testing_utils.types.Content(
              role='user', parts=[testing_utils.types.Part(text='start task')]
          ),
      )
  ]

  # Assert: Turn 1
  assert any(e.long_running_tool_ids for e in events1)

  # Arrange: Turn 2
  lro_id = None
  for e in events1:
    if e.content and e.content.parts:
      for p in e.content.parts:
        if (
            p.function_call
            and p.function_call.name == 'confirm_tool'
            and p.function_call.id
        ):
          lro_id = p.function_call.id
          break
      if lro_id:
        break

  if not lro_id:
    for e in events1:
      if e.long_running_tool_ids:
        lro_id = list(e.long_running_tool_ids)[0]
        break

  assert lro_id is not None
  invocation_id = events1[0].invocation_id

  confirm_response = testing_utils.types.Content(
      role='user',
      parts=[
          testing_utils.types.Part(
              function_response=testing_utils.types.FunctionResponse(
                  id=lro_id,
                  name='confirm_tool',
                  response={'result': 'done'},
              )
          )
      ],
  )

  # Act: Turn 2
  events2 = [
      e
      async for e in runner.run_async(
          user_id='test_user',
          session_id='test_session',
          invocation_id=invocation_id,
          new_message=confirm_response,
      )
  ]

  # Assert: Turn 2
  simplified2 = testing_utils.simplify_resumable_app_events(events2)
  assert ('agent_b', 'B task finished') in simplified2


@pytest.mark.asyncio
async def test_llm_agent_transfer_inside_custom_node():
  """Verify transfer from an LlmAgent called inside a custom dynamic node.

  Setup:
    - root_agent with sub_agents=[inner_agent, target_agent] to establish static sibling relation.
    - A custom @node that calls inner_agent via ctx.run_node.
    - A Workflow that executes the custom node.
  Act:
    - Run the workflow. inner_agent is executed and triggers transfer to target_agent.
  Assert:
    - The transfer is correctly resolved as SIBLING and target_agent executes.
  """
  from google.adk.workflow import node
  from google.adk.workflow import START
  from google.adk.workflow import Workflow

  # Arrange
  target_agent = Agent(name='target_agent')
  inner_agent = Agent(name='inner_agent')
  # Establish static hierarchy for transfer resolution
  root_agent = Agent(name='root_agent', sub_agents=[inner_agent, target_agent])

  inner_agent.model = testing_utils.MockModel.create(
      responses=[transfer_call_part('target_agent')]
  )
  target_agent.model = testing_utils.MockModel.create(
      responses=['hello from target']
  )

  @node(rerun_on_resume=True)
  async def custom_node(*, ctx, node_input):
    # Call llm agent inside custom node
    result = await ctx.run_node(inner_agent, node_input='go')
    yield f'custom: {result}'

  wf = Workflow(name='wf', edges=[(START, custom_node)])

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='test_user', session_id='test_session'
  )
  runner = Runner(
      app_name='test_app',
      node=wf,
      session_service=session_service,
  )

  # Act
  events = [
      e
      async for e in runner.run_async(
          user_id='test_user',
          session_id='test_session',
          new_message=testing_utils.types.Content(
              role='user', parts=[testing_utils.types.Part(text='start')]
          ),
      )
  ]

  simplified = testing_utils.simplify_events(events)

  # Assert
  assert ('inner_agent', transfer_call_part('target_agent')) in simplified
  assert ('target_agent', 'hello from target') in simplified


@pytest.mark.parametrize('is_resumable', [True, False])
async def test_transfer_target_failing_before_first_event_owns_next_turn(
    is_resumable: bool,
):
  """A target that fails before yielding still owns the next turn."""
  # Arrange
  root_model = testing_utils.MockModel.create(
      responses=[transfer_call_part('sub_agent_1')]
  )
  sub_model = testing_utils.MockModel.create(responses=['response_sub'])
  sub_model.error = errors.ServerError(
      503, {'error': {'code': 503, 'status': 'UNAVAILABLE'}}
  )

  sub_agent_1 = Agent(name='sub_agent_1', model=sub_model)
  root_agent = Agent(
      name='root_agent',
      model=root_model,
      sub_agents=[sub_agent_1],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act & Assert: Turn 1, the target's first model call fails
  with pytest.raises(errors.ServerError):
    await runner.run_async('test1')

  # Turn 2: the model is healthy again and the target answers
  sub_model.error = None
  events = await runner.run_async('test2')

  if not is_resumable:
    assert testing_utils.simplify_events(events) == [
        ('sub_agent_1', 'response_sub'),
    ]
  else:
    assert testing_utils.simplify_resumable_app_events(events) == [
        ('sub_agent_1', 'response_sub'),
        ('sub_agent_1', END_OF_AGENT),
    ]
  assert len(root_model.requests) == 1


@pytest.mark.parametrize('is_resumable', [True, False])
@pytest.mark.parametrize(
    'with_mid_agent, interrupt_path',
    [
        (False, 'root_agent@1/approver@1'),
        (True, 'root_agent@1/mid_agent@1/approver@1'),
    ],
)
async def test_resumed_sub_agent_replays_its_answered_interrupt(
    is_resumable: bool,
    with_mid_agent: bool,
    interrupt_path: str,
    monkeypatch: pytest.MonkeyPatch,
):
  """A sub-agent resumed by a function response is rehydrated from its run.

  approver does not rerun on resume, so once its interrupt is answered the
  scheduler completes it with the answer instead of running it again. That
  needs the run turn 2 resumes to be found under the path turn 1 recorded,
  which for a grandchild includes every ancestor on the static agent tree.
  """
  # Arrange
  runs: list[str] = []
  step_outputs: list[tuple[str, Any]] = []
  execute_step = DynamicNodeScheduler._execute_step  # pylint: disable=protected-access

  async def _record_step_output(self, *args, **kwargs):
    child_ctx = await execute_step(self, *args, **kwargs)
    step_outputs.append((child_ctx.node_path, child_ctx.output))
    return child_ctx

  monkeypatch.setattr(
      DynamicNodeScheduler, '_execute_step', _record_step_output
  )

  class _ApprovalAgent(BaseAgent):
    """Asks for approval once and waits for the answer."""

    wait_for_output: bool = True
    rerun_on_resume: bool = False

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      runs.append(ctx.invocation_id)
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          content=types.Content(
              role='model',
              parts=[
                  Part(
                      function_call=types.FunctionCall(
                          name='approve', args={}, id='fc-approve'
                      )
                  )
              ],
          ),
          long_running_tool_ids={'fc-approve'},
      )

  approver: BaseAgent = _ApprovalAgent(name='approver')
  root_child = approver
  if with_mid_agent:
    root_child = Agent(
        name='mid_agent',
        model=testing_utils.MockModel.create(
            responses=[transfer_call_part('approver')]
        ),
        sub_agents=[approver],
    )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part(root_child.name)]
      ),
      sub_agents=[root_child],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act: Turn 1 transfers to approver, which asks for approval.
  events1 = await runner.run_async('test1')
  step_outputs.clear()
  # Turn 2 answers it; the runner resumes approver.
  events2 = await runner.run_async(
      types.Content(
          role='user',
          parts=[
              Part(
                  function_response=types.FunctionResponse(
                      id='fc-approve',
                      name='approve',
                      response={'approved': True},
                  )
              )
          ],
      )
  )

  # Assert
  assert [e.node_info.path for e in events1 if e.long_running_tool_ids] == [
      interrupt_path
  ]
  assert len(runs) == 1
  assert not [e for e in events2 if e.long_running_tool_ids]
  # Replay completes approver's run with the answer as its output, without
  # running approver again.
  assert step_outputs == [(interrupt_path, {'approved': True})]


@pytest.mark.parametrize('is_resumable', [True, False])
async def test_continued_invocation_resumes_sub_agent_where_it_replied(
    is_resumable: bool,
):
  """Continuing an invocation in a sub-agent replays its runs there.

  In turn 1, sub_agent_1's first run (root_agent@1/sub_agent_1@1) transfers
  back to root_agent, which transfers to it again (root_agent@2/sub_agent_1@1)
  and it replies there. When the caller continues that invocation, the runner
  resumes sub_agent_1 at root_agent@1/sub_agent_1@1; replay fast-forwards that
  finished run and its transfers, and sub_agent_1 answers in the run where it
  replied, rather than in a second run recorded under the first run's path.
  """
  # Arrange
  response = [
      transfer_call_part('sub_agent_1'),
      transfer_call_part('root_agent'),
      transfer_call_part('sub_agent_1'),
      'response1',
      'response2',
  ]
  mock_model = testing_utils.MockModel.create(responses=response)
  sub_agent_1 = Agent(name='sub_agent_1', model=mock_model)
  root_agent = Agent(
      name='root_agent', model=mock_model, sub_agents=[sub_agent_1]
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act
  events1 = await runner.run_async('test1')
  events2 = await runner.run_async(
      'test2', invocation_id=events1[0].invocation_id
  )

  # Assert
  assert [
      (e.author, e.node_info.path)
      for e in events1 + events2
      if e.content and e.content.parts and e.content.parts[0].text
  ] == [
      ('sub_agent_1', 'root_agent@2/sub_agent_1@1'),
      ('sub_agent_1', 'root_agent@2/sub_agent_1@1'),
  ]
  assert len(mock_model.requests) == 5
