# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for ReplayInterceptor.

Verifies that ReplayInterceptor correctly checks and manages workflow resumption
replay interception.
"""

from unittest.mock import MagicMock

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.workflow._base_node import BaseNode
from google.adk.workflow._dynamic_node_scheduler import DynamicNodeRun
from google.adk.workflow._node_state import NodeState
from google.adk.workflow._node_status import NodeStatus
from google.adk.workflow.utils._rehydration_utils import _ChildScanState
from google.adk.workflow.utils._replay_interceptor import check_interception
from google.adk.workflow.utils._replay_interceptor import create_mock_context
from google.adk.workflow.utils._replay_interceptor import InterceptionResult
import pytest


def test_same_turn_completed():
  """Same-turn completed run intercepts and returns cached output, route, and transfer."""
  # Given a same-turn completed run
  run = DynamicNodeRun(
      state=NodeState(status=NodeStatus.COMPLETED),
      output='cached-out',
      route='route-a',
      transfer_to_agent='target-agent',
  )

  # When checked
  result = check_interception(
      node=BaseNode(name='node'),
      current_run=run,
  )

  # Then it intercepts with cached results
  assert not result.should_run
  assert result.output == 'cached-out'
  assert result.route == 'route-a'
  assert result.transfer_to_agent == 'target-agent'


def test_same_turn_waiting():
  """Same-turn waiting run intercepts and returns unresolved interrupts."""
  # Given a same-turn waiting run
  run = DynamicNodeRun(
      state=NodeState(status=NodeStatus.WAITING, interrupts=['fc-1']),
  )

  # When checked
  result = check_interception(
      node=BaseNode(name='node'),
      current_run=run,
  )

  # Then it intercepts and keeps waiting
  assert not result.should_run
  assert result.interrupts == {'fc-1'}


def test_same_turn_failed_run_reruns_with_resolved_responses():
  """A dynamic run that failed this turn runs again with its resolved responses.

  Its recovered events show its only interrupt answered, which on their own
  would complete a node that does not rerun on resume with the answer
  instead of running it. A static run falls through to its recovered events.
  """
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'fc-1'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': 'ans'},
  )
  dynamic_run = DynamicNodeRun(
      state=NodeState(status=NodeStatus.FAILED),
      recovered_state=recovered,
      is_static=False,
  )
  static_run = DynamicNodeRun(
      state=NodeState(status=NodeStatus.FAILED),
      recovered_state=recovered,
      is_static=True,
  )

  dynamic_result = check_interception(
      node=BaseNode(name='node', rerun_on_resume=False),
      recovered=recovered,
      current_run=dynamic_run,
  )
  static_result = check_interception(
      node=BaseNode(name='node', rerun_on_resume=False),
      recovered=recovered,
      current_run=static_run,
  )

  assert dynamic_result.should_run
  assert dynamic_result.resume_inputs == {'fc-1': 'ans'}
  assert not static_result.should_run
  assert static_result.output == 'ans'


def test_cross_turn_unresolved_interrupts_no_rerun():
  """Cross-turn unresolved interrupts keep waiting without rerun."""
  # Given unresolved interrupts and node without rerun_on_resume
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'fc-1', 'fc-2'},
      resolved_ids={'fc-1'},
  )
  node = BaseNode(name='node', rerun_on_resume=False)

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it stays waiting on unresolved interrupts
  assert not result.should_run
  assert result.interrupts == {'fc-2'}


def test_cross_turn_unresolved_interrupts_rerun():
  """Cross-turn unresolved interrupts with rerun resolves progress and reruns."""
  # Given unresolved interrupts and node with rerun_on_resume
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'fc-1', 'fc-2'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': 'ans'},
  )
  node = BaseNode(name='node', rerun_on_resume=True)

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it reruns with partial resolved inputs
  assert result.should_run
  assert result.resume_inputs == {'fc-1': 'ans'}


def test_cross_turn_completed():
  """Cross-turn completed run fast-forwards output and route."""
  # Given a completed run from history
  recovered = _ChildScanState(
      run_id='1',
      output='past-out',
      route='route-a',
  )
  node = BaseNode(name='node')

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it fast-forwards with cached output and route
  assert not result.should_run
  assert result.output == 'past-out'
  assert result.route == 'route-a'


def test_cross_turn_failed_reruns():
  """Cross-turn failed run is executed again instead of fast-forwarded."""
  # Given a run that raised in a prior turn
  recovered = _ChildScanState(run_id='1', error_code='ValueError')
  node = BaseNode(name='node')

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it reruns rather than replaying an empty output
  assert result.should_run
  assert result.output is None


def test_cross_turn_failed_after_partial_output_reruns():
  """A failure outranks output recorded before it, so the node reruns."""
  # Given a run that emitted output and then raised
  recovered = _ChildScanState(
      run_id='1',
      output='partial-out',
      error_code='ValueError',
  )
  node = BaseNode(name='node')

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then the stale output is not fast-forwarded
  assert result.should_run
  assert result.output is None


def test_cross_turn_failed_with_unresolved_interrupts_keeps_waiting():
  """A failure must not pull a node out of waiting for the user."""
  # Given a failed run that is still waiting on human input
  recovered = _ChildScanState(
      run_id='1',
      error_code='ValueError',
      interrupt_ids={'fc-1'},
  )
  node = BaseNode(name='node', rerun_on_resume=False)

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it stays waiting on the unresolved interrupt
  assert not result.should_run
  assert result.interrupts == {'fc-1'}


def test_cross_turn_failed_reruns_with_resolved_responses():
  """A node that answered its interrupts then failed reruns with them."""
  # Given a failed run whose interrupts were all resolved
  recovered = _ChildScanState(
      run_id='1',
      error_code='ValueError',
      interrupt_ids={'fc-1'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': 'ans'},
  )
  node = BaseNode(name='node')

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it reruns with the responses it already collected
  assert result.should_run
  assert result.resume_inputs == {'fc-1': 'ans'}


def test_cross_turn_all_resolved_no_rerun():
  """Cross-turn all resolved run without rerun auto-completes with responses."""
  # Given all resolved interrupts and node without rerun_on_resume
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'fc-1'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': 'ans'},
  )
  node = BaseNode(name='node', rerun_on_resume=False)

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it auto-completes
  assert not result.should_run
  assert result.output == 'ans'


def test_cross_turn_all_resolved_rerun():
  """Cross-turn all resolved run with rerun triggers rerun with responses."""
  # Given all resolved interrupts and node with rerun_on_resume
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'fc-1'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': 'ans'},
  )
  node = BaseNode(name='node', rerun_on_resume=True)

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it reruns
  assert result.should_run
  assert result.resume_inputs == {'fc-1': 'ans'}


def test_cross_turn_answered_tool_call_pause_reruns_node_without_rerun_on_resume():
  """An answered tool confirmation reruns the node instead of completing it.

  The answer belongs to the tool call an agent made inside the node, which only
  gets it when the node runs again.
  """
  # Given an answered tool confirmation
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'fc-1'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': {'confirmed': True}},
      tool_call_interrupt_ids={'fc-1'},
  )
  node = BaseNode(name='node', rerun_on_resume=False)

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it reruns with the answer instead of taking it as output
  assert result.should_run
  assert result.output is None
  assert result.resume_inputs == {'fc-1': {'confirmed': True}}


def test_cross_turn_partly_answered_tool_call_pauses_rerun_node_without_rerun_on_resume():
  """A tool confirmation answered while another waits reruns the node."""
  # Given one answered and one open tool confirmation
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'fc-1', 'fc-2'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': 'ans'},
      tool_call_interrupt_ids={'fc-1', 'fc-2'},
  )
  node = BaseNode(name='node', rerun_on_resume=False)

  # When checked
  result = check_interception(
      node=node,
      recovered=recovered,
  )

  # Then it reruns with the answered input
  assert result.should_run
  assert result.resume_inputs == {'fc-1': 'ans'}


@pytest.mark.parametrize('finished_after_resume', [False, True])
def test_cross_turn_no_outcome_static_vs_dynamic_run(
    finished_after_resume: bool,
):
  """Case 6 fast-forwards static runs with no outcome but reruns dynamic runs."""
  recovered = _ChildScanState(
      run_id='1', finished_after_resume=finished_after_resume
  )
  node = BaseNode(name='node', rerun_on_resume=False, wait_for_output=False)

  static_run = DynamicNodeRun(
      state=NodeState(run_id='1'),
      recovered_state=recovered,
      is_static=True,
  )
  dynamic_run = DynamicNodeRun(
      state=NodeState(run_id='1'),
      recovered_state=recovered,
      is_static=False,
  )

  static_result = check_interception(
      node=node,
      recovered=recovered,
      current_run=static_run,
  )
  dynamic_result = check_interception(
      node=node,
      recovered=recovered,
      current_run=dynamic_run,
  )

  assert not static_result.should_run
  assert dynamic_result.should_run


class _AgentNode(BaseAgent):
  """A minimal agent, standing in for a task- or chat-mode LlmAgent."""

  async def _run_async_impl(self, ctx):
    yield  # pragma: no cover


@pytest.mark.parametrize('is_static', [True, False])
def test_cross_turn_no_outcome_wait_for_output_node_like_plain_node(
    is_static: bool,
):
  """Case 6 treats a plain wait_for_output node like any other node.

  Its next trigger starts a new run, so a static run is fast-forwarded rather
  than rerun with the input it already handled. A dynamic run still reruns.
  """
  recovered = _ChildScanState(run_id='1')
  node = BaseNode(name='node', wait_for_output=True)
  run = DynamicNodeRun(
      state=NodeState(run_id='1'),
      recovered_state=recovered,
      is_static=is_static,
  )

  result = check_interception(node=node, recovered=recovered, current_run=run)

  assert result.should_run == (not is_static)


@pytest.mark.parametrize(
    'node',
    [
        BaseNode(name='node', wait_for_output=True, rerun_on_resume=True),
        _AgentNode(name='agent', wait_for_output=True),
    ],
    ids=['rerun_on_resume', 'agent'],
)
def test_cross_turn_no_outcome_waiting_agent_or_rerun_node_reruns(
    node: BaseNode,
):
  """Case 6 reruns a waiting agent or rerun_on_resume node to take new input."""
  recovered = _ChildScanState(run_id='1')
  run = DynamicNodeRun(
      state=NodeState(run_id='1'), recovered_state=recovered, is_static=True
  )

  result = check_interception(node=node, recovered=recovered, current_run=run)

  assert result.should_run


# --- create_mock_context ---


def _parent_ctx(branch=None):
  """A root Context standing in for the parent of an intercepted node."""
  ic = InvocationContext(
      invocation_id='inv-1',
      agent=MagicMock(spec=BaseAgent),
      session=Session(id='s', app_name='app', user_id='u'),
      session_service=InMemorySessionService(),
      branch=branch,
  )
  return Context(ic, node_path='wf@1')


def test_create_mock_context_fast_forward_carries_cached_results():
  """A fast-forwarded node exposes its cached results without executing."""
  parent = _parent_ctx()
  result = InterceptionResult(
      should_run=False,
      output='past-out',
      route='route-a',
      transfer_to_agent='target-agent',
  )

  ctx = create_mock_context(
      parent_ctx=parent,
      node=BaseNode(name='node'),
      run_id='1',
      result=result,
      ancestors=['wf@1'],
      node_path='wf@1/node@1',
  )

  assert ctx.output == 'past-out'
  # Marked emitted so the orchestrator does not re-emit the cached output.
  assert ctx._output_emitted is True
  assert ctx.route == 'route-a'
  assert ctx.actions.transfer_to_agent == 'target-agent'
  assert ctx._output_for_ancestors == ['wf@1']
  assert ctx.node_path == 'wf@1/node@1'


def test_create_mock_context_waiting_result_captures_interrupts_only():
  """A node paused on interrupts must not look like it produced an output."""
  parent = _parent_ctx()
  result = InterceptionResult(should_run=False, interrupts={'fc-1', 'fc-2'})

  ctx = create_mock_context(
      parent_ctx=parent,
      node=BaseNode(name='node'),
      run_id='1',
      result=result,
      ancestors=[],
      node_path='wf@1/node@1',
  )

  assert ctx.interrupt_ids == {'fc-1', 'fc-2'}
  assert ctx.output is None
  assert ctx._output_emitted is False
  assert ctx.route is None
  assert ctx.actions.transfer_to_agent is None


def test_create_mock_context_branch_override_does_not_touch_parent():
  """Overriding the branch is scoped to the replayed child's context."""
  parent = _parent_ctx(branch='root')
  result = InterceptionResult(should_run=False, output='out')

  ctx = create_mock_context(
      parent_ctx=parent,
      node=BaseNode(name='node'),
      run_id='1',
      result=result,
      ancestors=[],
      node_path='wf@1/node@1',
      branch='root.sub',
  )

  assert ctx.branch == 'root.sub'
  assert parent.branch == 'root'


@pytest.mark.parametrize('is_dynamic', [False, True])
def test_cross_turn_tool_node_completed_without_output_fast_forwards(
    is_dynamic: bool,
):
  """A rerun_on_resume node that returned None in a prior turn is not rerun."""
  # Given a node whose prior turn emitted a direct completion event with no
  # output, route, or interrupt
  recovered = _ChildScanState(run_id='1', finished_after_resume=True)
  node = BaseNode(name='dummy', rerun_on_resume=True)
  current_run = DynamicNodeRun(state=NodeState()) if is_dynamic else None

  # When checked, as a static node or as one scheduled with ctx.run_node()
  result = check_interception(
      node=node,
      recovered=recovered,
      current_run=current_run,
  )

  # Then it is fast-forwarded with no output
  assert not result.should_run
  assert result.output is None


@pytest.mark.parametrize(
    ('finished_after_resume', 'expected_should_run'),
    [(True, False), (False, True)],
)
def test_cross_turn_tool_node_resolved_interrupts(
    finished_after_resume: bool, expected_should_run: bool
):
  """A rerun_on_resume node that already reran with its answers is not rerun again."""
  # Given a node whose interrupt was answered, and which either reran and
  # returned None or has not rerun yet
  recovered = _ChildScanState(
      run_id='1',
      interrupt_ids={'confirm'},
      resolved_ids={'confirm'},
      resolved_responses={'confirm': {'confirmed': True}},
      finished_after_resume=finished_after_resume,
  )
  node = BaseNode(name='dummy', rerun_on_resume=True)

  # When checked
  result = check_interception(node=node, recovered=recovered)

  # Then it is fast-forwarded only if it already reran
  assert result.should_run is expected_should_run
  assert result.output is None


@pytest.mark.parametrize(
    (
        'output',
        'wait_for_output',
        'finished_after_resume',
        'expected_should_run',
        'expected_output',
        'expected_resume_inputs',
    ),
    [
        ('done', False, True, False, 'done', None),
        ('done', True, True, False, 'done', None),
        (None, False, True, False, None, None),
        (None, True, True, True, None, {'fc-1': 'ans'}),
        ('done', False, False, True, None, {'fc-1': 'ans'}),
    ],
)
def test_cross_turn_partial_resume_finished_after_resume(
    *,
    output: str | None,
    wait_for_output: bool,
    finished_after_resume: bool,
    expected_should_run: bool,
    expected_output: str | None,
    expected_resume_inputs: dict[str, str] | None,
) -> None:
  """A partially resumed rerun_on_resume node fast-forwards once finished."""
  recovered = _ChildScanState(
      run_id='1',
      output=output,
      interrupt_ids={'fc-1', 'fc-2'},
      resolved_ids={'fc-1'},
      resolved_responses={'fc-1': 'ans'},
      finished_after_resume=finished_after_resume,
  )
  node = BaseNode(
      name='dummy',
      rerun_on_resume=True,
      wait_for_output=wait_for_output,
  )

  result = check_interception(node=node, recovered=recovered)

  assert result.should_run is expected_should_run
  assert result.output == expected_output
  assert result.resume_inputs == expected_resume_inputs
  assert result.interrupts == set()


def test_cross_turn_function_call_event_still_reruns_node():
  """A rerun_on_resume node that crashed after a function_call event still reruns."""
  from google.adk.events.event import Event
  from google.adk.events.event import NodeInfo
  from google.adk.workflow.utils._rehydration_utils import _reconstruct_node_states
  from google.genai import types

  fc_event = Event(
      node_info=NodeInfo(path='/wf@1/agent@1'),
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id='fc-1', name='my_tool', args={}
                  )
              )
          ],
      ),
      invocation_id='inv-1',
  )
  states = _reconstruct_node_states(
      [fc_event], '/wf@1', invocation_id='inv-1', group_by_direct_child=True
  )
  recovered = states['agent@1']
  node = BaseNode(name='agent', rerun_on_resume=True)

  result = check_interception(node=node, recovered=recovered)

  assert result.should_run is True
  assert result.output is None
