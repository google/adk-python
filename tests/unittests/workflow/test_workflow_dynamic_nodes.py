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

"""Tests for dynamic node scheduling in new Workflow.

Covers the three cases from doc 18 (Dynamic Node Resume via Lazy Scan):
- Case 1: Fresh execution (no prior events)
- Case 2: Completed dedup (return cached output on rerun)
- Case 3: Interrupted resume (rerun with resume_inputs)

Plus edge cases for multiple dynamic nodes, nested dynamic nodes,
and use_as_output delegation.
"""

import asyncio
import contextlib
from typing import Any
from typing import AsyncGenerator
from unittest import mock

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.workflow import node
from google.adk.workflow import START
from google.adk.workflow._errors import DynamicNodeFailError
from google.adk.workflow._retry_config import RetryConfig
from google.adk.workflow._workflow import Workflow
from google.adk.workflow.utils._replay_manager import ReplayManager
from google.genai import types
from pydantic import BaseModel
import pytest

from .workflow_testing_utils import create_runner

# --- Helpers ---


async def _run(
    runner: Runner,
    ss: InMemorySessionService,
    session: Any,
    message: str,
) -> list[Event]:
  """Send a text message and collect events."""
  msg = types.Content(parts=[types.Part(text=message)], role='user')
  events: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg
  ):
    events.append(event)
  return events


async def _resume(
    runner: Runner,
    ss: InMemorySessionService,
    session: Any,
    fc_id: str,
    response: Any,
) -> list[Event]:
  """Send a function response and collect events."""
  if not isinstance(response, dict):
    response = {'value': response}
  msg = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='tool', id=fc_id, response=response
              )
          )
      ],
      role='user',
  )
  events: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg
  ):
    events.append(event)
  return events


def _outputs(events: list[Event]) -> list[Any]:
  """Extract non-None outputs."""
  return [e.output for e in events if e.output is not None]


def _interrupt_ids(events: list[Event]) -> set[str]:
  """Extract interrupt IDs from events."""
  ids: set[str] = set()
  for e in events:
    if e.long_running_tool_ids:
      ids.update(e.long_running_tool_ids)
  return ids


# =========================================================================
# Fresh execution (no resume)
# =========================================================================


@pytest.mark.asyncio
async def test_dynamic_node_fresh_execution():
  """Dynamic node runs normally on first invocation.

  Setup: Parent (rerun_on_resume=True) calls ctx.run_node(Child).
  Action: Send a text message to trigger the workflow.
  Assert: Parent receives Child's output and yields the combined result.
  """

  @node
  async def child(*, ctx, node_input):
    yield f'child got: {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(child, node_input='hello')
    yield f'parent got: {result}'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')

  outputs = _outputs(events)
  assert 'parent got: child got: hello' in outputs


@pytest.mark.asyncio
async def test_dynamic_node_with_downstream_static():
  """Dynamic child's output flows to a downstream static node.

  Setup: Parent calls ctx.run_node(Child). Parent is followed by
    a static After node in the graph.
  Action: Send a text message.
  Assert: After node receives Parent's output (which includes
    Child's result) as node_input.
  """

  @node
  async def child(*, ctx, node_input):
    yield f'child: {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(child, node_input='forwarded')
    yield result

  @node
  async def after(*, ctx, node_input):
    yield f'after: {node_input}'

  wf = Workflow(
      name='wf',
      edges=[(START, parent, after)],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'hello')
  outputs = _outputs(events)
  assert 'after: child: forwarded' in outputs


# =========================================================================
# Single-level resume (interrupt → FR → resume)
# =========================================================================


@pytest.mark.asyncio
async def test_dynamic_node_interrupted_resume():
  """Dynamic child interrupts, then resumes with FR on parent rerun.

  Setup: Parent calls ctx.run_node(Approver). Approver interrupts
    with fc-1.
  Action: Send FR for fc-1 with {answer: 'yes'}.
  Assert:
    - Approver resumes and outputs 'approved: yes'.
    - Parent yields the final combined result.
  """

  @node(rerun_on_resume=True)
  async def approver(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield f'approved: {ctx.resume_inputs["fc-1"]["answer"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='approve', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(approver)
    yield f'final: {result}'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-1' in _interrupt_ids(events1)

  # Run 2: resume
  events2 = await _resume(runner, ss, session, 'fc-1', {'answer': 'yes'})
  outputs = _outputs(events2)
  assert 'final: approved: yes' in outputs


@pytest.mark.asyncio
async def test_dynamic_node_completed_dedup_on_resume():
  """Completed dynamic child returns cached output when parent reruns.

  Setup: Parent calls ctx.run_node(Completer) then
    ctx.run_node(Interrupter). Completer completes, Interrupter
    interrupts with fc-1.
  Action: Send FR for fc-1 to resume.
  Assert:
    - Parent reruns (call_count increments to 2).
    - Completer is NOT re-executed (dedup returns cached output).
    - Interrupter resumes with the FR response.
    - Final output combines both results.
  """

  @node
  async def completer(*, ctx, node_input):
    yield 'completed_result'

  @node(rerun_on_resume=True)
  async def interrupter(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield f'resumed: {ctx.resume_inputs["fc-1"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  call_count = [0]

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    call_count[0] += 1

    r1 = await ctx.run_node(completer)
    r2 = await ctx.run_node(interrupter)
    yield f'{r1} + {r2}'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: completer completes, interrupter interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert _interrupt_ids(events1)
  assert call_count[0] == 1

  # Run 2: resume interrupter
  events2 = await _resume(runner, ss, session, 'fc-1', 'done')

  # Parent should have rerun (call_count=2).
  # Completer should NOT re-execute (dedup returns cached).
  # Interrupter resumes with FR.
  assert call_count[0] == 2
  outputs = _outputs(events2)
  assert 'completed_result + resumed: done' in outputs


@pytest.mark.asyncio
async def test_dynamic_node_sequential_interrupts():
  """Sequential dynamic children interrupt one at a time.

  Setup: Parent calls ctx.run_node(a) then ctx.run_node(b).
    Both children interrupt, but sequentially — a interrupts first,
    parent never reaches b until a is resolved.
  Action: Resume a, then b.
  Assert:
    - Run 1: only fc-a interrupts (parent didn't reach b).
    - Run 2 (resume fc-a): a completes, parent continues to b,
      b interrupts with fc-b.
    - Run 3 (resume fc-b): b completes, parent yields combined
      output.
  """

  @node(rerun_on_resume=True)
  async def a(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-a' in ctx.resume_inputs:
      yield f'a: {ctx.resume_inputs["fc-a"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-a'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-a'},
    )

  @node(rerun_on_resume=True)
  async def b(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-b' in ctx.resume_inputs:
      yield f'b: {ctx.resume_inputs["fc-b"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-b'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-b'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    r1 = await ctx.run_node(a, node_input=node_input)
    r2 = await ctx.run_node(b, node_input=node_input)
    yield f'{r1} + {r2}'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: a interrupts, parent never reaches b
  events1 = await _run(runner, ss, session, 'go')
  ids1 = _interrupt_ids(events1)
  assert 'fc-a' in ids1
  assert 'fc-b' not in ids1

  # Run 2: resume a → a completes, parent reaches b → b interrupts
  events2 = await _resume(runner, ss, session, 'fc-a', 'done-a')
  ids2 = _interrupt_ids(events2)
  assert 'fc-b' in ids2

  # Run 3: resume b → b completes, parent yields combined output
  events3 = await _resume(runner, ss, session, 'fc-b', 'done-b')
  outputs = _outputs(events3)
  assert 'a: done-a + b: done-b' in outputs


@pytest.mark.asyncio
async def test_dynamic_node_run_id_reused_on_resume():
  """Resumed dynamic child reuses run_id from original run.

  Setup: Parent calls ctx.run_node(Interrupter). Interrupter
    interrupts with fc-1.
  Action: Send FR for fc-1.
  Assert: The resumed Interrupter's output event has the same
    run_id as the original interrupt event.
  """

  @node(rerun_on_resume=True)
  async def interrupter(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield 'resumed'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(interrupter)
    yield result

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: interrupts
  events1 = await _run(runner, ss, session, 'go')
  interrupt_event = [e for e in events1 if e.long_running_tool_ids][0]
  original_run_id = interrupt_event.node_info.run_id

  # Run 2: resume
  events2 = await _resume(runner, ss, session, 'fc-1', 'ok')
  resumed_output_events = [
      e
      for e in events2
      if e.output == 'resumed' and 'interrupter' in (e.node_info.path or '')
  ]
  assert len(resumed_output_events) == 1
  assert resumed_output_events[0].node_info.run_id == original_run_id


# =========================================================================
# Nested workflow + dynamic node combinations
# =========================================================================


@pytest.mark.asyncio
async def test_nested_static_workflow_with_dynamic_interrupt():
  """Static sub-workflow's node schedules a dynamic node that interrupts.

  Setup: outer_wf → inner_wf (static). Inside inner_wf, a static
    parent node calls ctx.run_node(Approver). Approver interrupts.
  Action: Send FR to resume.
  Assert: Approver resumes, parent completes, inner_wf completes,
    outer_wf completes.
  """

  @node(rerun_on_resume=True)
  async def approver(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield f'approved: {ctx.resume_inputs["fc-1"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(approver)
    yield f'parent: {result}'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, parent)],
  )
  outer_wf = Workflow(
      name='outer_wf',
      edges=[(START, inner_wf)],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=outer_wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: dynamic approver interrupts inside inner_wf
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-1' in _interrupt_ids(events1)

  # Run 2: resume
  events2 = await _resume(runner, ss, session, 'fc-1', 'yes')
  outputs = _outputs(events2)
  assert 'parent: approved: yes' in outputs


@pytest.mark.asyncio
async def test_dynamic_workflow_with_static_interrupt():
  """Dynamic child is a Workflow whose static node interrupts.

  Setup: Parent calls ctx.run_node(inner_wf). inner_wf has a
    static Interrupter node that interrupts with fc-1.
  Action: Send FR to resume.
  Assert: Interrupter resumes, inner_wf completes, parent
    receives inner_wf's output.
  """

  @node(rerun_on_resume=True)
  async def step(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield f'done: {ctx.resume_inputs["fc-1"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, step)],
  )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(inner_wf)
    yield f'parent: {result}'

  outer_wf = Workflow(
      name='outer_wf',
      edges=[(START, parent)],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=outer_wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: inner_wf's static node interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-1' in _interrupt_ids(events1)

  # Run 2: resume
  events2 = await _resume(runner, ss, session, 'fc-1', 'ok')
  outputs = _outputs(events2)
  assert 'parent: done: ok' in outputs


@pytest.mark.asyncio
async def test_dynamic_workflow_with_nested_dynamic_interrupt():
  """Dynamic Workflow's inner node schedules another dynamic node.

  Setup: Parent calls ctx.run_node(inner_wf). inner_wf has a
    static Orchestrator node that calls ctx.run_node(Approver).
    Approver interrupts with fc-1.
  Action: Send FR to resume.
  Assert: Approver resumes → Orchestrator completes → inner_wf
    completes → Parent receives output. Three levels of dynamic
    nesting resolved correctly.
  """

  @node(rerun_on_resume=True)
  async def approver(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield f'approved: {ctx.resume_inputs["fc-1"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  @node(rerun_on_resume=True)
  async def orch(*, ctx, node_input):
    result = await ctx.run_node(approver)
    yield f'orch: {result}'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, orch)],
  )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(inner_wf)
    yield f'parent: {result}'

  outer_wf = Workflow(
      name='outer_wf',
      edges=[(START, parent)],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=outer_wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: deeply nested approver interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-1' in _interrupt_ids(events1)

  # Run 2: resume
  events2 = await _resume(runner, ss, session, 'fc-1', 'granted')
  outputs = _outputs(events2)
  assert 'parent: orch: approved: granted' in outputs


# =========================================================================
# Scoping: parallel parents with same-named dynamic children
# =========================================================================


@pytest.mark.asyncio
async def test_parallel_parents_same_named_dynamic_children():
  """Two static parents schedule dynamic children with the same name.

  Setup: outer_wf fans out to parent_a and parent_b (parallel).
    Both call ctx.run_node(Child(name='child')). parent_a's child
    completes, parent_b's child interrupts.
  Action: Send FR to resume parent_b's child.
  Assert:
    - parent_a's child and parent_b's child are distinct (scoped
      by parent_path: wf/parent_a/child vs wf/parent_b/child).
    - On resume, parent_a's child returns cached output (dedup),
      parent_b's child resumes with FR.
    - Both parents complete.
  """

  @node(rerun_on_resume=True)
  async def child(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-b' in ctx.resume_inputs:
      yield f'resumed: {ctx.resume_inputs["fc-b"]["value"]}'
      return
    if node_input == 'interrupt':
      yield Event(
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='tool', args={}, id='fc-b'
                      )
                  )
              ]
          ),
          long_running_tool_ids={'fc-b'},
      )
    else:
      yield f'child: {node_input}'

  @node(rerun_on_resume=True)
  async def parent_a(*, ctx, node_input):
    result = await ctx.run_node(child, node_input='complete')
    yield f'a: {result}'

  @node(rerun_on_resume=True)
  async def parent_b(*, ctx, node_input):
    result = await ctx.run_node(child, node_input='interrupt')
    yield f'b: {result}'

  from google.adk.workflow import JoinNode

  join = JoinNode(name='join')
  wf = Workflow(
      name='wf',
      edges=[
          (START, parent_a, join),
          (START, parent_b, join),
      ],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: parent_a completes, parent_b's child interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-b' in _interrupt_ids(events1)
  # parent_a should have completed
  a_outputs = [
      e.output for e in events1 if e.output and 'a: child' in str(e.output)
  ]
  assert len(a_outputs) == 1

  # Run 2: resume parent_b's child
  events2 = await _resume(runner, ss, session, 'fc-b', 'done')
  outputs = _outputs(events2)
  # Both parents completed, join has both results
  assert any('b: resumed: done' in str(o) for o in outputs)


# =========================================================================
# use_as_output + interrupt
# =========================================================================


@pytest.mark.asyncio
async def test_dynamic_node_use_as_output_with_interrupt():
  """Dynamic child with use_as_output=True interrupts then resumes.

  Setup: Parent calls ctx.run_node(child, use_as_output=True).
    Child interrupts with fc-1.
  Action: Send FR for fc-1.
  Assert:
    - On resume, child resumes and its output becomes the parent's
      output (use_as_output delegation).
    - The parent's own output event is suppressed.
  """

  @node(rerun_on_resume=True)
  async def child(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield f'child: {ctx.resume_inputs["fc-1"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(child, use_as_output=True)
    # Set on ctx so orchestrator reads it. _output_delegated
    # suppresses the output Event (child already emitted it).
    ctx.output = result
    yield  # keep as async generator

  wf = Workflow(
      name='wf',
      edges=[(START, parent)],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: child interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-1' in _interrupt_ids(events1)

  # Run 2: resume
  events2 = await _resume(runner, ss, session, 'fc-1', 'approved')
  outputs = _outputs(events2)
  assert 'child: approved' in outputs
  # Parent's output should be suppressed (use_as_output)
  parent_outputs = [
      e.output
      for e in events2
      if e.node_info.path == 'wf/parent' and e.output is not None
  ]
  assert len(parent_outputs) == 0


@pytest.mark.asyncio
async def test_dynamic_node_use_as_output_propagates_to_downstream_node():
  """A delegated child output reaches the next node without a return."""

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return '10 folders'

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)

  def receipt(node_input: str | None = None) -> str:
    return 'Packed: ' + (node_input or 'MISSING_ORDER')

  wf = Workflow(name='wf_delegated', edges=[(START, dispatch, receipt)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  events = await _run(runner, ss, session, 'Please pack 10 folders.')
  outputs = _outputs(events)
  assert 'Packed: 10 folders' in outputs
  assert 'Packed: MISSING_ORDER' not in outputs


@pytest.mark.asyncio
async def test_dynamic_node_use_as_output_validated_by_caller_schema():
  """A delegated child output is coerced by the caller's output_schema."""

  class Order(BaseModel):
    count: int

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return {'count': '10'}

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input) -> Order:
    await ctx.run_node(child, node_input, use_as_output=True)

  def receipt(node_input: Any) -> dict[str, Any]:
    return {'received': node_input}

  wf = Workflow(name='wf_schema', edges=[(START, dispatch, receipt)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  events = await _run(runner, ss, session, 'go')
  outputs = _outputs(events)
  assert {'received': {'count': 10}} in outputs
  assert {'received': {'count': '10'}} not in outputs


@pytest.mark.asyncio
async def test_dynamic_node_use_as_output_failed_child_output_not_passed():
  """A delegated child that fails after yielding does not pass its output."""

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    yield 'partial'
    raise RuntimeError('child failed')

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    with contextlib.suppress(DynamicNodeFailError):
      await ctx.run_node(child, node_input, use_as_output=True)

  def receipt(node_input: str | None = None) -> str:
    return 'Packed: ' + (node_input or 'MISSING_ORDER')

  wf = Workflow(name='wf_failed', edges=[(START, dispatch, receipt)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  events = await _run(runner, ss, session, 'go')
  outputs = _outputs(events)
  assert 'Packed: MISSING_ORDER' in outputs
  assert 'Packed: partial' not in outputs


@pytest.mark.asyncio
async def test_dynamic_node_use_as_output_explicit_return_wins():
  """A value the caller returns after delegating is what its successor gets."""

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return 'from child'

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)
    return 'from dispatch'

  def receipt(node_input: str | None = None) -> str:
    return 'Packed: ' + (node_input or 'MISSING_ORDER')

  wf = Workflow(name='wf_return', edges=[(START, dispatch, receipt)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  events = await _run(runner, ss, session, 'go')
  outputs = _outputs(events)
  assert 'Packed: from dispatch' in outputs
  assert 'Packed: from child' not in outputs


@pytest.mark.asyncio
async def test_dynamic_node_use_as_output_then_equal_ctx_output():
  """Setting ctx.output to the delegated value after delegating works."""

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return {'count': 10}

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)
    ctx.output = {'count': 10}

  def receipt(node_input: dict[str, int]) -> str:
    return f'Packed: {node_input["count"]}'

  wf = Workflow(name='wf_equal', edges=[(START, dispatch, receipt)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  events = await _run(runner, ss, session, 'go')
  outputs = _outputs(events)
  assert outputs.count({'count': 10}) == 1
  assert 'Packed: 10' in outputs


def _interrupting_receipt(seen: list[Any]):
  """Builds a downstream node that interrupts once, then reports its input."""

  @node(rerun_on_resume=True)
  async def receipt(ctx, node_input=None):
    seen.append(node_input)
    if 'fc-1' not in ctx.resume_inputs:
      yield RequestInput(message='approve?', interrupt_id='fc-1')
      return
    yield f'receipt got: {node_input}'

  return receipt


async def _run_then_resume(wf: Workflow):
  """Runs a workflow, then resumes its downstream 'fc-1' interrupt."""
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  events1 = await _run(runner, ss, session, 'go')
  events2 = await _resume(runner, ss, session, 'fc-1', 'approved')
  return ss, session, events1, events2


@pytest.mark.asyncio
async def test_use_as_output_explicit_return_survives_resume():
  """An explicit return after delegating still wins after resume.

  Setup: dispatch delegates the child output, then returns its own value;
    the downstream receipt interrupts.
  Act: resume the receipt interrupt.
  Assert: the receipt receives the dispatch value in both runs.
  """
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return 'from child'

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)
    return 'from dispatch'

  wf = Workflow(
      name='wf_return_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  _, _, _, events2 = await _run_then_resume(wf)
  assert seen == ['from dispatch', 'from dispatch']
  assert 'receipt got: from dispatch' in _outputs(events2)


@pytest.mark.asyncio
async def test_use_as_output_explicit_yield_after_delegation_survives_resume():
  """An explicit yield after delegating still wins after resume."""
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return 'from child'

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)
    yield 'from dispatch'

  wf = Workflow(
      name='wf_yield_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  _, _, _, events2 = await _run_then_resume(wf)
  assert seen == ['from dispatch', 'from dispatch']
  assert 'receipt got: from dispatch' in _outputs(events2)


@pytest.mark.asyncio
async def test_use_as_output_ctx_output_after_delegation_survives_resume():
  """Assigning ctx.output after delegating still wins after resume."""
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return 'from child'

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)
    ctx.output = 'from dispatch'

  wf = Workflow(
      name='wf_ctx_output_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  _, _, _, events2 = await _run_then_resume(wf)
  assert seen == ['from dispatch', 'from dispatch']
  assert 'receipt got: from dispatch' in _outputs(events2)


@pytest.mark.asyncio
async def test_use_as_output_explicit_yield_before_delegation_survives_resume():
  """An explicit yield before delegating is not overwritten on resume."""
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return 'from child'

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    yield 'from dispatch'
    await ctx.run_node(child, node_input, use_as_output=True)

  wf = Workflow(
      name='wf_yield_first_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  _, _, _, events2 = await _run_then_resume(wf)
  assert seen == ['from dispatch', 'from dispatch']
  assert 'receipt got: from dispatch' in _outputs(events2)


@pytest.mark.asyncio
async def test_use_as_output_failed_child_fallback_survives_resume():
  """A fallback after a failed delegated child still wins after resume."""
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    yield 'partial'
    raise RuntimeError('child failed')

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    with contextlib.suppress(DynamicNodeFailError):
      await ctx.run_node(child, node_input, use_as_output=True)
    return 'fallback'

  wf = Workflow(
      name='wf_failed_fallback_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  _, _, _, events2 = await _run_then_resume(wf)
  assert seen == ['fallback', 'fallback']
  assert 'receipt got: fallback' in _outputs(events2)


@pytest.mark.asyncio
async def test_use_as_output_failed_child_partial_not_resurrected_on_resume():
  """A failed child's partial output is not replayed as the parent output.

  Setup: dispatch delegates a child that yields then fails, suppresses the
    failure, and produces no explicit output; receipt interrupts.
  Act: resume the receipt interrupt.
  Assert: the receipt receives no input in either run, never 'partial'.
  """
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    yield 'partial'
    raise RuntimeError('child failed')

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    with contextlib.suppress(DynamicNodeFailError):
      await ctx.run_node(child, node_input, use_as_output=True)

  wf = Workflow(
      name='wf_failed_no_output_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  _, _, _, events2 = await _run_then_resume(wf)
  assert seen == [None, None]
  assert 'receipt got: None' in _outputs(events2)
  assert 'receipt got: partial' not in _outputs(events2)


@pytest.mark.asyncio
async def test_use_as_output_interrupted_child_explicit_output_wins():
  """Explicit output after an interrupted delegated child resumes wins.

  Setup: the delegated child yields a pre-interrupt value, then interrupts;
    on resume it completes and dispatch returns its own value, then the
    downstream receipt interrupts.
  Act: resume the child, then resume the receipt.
  Assert: the receipt receives the dispatch value, never the child's
    pre-interrupt or final delegated value.
  """
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    if 'fc-child' not in ctx.resume_inputs:
      yield 'pre-interrupt'
      yield RequestInput(message='continue?', interrupt_id='fc-child')
      return
    yield 'from child'

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)
    return 'from dispatch'

  wf = Workflow(
      name='wf_interrupted_child_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  await _run(runner, ss, session, 'go')
  await _resume(runner, ss, session, 'fc-child', 'approved')
  events3 = await _resume(runner, ss, session, 'fc-1', 'approved')
  assert seen == ['from dispatch', 'from dispatch']
  assert 'receipt got: from dispatch' in _outputs(events3)


@pytest.mark.asyncio
async def test_use_as_output_equal_ctx_output_one_event_after_resume():
  """An equal explicit output is persisted once and replays correctly."""
  seen: list[Any] = []

  @node(rerun_on_resume=True)
  async def child(ctx, node_input):
    return {'count': 10}

  @node(rerun_on_resume=True)
  async def dispatch(ctx, node_input):
    await ctx.run_node(child, node_input, use_as_output=True)
    ctx.output = {'count': 10}

  wf = Workflow(
      name='wf_equal_resume',
      edges=[(START, dispatch, _interrupting_receipt(seen))],
  )
  ss, session, _, events2 = await _run_then_resume(wf)
  saved = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )
  persisted = [e.output for e in saved.events if e.output == {'count': 10}]
  assert len(persisted) == 1
  assert seen == [{'count': 10}, {'count': 10}]
  assert "receipt got: {'count': 10}" in _outputs(events2)


# =========================================================================
# None-output completion after interrupt
# =========================================================================


@pytest.mark.asyncio
@pytest.mark.xfail(
    reason='No completion marker event for None output (event design flaw)'
)
async def test_dynamic_node_none_output_not_rerun():
  """Dynamic child that completed with None output is not re-run.

  Setup: Parent calls ctx.run_node(A) then ctx.run_node(B).
    A interrupts. On resume, A completes with no output (None).
    Parent continues to B, which also interrupts.
  Action: Resume B.
  Assert:
    - On Run 3, A should NOT re-run (it already completed).
    - A should return None (cached), B resumes.
    - Currently fails because A's None completion leaves no
      trace in session events — the lazy scan thinks A still
      needs to re-run.
  """
  run_count_a = [0]

  @node(rerun_on_resume=True)
  async def a(*, ctx, node_input):
    run_count_a[0] += 1
    if ctx.resume_inputs and 'fc-a' in ctx.resume_inputs:
      # Complete with no output.
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-a'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-a'},
    )

  @node(rerun_on_resume=True)
  async def b(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-b' in ctx.resume_inputs:
      yield f'b: {ctx.resume_inputs["fc-b"]["value"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-b'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-b'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    await ctx.run_node(a)
    result = await ctx.run_node(b)
    yield f'done: {result}'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: A interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-a' in _interrupt_ids(events1)
  assert run_count_a[0] == 1

  # Run 2: resume A → A completes (None), parent reaches B → B interrupts
  events2 = await _resume(runner, ss, session, 'fc-a', 'ok')
  assert 'fc-b' in _interrupt_ids(events2)
  assert run_count_a[0] == 2  # A re-ran once for resume

  # Run 3: resume B → A should NOT re-run (already completed)
  events3 = await _resume(runner, ss, session, 'fc-b', 'done')
  assert run_count_a[0] == 2  # A should NOT have run again
  outputs = _outputs(events3)
  assert any('done:' in str(o) for o in outputs)


# =========================================================================
# rerun_on_resume=False for dynamic node
# =========================================================================


@pytest.mark.asyncio
async def test_dynamic_node_rerun_on_resume_false():
  """Dynamic child with rerun_on_resume=False auto-completes on resume.

  Setup: Parent calls ctx.run_node(child). Child has
    rerun_on_resume=False and interrupts with fc-1.
  Action: Send FR for fc-1.
  Assert:
    - Child does NOT re-execute _run_impl.
    - Child auto-completes with the FR response as output.
    - Parent receives the auto-completed output.
  """
  run_count = [0]

  @node(rerun_on_resume=False)
  async def child(*, ctx, node_input):
    run_count[0] += 1
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(child)
    yield f'parent: {result}'

  wf = Workflow(
      name='wf',
      edges=[(START, parent)],
  )
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: child interrupts
  events1 = await _run(runner, ss, session, 'go')
  assert 'fc-1' in _interrupt_ids(events1)
  assert run_count[0] == 1

  # Run 2: resume
  events2 = await _resume(runner, ss, session, 'fc-1', {'answer': 42})

  # Child should NOT have re-executed (run_count stays 1).
  assert run_count[0] == 1
  # Parent receives the FR response as child's output (unwrapped).
  outputs = _outputs(events2)
  assert "parent: {'answer': 42}" in outputs


# =========================================================================
# Sequential run_id
# =========================================================================


@pytest.mark.asyncio
async def test_dynamic_nodes_get_run_id_one():
  """Each distinct dynamic child gets run_id '1' for its first run."""

  @node
  async def step_a(*, ctx, node_input):
    yield f'child: {node_input}'

  @node
  async def step_b(*, ctx, node_input):
    yield f'child: {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    a = await ctx.run_node(step_a, node_input='x')
    b = await ctx.run_node(step_b, node_input='y')
    yield f'{a},{b}'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')

  child_events = [
      (e.node_name, e.node_info.path.split('@')[-1])
      for e in events
      if e.output is not None
      and e.node_name
      and e.node_name.startswith('step_')
  ]
  # Each dynamic child is a distinct path, each gets run_id '1'.
  assert child_events == [('step_a', '1'), ('step_b', '1')]


@pytest.mark.asyncio
async def test_dynamic_node_keeps_run_id_on_resume():
  """A dynamic node that interrupts and resumes keeps the same run_id."""

  @node(rerun_on_resume=True)
  async def approver(*, ctx, node_input):
    if ctx.resume_inputs and 'fc-1' in ctx.resume_inputs:
      yield f'approved: {ctx.resume_inputs["fc-1"]["answer"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='approve', args={}, id='fc-1'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-1'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(approver)
    yield f'final: {result}'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: child interrupts.
  events1 = await _run(runner, ss, session, 'go')
  approver_run_ids_1 = [
      e.node_info.path.split('@')[-1]
      for e in events1
      if e.node_info.path and 'approver@' in e.node_info.path
  ]

  # Run 2: resume with function response.
  events2 = await _resume(runner, ss, session, 'fc-1', {'answer': 'yes'})
  approver_run_ids_2 = [
      e.node_info.path.split('@')[-1]
      for e in events2
      if e.node_info.path and 'approver@' in e.node_info.path
  ]

  # Same run_id across interrupt and resume.
  assert approver_run_ids_1
  assert approver_run_ids_2
  assert approver_run_ids_1[0] == approver_run_ids_2[0]


# =========================================================================
# Custom run_id
# =========================================================================


@pytest.mark.asyncio
async def test_custom_run_id_used_on_events():
  """ctx.run_node(run_id=...) sets the custom run_id on child events."""

  @node
  async def child(*, ctx, node_input):
    yield f'done: {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    result = await ctx.run_node(
        child, node_input='hello', run_id='my-custom-id'
    )
    yield result

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')

  child_events = [
      e
      for e in events
      if e.node_info and e.node_info.path and 'child' in e.node_info.path
  ]
  assert child_events
  assert all(
      e.node_info.path.split('@')[-1] == 'my-custom-id' for e in child_events
  )


# =========================================================================
# Failure handling in dynamic nodes
# =========================================================================


@pytest.mark.asyncio
async def test_dynamic_node_failure_handling():
  """Dynamic node throws exception; parent catches it and continues."""

  @node
  async def failing_node(*, ctx, node_input):
    if node_input == 'fail':
      raise ValueError('Intentional Failure')
    yield f'Processed {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    results = []
    try:
      await ctx.run_node(failing_node, node_input='fail')
    except DynamicNodeFailError as e:
      results.append(f'Caught: {str(e.error)}')

    res = await ctx.run_node(failing_node, node_input='work')
    results.append(f'Success: {res}')
    yield results

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')
  outputs = _outputs(events)

  # Find the list output from parent
  list_outputs = [o for o in outputs if isinstance(o, list)]
  assert len(list_outputs) == 1
  results = list_outputs[0]
  assert 'Caught: Intentional Failure' in results
  assert 'Success: Processed work' in results


@pytest.mark.asyncio
async def test_detached_dynamic_node_failure_surfaces():
  """A detached (un-awaited) dynamic node failure fails the workflow.

  The parent starts the child with asyncio.create_task(ctx.run_node(...))
  without awaiting it, so the child is still in flight when the graph
  finishes. Its failure would otherwise be swallowed and the workflow
  would report success.
  """

  @node
  async def failing_child(*, ctx, node_input):
    await asyncio.sleep(0.05)
    if node_input == 'fail':
      raise ValueError('detached boom')
    yield f'ok: {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    task = asyncio.create_task(ctx.run_node(failing_child, node_input='fail'))
    # The detached task's own exception is surfaced by the workflow; retrieve
    # it here only so asyncio does not warn that it was never retrieved.
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    await asyncio.sleep(0)  # let the scheduler register the detached run
    yield 'parent done'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  with pytest.raises(ValueError, match='detached boom'):
    await _run(runner, ss, session, 'go')


@pytest.mark.asyncio
async def test_detached_dynamic_node_interrupt_surfaces():
  """A detached dynamic node that interrupts fails the workflow.

  A detached node cannot be resumed, so its interrupt is surfaced as an
  error rather than being silently dropped.
  """

  @node
  async def interrupting_child(*, ctx, node_input):
    await asyncio.sleep(0.05)
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='approve', args={}, id='fc-det'
                    )
                )
            ]
        ),
        long_running_tool_ids={'fc-det'},
    )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    task = asyncio.create_task(ctx.run_node(interrupting_child))
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    await asyncio.sleep(0)  # let the scheduler register the detached run
    yield 'parent done'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  with pytest.raises(RuntimeError, match='detached node cannot be resumed'):
    await _run(runner, ss, session, 'go')


@pytest.mark.asyncio
async def test_detached_dynamic_node_success_keeps_workflow_succeeding():
  """A detached dynamic node that succeeds in flight keeps the workflow green.

  The in-flight detached run is awaited and inspected after the graph
  finishes, but a clean outcome must leave the workflow error free.
  """

  @node
  async def clean_child(*, ctx, node_input):
    await asyncio.sleep(0.05)
    yield 'child done'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    asyncio.create_task(ctx.run_node(clean_child))
    await asyncio.sleep(0)  # let the scheduler register the detached run
    yield 'parent done'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')

  assert 'parent done' in _outputs(events)


@pytest.mark.asyncio
async def test_detached_dynamic_node_finished_before_graph_end_is_not_checked():
  """A detached run that finished before the graph does is not inspected.

  Known limitation: a finished run cannot be told apart from an awaited,
  handled run, so get_dynamic_tasks() returns only in-flight tasks and this
  failure stays swallowed. Pinned so the boundary is not moved by accident.
  """

  @node
  async def early_failing_child(*, ctx, node_input):
    if node_input == 'fail':
      raise ValueError('early boom')
    yield f'ok: {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    task = asyncio.create_task(
        ctx.run_node(early_failing_child, node_input='fail')
    )
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    # Let the detached run finish while the graph is still running, so it is
    # already done when the outcome check looks for in-flight tasks.
    await asyncio.wait([task])
    yield 'parent done'

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')

  assert 'parent done' in _outputs(events)


@pytest.mark.asyncio
async def test_workflow_resume_does_not_rerun_completed_llm_agent():
  """Completed LlmAgent node is not rerun upon workflow resumption.

  Setup: Workflow with LlmAgent node and an interrupting node.
  Act:
    - Run 1: Start workflow, LlmAgent completes, workflow interrupts.
    - Run 2: Resume workflow by resolving interrupt.
  Assert:
    - LlmAgent does not run again in Run 2.
  """
  from google.adk.agents.llm_agent import LlmAgent

  from tests.unittests import testing_utils

  # Given a workflow with an LlmAgent and a mock model
  mock_model = testing_utils.MockModel.create(
      responses=['LLM output content', 'Duplicate run output']
  )

  agent = LlmAgent(name='my_agent', model=mock_model)

  @node
  async def interrupt_node(*, ctx, node_input):
    event = Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='tool', id='interrupt_1', args={}
                    )
                )
            ]
        )
    )
    event.long_running_tool_ids = {'interrupt_1'}
    yield event
    yield f'Resumed with {node_input}'

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    res = await ctx.run_node(agent, node_input='go')
    res2 = await ctx.run_node(interrupt_node, node_input=res)
    yield res2

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # When the workflow is run until it interrupts
  await _run(runner, ss, session, 'go')

  session = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )

  agent_events = [
      e for e in session.events if e.node_info.name == 'my_agent' and e.content
  ]
  assert len(agent_events) > 0
  agent_event = agent_events[-1]

  # Verify that runners.py cleared the output
  assert agent_event.output is None

  # When the workflow is resumed by resolving the interrupt
  resume_events = await _resume(
      runner, ss, session, fc_id='interrupt_1', response='done'
  )

  # Then the LlmAgent should not run again
  agent_runs_again = [
      e for e in resume_events if e.node_info.name == 'my_agent' and e.content
  ]
  assert (
      len(agent_runs_again) == 0
  ), 'Expected LlmAgent to NOT run again, but it did!'


# =========================================================================
# Parallel execution of dynamic nodes
# =========================================================================


@pytest.mark.asyncio
async def test_dynamic_node_parallel_execution():
  """Three parallel ctx.run_node calls via asyncio.gather return ordered results."""

  @node
  async def echo_node(*, ctx, node_input):
    yield node_input

  @node(rerun_on_resume=True)
  async def parent_node(*, ctx, node_input):
    tasks = [ctx.run_node(echo_node, node_input=f'call_{i}') for i in range(3)]
    results = await asyncio.gather(*tasks)
    yield results

  wf = Workflow(name='wf', edges=[(START, parent_node)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')
  outputs = _outputs(events)

  # Find the list output from parent
  list_outputs = [o for o in outputs if isinstance(o, list)]
  assert len(list_outputs) == 1
  results = list_outputs[0]
  assert results == ['call_0', 'call_1', 'call_2']


@pytest.mark.asyncio
async def test_inner_llm_agent_node_input_survives_tool_round_trip():
  """Inner LlmAgent's node_input reaches every LLM request across a tool round trip.

  Setup: Workflow with a single dynamic node whose body invokes an inner
    LlmAgent. The agent's mock model emits a function_call on the first
    turn and final text on the second turn.
  Act: Run the workflow once; the dynamic node passes USER_PHRASE to the
    inner agent.
  Assert:
    - The mock model is called exactly twice (pre- and post-tool).
    - USER_PHRASE appears in the user-role text of both LLM requests.
    - The second request contains both function_call and function_response
      (proving a real tool round trip occurred).
  """
  from google.adk.agents.llm_agent import LlmAgent
  from google.adk.tools import FunctionTool

  from tests.unittests import testing_utils

  USER_PHRASE = 'lookup price for token MARKER-7Z9'

  def lookup_price(token: str) -> dict:
    return {'price': '$9.99'}

  def _user_texts(req) -> list[str]:
    texts: list[str] = []
    for content in req.contents or []:
      if content.role != 'user':
        continue
      for part in content.parts or []:
        if part.text and not part.text.startswith('For context:'):
          texts.append(part.text)
    return texts

  def _part_kinds(req) -> list[str]:
    kinds: list[str] = []
    for content in req.contents or []:
      for part in content.parts or []:
        if part.function_call:
          kinds.append('function_call')
        elif part.function_response:
          kinds.append('function_response')
        else:
          kinds.append('text')
    return kinds

  mock_model = testing_utils.MockModel.create(
      responses=[
          [
              types.Part(
                  function_call=types.FunctionCall(
                      id='fc1',
                      name='lookup_price',
                      args={'token': 'MARKER-7Z9'},
                  )
              )
          ],
          'The price is $9.99.',
      ]
  )

  inner_agent = LlmAgent(
      name='inner_agent',
      model=mock_model,
      tools=[FunctionTool(lookup_price)],
  )

  @node(rerun_on_resume=True)
  async def parent(*, ctx, node_input):
    yield await ctx.run_node(inner_agent, node_input=USER_PHRASE)

  wf = Workflow(name='wf', edges=[(START, parent)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # When the workflow runs end-to-end through the tool round trip
  await _run(runner, ss, session, 'go')

  # Then the model is invoked exactly twice
  assert len(mock_model.requests) == 2

  # And USER_PHRASE survives into both LLM requests
  assert any(USER_PHRASE in t for t in _user_texts(mock_model.requests[0]))
  assert any(
      USER_PHRASE in t for t in _user_texts(mock_model.requests[1])
  ), 'original node_input was dropped from the second LLM request'

  # And the second request reflects a real tool round trip
  second_request_kinds = _part_kinds(mock_model.requests[1])
  assert 'function_call' in second_request_kinds
  assert 'function_response' in second_request_kinds


@pytest.mark.asyncio
async def test_parent_retry_reruns_only_failed_worker_items() -> None:
  """A retried parent reruns only the failed item of a worker it ran.

  Setup: a driver with a retry_config runs a parallel worker over three items
    through ctx.run_node and catches nothing; the 'fails' item fails on its
    first run only.
  Act: run the workflow once.
  Assert: the driver's retry reruns the failed worker, which replays the two
    items that completed instead of running them again, and the driver gets
    every result.
  """
  runs = {'ok1': 0, 'fails': 0, 'ok2': 0}

  @node(parallel_worker=True)
  async def worker(node_input: str) -> str:
    runs[node_input] += 1
    if node_input == 'fails' and runs[node_input] == 1:
      raise ValueError('fails on its first run')
    return f'{node_input}_done'

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  async def driver(ctx: Context) -> list[str]:
    return await ctx.run_node(worker, node_input=['ok1', 'fails', 'ok2'])

  wf = Workflow(name='wf', edges=[(START, driver)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await _run(runner, ss, session, 'go')

  assert runs == {'ok1': 1, 'fails': 2, 'ok2': 1}
  assert ['ok1_done', 'fails_done', 'ok2_done'] in _outputs(events)


@pytest.mark.asyncio
async def test_parent_retry_replays_work_of_a_cancelled_worker_item() -> None:
  """A retried parent replays what a cancelled worker item had completed.

  Setup: a driver with a retry_config runs a parallel worker over 'slow' and
    'bad'. 'slow' runs grandchild through ctx.run_node and then waits; 'bad'
    fails on its first run once grandchild has finished, so the worker cancels
    'slow'.
  Act: run the workflow once.
  Assert: the driver's retry runs 'slow' again, which replays grandchild
    instead of running it a second time, and the driver gets every result.
  """
  runs = {'grandchild': 0, 'slow': 0, 'bad': 0}
  grandchild_done = asyncio.Event()

  @node()
  async def grandchild() -> str:
    runs['grandchild'] += 1
    grandchild_done.set()
    return 'grandchild_done'

  @node(parallel_worker=True, rerun_on_resume=True)
  async def worker(ctx: Context, node_input: str) -> str:
    runs[node_input] += 1
    if node_input == 'slow':
      result = await ctx.run_node(grandchild)
      if runs['slow'] == 1:
        # Cancelled by the worker when 'bad' fails.
        await asyncio.Event().wait()
      return f'slow:{result}'
    if runs['bad'] == 1:
      await grandchild_done.wait()
      raise ValueError('bad fails on its first run')
    return 'bad_done'

  @node(
      rerun_on_resume=True,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  async def driver(ctx: Context) -> list[str]:
    return await ctx.run_node(worker, node_input=['slow', 'bad'])

  wf = Workflow(name='wf', edges=[(START, driver)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = await asyncio.wait_for(_run(runner, ss, session, 'go'), timeout=10.0)

  assert runs == {'grandchild': 1, 'slow': 2, 'bad': 2}
  assert ['slow:grandchild_done', 'bad_done'] in _outputs(events)


@contextlib.contextmanager
def _replay_over_whole_session():
  """Makes replay read every invocation's events."""
  with mock.patch.object(ReplayManager, '_in_scope', lambda self, event: True):
    yield


async def _run_multi_turn_resume_conversation() -> list[list[tuple[Any, ...]]]:
  """Runs turns that interrupt, resume, retry and nest; returns their events."""
  failures_left: dict[str, int] = {}

  @node(rerun_on_resume=True)
  async def approver(*, ctx, node_input):
    fc_id = f'fc-{node_input}'
    if ctx.resume_inputs and fc_id in ctx.resume_inputs:
      yield f'approved {node_input}: {ctx.resume_inputs[fc_id]["answer"]}'
      return
    yield Event(
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='approve', args={}, id=fc_id
                    )
                )
            ]
        ),
        long_running_tool_ids={fc_id},
    )

  def double(node_input: str) -> str:
    return node_input * 2

  def leaf(node_input: str) -> str:
    return f'leaf {node_input}'

  inner = Workflow(name='inner', edges=[(START, leaf)])

  def prep(node_input: Any) -> str:
    return node_input.parts[0].text

  @node(rerun_on_resume=True)
  async def orchestrator(*, ctx, node_input):
    doubled = await ctx.run_node(double, node_input=node_input)
    nested = await ctx.run_node(inner, node_input=node_input)
    answer = None
    if node_input.startswith('ask'):
      answer = await ctx.run_node(approver, node_input=node_input)
    yield f'{doubled}|{nested}|{answer}'

  @node(retry_config=RetryConfig(initial_delay=0.0, exceptions=['ValueError']))
  def flaky(node_input: str) -> str:
    left = failures_left.setdefault(node_input, 1)
    if left:
      failures_left[node_input] = left - 1
      raise ValueError('first attempt fails')
    return f'done {node_input}'

  wf = Workflow(name='wf', edges=[(START, prep, orchestrator, flaky)])
  ss = InMemorySessionService()
  runner = create_runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  turns = [
      await _run(runner, ss, session, 'plain1'),
      await _run(runner, ss, session, 'ask2'),
      await _resume(runner, ss, session, 'fc-ask2', {'answer': 'yes'}),
      await _run(runner, ss, session, 'plain3'),
      await _run(runner, ss, session, 'ask4'),
      await _run(runner, ss, session, 'plain5'),
      await _resume(runner, ss, session, 'fc-ask4', {'answer': 'late'}),
  ]
  final = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )
  invocation_order: dict[str, int] = {}

  def _summary(event: Event) -> tuple[Any, ...]:
    parts = event.content.parts if event.content and event.content.parts else []
    return (
        invocation_order.setdefault(event.invocation_id, len(invocation_order)),
        event.author,
        event.node_info.path,
        event.node_info.output_for,
        repr(event.output),
        event.branch,
        event.error_code,
        sorted(event.long_running_tool_ids or []),
        [repr(p.model_dump(exclude_none=True)) for p in parts],
    )

  return [[_summary(e) for e in events] for events in turns + [final.events]]


@pytest.mark.asyncio
async def test_multi_turn_resume_matches_replay_over_whole_session():
  """Replay from this invocation's events matches replay over the session."""
  scoped = await _run_multi_turn_resume_conversation()
  with _replay_over_whole_session():
    whole_session = await _run_multi_turn_resume_conversation()

  assert scoped == whole_session
  outputs = [s[4] for turn in scoped[:-1] for s in turn]
  assert "'approved ask2: yes'" in outputs
  assert "'approved ask4: late'" in outputs
  assert "'done plain5plain5|leaf plain5|None'" in outputs
