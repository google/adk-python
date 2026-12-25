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

"""Tests for the new Workflow(BaseNode) implementation.

Migrated from test_workflow_agent.py — each test validates the same
workflow behavior through Runner(node=...) instead of agent.run_async().
"""

import asyncio
from collections import Counter
from contextvars import ContextVar
from contextvars import Token
import gc
from typing import Any
from typing import AsyncGenerator
from unittest import mock
import uuid
import weakref

import anyio
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.sessions.state import StateSchemaError
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.workflow import node
from google.adk.workflow import RetryConfig
from google.adk.workflow._base_node import BaseNode
from google.adk.workflow._base_node import START
from google.adk.workflow._errors import NodeTimeoutError
from google.adk.workflow._graph import Edge
from google.adk.workflow._graph import Graph
from google.adk.workflow._join_node import JoinNode
from google.adk.workflow._node_status import NodeStatus
from google.adk.workflow._workflow import get_common_branch_prefix
from google.adk.workflow._workflow import Workflow
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.genai import types
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
import pytest

from . import workflow_testing_utils
from .. import testing_utils

# ---------------------------------------------------------------------------
# Shared helper nodes (used by multiple tests)
# ---------------------------------------------------------------------------


def _make_function_call_interrupt(fc_id: str, name: str = 'approve') -> Event:
  """Helper to create a raw function call interruption event."""
  return Event(
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(name=name, args={}, id=fc_id)
              )
          ]
      ),
      long_running_tool_ids={fc_id},
  )


class _OutputNode(BaseNode):
  """Yields a fixed output value."""

  value: Any = None

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    yield self.value


class _PassthroughNode(BaseNode):
  """Passes node_input through as output."""

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    yield node_input


class _RouteNode(BaseNode):
  """Yields output and sets a route."""

  value: Any = None
  route_value: Any = None

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    yield Event(output=self.value, route=self.route_value)


class _InputCapturingNode(BaseNode):
  """Captures node_input for later assertion."""

  model_config = ConfigDict(arbitrary_types_allowed=True)
  received_inputs: list[Any] = Field(default_factory=list)

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    self.received_inputs.append(node_input)
    yield {'received': node_input}


class _IntermediateContentNode(BaseNode):
  """Yields intermediate content events before output."""

  contents: list[types.Content] = Field(default_factory=list)
  value: Any = None

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    for content in self.contents:
      yield Event(content=content)
    if self.value is not None:
      yield self.value


class _BytesOutputNode(BaseNode):
  """Yields bytes content or raw bytes."""

  raw_bytes: bool = False

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    data = b'\x89PNG\r\n\x1a\n'
    if self.raw_bytes:
      yield data
    else:
      yield Event(
          content=types.Content(
              parts=[types.Part.from_bytes(data=data, mime_type='image/png')]
          ),
          output='bytes_sent',
      )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg
  ):
    events.append(event)
  return events, ss, session


def _outputs(events):
  """Extract non-None outputs from events."""
  return [e.output for e in events if e.output is not None]


def _output_by_node(events):
  """Extract (node_name_from_path, output) for child node events."""
  results = []
  for e in events:
    if e.output is not None and e.node_info.path and '/' in e.node_info.path:
      node_name = e.node_info.path.rsplit('/', 1)[-1]
      if '@' in node_name:
        node_name = node_name.rsplit('@', 1)[0]
      results.append((node_name, e.output))
  return results


# ---------------------------------------------------------------------------
# Tests — 1:1 mapping from test_workflow_agent.py
# ---------------------------------------------------------------------------


# 1. test_run_async → sequential A→B
@pytest.mark.asyncio
async def test_sequential_two_nodes():
  """Sequential A->B produces both outputs in order.

  Maps to: test_run_async in test_workflow_agent.py.
  """
  a = _OutputNode(name='NodeA', value='Hello')
  b = _OutputNode(name='NodeB', value='World')
  wf = Workflow(name='wf', edges=[(START, a, b)])

  events, _, _ = await _run_workflow(wf)

  by_node = _output_by_node(events)
  assert ('NodeA', 'Hello') in by_node
  assert ('NodeB', 'World') in by_node
  assert by_node.index(('NodeA', 'Hello')) < by_node.index(('NodeB', 'World'))


@pytest.mark.asyncio
async def test_event_validation_alias_does_not_route_workflow():
  """A custom event's aliased data does not become a workflow route."""

  class _DomainEvent(Event):
    destination: str = Field(validation_alias='route')

  async def emit_event():
    yield _DomainEvent(route='domain_destination', output='ready')

  def consume(node_input: str) -> str:
    return f'{node_input} processed'

  wf = Workflow(name='wf', edges=[(START, emit_event, consume)])

  events, _, _ = await _run_workflow(wf)

  assert ('consume', 'ready processed') in _output_by_node(events)
  assert all(event.actions.route is None for event in events)


@pytest.mark.asyncio
async def test_finished_turn_frees_its_session_without_gc():
  """A turn's session copy is freed by reference counting once the turn ends."""
  seen_sessions = []

  def record_session(ctx: Context) -> str:
    seen_sessions.append(weakref.ref(ctx.session))
    return 'done'

  wf = Workflow(name='wf', edges=[(START, record_session)])
  session_service = InMemorySessionService()
  runner = Runner(app_name='app', node=wf, session_service=session_service)
  session = await session_service.create_session(app_name='app', user_id='u')

  gc.collect()
  gc.disable()
  try:
    for _ in range(2):
      async for _ in runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(role='user', parts=[types.Part(text='hi')]),
      ):
        pass
    alive = [ref for ref in seen_sessions if ref() is not None]
  finally:
    gc.enable()

  assert len(seen_sessions) == 2
  assert not alive


# 2. test_run_async_with_intermediate_content
@pytest.mark.asyncio
async def test_intermediate_content_before_output():
  """Node yields content events before output.

  Maps to: test_run_async_with_intermediate_content in test_workflow_agent.py.
  """
  a = _IntermediateContentNode(
      name='NodeA',
      contents=[
          types.Content(parts=[types.Part(text='msg1')]),
          types.Content(parts=[types.Part(text='msg2')]),
      ],
      value='A output',
  )
  wf = Workflow(name='wf', edges=[(START, a)])

  events, _, _ = await _run_workflow(wf)

  texts = [
      p.text
      for e in events
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert texts.index('msg1') < texts.index('msg2')  # also asserts presence
  assert 'A output' in _outputs(events)


# 3. test_run_async_with_loop_and_break
@pytest.mark.asyncio
async def test_loop_with_conditional_break():
  """Loop iterates 3 times: A,Check repeats, then exits to B.

  Maps to: test_run_async_with_loop_and_break in test_workflow_agent.py.
  """

  class _IncrementingNode(BaseNode):

    model_config = ConfigDict(arbitrary_types_allowed=True)
    message: str = ''
    _tracker_ref: list = []

    def __init__(self, *, name: str, message: str, tracker: dict):
      super().__init__(name=name)
      object.__setattr__(self, 'message', message)
      object.__setattr__(self, '_tracker_ref', [tracker])

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      tracker = self._tracker_ref[0]
      count = tracker.get('iteration_count', 0) + 1
      tracker['iteration_count'] = count
      yield Event(
          output=self.message,
          route='continue_loop' if count < 3 else 'exit_loop',
      )

  tracker = {'iteration_count': 0}
  node_a = _OutputNode(name='NodeA', value='Looping')
  check = _IncrementingNode(
      name='CheckNode', message='Checking', tracker=tracker
  )
  node_b = _OutputNode(name='NodeB', value='Finished')
  wf = Workflow(
      name='wf',
      edges=[
          (START, node_a, check),
          (check, {'continue_loop': node_a, 'exit_loop': node_b}),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  assert tracker['iteration_count'] == 3
  by_node = _output_by_node(events)
  node_names = [name for name, _ in by_node]
  # 3 iterations of (NodeA, CheckNode) then NodeB
  assert node_names.count('NodeA') == 3
  assert node_names.count('CheckNode') == 3
  assert 'NodeB' in node_names


# 4. test_resume_behavior
@pytest.mark.asyncio
async def test_resume_after_interrupt():
  """Workflow resumes from HITL interrupt and continues execution.

  Maps to: test_resume_behavior in test_workflow_agent.py.
  Old test used crash/checkpoint resume. New test uses HITL interrupt/FR.
  """

  class _InterruptOnce(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield 'resumed'
        return

      fc_id = f'fc-{uuid.uuid4().hex[:8]}'
      ctx.state['_fc_id'] = fc_id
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

  a = _OutputNode(name='NodeA', value='A')
  b = _InterruptOnce(name='NodeB')
  c = _OutputNode(name='NodeC', value='C')
  wf = Workflow(name='wf', edges=[(START, a, b, c)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: A completes, B interrupts
  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  # A completed, B interrupted
  assert 'A' in [e.output for e in events1 if e.output is not None]
  assert any(e.long_running_tool_ids for e in events1)
  fc_id = None
  for e in events1:
    if e.long_running_tool_ids:
      fc_id = list(e.long_running_tool_ids)[0]

  # Run 2: resume B, then C runs
  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='approve', id=fc_id, response={'ok': True}
              )
          )
      ],
      role='user',
  )
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  outputs = [e.output for e in events2 if e.output is not None]
  assert 'resumed' in outputs
  assert 'C' in outputs


@pytest.mark.asyncio
async def test_resume_with_schema_validation_failure():
  """Workflow raises ValueError when resume response fails validation."""

  class _InterruptWithSchema(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield ctx.resume_inputs[fc_id]
        return

      fc_id = f'fc-{uuid.uuid4().hex[:8]}'
      ctx.state['_fc_id'] = fc_id
      from google.adk.events.request_input import RequestInput

      yield RequestInput(
          interrupt_id=fc_id,
          prompt='Enter an integer',
          response_schema={'type': 'integer'},
      )

  a = _InterruptWithSchema(name='NodeA')
  wf = Workflow(name='wf', edges=[(START, a)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  fc_id = None
  for e in events1:
    if e.long_running_tool_ids:
      fc_id = list(e.long_running_tool_ids)[0]

  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='adk_request_input', id=fc_id, response={'result': 'abc'}
              )
          )
      ],
      role='user',
  )

  with pytest.raises(ValueError, match='Validation failed for interrupt'):
    async for _ in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg2
    ):
      pass


@pytest.mark.asyncio
async def test_resume_with_schema_validation_failure_nested():
  """Workflow raises ValueError when resume response fails validation in nested workflow."""

  class _InterruptWithSchema(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield ctx.resume_inputs[fc_id]
        return

      fc_id = f'fc-{uuid.uuid4().hex[:8]}'
      ctx.state['_fc_id'] = fc_id
      from google.adk.events.request_input import RequestInput

      yield RequestInput(
          interrupt_id=fc_id,
          prompt='Enter an integer',
          response_schema={'type': 'integer'},
      )

  inner_wf = Workflow(
      name='inner_wf', edges=[(START, _InterruptWithSchema(name='NodeA'))]
  )
  outer_wf = Workflow(name='outer_wf', edges=[(START, inner_wf)])

  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=outer_wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  fc_id = None
  for e in events1:
    if e.long_running_tool_ids:
      fc_id = list(e.long_running_tool_ids)[0]

  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='adk_request_input', id=fc_id, response={'result': 'abc'}
              )
          )
      ],
      role='user',
  )

  with pytest.raises(ValueError, match='Validation failed for interrupt'):
    async for _ in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg2
    ):
      pass


@pytest.mark.asyncio
async def test_resume_with_schema_validation_failure_no_rerun():
  """Workflow raises ValueError when resume response fails validation even if rerun_on_resume is False."""

  class _InterruptWithSchema(BaseNode):
    rerun_on_resume: bool = False

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield ctx.resume_inputs[fc_id]
        return

      fc_id = f'fc-{uuid.uuid4().hex[:8]}'
      ctx.state['_fc_id'] = fc_id
      from google.adk.events.request_input import RequestInput

      yield RequestInput(
          interrupt_id=fc_id,
          prompt='Enter an integer',
          response_schema={'type': 'integer'},
      )

  a = _InterruptWithSchema(name='NodeA')
  wf = Workflow(name='wf', edges=[(START, a)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  fc_id = None
  for e in events1:
    if e.long_running_tool_ids:
      fc_id = list(e.long_running_tool_ids)[0]

  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='adk_request_input', id=fc_id, response={'result': 'abc'}
              )
          )
      ],
      role='user',
  )

  with pytest.raises(ValueError, match='Validation failed for interrupt'):
    async for _ in runner.run_async(
        user_id='u', session_id=session.id, new_message=msg2
    ):
      pass


# 5. test_agent_state_event_recorded
@pytest.mark.asyncio
async def test_internal_interrupt_event_not_persisted():
  """Workflow interrupt event is _adk_internal — not in session.

  Maps to: test_agent_state_event_recorded in test_workflow_agent.py.
  Old test verified checkpoint events. New test verifies the workflow's
  interrupt event is NOT persisted (child's event is sufficient).
  """

  class _InterruptNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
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

  wf = Workflow(name='wf', edges=[(START, _InterruptNode(name='ask'))])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  msg = types.Content(parts=[types.Part(text='go')], role='user')
  events: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg
  ):
    events.append(event)

  # Caller should see the child's interrupt event
  assert any(e.long_running_tool_ids for e in events)

  # Session should NOT have the workflow-level interrupt event
  updated = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )
  wf_interrupt_events = [
      e
      for e in updated.events
      if e.long_running_tool_ids and e.node_info.path == 'wf@1'
  ]
  assert wf_interrupt_events == []
  # But child's interrupt event SHOULD be in session
  child_interrupt_events = [
      e
      for e in updated.events
      if e.long_running_tool_ids
      and e.node_info.path
      and e.node_info.path.endswith('ask@1')
  ]
  assert len(child_interrupt_events) == 1


# 6. test_run_async_with_implicit_graph
@pytest.mark.asyncio
async def test_edge_tuple_syntax():
  """Edges defined via tuples work.

  Maps to: test_run_async_with_implicit_graph in test_workflow_agent.py.
  """
  a = _OutputNode(name='NodeA', value='Hello')
  b = _OutputNode(name='NodeB', value='World')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a),
          (a, b),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  outputs = _outputs(events)
  assert outputs.index('Hello') < outputs.index(
      'World'
  )  # also asserts presence


# 7. test_run_async_with_string_start
@pytest.mark.asyncio
async def test_string_start_in_edges():
  """'START' string works as edge source.

  Maps to: test_run_async_with_string_start in test_workflow_agent.py.
  """
  a = _OutputNode(name='NodeA', value='Hello')
  wf = Workflow(name='wf', edges=[('START', a)])

  events, _, _ = await _run_workflow(wf)

  assert 'Hello' in _outputs(events)


# 8. test_run_async_with_implicit_graph_with_edge_combinations
@pytest.mark.asyncio
async def test_mixed_edge_and_tuple_syntax():
  """Mix of Edge objects and tuple syntax in a 3-node chain.

  Maps to: test_run_async_with_implicit_graph_with_edge_combinations
  in test_workflow_agent.py.
  """
  from google.adk.workflow._graph import Edge as GraphEdge

  a = _OutputNode(name='NodeA', value='A')
  b = _OutputNode(name='NodeB', value='B')
  c = _OutputNode(name='NodeC', value='C')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a),
          GraphEdge(from_node=a, to_node=b),
          (b, c),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  by_node = _output_by_node(events)
  assert by_node.index(('NodeA', 'A')) < by_node.index(
      ('NodeB', 'B')
  )  # also asserts presence
  assert by_node.index(('NodeB', 'B')) < by_node.index(('NodeC', 'C'))


# 9. test_run_async_with_update_state_event
@pytest.mark.asyncio
async def test_state_update_via_event_persisted():
  """State updates via Event(state=...) are persisted to session.

  Maps to: test_run_async_with_update_state_event in test_workflow_agent.py.
  """

  class _Node(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(state={'key1': 'value1'})

  wf = Workflow(name='wf', edges=[(START, _Node(name='NodeA'))])

  events, ss, session = await _run_workflow(wf)
  updated = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )

  assert updated.state.get('key1') == 'value1'


# 11. test_run_async_with_raw_output_node
@pytest.mark.asyncio
async def test_raw_output_auto_wrapped():
  """Node yields raw value, auto-wrapped to Event(output=...).

  Maps to: test_run_async_with_raw_output_node in test_workflow_agent.py.
  """
  a = _OutputNode(name='NodeA', value='raw_data')
  wf = Workflow(name='wf', edges=[(START, a)])

  events, _, _ = await _run_workflow(wf)

  assert 'raw_data' in _outputs(events)


# 12. test_node_output_event_with_content_data
@pytest.mark.asyncio
async def test_content_return_produces_content_event():
  """FunctionNode returning Content yields content event, not output.

  Maps to: test_node_output_event_with_content_data
  in test_workflow_agent.py.
  """

  def content_fn() -> types.Content:
    return types.Content(parts=[types.Part(text='hello')])

  wf = Workflow(name='wf', edges=[(START, content_fn)])

  events, _, _ = await _run_workflow(wf)

  fn_events = [
      e for e in events if e.node_info.path and 'content_fn' in e.node_info.path
  ]
  assert len(fn_events) == 1
  assert fn_events[0].output is None
  assert fn_events[0].content == types.Content(parts=[types.Part(text='hello')])


# 13. test_input_propagation_linear
@pytest.mark.asyncio
async def test_input_propagation_linear():
  """Output of A becomes input to B.

  Maps to: test_input_propagation_linear in test_workflow_agent.py.
  """
  a = _OutputNode(name='NodeA', value='from_a')
  b = _InputCapturingNode(name='NodeB')
  wf = Workflow(name='wf', edges=[(START, a, b)])

  events, _, _ = await _run_workflow(wf)

  assert b.received_inputs == ['from_a']


# 14. test_input_propagation_fan_in_sequential
@pytest.mark.asyncio
async def test_input_propagation_fan_in():
  """Fan-in with asymmetric branches: C receives from A and B3.

  Maps to: test_input_propagation_fan_in_sequential
  in test_workflow_agent.py.
  """
  a = _OutputNode(name='NodeA', value='from_a')
  b = _OutputNode(name='NodeB', value='from_b')
  b2 = _PassthroughNode(name='NodeB2')
  b3 = _PassthroughNode(name='NodeB3')
  c = _InputCapturingNode(name='NodeC')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a),
          (START, b, b2, b3),
          (a, c),
          (b3, c),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  assert Counter(c.received_inputs) == Counter(['from_a', 'from_b'])


# 15. test_start_node_receives_user_content
@pytest.mark.asyncio
async def test_start_node_receives_user_content():
  """First node receives user message as input.

  Maps to: test_start_node_receives_user_content
  in test_workflow_agent.py.
  """
  a = _InputCapturingNode(name='NodeA')
  wf = Workflow(name='wf', edges=[(START, a)])

  events, _, _ = await _run_workflow(wf, message='hello')

  assert len(a.received_inputs) == 1
  assert a.received_inputs[0].parts[0].text == 'hello'


# 18. test_wait_for_output_suppresses_trigger


@pytest.mark.asyncio
async def test_wait_for_output_suppresses_downstream():
  """wait_for_output=True with no output prevents downstream from running.

  Maps to: test_wait_for_output_suppresses_trigger
  in test_workflow_agent.py.
  """

  class _NoOutputNode(BaseNode):
    wait_for_output: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(state={'seen': True})

  blocker = _NoOutputNode(name='blocker')
  downstream = _OutputNode(name='downstream', value='should_not_run')
  wf = Workflow(
      name='wf',
      edges=[
          (START, blocker),
          (blocker, downstream),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  assert 'should_not_run' not in _outputs(events)


# 19. test_wait_for_output_retrigger_then_complete
@pytest.mark.asyncio
async def test_wait_for_output_completes_after_all():
  """Gate with wait_for_output opens after 2 triggers, fires downstream.

  Maps to: test_wait_for_output_retrigger_then_complete
  in test_workflow_agent.py.
  """

  class _GateNode(BaseNode):
    triggers_needed: int = 2
    wait_for_output: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      count = (ctx.state.get(f'{self.name}_count') or 0) + 1
      if count >= self.triggers_needed:
        yield Event(
            output='gate_open',
            state={f'{self.name}_count': None},
        )
      else:
        yield Event(state={f'{self.name}_count': count})

  gate = _GateNode(name='Gate', triggers_needed=2)
  a = _OutputNode(name='NodeA', value='A')
  b = _OutputNode(name='NodeB', value='B')
  downstream = _OutputNode(name='Downstream', value='done')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a, gate, downstream),
          (START, b, gate),
      ],
  )

  events, _, _ = await _run_workflow(wf)
  by_node = _output_by_node(events)

  # A and B run first (parallel), then Gate opens, then Downstream
  assert len(by_node) == 4
  first_two = {by_node[0][0], by_node[1][0]}
  assert first_two == {'NodeA', 'NodeB'}
  assert by_node[2] == ('Gate', 'gate_open')
  assert by_node[3] == ('Downstream', 'done')


@pytest.mark.asyncio
async def test_wait_for_output_terminal_rerun_into_waiting_clears_output():
  """A wait_for_output terminal node rerun into WAITING ends with no output."""
  gate_runs = 0

  class _FirstOnlyGateNode(BaseNode):
    wait_for_output: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      del ctx, node_input
      nonlocal gate_runs
      gate_runs += 1
      if gate_runs == 1:
        yield Event(output='first_only')

  gate = _FirstOnlyGateNode(name='gate')
  inner = Workflow(
      name='inner',
      edges=[
          (START, _OutputNode(name='a', value='A'), gate),
          (START, _OutputNode(name='b', value='B'), gate),
      ],
  )
  capture = _InputCapturingNode(name='capture')
  outer = Workflow(name='outer', edges=[(START, inner, capture)])

  await _run_workflow(outer)

  assert gate_runs == 2
  assert capture.received_inputs == [None]


# 25. test_run_async_with_implicit_graph_chain
@pytest.mark.asyncio
async def test_chain_syntax():
  """(START, a, b, c) creates sequential chain producing all outputs.

  Maps to: test_run_async_with_implicit_graph_chain
  in test_workflow_agent.py.
  """
  a = _OutputNode(name='a', value='A')
  b = _OutputNode(name='b', value='B')
  c = _OutputNode(name='c', value='C')
  wf = Workflow(name='wf', edges=[(START, a, b, c)])

  events, _, _ = await _run_workflow(wf)
  by_node = _output_by_node(events)

  assert [name for name, _ in by_node] == ['a', 'b', 'c']
  assert [val for _, val in by_node] == ['A', 'B', 'C']


# 26. test_run_async_with_implicit_graph_fan_out
@pytest.mark.asyncio
async def test_fan_out():
  """Fan-out to multiple terminals raises ValueError.

  Maps to: test_run_async_with_implicit_graph_fan_out
  in test_workflow_agent.py.
  """
  a = _OutputNode(name='a', value='A')
  b = _InputCapturingNode(name='b')
  c = _InputCapturingNode(name='c')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a),
          (a, (b, c)),
      ],
  )

  with pytest.raises(ValueError, match='multiple terminal nodes'):
    await _run_workflow(wf)


# 27. test_run_async_with_implicit_graph_fan_in
@pytest.mark.asyncio
async def test_fan_in():
  """((a, b), c) — c triggered by both a and b.

  Maps to: test_run_async_with_implicit_graph_fan_in
  in test_workflow_agent.py.
  """
  a = _OutputNode(name='a', value='A')
  b = _OutputNode(name='b', value='B')
  c = _InputCapturingNode(name='c')
  wf = Workflow(
      name='wf',
      edges=[
          (START, (a, b)),
          ((a, b), c),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  assert Counter(c.received_inputs) == Counter(['A', 'B'])


# 28. test_run_async_with_implicit_graph_fan_out_fan_in
@pytest.mark.asyncio
async def test_fan_out_fan_in():
  """S fans out to (A, B), both feed into C.

  Maps to: test_run_async_with_implicit_graph_fan_out_fan_in
  in test_workflow_agent.py.
  """
  s = _OutputNode(name='s', value='S')
  a = _PassthroughNode(name='a')
  b = _PassthroughNode(name='b')
  c = _InputCapturingNode(name='c')
  wf = Workflow(
      name='wf',
      edges=[
          (START, s),
          (s, (a, b), c),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  # Both A and B receive S's output, C receives from both
  assert Counter(c.received_inputs) == Counter(['S', 'S'])


async def _run_workflow_with_plugins(
    wf: Workflow, plugins: list[BasePlugin]
) -> None:
  ss = InMemorySessionService()
  runner = Runner(
      app=App(name='test', root_agent=wf, plugins=plugins),
      session_service=ss,
  )
  session = await ss.create_session(app_name='test', user_id='u')
  async for _ in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(role='user', parts=[types.Part(text='start')]),
  ):
    pass


@pytest.mark.asyncio
async def test_node_hooks_scope_parallel_function_nodes_and_retries() -> None:
  """Two uses of the same function get isolated, per-attempt configuration."""
  target = ContextVar('target', default='unset')
  tokens: dict[int, Token[str]] = {}
  calls: list[tuple[str, str, int]] = []
  ready = asyncio.Event()

  class RoutingPlugin(BasePlugin):

    async def before_node_callback(
        self, *, node: BaseNode, ctx: Context
    ) -> None:
      if node.name in ('alert', 'info'):
        tokens[id(ctx)] = target.set(node.name)
        calls.append(('before', node.name, ctx.attempt_count))
        if len(tokens) == 2:
          ready.set()

    async def after_node_callback(
        self, *, node: BaseNode, ctx: Context
    ) -> None:
      if node.name in ('alert', 'info'):
        target.reset(tokens.pop(id(ctx)))
        calls.append(('after', node.name, ctx.attempt_count))

  async def notify(ctx: Context) -> str:
    await ready.wait()
    name = target.get()
    calls.append(('body', name, ctx.attempt_count))
    if name == 'alert' and ctx.attempt_count == 1:
      raise ValueError('retry')
    return name

  retry = RetryConfig(max_attempts=2, initial_delay=0, jitter=0)
  alert = node(name='alert', timeout=5, retry_config=retry)(notify)
  info = node(name='info', timeout=5)(notify)
  end = _InputCapturingNode(name='end')
  wf = Workflow(
      name='wf',
      edges=[(START, alert), (START, info), (alert, end), (info, end)],
  )
  await _run_workflow_with_plugins(wf, [RoutingPlugin(name='route')])

  assert Counter(end.received_inputs) == Counter(['alert', 'info'])
  for name, attempts in [('alert', 2), ('info', 1)]:
    assert [call for call in calls if call[1] == name] == [
        (phase, name, attempt)
        for attempt in range(1, attempts + 1)
        for phase in ('before', 'body', 'after')
    ]
  assert not tokens
  assert target.get() == 'unset'


@pytest.mark.parametrize('timeout', [None, 5])
async def test_node_hooks_restore_shared_context_on_retry(
    timeout: float | None,
) -> None:
  """Two plugins overriding the same value unwind before the next attempt."""
  route = ContextVar('route', default='unset')
  seen = []

  class RoutingPlugin(BasePlugin):

    async def before_node_callback(
        self, *, node: BaseNode, ctx: Context
    ) -> None:
      if node.name == 'send':
        seen.append((self.name, route.get()))
        self.token = route.set(self.name)

    async def after_node_callback(
        self, *, node: BaseNode, ctx: Context
    ) -> None:
      if node.name == 'send':
        route.reset(self.token)
        seen.append(('restored', route.get()))

  @node(
      timeout=timeout,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0, jitter=0),
  )
  async def send(ctx: Context) -> str:
    seen.append(('body', route.get()))
    if ctx.attempt_count == 1:
      raise ValueError('retry')
    return route.get()

  wf = Workflow(name='wf', edges=[(START, send)])
  await _run_workflow_with_plugins(
      wf, [RoutingPlugin(name='base'), RoutingPlugin(name='override')]
  )

  expected_attempt = [
      ('base', 'unset'),
      ('override', 'base'),
      ('body', 'override'),
      ('restored', 'base'),
      ('restored', 'unset'),
  ]
  assert seen == expected_attempt * 2


async def test_node_hooks_unwind_independent_cancel_scopes() -> None:
  """Each plugin must exit its scope while it is still the innermost one."""
  exited = []

  class ScopePlugin(BasePlugin):

    async def before_node_callback(
        self, *, node: BaseNode, ctx: Context
    ) -> None:
      if node.name == 'work':
        self.scope = anyio.CancelScope()
        self.scope.__enter__()

    async def after_node_callback(
        self, *, node: BaseNode, ctx: Context
    ) -> None:
      if node.name == 'work':
        self.scope.__exit__(None, None, None)
        exited.append(self.name)

  @node
  async def work(ctx: Context) -> str:
    return 'done'

  wf = Workflow(name='wf', edges=[(START, work)])
  await _run_workflow_with_plugins(
      wf, [ScopePlugin(name='outer'), ScopePlugin(name='inner')]
  )

  assert exited == ['inner', 'outer']


@pytest.mark.asyncio
async def test_after_node_runs_on_timeout_without_masking_it() -> None:
  phases: list[str] = []

  class CleanupPlugin(BasePlugin):

    async def after_node_callback(
        self, *, node: BaseNode, ctx: Context
    ) -> None:
      if node.name == 'slow':
        phases.append('cleanup')
        raise RuntimeError('cleanup failed')

  @node(timeout=0.1)
  async def slow(ctx: Context) -> None:
    phases.append('body')
    await asyncio.Event().wait()

  wf = Workflow(name='wf', edges=[(START, slow)])
  with pytest.raises(NodeTimeoutError):
    await _run_workflow_with_plugins(wf, [CleanupPlugin(name='cleanup')])
  assert phases == ['body', 'cleanup']


# 29. test_run_async_parallel_nodes_interleaved_events
@pytest.mark.asyncio
async def test_parallel_events_interleaved():
  """Parallel terminal nodes both producing output raises ValueError.

  Maps to: test_run_async_parallel_nodes_interleaved_events
  in test_workflow_agent.py.
  """
  a = _OutputNode(name='a', value='A')
  b = _OutputNode(name='b', value='B')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a),
          (START, b),
      ],
  )

  with pytest.raises(ValueError, match='multiple terminal nodes'):
    await _run_workflow(wf)


# 30. test_buffers_events_from_parallel_nodes
@pytest.mark.asyncio
async def test_parallel_events_all_delivered():
  """All events from parallel nodes fan-in to capture node.

  Maps to: test_buffers_events_from_parallel_nodes
  in test_workflow_agent.py.
  """
  a = _OutputNode(name='a', value='A')
  b = _OutputNode(name='b', value='B')
  capture = _InputCapturingNode(name='capture')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a),
          (START, b),
          (a, capture),
          (b, capture),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  assert Counter(capture.received_inputs) == Counter(['A', 'B'])


# 31. test_run_id_uniqueness
@pytest.mark.asyncio
async def test_run_id_unique_per_node():
  """Each node run gets a unique run_id.

  Maps to: test_run_id_uniqueness in test_workflow_agent.py.
  """
  a = _OutputNode(name='a', value='A')
  b = _OutputNode(name='b', value='B')
  wf = Workflow(name='wf', edges=[(START, a, b)])

  events, _, _ = await _run_workflow(wf)
  paths = [e.node_info.path for e in events if e.node_info.path]

  assert len(paths) >= 2
  # paths are unique per node run (because they contain @run_id)
  assert len(set(paths)) >= 2


# 32. test_run_id_uniqueness_nested
@pytest.mark.asyncio
async def test_run_id_unique_nested():
  """Nested workflow nodes also get unique IDs.

  Maps to: test_run_id_uniqueness_nested
  in test_workflow_agent.py.
  """
  inner_a = _OutputNode(name='inner_a', value='IA')
  inner = Workflow(name='inner', edges=[(START, inner_a)])
  outer_a = _OutputNode(name='outer_a', value='OA')
  wf = Workflow(name='wf', edges=[(START, outer_a, inner)])

  events, _, _ = await _run_workflow(wf)
  paths = [e.node_info.path for e in events if e.node_info.path]

  # paths are unique per node run (because they contain @run_id)
  assert len(set(paths)) >= 2


@pytest.mark.asyncio
async def test_run_id_sequential_in_loop():
  """Looping node gets sequential run_ids: 1, 2, 3."""
  tracker = {'count': 0}

  class _LoopNode(BaseNode):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      tracker['count'] += 1
      yield Event(
          output=f'iter-{tracker["count"]}',
          route='again' if tracker['count'] < 3 else 'done',
      )

  from google.adk.workflow._graph import Edge as GraphEdge

  loop = _LoopNode(name='loop')
  wf = Workflow(
      name='wf',
      edges=[
          (START, loop),
          GraphEdge(from_node=loop, to_node=loop, route='again'),
      ],
  )

  events, _, _ = await _run_workflow(wf)

  loop_run_ids = [
      e.node_info.path.split('@')[-1]
      for e in events
      if e.node_info.path and 'loop@' in e.node_info.path
  ]
  assert loop_run_ids == ['1', '2', '3']


# 33. test_resume_with_manual_state_verifies_input_persistence
@pytest.mark.asyncio
async def test_resume_downstream_receives_output():
  """After resume, downstream node receives the resumed node's output.

  Maps to: test_resume_with_manual_state_verifies_input_persistence
  in test_workflow_agent.py. Old test verified input from checkpoint.
  New test verifies output flows to downstream after HITL resume.
  """

  class _InterruptNode(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:

      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield f'response:{ctx.resume_inputs[fc_id]["value"]}'
        return
      fc_id = f'fc-{uuid.uuid4().hex[:8]}'
      ctx.state['_fc_id'] = fc_id
      yield Event(
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='get', args={}, id=fc_id
                      )
                  )
              ]
          ),
          long_running_tool_ids={fc_id},
      )

  a = _OutputNode(name='NodeA', value='from_a')
  b = _InterruptNode(name='NodeB')
  c = _InputCapturingNode(name='NodeC')
  wf = Workflow(name='wf', edges=[(START, a, b, c)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: A completes, B interrupts
  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  # A completed, B interrupted
  assert 'from_a' in [e.output for e in events1 if e.output is not None]
  fc_id = None
  for e in events1:
    if e.long_running_tool_ids:
      fc_id = list(e.long_running_tool_ids)[0]
  assert fc_id

  # Run 2: resume B with value, C receives B's output
  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='get', id=fc_id, response={'value': 42}
              )
          )
      ],
      role='user',
  )
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  # NodeC should have captured NodeB's resume output
  assert c.received_inputs == ['response:42']


# 34. test_run_async_with_multiple_node_outputs_fails
@pytest.mark.asyncio
async def test_multiple_outputs_rejected():
  """Node yielding two outputs raises error.

  Maps to: test_run_async_with_multiple_node_outputs_fails
  in test_workflow_agent.py.
  """

  class _Node(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(output='first')
      yield Event(output='second')

  wf = Workflow(name='wf', edges=[(START, _Node(name='a'))])

  with pytest.raises(ValueError, match='at most one output'):
    await _run_workflow(wf)


# 38. test_run_async_streaming_behavior
@pytest.mark.asyncio
async def test_streaming_partial_events():
  """Partial events are streamed before final output.

  Maps to: test_run_async_streaming_behavior
  in test_workflow_agent.py.
  """

  class _Node(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(
          content=types.Content(parts=[types.Part(text='partial1')]),
          partial=True,
      )
      yield Event(
          content=types.Content(parts=[types.Part(text='partial2')]),
          partial=True,
      )
      yield Event(output='final')

  wf = Workflow(name='wf', edges=[(START, _Node(name='a'))])

  events, _, _ = await _run_workflow(wf)
  partials = [e for e in events if e.partial]

  assert len(partials) == 2
  assert 'final' in _outputs(events)


# 39. test_workflow_agent_unsupported_base_agent_fields
# SKIP — BaseAgent-specific, not applicable to Workflow(BaseNode).


# 40. test_node_path_generation
@pytest.mark.asyncio
async def test_node_path_correct():
  """Events have correct node_info.path.

  Maps to: test_node_path_generation in test_workflow_agent.py.
  """
  a = _OutputNode(name='NodeA', value='A')
  b = _OutputNode(name='NodeB', value='B')
  wf = Workflow(name='wf', edges=[(START, a, b)])

  events, _, _ = await _run_workflow(wf)
  paths = [e.node_info.path for e in events if e.node_info.path]

  assert any(p.endswith('NodeA@1') for p in paths)
  assert any(p.endswith('NodeB@1') for p in paths)
  assert all('None' not in p for p in paths)


# --- Additional: function node auto-wrap ---


@pytest.mark.asyncio
async def test_function_node_auto_wrap():
  """Callable in edge is auto-wrapped to FunctionNode."""

  def greet(node_input):
    return 'hi'

  wf = Workflow(name='wf', edges=[(START, greet)])

  events, _, _ = await _run_workflow(wf)

  assert 'hi' in _outputs(events)


# --- Additional: empty workflow ---


@pytest.mark.asyncio
async def test_empty_workflow():
  """Workflow with no edges produces no output."""
  wf = Workflow(name='wf', edges=[])

  events, _, _ = await _run_workflow(wf)

  assert _outputs(events) == []


# ---------------------------------------------------------------------------
# use_as_output=True (dynamic output delegation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_use_as_output_function_to_function():
  """Node A delegates output to dynamic child B via use_as_output=True.

  B's output event appears; A's duplicate is suppressed.
  """
  from google.adk.workflow._function_node import FunctionNode

  def func_b() -> str:
    return 'from_b'

  async def func_a(ctx: Context) -> str:
    return await ctx.run_node(func_b, use_as_output=True)

  node_a = FunctionNode(func=func_a, rerun_on_resume=True)

  wf = Workflow(name='wf', edges=[(START, node_a)])
  events, _, _ = await _run_workflow(wf)

  by_node = _output_by_node(events)
  # func_b emits output; func_a's duplicate is suppressed.
  assert ('func_b', 'from_b') in by_node
  assert not any(name == 'func_a' for name, _ in by_node)

  # output_for includes child, parent, and workflow paths.
  # func_a is terminal, so its output also represents the workflow's.
  output_event = [
      e for e in events if e.node_info.name.split('@')[0] == 'func_b'
  ][0]
  assert output_event.node_info.output_for == [
      'wf@1/func_a@1/func_b@1',
      'wf@1/func_a@1',
      'wf@1',
  ]


@pytest.mark.asyncio
async def test_use_as_output_function_to_workflow():
  """Node A delegates output to a nested Workflow via use_as_output=True.

  The inner Workflow's terminal node output is used as A's output.
  """
  from google.adk.workflow._function_node import FunctionNode

  def step_1() -> str:
    return 'step_1_done'

  def step_2(node_input: str) -> str:
    return f'final:{node_input}'

  inner_wf = Workflow(
      name='inner_wf',
      edges=[(START, step_1, step_2)],
  )

  async def func_a(ctx: Context):
    return await ctx.run_node(inner_wf, use_as_output=True)

  node_a = FunctionNode(func=func_a, rerun_on_resume=True)

  wf = Workflow(name='wf', edges=[(START, node_a)])
  events, _, _ = await _run_workflow(wf)

  by_node = _output_by_node(events)
  # step_2 is the terminal; func_a's duplicate is suppressed.
  assert ('step_2', 'final:step_1_done') in by_node
  assert not any(name == 'func_a' for name, _ in by_node)


@pytest.mark.asyncio
async def test_use_as_output_custom_node():
  """Custom BaseNode delegates output via use_as_output."""
  from google.adk.workflow._function_node import FunctionNode

  def func_b() -> str:
    return 'delegated_output'

  class _Delegator(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await ctx.run_node(func_b, use_as_output=True)
      return
      yield

  wf = Workflow(name='wf', edges=[(START, _Delegator(name='delegator'))])
  events, _, _ = await _run_workflow(wf)

  by_node = _output_by_node(events)
  assert ('func_b', 'delegated_output') in by_node
  assert not any(name == 'delegator' for name, _ in by_node)


@pytest.mark.asyncio
@pytest.mark.parametrize('delegate_output', [False, True])
@pytest.mark.parametrize('message_kind', ['text', 'image'])
async def test_delegated_output_preserves_message_content(
    delegate_output: bool, message_kind: str
):
  """Delegating output suppresses duplicates without losing message content."""
  if message_kind == 'text':
    part = types.Part(text='Please review the result.')
  else:
    part = types.Part.from_bytes(data=b'image-data', mime_type='image/png')
  content = types.Content(role='model', parts=[part])

  class _Delegator(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      result = await ctx.run_node(
          _OutputNode(name='child', value='answer'),
          use_as_output=delegate_output,
      )
      yield Event(output=result, content=content)

  wf = Workflow(name='wf', edges=[(START, _Delegator(name='delegator'))])
  events, ss, session = await _run_workflow(wf)
  messages = [e for e in events if e.content == content]
  assert len(messages) == 1
  assert messages[0].output == (None if delegate_output else 'answer')
  assert _outputs(events).count('answer') == (1 if delegate_output else 2)
  persisted = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )
  assert persisted is not None
  assert sum(e.content == content for e in persisted.events) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('delegate_output', [False, True])
@pytest.mark.parametrize(
    'error_fields',
    [
        {'error_code': 'UPSTREAM_ERROR'},
        {'error_message': 'The upstream operation failed.'},
        {
            'error_code': 'UPSTREAM_ERROR',
            'error_message': 'The upstream operation failed.',
        },
    ],
)
async def test_delegated_output_preserves_error_details(
    delegate_output: bool, error_fields: dict[str, str]
):
  """Delegated output keeps errors, and keeps output beside an error code."""

  class _Delegator(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      result = await ctx.run_node(
          _OutputNode(name='child', value='answer'),
          use_as_output=delegate_output,
      )
      yield Event(output=result, **error_fields)

  wf = Workflow(name='wf', edges=[(START, _Delegator(name='delegator'))])
  events, ss, session = await _run_workflow(wf)
  errors = [e for e in events if e.error_code or e.error_message]
  assert len(errors) == 1
  for field, value in error_fields.items():
    assert getattr(errors[0], field) == value
  assert errors[0].output == (
      None if delegate_output and 'error_code' not in error_fields else 'answer'
  )
  assert _outputs(events).count('answer') == (
      1 if delegate_output and 'error_code' not in error_fields else 2
  )
  persisted = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )
  assert persisted is not None
  assert (
      sum(bool(e.error_code or e.error_message) for e in persisted.events) == 1
  )


@pytest.mark.asyncio
async def test_delegated_output_with_error_is_not_rerun_on_resume():
  """A delegator that completed with an error event is not rerun on resume."""
  delegator_runs = []

  class _Delegator(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      delegator_runs.append(node_input)
      result = await ctx.run_node(
          _OutputNode(name='child', value='answer'), use_as_output=True
      )
      yield Event(output=result, error_code='UPSTREAM_ERROR')

  class _Approval(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if ctx.resume_inputs and 'approval' in ctx.resume_inputs:
        yield Event(output=node_input)
        return
      yield _make_function_call_interrupt('approval')

  wf = Workflow(
      name='wf',
      edges=[(START, _Delegator(name='delegator'), _Approval(name='approval'))],
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  async for _ in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(role='user', parts=[types.Part(text='go')]),
  ):
    pass
  resumed_events = [
      event
      async for event in runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='approve', id='approval', response={'ok': True}
                      )
                  )
              ],
          ),
      )
  ]
  assert len(delegator_runs) == 1
  assert 'answer' in _outputs(resumed_events)


@pytest.mark.asyncio
async def test_delegated_output_preserves_confirmation_and_resume():
  """A parent can request confirmation after publishing its child's output.

  Setup: a parent delegates output, then yields a combined output/interrupt
  event.
  Act: run once, then respond to its approval request.
  Assert: the request is persisted and visible, and downstream runs only on
  resume.
  """
  downstream_inputs = []

  class _ApprovalNode(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if ctx.resume_inputs and 'approval' in ctx.resume_inputs:
        yield Event(
            output='approved answer',
            content=types.Content(parts=[types.Part(text='Approved.')]),
        )
        return
      result = await ctx.run_node(
          _OutputNode(name='child', value='answer'), use_as_output=True
      )
      event = _make_function_call_interrupt('approval')
      event.output = result
      yield event

  def downstream(node_input):
    downstream_inputs.append(node_input)
    return 'finished'

  wf = Workflow(
      name='wf',
      edges=[(START, _ApprovalNode(name='approval_node'), downstream)],
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  first_events = [
      event
      async for event in runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(role='user', parts=[types.Part(text='go')]),
      )
  ]
  requests = [
      e for e in first_events if e.long_running_tool_ids == {'approval'}
  ]
  assert len(requests) == 1
  assert requests[0].get_function_calls()[0].id == 'approval'
  assert requests[0].output is None
  assert _outputs(first_events).count('answer') == 1
  assert downstream_inputs == []
  persisted = await ss.get_session(
      app_name='test', user_id='u', session_id=session.id
  )
  assert persisted is not None
  assert any(e.long_running_tool_ids == {'approval'} for e in persisted.events)

  resumed_events = [
      event
      async for event in runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='approve', id='approval', response={'ok': True}
                      )
                  )
              ],
          ),
      )
  ]
  assert downstream_inputs == ['approved answer']
  assert 'finished' in _outputs(resumed_events)


@pytest.mark.asyncio
async def test_use_as_output_nested_delegation():
  """Chained delegation: A → B → C, all use_as_output=True.

  Only C's output event should appear; A and B are suppressed.
  """
  from google.adk.workflow._function_node import FunctionNode

  def func_c() -> str:
    return 'from_c'

  node_c = FunctionNode(func=func_c)

  async def func_b(ctx: Context) -> str:
    return await ctx.run_node(node_c, use_as_output=True)

  node_b = FunctionNode(func=func_b, rerun_on_resume=True)

  async def func_a(ctx: Context) -> str:
    return await ctx.run_node(node_b, use_as_output=True)

  node_a = FunctionNode(func=func_a, rerun_on_resume=True)

  wf = Workflow(name='wf', edges=[(START, node_a)])
  events, _, _ = await _run_workflow(wf)

  by_node = _output_by_node(events)
  assert ('func_c', 'from_c') in by_node
  assert not any(name in ('func_a', 'func_b') for name, _ in by_node)

  # output_for includes full ancestor chain plus workflow path.
  # func_a is terminal, so the chain extends to the workflow.
  output_event = [
      e for e in events if e.node_info.name.split('@')[0] == 'func_c'
  ][0]
  assert output_event.node_info.output_for == [
      'wf@1/func_a@1/func_b@1/func_c@1',
      'wf@1/func_a@1/func_b@1',
      'wf@1/func_a@1',
      'wf@1',
  ]


@pytest.mark.asyncio
async def test_use_as_output_with_downstream():
  """Delegated output flows to downstream node via graph edge.

  A delegates to B via use_as_output. downstream is after A and
  receives B's output as node_input.
  """
  from google.adk.workflow._function_node import FunctionNode

  def func_b() -> str:
    return 'from_b'

  async def func_a(ctx: Context) -> str:
    return await ctx.run_node(func_b, use_as_output=True)

  node_a = FunctionNode(func=func_a, rerun_on_resume=True)

  downstream = _InputCapturingNode(name='downstream')

  wf = Workflow(name='wf', edges=[(START, node_a, downstream)])
  events, _, _ = await _run_workflow(wf)

  assert downstream.received_inputs == ['from_b']


@pytest.mark.asyncio
async def test_use_as_output_duplicate_raises():
  """Calling use_as_output=True twice in the same node raises ValueError."""
  from google.adk.workflow._function_node import FunctionNode

  def func_b() -> str:
    return 'from_b'

  def func_c() -> str:
    return 'from_c'

  async def func_a(ctx: Context):
    await ctx.run_node(func_b, use_as_output=True)
    await ctx.run_node(func_c, use_as_output=True)

  node_a = FunctionNode(func=func_a, rerun_on_resume=True)

  wf = Workflow(name='wf', edges=[(START, node_a)])

  with pytest.raises(ValueError, match='use_as_output'):
    await _run_workflow(wf)


@pytest.mark.asyncio
async def test_without_use_as_output_parent_emits_duplicate():
  """Without use_as_output, parent re-emits child's output (duplicate)."""
  from google.adk.workflow._function_node import FunctionNode

  def func_b() -> str:
    return 'from_b'

  node_b = FunctionNode(func=func_b)

  async def func_a(ctx: Context) -> str:
    return await ctx.run_node(node_b)

  node_a = FunctionNode(func=func_a, rerun_on_resume=True)

  wf = Workflow(name='wf', edges=[(START, node_a)])
  events, _, _ = await _run_workflow(wf)

  by_node = _output_by_node(events)
  # Both func_b AND func_a emit output (duplicate).
  assert ('func_b', 'from_b') in by_node
  assert ('func_a', 'from_b') in by_node

  # func_b's output_for is just its own path (no delegation).
  b_event = [e for e in events if e.node_info.name.split('@')[0] == 'func_b'][0]
  assert b_event.node_info.output_for == ['wf@1/func_a@1/func_b@1']
  # func_a is terminal, so its output_for includes the workflow path.
  a_event = [
      e
      for e in events
      if e.node_info.name and e.node_info.name.split('@')[0] == 'func_a'
  ][0]
  assert a_event.node_info.output_for == ['wf@1/func_a@1', 'wf@1']


@pytest.mark.asyncio
async def test_terminal_node_output_dedup():
  """Terminal node output is not duplicated by the workflow.

  The terminal node's output event includes the workflow path in
  output_for, and the workflow does not emit a separate output event.
  """

  def step_a(node_input: str) -> str:
    return node_input.upper()

  def step_b(node_input: str) -> str:
    return f'final: {node_input}'

  wf = Workflow(name='wf', edges=[(START, step_a, step_b)])
  events, _, _ = await _run_workflow(wf, 'hello')

  output_events = [e for e in events if e.output is not None]

  # step_a is not terminal — its output_for is just its own path.
  a_events = [
      e
      for e in output_events
      if e.node_info.name and e.node_info.name.split('@')[0] == 'step_a'
  ]
  assert len(a_events) == 1
  assert a_events[0].node_info.output_for == ['wf@1/step_a@1']

  # step_b is terminal — its output_for includes the workflow path.
  b_events = [
      e
      for e in output_events
      if e.node_info.name and e.node_info.name.split('@')[0] == 'step_b'
  ]
  assert len(b_events) == 1
  assert b_events[0].node_info.output_for == ['wf@1/step_b@1', 'wf@1']
  assert b_events[0].output == 'final: HELLO'

  # No duplicate output event from the workflow itself.
  wf_events = [e for e in output_events if e.node_info.path == 'wf@1']
  assert len(wf_events) == 0


@pytest.mark.asyncio
async def test_terminal_node_output_dedup_nested():
  """Terminal output dedup works for nested workflows.

  Inner workflow's terminal node output propagates to the outer
  workflow without duplication.
  """

  def inner_node(node_input: str) -> str:
    return node_input.upper()

  inner_wf = Workflow(name='inner', edges=[(START, inner_node)])

  def outer_node(node_input: str) -> str:
    return f'wrapped: {node_input}'

  outer_wf = Workflow(name='outer', edges=[(START, inner_wf, outer_node)])
  events, _, _ = await _run_workflow(outer_wf, 'test')

  output_events = [e for e in events if e.output is not None]

  # inner_node is terminal in inner_wf — includes inner_wf path.
  inner_events = [
      e
      for e in output_events
      if e.node_info.name and e.node_info.name.split('@')[0] == 'inner_node'
  ]
  assert len(inner_events) == 1
  assert inner_events[0].node_info.output_for == [
      'outer@1/inner@1/inner_node@1',
      'outer@1/inner@1',
  ]

  # outer_node is terminal in outer_wf — includes outer_wf path.
  outer_events = [
      e
      for e in output_events
      if e.node_info.name and e.node_info.name.split('@')[0] == 'outer_node'
  ]
  assert len(outer_events) == 1
  assert outer_events[0].node_info.output_for == [
      'outer@1/outer_node@1',
      'outer@1',
  ]
  assert outer_events[0].output == 'wrapped: TEST'

  # No duplicate output events from the workflows themselves.
  wf_output_events = [
      e
      for e in output_events
      if e.node_info.path in ('outer@1', 'outer@1/inner@1')
  ]
  assert len(wf_output_events) == 0


@pytest.mark.asyncio
async def test_nested_workflow_given_a_graph_passes_its_output_on():
  """A nested Workflow built with graph= hands its terminal output on."""

  def inner_node(node_input: str) -> str:
    return node_input.upper()

  inner_wf = Workflow(
      name='inner', graph=Graph.from_edge_items([(START, inner_node)])
  )

  def outer_node(node_input: str) -> str:
    return f'wrapped: {node_input}'

  outer_wf = Workflow(name='outer', edges=[(START, inner_wf, outer_node)])
  events, _, _ = await _run_workflow(outer_wf, 'test')

  by_node = _output_by_node(events)
  assert by_node == [('inner_node', 'TEST'), ('outer_node', 'wrapped: TEST')]
  inner_event = next(e for e in events if e.output == 'TEST')
  assert inner_event.node_info.output_for == [
      'outer@1/inner@1/inner_node@1',
      'outer@1/inner@1',
  ]


@pytest.mark.asyncio
async def test_nested_workflow_copied_with_a_graph_passes_its_output_on():
  """A nested Workflow given a graph by model_copy hands its output on."""

  def inner_node(node_input: str) -> str:
    return node_input.upper()

  inner_wf = Workflow(name='inner').model_copy(
      update={'graph': Graph.from_edge_items([(START, inner_node)])}
  )

  def outer_node(node_input: str) -> str:
    return f'wrapped: {node_input}'

  outer_wf = Workflow(name='outer', edges=[(START, inner_wf, outer_node)])
  events, _, _ = await _run_workflow(outer_wf, 'test')

  by_node = _output_by_node(events)
  assert by_node == [('inner_node', 'TEST'), ('outer_node', 'wrapped: TEST')]


def test_workflow_validates_a_graph_passed_directly():
  """A graph passed with graph= is validated like one built from edges."""
  a = _OutputNode(name='a', value='A')
  b = _OutputNode(name='b', value='B')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=a),
          Edge(from_node=b, to_node=a),
      ]
  )

  with pytest.raises(ValueError, match='unreachable from START'):
    Workflow(name='wf', graph=graph)


def test_workflow_copied_with_a_graph_rejects_an_unreachable_node():
  """A graph passed by model_copy is validated like one built from edges."""
  a = _OutputNode(name='a', value='A')
  b = _OutputNode(name='b', value='B')
  graph = Graph(
      edges=[
          Edge(from_node=START, to_node=a),
          Edge(from_node=b, to_node=a),
      ]
  )

  with pytest.raises(ValueError, match='unreachable from START'):
    Workflow(name='wf').model_copy(update={'graph': graph})


def test_workflow_copied_with_a_graph_validates_state_schema():
  """A graph passed by model_copy is checked against state_schema."""

  class _Schema(BaseModel):
    counter: int

  def node_with_unknown_param(unknown_param: str) -> str:
    return unknown_param

  wf = Workflow(name='wf', state_schema=_Schema)

  with pytest.raises(StateSchemaError, match='unknown_param'):
    wf.model_copy(
        update={
            'graph': Graph.from_edge_items([(START, node_with_unknown_param)])
        }
    )


# --- wait_for_output + HITL resume ---


@pytest.mark.asyncio
async def test_wait_for_output_node_preserves_state_across_resume():
  """Wait-for-output node preserves received triggers across workflow resume.

  Setup:
    START -> NodeA (completes) -> Gate (wait_for_output, needs 2 triggers).
    START -> NodeB (interrupts) -> Gate.
  Act:
    - Turn 1: Start workflow. NodeA completes, NodeB interrupts. Gate waits (1/2).
    - Turn 2: Resume with NodeB response. NodeB completes, triggers Gate (2/2).
  Assert:
    - Gate opens in Turn 2 and produces output.
  """

  class _InterruptOnce(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield 'B_done'
        return
      fc_id = f'fc-{uuid.uuid4().hex[:8]}'
      ctx.state['_fc_id'] = fc_id
      yield _make_function_call_interrupt(fc_id)

  a = _OutputNode(name='NodeA', value='A')
  b = _InterruptOnce(name='NodeB')
  gate = JoinNode(name='Gate')
  downstream = _OutputNode(name='Downstream', value='done')
  wf = Workflow(
      name='wf',
      edges=[
          (START, a, gate, downstream),
          (START, b, gate),
      ],
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: A completes, B interrupts, Gate triggered once (no output)
  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  outputs1 = [e.output for e in events1 if e.output is not None]
  assert 'A' in outputs1
  assert any(e.long_running_tool_ids for e in events1)
  # Gate should NOT have opened (only 1 of 2 triggers received)
  assert not any(isinstance(o, dict) and 'NodeA' in o for o in outputs1)

  fc_id = None
  for e in events1:
    if e.long_running_tool_ids:
      fc_id = list(e.long_running_tool_ids)[0]

  # Run 2: resume B → Gate gets 2nd trigger → opens → Downstream runs
  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='approve', id=fc_id, response={'ok': True}
              )
          )
      ],
      role='user',
  )
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  outputs = [e.output for e in events2 if e.output is not None]
  assert 'B_done' in outputs
  # Gate opened with both inputs collected
  gate_output = [o for o in outputs if isinstance(o, dict)]
  assert len(gate_output) == 1
  assert 'NodeA' in gate_output[0]
  assert 'NodeB' in gate_output[0]
  assert 'done' in outputs


@pytest.mark.asyncio
async def test_wait_for_output_node_in_loop_generates_unique_paths():
  """Wait-for-output node in loop generates unique paths across iterations.

  Setup:
    Workflow with a loop: START -> Process -> [NodeA, NodeB] -> Join -> Handle.
    Handle loops back to Process on first iteration, exits on second.
    NodeB interrupts on first run of each iteration.
  Act:
    - Turn 1: Start workflow. NodeA completes, NodeB interrupts. Join waits.
    - Turn 2: Resume with NodeB response. Handle loops back. Process runs again.
              NodeA completes, NodeB interrupts again.
    - Turn 3: Resume with NodeB response again. Join opens.
  Assert:
    - JoinNode runs with path ending in `Join@2` in the second iteration.
  """

  class _InterruptOnce(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield 'B_done'
        return
      fc_id = 'fc-interrupt'
      ctx.state['_fc_id'] = fc_id
      yield _make_function_call_interrupt(fc_id)

  class _HandleNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      # Loop back if this is the first iteration
      count = ctx.state.get('loop_count', 0) + 1
      ctx.state['loop_count'] = count
      if count == 1:
        yield Event(route='loop')
      else:
        yield Event(route='exit', output='finished')

  process = _PassthroughNode(name='Process')
  a = _OutputNode(name='NodeA', value='A')
  b = _InterruptOnce(name='NodeB')
  join = JoinNode(name='Join')
  handle = _HandleNode(name='Handle')
  exit_node = _PassthroughNode(name='Exit')

  wf = Workflow(
      name='loop_wf',
      edges=[
          (START, process),
          (process, a),
          (process, b),
          (a, join),
          (b, join),
          (join, handle),
          (handle, {'loop': process, 'exit': exit_node}),
      ],
  )

  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Turn 1: process runs, A completes, B interrupts, Join waits
  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  # Verify paths in Turn 1
  join_events1 = [
      e for e in events1 if e.node_info and 'Join' in e.node_info.path
  ]
  # JoinNode does not yield events until all inputs are collected.

  # Turn 2: Provide response for NodeB (InterruptNode)
  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='approve', id='fc-interrupt', response={'ok': True}
              )
          )
      ],
      role='user',
  )

  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  # Workflow loops back. NodeB interrupts again in the second iteration.

  # Turn 3: Provide response for NodeB again!
  events3: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events3.append(event)

  # JoinNode opens in the second iteration and produces output.

  join_events3 = [
      e for e in events3 if e.node_info and 'Join@2' in e.node_info.path
  ]
  assert len(join_events3) > 0, 'JoinNode should run again in loop with @2'


# --- run_id reuse on resume ---


@pytest.mark.asyncio
async def test_run_id_reused_on_resume():
  """Resumed node reuses run_id from original interrupted run."""

  class _InterruptOnce(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      fc_id = ctx.state.get('_fc_id')
      if fc_id and ctx.resume_inputs and fc_id in ctx.resume_inputs:
        ctx.state['_fc_id'] = None
        yield 'resumed'
        return
      fc_id = str(uuid.uuid4())
      ctx.state['_fc_id'] = fc_id
      yield _make_function_call_interrupt(fc_id)

  wf = Workflow(
      name='wf',
      edges=[(START, _InterruptOnce(name='ask'))],
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: interrupts
  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  fc_id = None
  original_run_id = None
  for e in events1:
    if e.long_running_tool_ids:
      fc_id = list(e.long_running_tool_ids)[0]
      original_run_id = e.node_info.run_id

  assert fc_id is not None
  assert original_run_id is not None

  # Run 2: resume
  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='approve', id=fc_id, response={'ok': True}
              )
          )
      ],
      role='user',
  )
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  # Resumed node should have the same run_id
  resumed_events = [
      e
      for e in events2
      if e.node_info.path
      and e.node_info.path.endswith('ask@1')
      and e.output is not None
  ]
  assert len(resumed_events) == 1
  assert resumed_events[0].node_info.run_id == original_run_id


@pytest.mark.asyncio
async def test_route_without_output_triggers_downstream_on_resume():
  """Node with route but no output triggers downstream on resume.

  Setup:
    START -> NodeA (yields route='next') -> NodeB (interrupts).
  Act:
    - Turn 1: Run workflow. NodeA completes with route, NodeB interrupts.
    - Turn 2: Resume workflow by resolving NodeB's interrupt.
  Assert:
    - Turn 1: NodeB was triggered (indicated by interrupt).
    - Turn 2: NodeB runs and produces output (proving it was triggered).
  """

  class _TestRouteNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(route='next')

  class _InterruptOnce(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if ctx.resume_inputs and 'fc-123' in ctx.resume_inputs:
        yield Event(output='done')
        return
      yield Event(
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='approve', args={}, id='fc-123'
                      )
                  )
              ]
          ),
          long_running_tool_ids={'fc-123'},
      )

  route_node = _TestRouteNode(name='route_node')
  target_node = _InterruptOnce(name='target_node')
  wf = Workflow(
      name='wf',
      edges=[
          (START, route_node),
          (route_node, {'next': target_node}),
      ],
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  assert any(e.long_running_tool_ids for e in events1)

  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='approve', id='fc-123', response={'ok': True}
              )
          )
      ],
      role='user',
  )
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  outputs = [e.output for e in events2 if e.output is not None]
  assert 'done' in outputs


@pytest.mark.asyncio
async def test_rerun_on_resume_false_preserves_route_on_resume():
  """A rerun_on_resume=False node that sets ctx.route preserves it on resume.

  Setup:
    START -> RouteAndInterruptNode (sets ctx.route='go', interrupts)
          -> {'go': TargetNode}
  Act:
    - Turn 1: RouteAndInterruptNode sets route and interrupts.
    - Turn 2: Resume by resolving the interrupt.
  Assert:
    - Turn 2: TargetNode fires (proving the route survived the resume)
              and produces output 'reached'.
  """

  class _RouteAndInterruptNode(BaseNode):
    """Sets ctx.route directly and interrupts. rerun_on_resume=False."""

    rerun_on_resume: bool = False

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      ctx.route = 'go'
      yield Event(
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='confirm', args={}, id='fc-route-1'
                      )
                  )
              ]
          ),
          long_running_tool_ids={'fc-route-1'},
      )

  class _TargetNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(output='reached')

  route_node = _RouteAndInterruptNode(name='route_node')
  target_node = _TargetNode(name='target_node')
  wf = Workflow(
      name='wf',
      edges=[
          (START, route_node),
          (route_node, {'go': target_node}),
      ],
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Turn 1: route_node sets route and interrupts.
  msg1 = types.Content(parts=[types.Part(text='start')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  assert any(e.long_running_tool_ids for e in events1)

  # Turn 2: resolve the interrupt.
  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='confirm', id='fc-route-1', response={'ok': True}
              )
          )
      ],
      role='user',
  )
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  # target_node should have fired via the 'go' route.
  outputs = [e.output for e in events2 if e.output is not None]
  assert 'reached' in outputs


@pytest.mark.asyncio
async def test_route_and_output_triggers_downstream_on_resume():
  """Node with route and output triggers downstream on resume.

  Setup:
    START -> NodeA (yields route='next', output='A') -> NodeB (interrupts).
  Act:
    - Turn 1: Run workflow. NodeA completes with route and output, NodeB interrupts.
    - Turn 2: Resume workflow by resolving NodeB's interrupt.
  Assert:
    - Turn 1: NodeB was triggered (indicated by interrupt).
    - Turn 2: NodeB runs and produces output (proving it was triggered).
  """

  class _RouteAndOutputNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(route='next', output='A')

  class _InterruptOnce(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if ctx.resume_inputs and 'fc-123' in ctx.resume_inputs:
        assert node_input == 'A'
        yield Event(output='done')
        return
      yield Event(
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='approve', args={}, id='fc-123'
                      )
                  )
              ]
          ),
          long_running_tool_ids={'fc-123'},
      )

  route_node = _RouteAndOutputNode(name='route_node')
  target_node = _InterruptOnce(name='target_node')
  wf = Workflow(
      name='wf',
      edges=[
          (START, route_node),
          (route_node, {'next': target_node}),
      ],
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  msg1 = types.Content(parts=[types.Part(text='go')], role='user')
  events1: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  assert any(e.long_running_tool_ids for e in events1)

  msg2 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='approve', id='fc-123', response={'ok': True}
              )
          )
      ],
      role='user',
  )
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  outputs = [e.output for e in events2 if e.output is not None]
  assert 'done' in outputs


# ---------------------------------------------------------------------------
# get_common_branch_prefix
# ---------------------------------------------------------------------------


def test_get_common_branch_prefix_stops_at_a_differing_segment():
  """Branches are compared segment by segment, never character by character.

  'root.loop_a@1' and 'root.loop_b@1' share the text 'root.loop_' but only
  the 'root' branch; treating the shared text as a prefix would name a
  branch that does not exist.
  """
  assert get_common_branch_prefix(['root.loop_a@1', 'root.loop_b@1']) == 'root'


def test_get_common_branch_prefix_keeps_every_shared_segment():
  """All leading segments common to every branch are retained."""
  branches = ['root.wf@1.a@1', 'root.wf@1.b@1', 'root.wf@1.b@1.deep@1']
  assert get_common_branch_prefix(branches) == 'root.wf@1'


def test_get_common_branch_prefix_is_empty_when_roots_differ():
  """Branches with nothing in common have no shared prefix."""
  assert get_common_branch_prefix(['a@1.x@1', 'b@1.x@1']) == ''


def test_get_common_branch_prefix_of_no_branches_is_empty():
  """No branches means no prefix rather than an error."""
  assert get_common_branch_prefix([]) == ''


def test_get_common_branch_prefix_of_identical_branches_is_that_branch():
  """Identical branches share all of their segments."""
  assert get_common_branch_prefix(['A@1', 'A@1']) == 'A@1'


def test_get_common_branch_prefix_is_empty_when_any_branch_is_empty():
  """An unbranched member leaves nothing for the others to share."""
  assert get_common_branch_prefix(['A@1', '']) == ''
  assert get_common_branch_prefix(['', '']) == ''


async def test_workflow_with_abort_signal():
  """Setting abort_signal terminates active workflow execution early."""

  class _LongRunningNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await asyncio.sleep(5.0)
      yield Event(output='should_not_reach_here')

  node_a = _LongRunningNode(name='LongNode')
  wf = Workflow(name='wf', edges=[(START, node_a)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  abort_signal = asyncio.Event()

  async def trigger_abort():
    await asyncio.sleep(0.1)
    abort_signal.set()

  asyncio.create_task(trigger_abort())

  events: list[Event] = []
  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(parts=[types.Part(text='go')], role='user'),
      abort_signal=abort_signal,
  ):
    events.append(event)

  outputs = [e.output for e in events if e.output is not None]
  assert 'should_not_reach_here' not in outputs


async def test_workflow_parallel_nodes_abort():
  """Triggering abort_signal cancels all parallel workflow branches."""
  cancelled_nodes = []

  class _CancellableNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      try:
        await asyncio.sleep(5.0)
        yield Event(output=f'{self.name}_done')
      except asyncio.CancelledError:
        cancelled_nodes.append(self.name)
        raise

  node_1 = _CancellableNode(name='node_1')
  node_2 = _CancellableNode(name='node_2')
  wf = Workflow(name='parallel_wf', edges=[(START, node_1), (START, node_2)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  abort_signal = asyncio.Event()

  async def trigger_abort():
    await asyncio.sleep(0.1)
    abort_signal.set()

  asyncio.create_task(trigger_abort())

  events: list[Event] = []
  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(parts=[types.Part(text='go')], role='user'),
      abort_signal=abort_signal,
  ):
    events.append(event)

  assert set(cancelled_nodes) == {'node_1', 'node_2'}


async def test_workflow_cancel_while_parked_cleans_up_abort_task():
  """Cancelling a workflow task while parked in wait cleans up background abort waiter tasks."""
  started = asyncio.Event()

  class _HangingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      started.set()
      await asyncio.sleep(10.0)
      yield Event(output='done')

  node = _HangingNode(name='hanging_node')
  wf = Workflow(name='cancel_wf', edges=[(START, node)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  abort_signal = asyncio.Event()

  async def run_runner():
    async for _ in runner.run_async(
        user_id='u',
        session_id=session.id,
        new_message=types.Content(parts=[types.Part(text='go')], role='user'),
        abort_signal=abort_signal,
    ):
      pass

  runner_task = asyncio.create_task(run_runner())
  await started.wait()
  runner_task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await runner_task

  current = asyncio.current_task()
  pending = [
      t for t in asyncio.all_tasks() if t is not current and not t.done()
  ]
  assert not pending


async def test_workflow_without_abort_signal_runs_normally():
  """Running a workflow without an external abort_signal executes nodes with is_aborted False."""
  observed_aborted = None

  class _CheckingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      nonlocal observed_aborted
      observed_aborted = ctx.is_aborted
      yield Event(output='node_done')

  node = _CheckingNode(name='checking_node')
  wf = Workflow(name='no_abort_wf', edges=[(START, node)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events = []
  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(parts=[types.Part(text='go')], role='user'),
  ):
    events.append(event)

  assert observed_aborted is False
  outputs = [e.output for e in events if e.output is not None]
  assert 'node_done' in outputs


async def test_workflow_in_node_abort_wakes_parked_run_loop():
  """Calling abort() from inside a node wakes the workflow loop and cancels pending sibling nodes.

  Both nodes stay busy after the abort, so no node task ever completes. Only the
  run loop's wait on the abort signal can unpark it; without that wait task the
  workflow would block until the sleeps expired.
  """
  cancelled_nodes = []

  class _AbortingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      ctx._invocation_context.abort()  # pylint: disable=protected-access
      try:
        await asyncio.sleep(5.0)
        yield Event(output='should_not_reach_here')
      except asyncio.CancelledError:
        cancelled_nodes.append(self.name)
        raise

  class _BusyNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      try:
        await asyncio.sleep(5.0)
        yield Event(output='should_not_reach_here')
      except asyncio.CancelledError:
        cancelled_nodes.append(self.name)
        raise

  aborting = _AbortingNode(name='aborting_node')
  busy = _BusyNode(name='busy_node')
  wf = Workflow(
      name='in_node_abort_wf', edges=[(START, aborting), (START, busy)]
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  await asyncio.wait_for(
      _drain(
          runner.run_async(
              user_id='u',
              session_id=session.id,
              new_message=types.Content(
                  parts=[types.Part(text='go')], role='user'
              ),
          ),
          events,
      ),
      timeout=2.0,
  )

  assert set(cancelled_nodes) == {'aborting_node', 'busy_node'}
  outputs = [e.output for e in events if e.output is not None]
  assert 'should_not_reach_here' not in outputs


async def test_workflow_abort_does_not_record_completion_on_resumable_session():
  """An aborted workflow must not record itself as completed.

  A resumable session persists an `end_of_agent` marker on clean completion, so
  emitting one for an aborted run would make a later resume believe the
  workflow already finished.
  """
  started = asyncio.Event()

  class _HangingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      started.set()
      await asyncio.sleep(5.0)
      yield Event(output='should_not_reach_here')

  node = _HangingNode(name='hanging_node')
  wf = Workflow(name='abort_resumable_wf', edges=[(START, node)])
  ss = InMemorySessionService()
  runner = Runner(
      app=App(
          name='test',
          root_agent=wf,
          resumability_config=ResumabilityConfig(is_resumable=True),
      ),
      session_service=ss,
  )
  session = await ss.create_session(app_name='test', user_id='u')
  abort_signal = asyncio.Event()

  async def trigger_abort():
    await started.wait()
    abort_signal.set()

  abort_task = asyncio.create_task(trigger_abort())

  events: list[Event] = []
  await asyncio.wait_for(
      _drain(
          runner.run_async(
              user_id='u',
              session_id=session.id,
              new_message=types.Content(
                  parts=[types.Part(text='go')], role='user'
              ),
              abort_signal=abort_signal,
          ),
          events,
      ),
      timeout=2.0,
  )
  await abort_task

  assert not any(e.actions.end_of_agent for e in events)


async def test_workflow_abort_still_emits_event_node_already_produced():
  """An event the node already produced survives the abort break.

  The node aborts and then yields; that event represents work already done
  (for example a function response whose tool ran), so it must still reach the
  caller instead of being dropped by the abort check.
  """

  class _AbortThenYieldNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      ctx._invocation_context.abort()  # pylint: disable=protected-access
      yield Event(output='produced_before_abort_break')

  node = _AbortThenYieldNode(name='aborting_producer')
  wf = Workflow(name='abort_producer_wf', edges=[(START, node)])
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  await asyncio.wait_for(
      _drain(
          runner.run_async(
              user_id='u',
              session_id=session.id,
              new_message=types.Content(
                  parts=[types.Part(text='go')], role='user'
              ),
          ),
          events,
      ),
      timeout=2.0,
  )

  outputs = [e.output for e in events if e.output is not None]
  assert 'produced_before_abort_break' in outputs


async def test_standalone_root_node_abort_unparks_consumer_immediately():
  """Tripping abort_signal while a standalone root BaseNode is idle unparks _consume_event_queue immediately."""
  started = asyncio.Event()
  cancelled = False

  class _IdleRootNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      nonlocal cancelled
      started.set()
      try:
        await asyncio.sleep(10.0)
        yield Event(output='should_not_reach_here')
      except asyncio.CancelledError:
        cancelled = True
        raise

  node = _IdleRootNode(name='idle_root_node')
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=node, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')
  abort_signal = asyncio.Event()

  async def trigger_abort():
    await started.wait()
    abort_signal.set()

  trigger_task = asyncio.create_task(trigger_abort())
  events: list[Event] = []
  await asyncio.wait_for(
      _drain(
          runner.run_async(
              user_id='u',
              session_id=session.id,
              new_message=types.Content(
                  parts=[types.Part(text='go')], role='user'
              ),
              abort_signal=abort_signal,
          ),
          events,
      ),
      timeout=2.0,
  )
  await trigger_task

  assert cancelled is True
  outputs = [e.output for e in events if e.output is not None]
  assert 'should_not_reach_here' not in outputs


async def _drain(agen: AsyncGenerator[Event, None], sink: list[Event]) -> None:
  """Consume an event stream into sink."""
  async for event in agen:
    sink.append(event)


async def test_workflow_error_drains_completed_sibling_nodes():
  """Sibling nodes that complete in the same tick as a failing node have their completions preserved."""
  succeeding_completed = False
  handle_completion_calls = []

  class _FailingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await asyncio.sleep(0)
      raise ValueError('node failure')
      yield Event(output='should_not_reach_here')

  class _SucceedingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      nonlocal succeeding_completed
      await asyncio.sleep(0)
      succeeding_completed = True
      yield Event(output='sibling_output')

  failing = _FailingNode(name='failing_node')
  succeeding = _SucceedingNode(name='succeeding_node')
  wf = Workflow(
      name='sibling_error_wf', edges=[(START, failing), (START, succeeding)]
  )
  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  original_handle_completion = Workflow._handle_completion

  def spy_handle_completion(self, loop_state, node_name, child_ctx, ctx):
    handle_completion_calls.append(node_name)
    return original_handle_completion(
        self, loop_state, node_name, child_ctx, ctx
    )

  events: list[Event] = []
  with mock.patch.object(
      Workflow, '_handle_completion', new=spy_handle_completion
  ):
    with pytest.raises(ValueError, match='node failure'):
      async for event in runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(parts=[types.Part(text='go')], role='user'),
      ):
        events.append(event)

  assert succeeding_completed is True
  assert handle_completion_calls == ['failing_node', 'succeeding_node']
  outputs = [e.output for e in events if e.output is not None]
  assert 'sibling_output' in outputs


async def test_workflow_error_drain_marks_errored_sibling_failed_in_checkpoint():
  """An errored sibling drained after the initial batch is marked failed in checkpoints."""
  first_batch_emitted = asyncio.Event()

  class _ImmediateSuccessNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(output='first_output')

  class _ImmediateFailNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      raise ValueError('first failure')
      yield Event(output='unreachable')

  class _DelayedFailNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await first_batch_emitted.wait()
      raise ValueError('second failure')
      yield Event(output='unreachable')

  class _DelayedSuccessNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await first_batch_emitted.wait()
      yield Event(output='second_output')

  first_ok = _ImmediateSuccessNode(name='first_ok')
  failing_1 = _ImmediateFailNode(name='failing_1')
  failing_2 = _DelayedFailNode(name='failing_2')
  second_ok = _DelayedSuccessNode(name='second_ok')
  wf = Workflow(
      name='drain_checkpoint_wf',
      edges=[
          (START, first_ok),
          (START, failing_1),
          (START, failing_2),
          (START, second_ok),
      ],
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = Runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  with pytest.raises(ValueError, match='first failure'):
    async for event in runner.run_async(
        user_id='u',
        session_id=session.id,
        new_message=types.Content(parts=[types.Part(text='go')], role='user'),
    ):
      events.append(event)
      if event.error_message == 'first failure':
        first_batch_emitted.set()
      await asyncio.sleep(0)

  checkpoints = [
      e.actions.agent_state['nodes']
      for e in events
      if e.actions
      and e.actions.agent_state
      and 'nodes' in e.actions.agent_state
  ]
  assert checkpoints
  last_checkpoint = checkpoints[-1]
  assert last_checkpoint['first_ok']['status'] == NodeStatus.COMPLETED.value
  assert last_checkpoint['failing_1']['status'] == NodeStatus.FAILED.value
  assert last_checkpoint['failing_2']['status'] == NodeStatus.FAILED.value
  assert last_checkpoint['second_ok']['status'] == NodeStatus.COMPLETED.value


def _node_checkpoints(events: list[Event]) -> list[dict[str, Any]]:
  """Extract the node-status snapshots of `agent_state` checkpoint events."""
  return [
      e.actions.agent_state['nodes']
      for e in events
      if e.actions
      and e.actions.agent_state
      and 'nodes' in e.actions.agent_state
  ]


class _PassthroughWorkflow(Workflow):
  """Overrides `_handle_completion` and delegates to the base class."""

  async def _handle_completion(
      self,
      loop_state: Any,
      node_name: str,
      child_ctx: Context,
      ctx: Context,
  ) -> None:
    await super()._handle_completion(loop_state, node_name, child_ctx, ctx)


@pytest.mark.parametrize(
    'workflow_cls',
    [Workflow, _PassthroughWorkflow],
    ids=['workflow', 'completion_override'],
)
async def test_workflow_handoff_coalesces_completion_and_start_checkpoint(
    workflow_cls: type[Workflow],
):
  """A sequential handoff emits one coalesced COMPLETED+RUNNING checkpoint.

  The `completion_override` case runs a subclass that overrides
  `_handle_completion` and delegates to the base class.
  """

  class _StepNode(BaseNode):

    output_value: str

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(output=self.output_value)

  node_a = _StepNode(name='a', output_value='out_a')
  node_b = _StepNode(name='b', output_value='out_b')
  wf = workflow_cls(
      name='handoff_wf', edges=[(START, node_a), (node_a, node_b)]
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = workflow_testing_utils.create_runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(parts=[types.Part(text='go')], role='user'),
  ):
    events.append(event)

  assert _node_checkpoints(events) == [
      {'a': {'status': NodeStatus.RUNNING.value, 'interrupts': []}},
      {
          'a': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
          'b': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
      },
      {
          'a': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
          'b': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
      },
  ]


async def test_workflow_fan_out_records_all_branch_starts_in_one_checkpoint():
  """A fan-out records all branch starts in one RUNNING checkpoint.

  Setup: START fans out to b0, b1 and b2. The session service blocks the
    first checkpoint append until all three branches have started.
  Act: run the workflow with a 2-second timeout.
  Assert: the run does not time out, and its first event is one checkpoint
    with every branch RUNNING.
  """
  started_branches: list[str] = []
  all_branches_started = asyncio.Event()

  class _BranchNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      started_branches.append(self.name)
      if len(started_branches) == 3:
        all_branches_started.set()
      yield Event(output=f'done_{self.name}')

  class _GateFirstCheckpointSessionService(InMemorySessionService):

    first_checkpoint_seen: bool = False

    async def append_event(self, session: Session, event: Event) -> Event:
      if (
          not self.first_checkpoint_seen
          and event.actions
          and event.actions.agent_state
          and 'nodes' in event.actions.agent_state
      ):
        self.first_checkpoint_seen = True
        await all_branches_started.wait()
      return await super().append_event(session=session, event=event)

  b0 = _BranchNode(name='b0')
  b1 = _BranchNode(name='b1')
  b2 = _BranchNode(name='b2')
  join = JoinNode(name='join')
  wf = Workflow(
      name='fanout_wf',
      edges=[
          (START, (b0, b1, b2)),
          ((b0, b1, b2), join),
      ],
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = _GateFirstCheckpointSessionService()
  runner = workflow_testing_utils.create_runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  await asyncio.wait_for(
      _drain(
          runner.run_async(
              user_id='u',
              session_id=session.id,
              new_message=types.Content(
                  parts=[types.Part(text='go')], role='user'
              ),
          ),
          events,
      ),
      timeout=2.0,
  )

  assert started_branches == ['b0', 'b1', 'b2']
  assert events[0].actions.agent_state == {
      'nodes': {
          'b0': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
          'b1': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
          'b2': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
      }
  }


async def test_workflow_lone_failing_node_emits_failed_checkpoint():
  """A lone failing node is recorded as FAILED in the final checkpoint."""

  class _FailingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      raise ValueError('boom')
      yield Event(output='unreachable')

  wf = Workflow(
      name='lone_fail_wf', edges=[(START, _FailingNode(name='failing'))]
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = workflow_testing_utils.create_runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  with pytest.raises(ValueError, match='boom'):
    async for event in runner.run_async(
        user_id='u',
        session_id=session.id,
        new_message=types.Content(parts=[types.Part(text='go')], role='user'),
    ):
      events.append(event)

  assert _node_checkpoints(events) == [
      {'failing': {'status': NodeStatus.RUNNING.value, 'interrupts': []}},
      {'failing': {'status': NodeStatus.FAILED.value, 'interrupts': []}},
  ]


@pytest.mark.parametrize(
    'late_sibling_fails', [False, True], ids=['late_completes', 'late_fails']
)
async def test_workflow_error_only_tick_drains_and_checkpoints_siblings(
    late_sibling_fails: bool,
):
  """Siblings released by the first error still reach the final checkpoint.

  Setup: failing_1 fails at once; failing_2 and late block until the
    consumer sees failing_1's error, so the error tick holds only failures.
    late then completes, or fails in the `late_fails` case.
  Assert: late was still RUNNING when failing_1 was checkpointed FAILED, and
    the last checkpoint records the final status of every node.
  """
  first_failure_emitted = asyncio.Event()

  class _ImmediateFailNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      raise ValueError('first failure')
      yield Event(output='unreachable')

  class _DelayedFailNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await first_failure_emitted.wait()
      raise ValueError('second failure')
      yield Event(output='unreachable')

  class _DelayedSuccessNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await first_failure_emitted.wait()
      yield Event(output='delayed_output')

  late_cls = _DelayedFailNode if late_sibling_fails else _DelayedSuccessNode
  wf = Workflow(
      name='error_only_drain_wf',
      edges=[
          (START, _ImmediateFailNode(name='failing_1')),
          (START, _DelayedFailNode(name='failing_2')),
          (START, late_cls(name='late')),
      ],
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = workflow_testing_utils.create_runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  with pytest.raises(ValueError, match='first failure'):
    async for event in runner.run_async(
        user_id='u',
        session_id=session.id,
        new_message=types.Content(parts=[types.Part(text='go')], role='user'),
    ):
      events.append(event)
      if event.error_message == 'first failure':
        first_failure_emitted.set()
      await asyncio.sleep(0)

  checkpoints = _node_checkpoints(events)
  # late was still RUNNING when failing_1 was checkpointed FAILED, so a later
  # drain pass recorded its final status.
  assert checkpoints[1]['failing_1']['status'] == NodeStatus.FAILED.value
  assert checkpoints[1]['late']['status'] == NodeStatus.RUNNING.value
  late_status = (
      NodeStatus.FAILED if late_sibling_fails else NodeStatus.COMPLETED
  )
  assert checkpoints[-1] == {
      'failing_1': {'status': NodeStatus.FAILED.value, 'interrupts': []},
      'failing_2': {'status': NodeStatus.FAILED.value, 'interrupts': []},
      'late': {'status': late_status.value, 'interrupts': []},
  }
  assert _outputs(events) == ([] if late_sibling_fails else ['delayed_output'])


async def test_workflow_wait_for_output_without_output_checkpoints_waiting():
  """A wait_for_output node that yields no output is checkpointed WAITING."""

  class _NoOutputNode(BaseNode):
    wait_for_output: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(state={'seen': True})

  blocker = _NoOutputNode(name='blocker')
  downstream = _OutputNode(name='downstream', value='should_not_run')
  wf = Workflow(
      name='wait_for_output_wf',
      edges=[
          (START, blocker),
          (blocker, downstream),
      ],
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = workflow_testing_utils.create_runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  events: list[Event] = []
  await _drain(
      runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(parts=[types.Part(text='go')], role='user'),
      ),
      events,
  )

  assert _node_checkpoints(events) == [
      {'blocker': {'status': NodeStatus.RUNNING.value, 'interrupts': []}},
      {'blocker': {'status': NodeStatus.WAITING.value, 'interrupts': []}},
  ]


async def test_workflow_resume_trailing_replay_checkpoints_completed():
  """A trailing replayed node started with a checkpoint ends COMPLETED.

  Setup: replay_sub completes before ask_a pauses on an interrupt, and
    rep_b -> rep_c completes after ask_a pauses.
  Act: resume answering ask_a.
  Assert: replay_sub emits no checkpoints on Turn 2, wf's penultimate
    checkpoint records rep_c RUNNING when ask_a finishes, and wf's final
    checkpoint marks every node COMPLETED.
  """
  ask_a_interrupted = asyncio.Event()

  class _AskNode(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if ctx.resume_inputs and 'int_a' in ctx.resume_inputs:
        yield Event(state={'approved': ctx.resume_inputs['int_a']})
      else:
        yield RequestInput(interrupt_id='int_a', message='Approve?')
        ask_a_interrupted.set()

  class _WaitInterruptNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await ask_a_interrupted.wait()
      yield Event(output='b_done')

  sub_wf = Workflow(
      name='replay_sub',
      edges=[(START, _OutputNode(name='sub_step', value='sub_done'))],
  )
  ask_a = _AskNode(name='ask_a')
  rep_b = _WaitInterruptNode(name='rep_b')
  rep_c = _OutputNode(name='rep_c', value='c_done')
  wf = Workflow(
      name='trailing_replay_wf',
      edges=[
          (START, sub_wf),
          (sub_wf, ask_a),
          (START, rep_b),
          (rep_b, rep_c),
      ],
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = workflow_testing_utils.create_runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  turn1_events: list[Event] = []
  await _drain(
      runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(parts=[types.Part(text='go')], role='user'),
      ),
      turn1_events,
  )

  resume_msg = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='adk_request_input',
                  id='int_a',
                  response={'result': 'yes'},
              )
          )
      ],
      role='user',
  )
  turn2_events: list[Event] = []
  await _drain(
      runner.run_async(
          user_id='u',
          session_id=session.id,
          invocation_id=turn1_events[0].invocation_id,
          new_message=resume_msg,
      ),
      turn2_events,
  )

  sub_checkpoints = _node_checkpoints(
      [e for e in turn2_events if e.author == 'replay_sub']
  )
  wf_checkpoints = _node_checkpoints(
      [e for e in turn2_events if e.author == 'trailing_replay_wf']
  )
  assert sub_checkpoints == []
  assert wf_checkpoints[-1] == {
      'replay_sub': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
      'ask_a': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
      'rep_b': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
      'rep_c': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
  }
  assert wf_checkpoints[-2]['rep_c']['status'] == NodeStatus.RUNNING.value


@pytest.mark.parametrize(
    'sub_blocks_on_resume',
    [False, True],
    ids=['replayed_drains', 'replayed_blocked'],
)
async def test_workflow_resume_error_drain_handles_replayed_sibling(
    sub_blocks_on_resume: bool,
):
  """Error drain checkpoints drained replayed siblings without duplicates.

  Setup: Turn 1 pauses on ask_fail, then finishes sub_wf -> join-predecessor
    order ['ask_fail@1', 'sub_wf@1', 'rep_c@1']. On Turn 2, ask_fail raises;
    sub_wf either finishes (releasing rep_c on the barrier) or stays blocked.
  Assert: when rep_c drains, the final checkpoint marks it COMPLETED; when
    rep_c stays blocked on the barrier, no duplicate checkpoint is emitted.
  """
  ask_interrupted = asyncio.Event()
  sub_finished_turn1 = asyncio.Event()
  sub_out_seen_turn2 = asyncio.Event()
  never_done = asyncio.Event()
  turn = 0

  class _AskThenFailNode(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if ctx.resume_inputs and 'int_a' in ctx.resume_inputs:
        if not sub_blocks_on_resume:
          await sub_out_seen_turn2.wait()
        raise ValueError('resume boom')
      yield RequestInput(interrupt_id='int_a', message='Approve?')
      ask_interrupted.set()

  class _SubGateNode(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await ask_interrupted.wait()
      if turn == 2 and sub_blocks_on_resume:
        await never_done.wait()
      if False:  # pylint: disable=using-constant-test
        yield

  class _SubStepNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await ask_interrupted.wait()
      yield Event(output='sub_done')
      sub_finished_turn1.set()

  class _RepCNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await sub_finished_turn1.wait()
      yield Event(output='c_done')

  sub_step = _SubStepNode(name='sub_step')
  sub_edges = (
      [(START, _SubGateNode(name='sub_gate'), sub_step)]
      if sub_blocks_on_resume
      else [(START, sub_step)]
  )
  sub_wf = Workflow(name='sub_wf', edges=sub_edges)
  ask_fail = _AskThenFailNode(name='ask_fail')
  rep_c = _RepCNode(name='rep_c')
  join = JoinNode(name='join')
  wf = Workflow(
      name='error_drain_replay_wf',
      edges=[
          (START, ask_fail),
          (START, (sub_wf, rep_c)),
          ((ask_fail, sub_wf, rep_c), join),
      ],
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = workflow_testing_utils.create_runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  turn = 1
  turn1_events: list[Event] = []
  await _drain(
      runner.run_async(
          user_id='u',
          session_id=session.id,
          new_message=types.Content(parts=[types.Part(text='go')], role='user'),
      ),
      turn1_events,
  )

  turn = 2
  resume_msg = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='adk_request_input',
                  id='int_a',
                  response={'result': 'yes'},
              )
          )
      ],
      role='user',
  )
  turn2_events: list[Event] = []
  with pytest.raises(ValueError, match='resume boom'):
    async for event in runner.run_async(
        user_id='u',
        session_id=session.id,
        invocation_id=turn1_events[0].invocation_id,
        new_message=resume_msg,
    ):
      turn2_events.append(event)
      if event.output == 'sub_done':
        sub_out_seen_turn2.set()

  wf_checkpoints = _node_checkpoints(
      [e for e in turn2_events if e.author == 'error_drain_replay_wf']
  )
  if sub_blocks_on_resume:
    assert wf_checkpoints == [
        {
            'ask_fail': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
            'sub_wf': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
            'rep_c': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
        },
        {
            'ask_fail': {'status': NodeStatus.FAILED.value, 'interrupts': []},
            'sub_wf': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
            'rep_c': {'status': NodeStatus.RUNNING.value, 'interrupts': []},
        },
    ]
  else:
    assert wf_checkpoints[-2]['rep_c']['status'] == NodeStatus.RUNNING.value
    assert wf_checkpoints[-1] == {
        'ask_fail': {'status': NodeStatus.FAILED.value, 'interrupts': []},
        'sub_wf': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
        'rep_c': {'status': NodeStatus.COMPLETED.value, 'interrupts': []},
    }


@pytest.mark.asyncio
async def test_workflow_abort_yields_abort_event_and_runs_after_run():
  """Aborting a workflow yields one abort event; breaking out still runs after_run."""
  after_run_called = False

  class _TestPlugin(BasePlugin):

    async def after_run_callback(self, *, invocation_context) -> None:
      nonlocal after_run_called
      after_run_called = True

  class _LongRunningNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      await asyncio.sleep(5.0)
      yield Event(output='should_not_reach_here')

  wf = Workflow(name='wf', edges=[(START, _LongRunningNode(name='LongNode'))])
  ss = InMemorySessionService()
  runner = Runner(
      app=App(name='test_app', root_agent=wf, plugins=[_TestPlugin(name='p')]),
      session_service=ss,
  )
  session = await ss.create_session(app_name='test_app', user_id='u')
  abort_signal = asyncio.Event()
  asyncio.get_running_loop().call_later(0.05, abort_signal.set)

  events = []
  agen = runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(parts=[types.Part(text='go')], role='user'),
      abort_signal=abort_signal,
  )
  async for event in agen:
    events.append(event)
    if event.error_code == 'INVOCATION_ABORTED':
      break
  await agen.aclose()

  assert [e.error_code for e in events] == ['INVOCATION_ABORTED']
  assert after_run_called is True


def test_workflow_iter_static_children_yields_graph_nodes_without_start():
  """Workflow._iter_static_children yields compiled graph nodes excluding START."""
  node_a = BaseNode(name='a')
  node_b = BaseNode(name='b')
  wf = Workflow(name='my_wf', edges=[(START, node_a), (node_a, node_b)])

  children = list(wf._iter_static_children())
  assert [c.name for c in children] == ['a', 'b']


def test_workflow_iter_static_children_empty_when_no_graph():
  """Workflow._iter_static_children yields nothing when the workflow has no graph."""
  wf = Workflow(name='empty_wf')
  assert list(wf._iter_static_children()) == []


@pytest.mark.asyncio
async def test_workflow_resume_task_on_replay_barrier_allows_siblings():
  """A waiting task agent on the replay barrier stays RUNNING until ready."""
  # Arrange
  node_b_interrupted = asyncio.Event()

  class _NodeA(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(output='a_done')

  class _NodeB(BaseNode):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if ctx.resume_inputs and 'int_b' in ctx.resume_inputs:
        yield Event(output=f"b_done:{ctx.resume_inputs['int_b']}")
        return
      yield RequestInput(interrupt_id='int_b', message='Approve node_b')
      node_b_interrupted.set()

  def ask_task():
    return None

  async def _wait_for_node_b(*, callback_context, llm_request):
    del callback_context, llm_request
    await node_b_interrupted.wait()
    return None

  task_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='ask_task', args={}),
      ]
  )
  node_a = _NodeA(name='node_a')
  node_b = _NodeB(name='node_b')
  task_agent = LlmAgent(
      name='task_agent',
      model=task_model,
      tools=[LongRunningFunctionTool(func=ask_task)],
      mode='task',
      before_model_callback=_wait_for_node_b,
  )
  wf = Workflow(
      name='replay_barrier_task_wf',
      edges=[(START, node_a), (START, task_agent), (node_a, node_b)],
  )
  app = App(
      name='test',
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  ss = InMemorySessionService()
  runner = Runner(app=app, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  turn1_events: list[Event] = []
  await asyncio.wait_for(
      _drain(
          runner.run_async(
              user_id='u',
              session_id=session.id,
              new_message=types.Content(
                  parts=[types.Part(text='go')], role='user'
              ),
          ),
          turn1_events,
      ),
      timeout=2.0,
  )
  task_interrupt_ids = {
      lro_id
      for e in turn1_events
      if e.long_running_tool_ids
      for lro_id in e.long_running_tool_ids
      if lro_id != 'int_b'
  }
  assert len(task_interrupt_ids) == 1

  # Act: resume answering only int_b while task_agent stays unresolved behind
  # node_b@1 on the ['node_a@1', 'node_b@1', 'task_agent@1'] sequence barrier.
  resume_msg = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='adk_request_input',
                  id='int_b',
                  response={'result': 'approved'},
              )
          )
      ],
      role='user',
  )
  turn2_events: list[Event] = []
  await asyncio.wait_for(
      _drain(
          runner.run_async(
              user_id='u',
              session_id=session.id,
              invocation_id=turn1_events[0].invocation_id,
              new_message=resume_msg,
          ),
          turn2_events,
      ),
      timeout=2.0,
  )

  # Assert
  outputs = [e.output for e in turn2_events if e.output is not None]
  assert 'b_done:approved' in outputs
  checkpoints = [
      e.actions.agent_state['nodes']
      for e in turn2_events
      if e.actions
      and e.actions.agent_state
      and 'nodes' in e.actions.agent_state
  ]
  assert len(checkpoints) >= 2
  for cp in checkpoints[:-1]:
    assert cp['task_agent']['status'] == NodeStatus.RUNNING.value
  assert checkpoints[-1]['node_b']['status'] == NodeStatus.COMPLETED.value
  assert checkpoints[-1]['task_agent']['status'] == NodeStatus.WAITING.value
  assert set(checkpoints[-1]['task_agent']['interrupts']) == task_interrupt_ids


@pytest.mark.asyncio
@pytest.mark.parametrize('nested', [False, True])
async def test_workflow_resume_direct_sibling_transfer_preserves_inputs(
    nested: bool,
):
  """A sibling transfer target under a Workflow resumes with its inputs."""
  # Arrange
  seen_resume_inputs: list[dict[str, Any]] = []

  class _BetaAgent(BaseAgent):
    rerun_on_resume: bool = True

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      del node_input
      ctx.event_author = self.name
      seen_resume_inputs.append(dict(ctx.resume_inputs or {}))
      if ctx.resume_inputs and 'int_beta' in ctx.resume_inputs:
        yield Event(output=f"beta_done:{ctx.resume_inputs['int_beta']}")
        return
      yield RequestInput(interrupt_id='int_beta', message='Approve beta')

  class _Downstream(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      del ctx
      yield Event(output=f'downstream:{node_input}')

  alpha_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='transfer_to_agent', args={'agent_name': 'beta'}
          ),
      ]
  )
  alpha = LlmAgent(name='alpha', model=alpha_model)
  beta = _BetaAgent(name='beta')
  coordinator = LlmAgent(
      name='coordinator',
      model=testing_utils.MockModel.create(responses=[]),
      sub_agents=[alpha, beta],
  )
  assert coordinator.sub_agents == [alpha, beta]
  wf = Workflow(
      name='inner_wf',
      edges=[(START, alpha), (alpha, _Downstream(name='downstream'))],
  )
  root = Workflow(name='outer_wf', edges=[(START, wf)]) if nested else wf
  app = App(
      name='test',
      root_agent=root,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Act: turn 1 transfers alpha -> sibling beta directly under inner_wf and
  # pauses on beta; turn 2 resolves int_beta and finishes downstream.
  turn1_events = await runner.run_async(testing_utils.get_user_content('go'))
  resume_msg = testing_utils.UserContent(
      create_request_input_response('int_beta', {'result': 'approved'})
  )
  turn2_events = await runner.run_async(
      new_message=resume_msg,
      invocation_id=turn1_events[0].invocation_id,
  )

  # Assert
  wf_prefix = 'outer_wf@1/inner_wf@1' if nested else 'inner_wf@1'
  expected_beta_path = f'{wf_prefix}/beta@1'
  expected_downstream_path = f'{wf_prefix}/downstream@1'
  assert any(
      e.author == 'beta'
      and e.long_running_tool_ids == {'int_beta'}
      and e.node_info.path == expected_beta_path
      for e in turn1_events
  )
  assert not any(
      e.node_info.path == expected_downstream_path for e in turn1_events
  )
  assert len(alpha_model.requests) == 1
  assert seen_resume_inputs == [{}, {'int_beta': 'approved'}]
  observed_turn2 = [
      (e.author, e.node_info.path, e.output)
      for e in turn2_events
      if e.author == 'beta'
      or e.node_info.path == expected_downstream_path
      or e.actions.end_of_agent
  ]
  expected_turn2 = [
      ('beta', expected_beta_path, 'beta_done:approved'),
      ('inner_wf', expected_downstream_path, 'downstream:beta_done:approved'),
      ('inner_wf', '', None),
  ]
  if nested:
    expected_turn2.append(('outer_wf', '', None))
  assert observed_turn2 == expected_turn2
