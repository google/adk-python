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

"""Unit tests for _batch_tool_executor."""

from __future__ import annotations

import asyncio
import contextvars
from unittest import mock

from google.adk.agents.context import Context
from google.adk.agents.invocation_context import _AbortState
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm.task._finish_task_tool import FINISH_TASK_TOOL_NAME
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.flows.llm_flows.core import _function_call_postprocessor
from google.adk.flows.llm_flows.core._resume import decide_step_resume
from google.adk.flows.llm_flows.core._resume import ResumeAction
from google.adk.flows.llm_flows.tools import _batch_executor as _batch_tool_executor
from google.adk.flows.llm_flows.tools._caller import PreparedFunctionCall
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.adk.tools.tool_context import ToolContext
from google.adk.workflow import node
from google.adk.workflow._errors import NodeInterruptedError
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.genai import types
import pytest

from .... import testing_utils


def test_deep_merge_dicts_basic() -> None:
  d1 = {'a': 1, 'nested': {'x': 10}}
  d2 = {'b': 2, 'nested': {'y': 20}}
  merged = _batch_tool_executor.deep_merge_dicts(d1, d2)
  assert merged == {'a': 1, 'b': 2, 'nested': {'x': 10, 'y': 20}}


def test_deep_merge_dicts_overwrite() -> None:
  d1 = {'a': 1, 'nested': {'x': 10}}
  d2 = {'a': 99, 'nested': {'x': 20}}
  merged = _batch_tool_executor.deep_merge_dicts(d1, d2)
  assert merged == {'a': 99, 'nested': {'x': 20}}


def test_deep_merge_dicts_does_not_mutate_nested_dict_of_d1() -> None:
  nested = {'x': 1}
  merged = _batch_tool_executor.deep_merge_dicts(
      {'nested': nested}, {'nested': {'y': 2}}
  )
  assert merged == {'nested': {'x': 1, 'y': 2}}
  assert nested == {'x': 1}


def test_merge_parallel_function_response_events_empty() -> None:
  with pytest.raises(ValueError, match='No function response events provided.'):
    _batch_tool_executor.merge_parallel_function_response_events([])


def test_merge_parallel_function_response_events_single() -> None:
  event = Event(
      invocation_id='inv-1',
      author='agent',
      content=types.Content(
          role='user',
          parts=[types.Part.from_text(text='result')],
      ),
  )
  merged = _batch_tool_executor.merge_parallel_function_response_events([event])
  assert merged is event


def test_merge_parallel_function_response_events_multiple() -> None:
  event1 = Event(
      invocation_id='inv-1',
      author='agent',
      branch='main',
      content=types.Content(
          role='user',
          parts=[types.Part.from_text(text='part1')],
      ),
      actions=EventActions(state_delta={'key1': 'val1'}),
  )
  event2 = Event(
      invocation_id='inv-1',
      author='agent',
      branch='main',
      content=types.Content(
          role='user',
          parts=[types.Part.from_text(text='part2')],
      ),
      actions=EventActions(state_delta={'key2': 'val2'}),
  )
  merged = _batch_tool_executor.merge_parallel_function_response_events(
      [event1, event2]
  )
  assert merged.invocation_id == 'inv-1'
  assert merged.author == 'agent'
  assert merged.content is not None
  assert merged.content.parts is not None
  assert len(merged.content.parts) == 2
  assert merged.content.parts[0].text == 'part1'
  assert merged.content.parts[1].text == 'part2'
  assert merged.actions.state_delta == {'key1': 'val1', 'key2': 'val2'}


def _state_delta_event(state_delta: dict[str, object]) -> Event:
  return Event(
      invocation_id='inv-1',
      author='agent',
      actions=EventActions(state_delta=state_delta),
  )


def test_merge_parallel_events_model_then_dict_no_mixing() -> None:
  merged = _batch_tool_executor.merge_parallel_function_response_events([
      _state_delta_event(
          {'key': types.GroundingMetadata(web_search_queries=['first'])}
      ),
      _state_delta_event({'key': {'retrievalQueries': ['second']}}),
  ])
  assert merged.actions.state_delta == {'key': {'retrievalQueries': ['second']}}


def test_merge_parallel_events_keeps_model_in_dict_typed() -> None:
  metadata = types.GroundingMetadata(web_search_queries=['query'])
  merged = _batch_tool_executor.merge_parallel_function_response_events([
      _state_delta_event({'key': {'metadata': metadata}}),
      _state_delta_event({'key': {'other': 1}}),
  ])
  assert merged.actions.state_delta == {
      'key': {'metadata': metadata, 'other': 1}
  }
  assert isinstance(
      merged.actions.state_delta['key']['metadata'], types.GroundingMetadata
  )


@pytest.mark.asyncio
async def test_gather_or_cancel_success() -> None:
  async def worker(n: int) -> int:
    return n * 2

  tasks = [asyncio.create_task(worker(i)) for i in range(3)]
  results = await _batch_tool_executor._gather_or_cancel(tasks)
  assert results == [0, 2, 4]


@pytest.mark.asyncio
async def test_gather_or_cancel_cancels_siblings_on_failure() -> None:
  cancelled = False

  async def failing_worker() -> None:
    await asyncio.sleep(0.01)
    raise RuntimeError('boom')

  async def slow_worker() -> None:
    nonlocal cancelled
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      cancelled = True
      raise

  tasks = [
      asyncio.create_task(failing_worker()),
      asyncio.create_task(slow_worker()),
  ]
  with pytest.raises(RuntimeError, match='boom'):
    await _batch_tool_executor._gather_or_cancel(tasks)

  assert cancelled


@pytest.mark.asyncio
async def test_gather_or_cancel_cancels_siblings_on_cancelled_error() -> None:
  """A child-raised CancelledError cancels unfinished sibling tasks."""
  started = asyncio.Event()
  sibling_cancelled = False
  sibling_finished = False

  async def failing_worker() -> None:
    await started.wait()
    raise asyncio.CancelledError()

  async def slow_worker() -> None:
    nonlocal sibling_cancelled, sibling_finished
    started.set()
    try:
      await asyncio.sleep(10)
      sibling_finished = True
    except asyncio.CancelledError:
      sibling_cancelled = True
      raise

  tasks = [
      asyncio.create_task(failing_worker()),
      asyncio.create_task(slow_worker()),
  ]
  with pytest.raises(asyncio.CancelledError):
    await _batch_tool_executor._gather_or_cancel(tasks)

  assert sibling_cancelled
  assert not sibling_finished
  assert all(t.done() for t in tasks)


@pytest.mark.asyncio
async def test_gather_or_cancel_cancels_siblings_on_self_cancel() -> None:
  """A child that cancels its own task still tears down unfinished siblings."""
  started = asyncio.Event()
  sibling_cancelled = False
  sibling_finished = False

  async def self_cancelling_worker() -> None:
    await started.wait()
    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    await asyncio.sleep(0)

  async def slow_worker() -> None:
    nonlocal sibling_cancelled, sibling_finished
    started.set()
    try:
      await asyncio.sleep(10)
      sibling_finished = True
    except asyncio.CancelledError:
      sibling_cancelled = True
      raise

  tasks = [
      asyncio.create_task(self_cancelling_worker()),
      asyncio.create_task(slow_worker()),
  ]
  with pytest.raises(asyncio.CancelledError):
    await _batch_tool_executor._gather_or_cancel(tasks)

  assert sibling_cancelled
  assert not sibling_finished
  assert all(t.done() for t in tasks)


@pytest.mark.asyncio
async def test_gather_or_cancel_cancels_and_awaits_tasks_on_cancelled_error() -> (
    None
):
  """Cancelling the gather task cancels and awaits unfinished child tasks."""
  started = asyncio.Event()
  cleanup_finished = False

  async def fast_cancel_worker() -> None:
    await asyncio.sleep(10)

  async def slow_cleanup_worker() -> None:
    nonlocal cleanup_finished
    started.set()
    try:
      await asyncio.sleep(10)
    finally:
      await asyncio.sleep(0.02)
      cleanup_finished = True

  fast_task = asyncio.create_task(fast_cancel_worker())
  slow_task = asyncio.create_task(slow_cleanup_worker())
  gather_task = asyncio.create_task(
      _batch_tool_executor._gather_or_cancel([fast_task, slow_task])
  )
  await started.wait()

  gather_task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await gather_task

  assert fast_task.cancelled()
  assert slow_task.cancelled()
  assert cleanup_finished


@pytest.mark.asyncio
async def test_gather_or_cancel_cancels_tasks_on_generator_exit() -> None:
  """Closing the coroutine mid-await (GeneratorExit) still cancels the child tasks."""

  async def slow_worker() -> None:
    await asyncio.sleep(10)

  task = asyncio.create_task(slow_worker())
  coro = _batch_tool_executor._gather_or_cancel([task])
  coro.send(None)
  coro.close()
  await asyncio.sleep(0)

  assert task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'cancel_caller, expected_error',
    [(False, RuntimeError), (True, asyncio.CancelledError)],
)
async def test_gather_or_cancel_cancels_siblings_after_a_pause(
    cancel_caller: bool, expected_error: type[BaseException]
) -> None:
  """While waiting out a pause, a failure or cancellation cancels the rest."""
  fail = asyncio.Event()

  async def pausing_worker() -> None:
    raise NodeInterruptedError()

  async def failing_worker() -> None:
    await fail.wait()
    raise RuntimeError('boom')

  slow_task = asyncio.create_task(asyncio.sleep(10))
  gather_task = asyncio.create_task(
      _batch_tool_executor._gather_or_cancel([
          asyncio.create_task(pausing_worker()),
          asyncio.create_task(failing_worker()),
          slow_task,
      ])
  )
  await asyncio.sleep(0.01)
  assert not slow_task.done()

  if cancel_caller:
    gather_task.cancel()
  else:
    fail.set()
  with pytest.raises(expected_error):
    await gather_task

  assert slow_task.cancelled()


_probe: contextvars.ContextVar[str] = contextvars.ContextVar(
    'probe', default='unset'
)


def _prepared_call_with_snapshot(value: str) -> PreparedFunctionCall:
  """Builds a prepared call whose snapshot has `_probe` set to `value`."""

  def take_snapshot() -> contextvars.Context:
    _probe.set(value)
    return contextvars.copy_context()

  return PreparedFunctionCall(
      function_call=types.FunctionCall(name='t', id='call-1', args={}),
      tool=BaseTool(name='t', description='desc'),
      tool_context=mock.create_autospec(ToolContext, instance=True),
      function_args={},
      # Run in a throwaway context so the setter does not touch this test's own.
      contextvars_snapshot=contextvars.copy_context().run(take_snapshot),
  )


@pytest.mark.asyncio
async def test_start_execute_task_runs_in_the_prepare_snapshot() -> None:
  async def read_then_overwrite_probe() -> str:
    seen = _probe.get()
    _probe.set('set-by-the-tool')
    return seen

  prepared = _prepared_call_with_snapshot('set-by-prepare')

  # The task starts from the snapshot, so it sees what prepare left there.
  task = _batch_tool_executor._start_execute_task(
      prepared, read_then_overwrite_probe()
  )
  assert await task == 'set-by-prepare'

  # It got a copy, so its own write reached neither the snapshot nor the caller.
  assert prepared.contextvars_snapshot[_probe] == 'set-by-prepare'
  assert _probe.get() == 'unset'


@pytest.mark.asyncio
async def test_start_execute_task_keeps_parallel_calls_isolated() -> None:
  async def read_probe() -> str:
    await asyncio.sleep(0)
    return _probe.get()

  prepared = [_prepared_call_with_snapshot(f'call-{i}') for i in range(3)]
  results = await asyncio.gather(*[
      _batch_tool_executor._start_execute_task(call, read_probe())
      for call in prepared
  ])

  assert results == ['call-0', 'call-1', 'call-2']


@pytest.mark.asyncio
async def test_execute_prepared_function_calls_sets_live_session_id_and_merges() -> (
    None
):
  mock_ic = mock.MagicMock()
  mock_ic.session.state = {}
  prepared_1 = _prepared_call_with_snapshot('call-1')
  prepared_2 = _prepared_call_with_snapshot('call-2')

  ev1 = Event(
      invocation_id='inv-1',
      author='agent',
      content=types.Content(
          role='user', parts=[types.Part.from_text(text='r1')]
      ),
  )
  ev2 = Event(
      invocation_id='inv-1',
      author='agent',
      content=types.Content(
          role='user', parts=[types.Part.from_text(text='r2')]
      ),
  )
  call_executor = mock.AsyncMock(side_effect=[ev1, ev2])

  merged = await _batch_tool_executor.execute_prepared_function_calls(
      mock_ic,
      [prepared_1, prepared_2],
      call_executor=call_executor,
      live_session_id='live-sess-1',
  )

  assert merged is not None
  assert merged.live_session_id == 'live-sess-1'
  assert merged.content is not None
  assert [p.text for p in merged.content.parts] == ['r1', 'r2']


def _response_event(name: str, **actions) -> Event:
  return Event(
      invocation_id='inv-1',
      author='agent',
      content=types.Content(
          role='user',
          parts=[types.Part.from_function_response(name=name, response={})],
      ),
      actions=EventActions(**actions),
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'name, actions, kept',
    [
        ('plain', {}, True),
        ('state_delta', {'state_delta': {'k': 'v'}}, True),
        ('transfer', {'transfer_to_agent': 'other'}, False),
        ('escalate', {'escalate': True}, False),
        (
            'confirmation',
            {'requested_tool_confirmations': {'id': ToolConfirmation()}},
            False,
        ),
        ('set_model_response', {'set_model_response': {'a': 1}}, False),
        (FINISH_TASK_TOOL_NAME, {}, False),
    ],
)
async def test_keep_completed_responses_keeps_only_finished_plain_results(
    name: str, actions: dict, kept: bool
) -> None:
  """Finished plain results are merged and kept; control actions are not."""
  mock_ic = mock.MagicMock()
  mock_ic.session.state = {}
  mock_ic.live_request_queue = None
  mock_ic.is_aborted = False

  async def returns(event):
    return event

  async def raises():
    raise RuntimeError('boom')

  tasks = [
      asyncio.create_task(returns(_response_event('fast'))),
      asyncio.create_task(asyncio.Event().wait()),
      asyncio.create_task(raises()),
      asyncio.create_task(returns(None)),
      asyncio.create_task(returns(_response_event(name, **actions))),
  ]
  await asyncio.sleep(0)
  tasks[1].cancel()
  await asyncio.gather(*tasks, return_exceptions=True)

  # The cancelled call, the call that raised and the None result get nothing.
  merged = _batch_tool_executor._keep_completed_responses(mock_ic, tasks)
  assert merged is not None
  assert [r.name for r in merged.get_function_responses()] == (
      ['fast', name] if kept else ['fast']
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'live_mode, is_aborted, expected',
    [
        (True, False, None),
        (False, True, ['fast']),
    ],
)
async def test_keep_completed_responses_live_and_aborted(
    live_mode: bool, is_aborted: bool, expected: list[str] | None
) -> None:
  """Live mode skips keeping responses; aborted invocations still collect them."""
  mock_ic = mock.MagicMock()
  mock_ic.session.state = {}
  mock_ic.live_request_queue = mock.MagicMock() if live_mode else None
  mock_ic.is_aborted = is_aborted

  async def returns(event):
    return event

  task = asyncio.create_task(returns(_response_event('fast')))
  await task

  merged = _batch_tool_executor._keep_completed_responses(mock_ic, [task])
  assert (
      None
      if merged is None
      else [r.name for r in merged.get_function_responses()]
  ) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'mode, aborting, live_mode, expected_names',
    [
        ('cancel_mixed', True, False, ['plain']),
        ('cancel_mixed', False, False, []),
        ('cancel_mixed', True, True, []),
        ('error', True, False, ['plain']),
        ('normal', True, False, ['plain']),
    ],
)
async def test_execute_prepared_calls_abort_stashing(
    mode: str, aborting: bool, live_mode: bool, expected_names: list[str]
) -> None:
  """Batch executor stashes completed plain responses only while aborting."""
  mock_ic = mock.MagicMock()
  mock_ic.session.state = {}
  mock_ic.live_request_queue = mock.MagicMock() if live_mode else None
  mock_ic.is_aborted = aborting and mode != 'normal'
  mock_ic._abort_state = _AbortState()

  if mode == 'cancel_mixed':
    calls = [_prepared_call_with_snapshot(f'c{i}') for i in range(5)]
    done_count = 0
    fast_done = asyncio.Event()

    async def run_cancel(prepared: PreparedFunctionCall) -> Event | None:
      nonlocal done_count
      if prepared is calls[4]:
        await asyncio.Event().wait()
        return None
      done_count += 1
      if done_count == 4:
        fast_done.set()
      if prepared is calls[0]:
        return _response_event('plain', state_delta={'k': 'v'})
      if prepared is calls[1]:
        return _response_event('transfer', transfer_to_agent='other')
      if prepared is calls[2]:
        return _response_event(
            'confirm',
            requested_tool_confirmations={'c2': ToolConfirmation()},
        )
      return _response_event(FINISH_TASK_TOOL_NAME)

    batch_task = asyncio.create_task(
        _batch_tool_executor.execute_prepared_function_calls(
            mock_ic, calls, call_executor=run_cancel
        )
    )
    await fast_done.wait()
    await asyncio.sleep(0)
    batch_task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await batch_task
  elif mode == 'error':
    c1, c2 = _prepared_call_with_snapshot('c1'), _prepared_call_with_snapshot(
        'c2'
    )
    fast_done = asyncio.Event()

    async def run_err(prepared: PreparedFunctionCall) -> Event | None:
      if prepared is c1:
        fast_done.set()
        return _response_event('plain')
      await fast_done.wait()
      await asyncio.sleep(0)
      raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom') as exc_info:
      await _batch_tool_executor.execute_prepared_function_calls(
          mock_ic, [c1, c2], call_executor=run_err
      )
    assert (
        _batch_tool_executor.pop_kept_function_response_event(exc_info.value)
        is None
    )
  else:
    c1, c2 = _prepared_call_with_snapshot('c1'), _prepared_call_with_snapshot(
        'c2'
    )

    async def run_normal(prepared: PreparedFunctionCall) -> Event | None:
      if prepared is c1:
        return _response_event('plain', state_delta={'k': 'v'})
      mock_ic.is_aborted = True
      return _response_event('second', transfer_to_agent='other')

    merged = await _batch_tool_executor.execute_prepared_function_calls(
        mock_ic, [c1, c2], call_executor=run_normal
    )
    assert merged is not None
    assert [r.name for r in merged.get_function_responses()] == [
        'plain',
        'second',
    ]

  stashed = mock_ic._abort_state.drain_kept_events()
  actual_names = [r.name for ev in stashed for r in ev.get_function_responses()]
  assert actual_names == expected_names
  if mode == 'cancel_mixed' and expected_names:
    assert stashed[0].actions.state_delta == {'k': 'v'}


@pytest.mark.asyncio
async def test_execute_and_postprocess_preserve_completed_responses_on_node_interrupted() -> (
    None
):
  """Completed sibling tool responses are yielded on Turn 1 and skipped on Turn 2 resume."""
  # Arrange
  mock_ic = mock.MagicMock()
  mock_ic.session.state = {}
  mock_ic.live_request_queue = None
  mock_ic.is_aborted = False
  mock_ic.is_resumable = True
  mock_ic.branch = None
  mock_ic.agent.name = 'agent'
  mock_ic.should_pause_invocation.return_value = False

  prepared_1 = _prepared_call_with_snapshot('call-1')
  prepared_1.function_call = types.FunctionCall(
      name='fast', id='call-1', args={}
  )
  prepared_1.tool = BaseTool(name='fast', description='desc')
  prepared_2 = _prepared_call_with_snapshot('call-2')
  prepared_2.function_call = types.FunctionCall(
      name='slow', id='call-2', args={}
  )
  prepared_2.tool = BaseTool(name='slow', description='desc')

  fast_event = _response_event('fast', state_delta={'saved': True})
  fast_event.content.parts[0].function_response.id = 'call-1'
  slow_event = _response_event('slow', state_delta={'finished': True})
  slow_event.content.parts[0].function_response.id = 'call-2'

  fast_runs = 0
  slow_runs = 0

  async def run_one(prepared: PreparedFunctionCall) -> Event | None:
    nonlocal fast_runs, slow_runs
    if prepared is prepared_1:
      fast_runs += 1
      return fast_event
    slow_runs += 1
    await asyncio.sleep(0)
    if slow_runs == 1:
      raise NodeInterruptedError()
    return slow_event

  async def fake_handle_function_calls(ic, fc_event, tools_dict):
    call_ids = {fc.id for fc in fc_event.get_function_calls()}
    active_prepared = [
        p
        for p in (prepared_1, prepared_2)
        if not call_ids or p.function_call.id in call_ids
    ]
    return await _batch_tool_executor.execute_prepared_function_calls(
        ic, active_prepared, call_executor=run_one
    )

  llm_request = mock.MagicMock()
  llm_request.tools_dict = {'fast': prepared_1.tool, 'slow': prepared_2.tool}
  fc_event = Event(
      invocation_id='inv-1',
      author='agent',
      content=types.Content(
          role='model',
          parts=[
              types.Part(function_call=prepared_1.function_call),
              types.Part(function_call=prepared_2.function_call),
          ],
      ),
  )

  # Act / Assert - Turn 1: fast completes and is yielded before NodeInterruptedError.
  emitted: list[Event] = []
  with mock.patch(
      'google.adk.flows.llm_flows.functions.handle_function_calls_async',
      side_effect=fake_handle_function_calls,
  ):
    with pytest.raises(NodeInterruptedError):
      async for (
          ev
      ) in _function_call_postprocessor.postprocess_handle_function_calls_async(
          mock_ic, fc_event, llm_request
      ):
        emitted.append(ev)

    assert [ev.id for ev in emitted] == [fast_event.id]
    assert emitted[0].actions.state_delta == {'saved': True}
    assert fast_runs == 1
    assert slow_runs == 1

    # Turn 2: resume replays only slow (call-2) without re-running fast (call-1).
    sub_reply = Event(
        invocation_id='inv-1',
        author='user',
        branch='agent.slow@call-2',
        content=types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id='sub-1',
                        name='adk_request_input',
                        response={'answer': 'ok'},
                    )
                )
            ],
        ),
    )
    mock_ic._get_events.return_value = [fc_event, *emitted, sub_reply]
    decision = decide_step_resume(mock_ic, llm_request.tools_dict)
    assert decision.action is ResumeAction.REPLAY_CALLS
    assert [fc.id for fc in decision.replay_event().get_function_calls()] == [
        'call-2'
    ]

    turn2_emitted: list[Event] = []
    async for (
        ev
    ) in _function_call_postprocessor.postprocess_handle_function_calls_async(
        mock_ic, decision.replay_event(), llm_request
    ):
      turn2_emitted.append(ev)

  assert [ev.id for ev in turn2_emitted] == [slow_event.id]
  assert fast_runs == 1
  assert slow_runs == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('pausing_call_first', [True, False])
@pytest.mark.parametrize('is_resumable', [True, False])
async def test_pausing_call_does_not_make_parallel_sibling_run_twice(
    is_resumable: bool, pausing_call_first: bool
) -> None:
  """A sibling of a call that pauses for input finishes and runs only once."""
  debits = []

  @node(rerun_on_resume=True)
  async def approve(ctx: Context):
    """Asks a human for approval."""
    if 'approval' not in ctx.resume_inputs:
      yield RequestInput(interrupt_id='approval', message='Approve?')
      return
    yield Event(output='approved')

  async def transfer() -> str:
    """Moves money."""
    debits.append('debit')
    # Still running when `approve` pauses.
    await asyncio.sleep(0.1)
    return 'sent'

  calls = [
      types.Part.from_function_call(name=name, args={})
      for name in ('approve', 'transfer')
  ]
  if not pausing_call_first:
    calls.reverse()
  model = testing_utils.MockModel.create(responses=[calls, 'done'])
  app = App(
      name='test_app',
      root_agent=LlmAgent(name='agent', model=model, tools=[approve, transfer]),
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  paused = await runner.run_async(testing_utils.get_user_content('go'))
  resumed = await runner.run_async(
      testing_utils.UserContent(
          create_request_input_response('approval', {'approved': True})
      )
  )

  assert debits == ['debit']
  assert [r.name for e in paused for r in e.get_function_responses()] == [
      'transfer'
  ]
  assert [r.name for e in resumed for r in e.get_function_responses()] == [
      'approve'
  ]


@pytest.mark.asyncio
async def test_handle_function_calls_live_compat_wrapper() -> None:
  mock_context = mock.MagicMock()
  mock_event = mock.MagicMock()
  mock_tools = {'tool': mock.MagicMock()}
  mock_result = mock.MagicMock()

  with mock.patch(
      'google.adk.flows.llm_flows.tools._live_caller.handle_function_calls_live',
      new_callable=mock.AsyncMock,
      return_value=mock_result,
  ) as mock_handle:
    with pytest.warns(DeprecationWarning, match='handle_function_calls_live'):
      res = await _batch_tool_executor.handle_function_calls_live(
          mock_context, mock_event, mock_tools
      )
    assert res is mock_result
    mock_handle.assert_awaited_once_with(
        invocation_context=mock_context,
        function_call_event=mock_event,
        tools_dict=mock_tools,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('with_abort_state', [False, True])
async def test_spec_mock_invocation_context_without_live_request_queue(
    with_abort_state: bool,
) -> None:
  """Mock(spec=InvocationContext) without Pydantic fields works in batch executor."""
  mock_ic = mock.MagicMock(spec=InvocationContext)
  mock_ic.agent = LlmAgent(name='agent')
  mock_ic.invocation_id = 'inv-1'
  mock_ic.branch = None
  mock_ic.session = mock.MagicMock()
  mock_ic.session.state = {}
  mock_ic.plugin_manager = mock.AsyncMock()
  mock_ic.plugin_manager.run_before_tool_callback.return_value = None
  mock_ic.plugin_manager.run_after_tool_callback.return_value = None
  mock_ic.run_config = None
  if with_abort_state:
    mock_ic._abort_state = _AbortState()

  def ping() -> dict[str, str]:
    return {'status': 'ok'}

  tool = FunctionTool(ping)
  call = types.FunctionCall(name='ping', id='call-1', args={})

  response_event = await _batch_tool_executor.handle_function_call_list_async(
      mock_ic, [call], {'ping': tool}
  )

  assert response_event is not None
  responses = response_event.get_function_responses()
  assert [r.name for r in responses] == ['ping']
  assert (
      _batch_tool_executor.pop_plain_response_event(mock_ic, response_event)
      is response_event
  )

  async def _returns_event() -> Event:
    return response_event

  task = asyncio.create_task(_returns_event())
  await task
  kept = _batch_tool_executor._keep_completed_responses(mock_ic, [task])
  assert kept is response_event


@pytest.mark.asyncio
async def test_plain_mock_invocation_context_treats_live_queue_as_present() -> (
    None
):
  """Unspec'd MagicMock() treats auto-created live_request_queue as non-None."""
  mock_ic = mock.MagicMock()
  plain_event = _response_event('ping')

  assert (
      _batch_tool_executor.pop_plain_response_event(mock_ic, plain_event)
      is None
  )

  async def _returns_event() -> Event:
    return plain_event

  task = asyncio.create_task(_returns_event())
  await task
  assert _batch_tool_executor._keep_completed_responses(mock_ic, [task]) is None
