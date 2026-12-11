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

import asyncio

from google.adk.agents.llm_agent import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.tools.background_agent_tool import BackgroundAgentTool
from google.adk.tools.background_agent_tool import BackgroundTaskManager
from google.adk.tools.background_agent_tool import run_with_background_tasks
from google.genai import types
import pytest

from .. import testing_utils


def _user_message(text: str) -> types.Content:
  return types.Content(role='user', parts=[types.Part(text=text)])


def _event_text(event) -> str:
  if not event.content or not event.content.parts:
    return ''
  return ''.join(p.text or '' for p in event.content.parts)


def _build(gate: asyncio.Event, child_error: Exception | None = None):
  """Builds a parent that launches a child blocked on ``gate``."""

  async def slow_work() -> str:
    await gate.wait()
    return 'ok'

  if child_error is None:
    child_model = testing_utils.MockModel.create(
        responses=[
            types.Part.from_function_call(name='slow_work', args={}),
            'child result: 42',
        ]
    )
    child_tools = [slow_work]
  else:
    child_model = testing_utils.MockModel.create(
        responses=[], error=child_error
    )
    child_tools = []
  child = LlmAgent(
      name='child',
      description='Does slow work.',
      model=child_model,
      tools=child_tools,
  )

  parent_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='child', args={'request': 'go'}),
          'launched, waiting',
          'the child said it is done',
      ]
  )
  manager = BackgroundTaskManager()
  parent = LlmAgent(
      name='parent',
      model=parent_model,
      tools=[BackgroundAgentTool(child, manager=manager)],
  )
  return parent, parent_model, manager


async def _start_session(runner: InMemoryRunner):
  session = await runner.session_service.create_session(
      app_name=runner.app_name, user_id='u'
  )
  return session.id


@pytest.mark.asyncio
async def test_parent_turn_ends_while_child_is_still_running():
  gate = asyncio.Event()
  parent, _, manager = _build(gate)
  runner = InMemoryRunner(agent=parent)
  session_id = await _start_session(runner)

  pending_when_parent_spoke = None
  async for event in run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session_id,
      new_message=_user_message('start'),
  ):
    if _event_text(event) == 'launched, waiting':
      # The child is blocked on the gate: the parent finished its turn
      # without waiting for it.
      pending_when_parent_spoke = manager.pending
      assert not gate.is_set()
      gate.set()

  assert pending_when_parent_spoke == 1
  assert manager.pending == 0


@pytest.mark.asyncio
async def test_result_reaches_parent_as_a_new_turn():
  gate = asyncio.Event()
  parent, parent_model, manager = _build(gate)
  runner = InMemoryRunner(agent=parent)
  session_id = await _start_session(runner)

  texts = []
  async for event in run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session_id,
      new_message=_user_message('start'),
  ):
    texts.append(_event_text(event))
    if _event_text(event) == 'launched, waiting':
      gate.set()

  assert texts[-1] == 'the child said it is done'
  # The last request the parent model saw contains the notification.
  last_request = parent_model.requests[-1]
  contents = ' '.join(
      p.text or '' for c in last_request.contents for p in c.parts or []
  )
  assert '<task-notification task_id="child-1" agent="child"' in contents
  assert 'status="completed"' in contents
  assert 'child result: 42' in contents


@pytest.mark.asyncio
async def test_launch_returns_task_id_immediately():
  gate = asyncio.Event()
  parent, _, manager = _build(gate)
  runner = InMemoryRunner(agent=parent)
  session_id = await _start_session(runner)

  responses = []
  async for event in run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session_id,
      new_message=_user_message('start'),
  ):
    for part in (event.content.parts if event.content else []) or []:
      if part.function_response:
        responses.append(part.function_response.response)
    if _event_text(event) == 'launched, waiting':
      gate.set()

  assert responses == [{'status': 'launched', 'task_id': 'child-1'}]


@pytest.mark.asyncio
async def test_failed_child_is_reported_as_failed():
  gate = asyncio.Event()
  parent, parent_model, manager = _build(
      gate, child_error=RuntimeError('model exploded')
  )
  runner = InMemoryRunner(agent=parent)
  session_id = await _start_session(runner)

  async for _ in run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session_id,
      new_message=_user_message('start'),
  ):
    pass

  contents = ' '.join(
      p.text or ''
      for c in parent_model.requests[-1].contents
      for p in c.parts or []
  )
  assert 'status="failed"' in contents
  assert 'model exploded' in contents


@pytest.mark.asyncio
async def test_breaking_out_cancels_running_children():
  gate = asyncio.Event()  # never set
  parent, _, manager = _build(gate)
  runner = InMemoryRunner(agent=parent)
  session_id = await _start_session(runner)

  agen = run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session_id,
      new_message=_user_message('start'),
  )
  async for event in agen:
    if _event_text(event) == 'launched, waiting':
      assert manager.pending == 1
      break
  await agen.aclose()

  assert manager.pending == 0


@pytest.mark.asyncio
async def test_manager_next_result_without_pending_raises():
  manager = BackgroundTaskManager()
  with pytest.raises(RuntimeError):
    await manager.next_result()


@pytest.mark.asyncio
async def test_manager_collects_results_in_finish_order():
  manager = BackgroundTaskManager()

  async def work(delay: float, value: str) -> str:
    await asyncio.sleep(delay)
    return value

  manager.launch('slow', work(0.05, 'slow-out'))
  manager.launch('fast', work(0.0, 'fast-out'))
  assert manager.pending == 2

  first = await manager.next_result()
  second = await manager.next_result()

  assert (first.agent_name, first.output) == ('fast', 'fast-out')
  assert (second.agent_name, second.output) == ('slow', 'slow-out')
  assert manager.pending == 0


def _contents_text(request) -> str:
  return ' '.join(p.text or '' for c in request.contents for p in c.parts or [])


async def _collect(runner, manager, session_id, text='start'):
  events = []
  async for event in run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session_id,
      new_message=_user_message(text),
  ):
    events.append(event)
  return events


def _follow_up_setup():
  child_model = testing_utils.MockModel.create(
      responses=['the secret is 7319', 'it was 7319']
  )
  child = LlmAgent(
      name='child', description='Knows a secret.', model=child_model
  )
  parent_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='child', args={'request': 'go'}),
          'asked the child',
          types.Part.from_function_call(
              name='child',
              args={'request': 'what was the secret?', 'task_id': 'child-1'},
          ),
          'asked again',
          'the child remembered 7319',
      ]
  )
  manager = BackgroundTaskManager()
  parent = LlmAgent(
      name='parent',
      model=parent_model,
      tools=[BackgroundAgentTool(child, manager=manager)],
  )
  return parent, parent_model, child_model, manager


@pytest.mark.asyncio
async def test_follow_up_replays_the_earlier_exchange_to_the_child():
  parent, parent_model, child_model, manager = _follow_up_setup()
  runner = InMemoryRunner(agent=parent)
  session_id = await _start_session(runner)

  events = await _collect(runner, manager, session_id)

  assert _event_text(events[-1]) == 'the child remembered 7319'
  second_prompt = _contents_text(child_model.requests[-1])
  assert 'Request 1: go' in second_prompt
  assert 'Your answer 1: the secret is 7319' in second_prompt
  assert 'New request: what was the secret?' in second_prompt
  # The result of the follow-up reached the parent under the same task id.
  notification = _contents_text(parent_model.requests[-1])
  assert 'task_id="child-1"' in notification
  assert 'it was 7319' in notification
  assert manager.pending == 0


@pytest.mark.asyncio
async def test_follow_up_to_a_running_task_is_refused():
  gate = asyncio.Event()
  parent, _, manager = _build(gate)
  tool = parent.tools[0]
  runner = InMemoryRunner(agent=parent)
  session_id = await _start_session(runner)

  agen = run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session_id,
      new_message=_user_message('start'),
  )
  async for event in agen:
    if _event_text(event) == 'launched, waiting':
      assert manager.is_running('child-1')
      result = await tool.run_async(
          args={'request': 'again', 'task_id': 'child-1'},
          tool_context=None,
      )
      break
  await agen.aclose()

  assert result['status'] == 'error'
  assert 'still running' in result['error']


@pytest.mark.asyncio
async def test_follow_up_to_an_unknown_task_is_refused():
  parent, _, _, manager = _follow_up_setup()
  tool = parent.tools[0]

  result = await tool.run_async(
      args={'request': 'again', 'task_id': 'child-9'}, tool_context=None
  )
  other_agent = await tool.run_async(
      args={'request': 'again', 'task_id': 'someone-else-1'},
      tool_context=None,
  )

  assert result['status'] == 'error'
  assert 'No finished task' in result['error']
  assert other_agent['status'] == 'error'
  assert manager.pending == 0


def test_declaration_offers_an_optional_task_id():
  _, _, _, manager = _follow_up_setup()
  child = LlmAgent(
      name='child',
      description='d',
      model=testing_utils.MockModel.create(['x']),
  )
  declaration = BackgroundAgentTool(child, manager=manager)._get_declaration()

  schema = declaration.parameters_json_schema or declaration.parameters
  properties = (
      schema['properties'] if isinstance(schema, dict) else schema.properties
  )
  assert 'task_id' in properties
  assert 'request' in properties
  assert 'task_id' in declaration.description


def test_manager_history_keeps_completed_runs_in_order():
  async def run():
    manager = BackgroundTaskManager()

    async def work(value):
      return value

    tid = manager.launch('a', work('one'), request='first')
    await manager.next_result()
    manager.launch('a', work('two'), task_id=tid, request='second')
    await manager.next_result()
    return manager.history(tid)

  assert asyncio.run(run()) == [('first', 'one'), ('second', 'two')]


async def _drive(runner, session_id, gate=None, text='start'):
  """Iterates ``runner.run_async`` and returns the texts of the events."""
  texts = []
  async for event in runner.run_async(
      user_id='u', session_id=session_id, new_message=_user_message(text)
  ):
    texts.append(_event_text(event))
    if gate is not None and _event_text(event) == 'launched, waiting':
      gate.set()
  return texts


@pytest.mark.asyncio
async def test_runner_wakes_the_parent_without_the_helper():
  gate = asyncio.Event()
  parent, parent_model, manager = _build(gate)
  runner = InMemoryRunner(agent=parent, background_task_manager=manager)
  session_id = await _start_session(runner)

  texts = await _drive(runner, session_id, gate)

  assert texts[-1] == 'the child said it is done'
  assert 'child result: 42' in _contents_text(parent_model.requests[-1])
  assert manager.pending == 0


@pytest.mark.asyncio
async def test_runner_first_turn_does_not_wait_for_the_child():
  gate = asyncio.Event()
  parent, _, manager = _build(gate)
  runner = InMemoryRunner(agent=parent, background_task_manager=manager)
  session_id = await _start_session(runner)

  agen = runner.run_async(
      user_id='u', session_id=session_id, new_message=_user_message('start')
  )
  async for event in agen:
    if _event_text(event) == 'launched, waiting':
      # The child is still blocked, yet the parent already spoke.
      assert manager.is_running('child-1')
      assert not gate.is_set()
      break
  await agen.aclose()

  # Closing the iteration cancels the child of this session.
  assert manager.pending == 0
  assert not manager.is_running('child-1')


@pytest.mark.asyncio
async def test_runner_without_a_manager_behaves_as_before():
  gate = asyncio.Event()
  parent, _, manager = _build(gate)
  runner = InMemoryRunner(agent=parent)  # no background_task_manager
  session_id = await _start_session(runner)

  texts = await _drive(runner, session_id)

  assert texts[-1] == 'launched, waiting'
  # Nothing woke the parent: the child is still running.
  assert manager.pending == 1
  await manager.cancel_all(('u', session_id))


@pytest.mark.asyncio
async def test_results_are_delivered_only_to_the_session_that_launched_them():
  manager = BackgroundTaskManager()

  async def work(value):
    return value

  a = ('u', 'session-a')
  b = ('u', 'session-b')
  manager.launch('x', work('for a'), session_key=a)
  manager.launch('x', work('for b'), session_key=b)

  assert manager.pending_in(a) == 1
  assert manager.pending_in(b) == 1
  assert (await manager.next_result(b)).output == 'for b'
  assert manager.pending_in(a) == 1
  assert (await manager.next_result(a)).output == 'for a'
  with pytest.raises(RuntimeError):
    await manager.next_result(a)


@pytest.mark.asyncio
async def test_cancel_all_only_touches_one_session():
  manager = BackgroundTaskManager()
  never = asyncio.Event()

  async def wait():
    await never.wait()

  a = ('u', 'session-a')
  b = ('u', 'session-b')
  id_a = manager.launch('x', wait(), session_key=a)
  id_b = manager.launch('x', wait(), session_key=b)

  await manager.cancel_all(a)

  assert not manager.is_running(id_a)
  assert manager.is_running(id_b)
  assert manager.pending_in(a) == 0
  assert manager.pending_in(b) == 1
  await manager.cancel_all(b)


@pytest.mark.asyncio
async def test_abort_signal_stops_the_wait_for_background_tasks():
  from google.adk.tools.background_agent_tool import run_until_idle

  manager = BackgroundTaskManager()
  never = asyncio.Event()
  abort = asyncio.Event()

  async def wait():
    await never.wait()

  async def run_once(*, user_id, session_id, new_message, **kwargs):
    manager.launch('x', wait(), session_key=(user_id, session_id))
    abort.set()
    return
    yield  # pylint: disable=unreachable

  events = [
      e
      async for e in run_until_idle(
          run_once,
          manager,
          user_id='u',
          session_id='s',
          new_message=_user_message('go'),
          abort_signal=abort,
      )
  ]

  assert events == []
  assert manager.pending == 0
