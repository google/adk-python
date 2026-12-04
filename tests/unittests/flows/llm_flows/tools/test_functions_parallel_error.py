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
from contextlib import aclosing
from typing import Any

from google.adk.agents.llm_agent import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.events.event import Event
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .... import testing_utils


def function_call(function_call_id, name, args: dict[str, Any]) -> types.Part:
  part = types.Part.from_function_call(name=name, args=args)
  part.function_call.id = function_call_id
  return part


@pytest.mark.asyncio
async def test_parallel_function_call_error_fail_fast():
  id_1 = 'id_1'
  id_2 = 'id_2'
  responses = [
      [
          function_call(id_1, 'fail_tool', {}),
          function_call(id_2, 'sleep_tool', {}),
      ],
      [
          types.Part.from_text(text='final response'),
      ],
  ]

  mock_model = testing_utils.MockModel.create(responses=responses)

  fail_called = False
  sleep_started = False
  sleep_completed = False
  sleep_cancelled = False

  async def fail_tool(tool_context: ToolContext) -> str:
    nonlocal fail_called
    fail_called = True
    raise ValueError('Tool failed intentionally')

  async def sleep_tool(tool_context: ToolContext) -> str:
    nonlocal sleep_started, sleep_completed, sleep_cancelled
    sleep_started = True
    try:
      await asyncio.sleep(10)  # Sleep long enough to be cancelled
      sleep_completed = True
      return 'Tool succeeded'
    except asyncio.CancelledError:
      sleep_cancelled = True
      raise

  agent = Agent(
      name='root_agent',
      model=mock_model,
      tools=[fail_tool, sleep_tool],
  )

  runner = testing_utils.InMemoryRunner(agent)

  with pytest.raises(ValueError, match='Tool failed intentionally'):
    await runner.run_async(
        new_message=types.Content(parts=[types.Part(text='test')]),
    )

  assert fail_called
  assert sleep_started
  assert not sleep_completed
  assert sleep_cancelled


def _parallel_tool_responses() -> list[list[types.Part]]:
  return [
      [
          function_call('id_1', 'stopper', {}),
          function_call('id_2', 'sibling', {}),
      ],
      [
          types.Part.from_text(text='final response'),
      ],
  ]


async def _run_parallel_child_cancel(
    stopper,
    sibling,
    execution: str = 'run_async',
    after_tool_callback=None,
) -> list[Event]:
  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(
          responses=_parallel_tool_responses()
      ),
      tools=[stopper, sibling],
      after_tool_callback=after_tool_callback,
  )
  runner = testing_utils.InMemoryRunner(agent, check_invariants=False)
  session = runner.session
  user_message = types.Content(role='user', parts=[types.Part(text='test')])
  # Runner swallows CancelledError at root-task cleanup so the caller is
  # not itself cancelled; the invariant is that sibling tools are torn down
  # before that iterator returns.
  streaming_mode = (
      StreamingMode.SSE if execution == 'sse' else StreamingMode.NONE
  )
  yielded = []
  async with aclosing(
      runner.runner.run_async(
          user_id=session.user_id,
          session_id=session.id,
          new_message=user_message,
          run_config=RunConfig(streaming_mode=streaming_mode),
      )
  ) as agen:
    async for event in agen:
      yielded.append(event)
  return yielded


_EXECUTIONS = [
    pytest.param('run_async', id='run-async'),
    pytest.param('sse', id='run-async-sse'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('execution', _EXECUTIONS)
async def test_parallel_function_call_cancels_siblings_on_cancelled_error(
    execution: str,
) -> None:
  """A tool that raises CancelledError cancels unfinished sibling tools."""
  started = asyncio.Event()
  release = asyncio.Event()
  sibling_task = None
  sibling_completed = False
  sibling_cancelled = False

  async def stopper(tool_context: ToolContext) -> str:
    await started.wait()
    raise asyncio.CancelledError()

  async def sibling(tool_context: ToolContext) -> str:
    nonlocal sibling_task, sibling_completed, sibling_cancelled
    sibling_task = asyncio.current_task()
    started.set()
    try:
      await release.wait()
      sibling_completed = True
      return 'ok'
    except asyncio.CancelledError:
      sibling_cancelled = True
      raise

  await _run_parallel_child_cancel(stopper, sibling, execution=execution)

  pending = sibling_task is not None and not sibling_task.done()
  release.set()
  if sibling_task is not None:
    await asyncio.gather(sibling_task, return_exceptions=True)

  assert sibling_task is not None
  assert sibling_cancelled
  assert not sibling_completed
  assert not pending


@pytest.mark.asyncio
@pytest.mark.parametrize('execution', _EXECUTIONS)
async def test_parallel_child_cancel_does_not_yield_completed_responses(
    execution: str,
) -> None:
  """A child cancellation yields no completed sibling response.

  A tool whose after-tool callback cancels itself makes the batch raise
  CancelledError, and the ordinary postprocessor lets it propagate
  without yielding the sibling that already finished: the sibling's
  response is recovered only in the confirmation flow, where a retried
  approval must not run it again. The runner swallows the cancellation
  as before.
  """

  async def stopper(tool_context: ToolContext) -> dict:
    return {'done': 'stopper'}

  async def sibling(tool_context: ToolContext) -> dict:
    return {'done': 'sibling'}

  async def after_tool(tool, args, tool_context, tool_response) -> None:
    if tool.name == 'stopper':
      raise asyncio.CancelledError()

  yielded = await _run_parallel_child_cancel(
      stopper, sibling, execution=execution, after_tool_callback=after_tool
  )

  responded = {
      response.name
      for event in yielded
      for response in event.get_function_responses()
  }
  assert responded == set()


@pytest.mark.asyncio
@pytest.mark.parametrize('execution', _EXECUTIONS)
async def test_parallel_function_call_cancels_siblings_when_tool_cancels_itself(
    execution: str,
) -> None:
  """A tool that cancels its own task cancels unfinished sibling tools."""
  started = asyncio.Event()
  release = asyncio.Event()
  sibling_task = None
  sibling_completed = False
  sibling_cancelled = False

  async def stopper(tool_context: ToolContext) -> str:
    await started.wait()
    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    await asyncio.sleep(0)
    return 'should not reach'

  async def sibling(tool_context: ToolContext) -> str:
    nonlocal sibling_task, sibling_completed, sibling_cancelled
    sibling_task = asyncio.current_task()
    started.set()
    try:
      await release.wait()
      sibling_completed = True
      return 'ok'
    except asyncio.CancelledError:
      sibling_cancelled = True
      raise

  await _run_parallel_child_cancel(stopper, sibling, execution=execution)

  pending = sibling_task is not None and not sibling_task.done()
  release.set()
  if sibling_task is not None:
    await asyncio.gather(sibling_task, return_exceptions=True)

  assert sibling_task is not None
  assert sibling_cancelled
  assert not sibling_completed
  assert not pending
