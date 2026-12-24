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

"""Tests that a live agent stops its background tools when its run ends.

Live mode runs two kinds of tools as background tasks that outlive the model
turn that started them: streaming tools and non-blocking tools. Both belong to
the agent run that started them, and both stop when it ends -- including when
it ends by handing off to another agent, which is when the next agent takes
over the live request queue they write to.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from contextlib import asynccontextmanager
from typing import Any
from typing import AsyncGenerator
from typing import Callable
from unittest import mock

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.events.event import Event
from google.adk.flows.llm_flows import base_llm_flow
from google.adk.flows.llm_flows import functions
from google.adk.live import _flow_utils
from google.adk.live import _live_llm_flow
from google.adk.live import LiveRequestQueue
from google.adk.live._active_background_tool import ActiveBackgroundTool
from google.adk.live._active_streaming_tool import ActiveStreamingTool
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest
from websockets.exceptions import ConnectionClosed

from .. import testing_utils

_MONITOR = 'monitor'
_MAX_EVENTS = 50
# Slow enough that a monitor left running is unmistakable, yet quick enough
# that a turn produces only a handful of ticks before it ends.
_TICK_SECONDS = 0.1


def _call(name: str) -> LlmResponse:
  """A model turn that calls ``name`` with no arguments."""
  return LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part.from_function_call(name=name, args={})],
      ),
      turn_complete=False,
  )


async def _run_live_turn(
    tools: list[Any],
    *,
    calls: list[str],
    stop_when: Callable[[list[Event]], bool] | None = None,
    timeout: float = 5.0,
) -> tuple[list[Event], bool]:
  """Runs a live turn in which the model makes ``calls``, in order.

  Returns the events the caller saw and whether the stream ended on its own.
  It does not end on its own if ``stop_when`` asked to stop early, or if the
  turn is still producing events once ``timeout`` elapses.
  """
  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([_call(name) for name in calls]),
      tools=tools,
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(app_name='app', agent=agent, session_service=session_service)
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )

  events: list[Event] = []
  ended = False

  async def _consume() -> None:
    nonlocal ended
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        events.append(event)
        if len(events) >= _MAX_EVENTS or (stop_when and stop_when(events)):
          return
      ended = True

  try:
    await asyncio.wait_for(_consume(), timeout=timeout)
  except asyncio.TimeoutError:
    pass
  # Let the teardown that the generator's closure kicked off finish.
  for _ in range(10):
    await asyncio.sleep(0)
  return events, ended


def _task_completed() -> str:
  """The signal a live agent uses to end its own turn."""
  return 'done'


@pytest.mark.asyncio
async def test_teardown_empties_the_registry(
    monkeypatch: pytest.MonkeyPatch,
):
  """The registry keeps no tool of a run that is over.

  Tools that stop on request retire themselves, so this uses two that refuse
  to: what is left behind is exactly what teardown has to sweep up.
  """
  monkeypatch.setattr(_flow_utils, '_TOOL_SHUTDOWN_TIMEOUT_SECONDS', 0.05)

  def refuses_to_stop() -> Any:
    """Ignores the first cancellation; honors the second, so this test ends."""
    swallowed = False

    async def run() -> None:
      nonlocal swallowed
      while True:
        try:
          await asyncio.sleep(0.01)
        except asyncio.CancelledError:
          if swallowed:
            raise
          swallowed = True

    return run()

  streaming_task = asyncio.create_task(refuses_to_stop())
  non_blocking_task = asyncio.create_task(refuses_to_stop())
  await asyncio.sleep(0)

  invocation_context = await testing_utils.create_invocation_context(
      agent=Agent(name='agent', model=testing_utils.MockModel.create([]))
  )
  invocation_context._add_background_tool(
      ActiveBackgroundTool(
          tool_name=_MONITOR,
          function_call_id='call_1',
          task=streaming_task,
          input_stream=LiveRequestQueue(),
          is_generator=True,
      )
  )
  invocation_context._add_background_tool(
      ActiveBackgroundTool(
          tool_name='lookup',
          function_call_id='call_2',
          task=non_blocking_task,
      )
  )

  await _flow_utils.stop_background_tool_tasks(invocation_context)

  assert not invocation_context._active_background_tools

  # The registry no longer holds them, so this test owns their disposal: a
  # task left pending here would stall the event loop's shutdown.
  for task in (streaming_task, non_blocking_task):
    task.cancel()
  await asyncio.gather(
      streaming_task, non_blocking_task, return_exceptions=True
  )
  assert streaming_task.done() and non_blocking_task.done()


@pytest.mark.asyncio
async def test_teardown_stops_every_parallel_call_of_one_streaming_tool():
  """Teardown cancels every call of a streaming tool, not just the last one.

  Setup: one model turn calls the same streaming tool twice.
  Act: once both calls are running, tear down the live run.
  Assert: both calls are cancelled, and nothing stays registered.
  """
  started_tasks: list[asyncio.Task[Any]] = []
  both_started = asyncio.Event()

  async def monitor(symbol: str) -> AsyncGenerator[str, None]:
    started_tasks.append(asyncio.current_task())
    if len(started_tasks) == 2:
      both_started.set()
    yield f'watching {symbol}'
    await asyncio.sleep(100)

  tool = FunctionTool(func=monitor)
  agent = Agent(
      name='agent', model=testing_utils.MockModel.create([]), tools=[tool]
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name=tool.name, args={'symbol': symbol}, id=f'fc_{symbol}'
                  )
              )
              for symbol in ('GOOG', 'AAPL')
          ],
      ),
  )

  try:
    await functions.handle_function_calls_live(
        invocation_context, event, {tool.name: tool}
    )
    await asyncio.wait_for(both_started.wait(), timeout=5)

    await _flow_utils.stop_background_tool_tasks(invocation_context)

    assert [task.done() for task in started_tasks] == [True, True]
    assert not invocation_context._active_background_tools
  finally:
    for task in started_tasks:
      task.cancel()
    await asyncio.gather(*started_tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_streaming_tool_stops_when_its_agent_hands_off():
  """A handoff ends the agent's run, so its background tools end with it.

  The sub agent takes over the live request queue: a tool still running for
  the previous agent would push function responses at a model that never
  called it.
  """
  tasks: list[asyncio.Task[Any]] = []
  ticks = 0
  seen_by_sub_agent: dict[str, Any] = {}

  async def monitor() -> AsyncGenerator[Any, None]:
    nonlocal ticks
    tasks.append(asyncio.current_task())
    while True:
      ticks += 1
      yield {'tick': ticks}
      await asyncio.sleep(_TICK_SECONDS)

  def report() -> str:
    """Records, from inside the sub agent, what the handoff left running."""
    seen_by_sub_agent['monitor_stopped'] = tasks[0].done()
    seen_by_sub_agent['ticks'] = ticks
    return 'reported'

  sub_agent = Agent(
      name='sub_agent',
      model=testing_utils.MockModel.create([_call('report')]),
      tools=[report],
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([
          _call(_MONITOR),
          LlmResponse(
              content=types.Content(
                  role='model',
                  parts=[
                      types.Part.from_function_call(
                          name='transfer_to_agent',
                          args={'agent_name': 'sub_agent'},
                      )
                  ],
              ),
              turn_complete=False,
          ),
      ]),
      tools=[monitor],
      sub_agents=[sub_agent],
  )

  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(
      app_name='app', agent=root_agent, session_service=session_service
  )
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      seen = 0
      async for _ in agen:
        seen += 1
        # Stop once the sub agent has run, or the replaying mock loops.
        if 'monitor_stopped' in seen_by_sub_agent or seen >= _MAX_EVENTS:
          return

  try:
    await asyncio.wait_for(_consume(), timeout=10.0)
  except asyncio.TimeoutError:
    pass

  assert seen_by_sub_agent.get('monitor_stopped'), (
      'the monitor was still running while the sub agent held the live'
      ' request queue'
  )
  # It stopped at the handoff, not merely by the end of the session.
  await asyncio.sleep(_TICK_SECONDS * 3)
  assert ticks == seen_by_sub_agent['ticks']


@pytest.mark.asyncio
async def test_handoff_stops_feeding_the_stopped_tools_stream():
  """A stopped tool's stream is dropped, not left collecting live input.

  ``send_to_model`` duplicates every live request into each registered
  stream, so an entry left behind after the tool is gone grows for the rest of
  the session -- one entry per audio chunk the user speaks.
  """
  contexts: list[InvocationContext] = []
  handed_off = asyncio.Event()

  async def monitor(
      tool_context: ToolContext, input_stream: LiveRequestQueue
  ) -> AsyncGenerator[Any, None]:
    # Declaring `input_stream` is what gets this tool a dedicated queue.
    contexts.append(tool_context._invocation_context)
    while True:
      await input_stream.get()
      yield {'saw': 'input'}

  def report() -> str:
    handed_off.set()
    return 'sub agent is live'

  sub_agent = Agent(
      name='sub_agent',
      model=testing_utils.MockModel.create([_call('report')]),
      tools=[report],
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([
          _call(_MONITOR),
          LlmResponse(
              content=types.Content(
                  role='model',
                  parts=[
                      types.Part.from_function_call(
                          name='transfer_to_agent',
                          args={'agent_name': 'sub_agent'},
                      )
                  ],
              ),
              turn_complete=False,
          ),
      ]),
      tools=[monitor],
      sub_agents=[sub_agent],
  )

  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(
      app_name='app', agent=root_agent, session_service=session_service
  )
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      seen = 0
      async for _ in agen:
        seen += 1
        if handed_off.is_set():
          # The user keeps talking while the sub agent is in charge.
          for _ in range(25):
            live_request_queue.send_realtime(
                types.Blob(data=b'...', mime_type='audio/pcm')
            )
            await asyncio.sleep(0.005)
          return
        if seen >= _MAX_EVENTS:
          return

  try:
    await asyncio.wait_for(_consume(), timeout=10.0)
  except asyncio.TimeoutError:
    pass

  assert not any(
      active.tool_name == _MONITOR
      for active in (contexts[0]._active_background_tools or {}).values()
  ), (
      'the stopped tool is still registered, so every live request the user'
      ' sends for the rest of the session is copied into its stream'
  )


@pytest.mark.asyncio
async def test_streaming_tool_stops_when_the_live_turn_ends():
  """A streaming tool that never stops on its own is stopped for it."""
  tasks: list[asyncio.Task[Any]] = []
  ticks = 0
  started = asyncio.Event()

  async def monitor() -> AsyncGenerator[Any, None]:
    nonlocal ticks
    tasks.append(asyncio.current_task())
    started.set()
    while True:
      ticks += 1
      yield {'tick': ticks}
      await asyncio.sleep(_TICK_SECONDS)

  async def task_completed() -> str:
    # Ends the turn only once the monitor is up, so the turn cannot end
    # before there is anything to stop.
    await started.wait()
    return _task_completed()

  events, ended = await _run_live_turn(
      [monitor, task_completed], calls=[_MONITOR, 'task_completed']
  )

  assert ended, (
      'the live stream never ended: the streaming tool kept producing after'
      f' the agent turn was over. Saw: {len(events)} events.'
  )
  assert tasks[0].done()
  # And it really is stopped, not merely between ticks.
  ticks_at_the_end = ticks
  await asyncio.sleep(_TICK_SECONDS * 3)
  assert ticks == ticks_at_the_end


@pytest.mark.asyncio
async def test_streaming_tool_stops_when_the_caller_stops_listening():
  """Abandoning the stream stops the tool too, rather than leaking it."""
  tasks: list[asyncio.Task[Any]] = []
  ticks = 0
  started = asyncio.Event()

  async def monitor() -> AsyncGenerator[Any, None]:
    nonlocal ticks
    tasks.append(asyncio.current_task())
    started.set()
    while True:
      ticks += 1
      yield {'tick': ticks}
      await asyncio.sleep(_TICK_SECONDS)

  async def sync() -> str:
    # Answers only once the monitor is up, so the event that makes the caller
    # walk away cannot arrive before there is something to leak.
    await started.wait()
    return 'ok'

  _, ended = await _run_live_turn(
      [monitor, sync],
      calls=[_MONITOR, 'sync'],
      stop_when=lambda _: started.is_set(),
  )

  assert not ended  # The caller walked away mid-stream.
  assert tasks[0].done()
  ticks_at_the_end = ticks
  await asyncio.sleep(_TICK_SECONDS * 3)
  assert ticks == ticks_at_the_end


@pytest.mark.asyncio
async def test_non_blocking_tool_stops_when_the_live_turn_ends():
  """A non-blocking tool's task is cancelled with the invocation."""
  started = asyncio.Event()
  cancelled = asyncio.Event()

  async def slow_lookup() -> str:
    started.set()
    try:
      await asyncio.sleep(30)
    except asyncio.CancelledError:
      cancelled.set()
      raise
    return 'never'

  async def task_completed() -> str:
    await started.wait()
    return _task_completed()

  scheduled = FunctionTool(func=slow_lookup)
  scheduled.response_scheduling = types.FunctionResponseScheduling.SILENT

  _, ended = await _run_live_turn(
      [scheduled, task_completed], calls=['slow_lookup', 'task_completed']
  )

  assert ended
  assert cancelled.is_set()


@pytest.mark.asyncio
async def test_tool_that_returns_once_still_receives_live_input():
  """A tool that reads the user's input and answers once gets that input.

  Reading the live input stream is not tied to yielding several results: a
  tool can watch what the user sends and answer with a single value.
  """
  seen: list[bytes | None] = []

  async def describe_scene(input_stream: LiveRequestQueue) -> dict[str, str]:
    request = await input_stream.get()
    seen.append(request.blob.data if request.blob else None)
    return {'scene': 'described'}

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([_call('describe_scene')]),
      tools=[describe_scene],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(app_name='app', agent=agent, session_service=session_service)
  live_request_queue = LiveRequestQueue()

  events: list[Event] = []

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        events.append(event)
        if event.get_function_calls():
          # The stream carries what the user sends while the tool runs, so
          # this speaks once the call is on its way.
          live_request_queue.send_realtime(
              types.Blob(data=b'what is this', mime_type='audio/pcm')
          )
        if any(
            response.name == 'describe_scene'
            for response in event.get_function_responses()
        ):
          return
        if len(events) >= _MAX_EVENTS:
          return

  try:
    await asyncio.wait_for(_consume(), timeout=10.0)
  except asyncio.TimeoutError:
    pass

  assert seen == [b'what is this']
  assert [
      response.response
      for event in events
      for response in event.get_function_responses()
  ] == [{'scene': 'described'}]


@pytest.mark.asyncio
async def test_finished_tool_stops_receiving_live_input():
  """A tool that has answered no longer collects the user's live input.

  Every live request is copied into each registered stream, so a stream left
  behind after the call finished grows for the rest of the session.
  """
  contexts: list[InvocationContext] = []
  answered = asyncio.Event()

  async def describe_scene(
      tool_context: ToolContext, input_stream: LiveRequestQueue
  ) -> dict[str, str]:
    contexts.append(tool_context._invocation_context)
    await input_stream.get()
    return {'scene': 'described'}

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([_call('describe_scene')]),
      tools=[describe_scene],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(app_name='app', agent=agent, session_service=session_service)
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      seen = 0
      async for event in agen:
        seen += 1
        if event.get_function_calls():
          live_request_queue.send_realtime(
              types.Blob(data=b'what is this', mime_type='audio/pcm')
          )
        if any(
            response.name == 'describe_scene'
            for response in event.get_function_responses()
        ):
          answered.set()
        if answered.is_set():
          # The user keeps talking after the tool has answered.
          for _ in range(25):
            live_request_queue.send_realtime(
                types.Blob(data=b'...', mime_type='audio/pcm')
            )
            await asyncio.sleep(0.005)
          return
        if seen >= _MAX_EVENTS:
          return

  try:
    await asyncio.wait_for(_consume(), timeout=10.0)
  except asyncio.TimeoutError:
    pass

  assert contexts, 'the tool never ran'
  assert not any(
      active.tool_name == 'describe_scene'
      for active in (contexts[0]._active_background_tools or {}).values()
  ), (
      'the finished call is still registered, so every live request the user'
      ' sends for the rest of the session is copied into its stream'
  )


def _late_tool_agents(tool: Any, call_name: str) -> Agent:
  """A root agent that calls ``tool`` and then hands off to a sub agent."""

  def report() -> str:
    """The sub agent's own tool, proving it took over the queue."""
    return 'sub agent is live'

  sub_agent = Agent(
      name='sub_agent',
      model=testing_utils.MockModel.create([_call('report')]),
      tools=[report],
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([
          _call(call_name),
          LlmResponse(
              content=types.Content(
                  role='model',
                  parts=[
                      types.Part.from_function_call(
                          name='transfer_to_agent',
                          args={'agent_name': 'sub_agent'},
                      )
                  ],
              ),
              turn_complete=False,
          ),
      ]),
      tools=[tool],
      sub_agents=[sub_agent],
  )
  return root_agent


async def _handoff_with_background_tool(
    *,
    streaming: bool = False,
) -> tuple[bool, bool, list[str]]:
  """Hands off while a background tool of the root agent is still in flight.

  Returns whether the tool ever started, whether the tool was cancelled
  before the transfer delay began, and the names of the function responses
  that reached the model connection after the transfer event was yielded.
  """
  started = asyncio.Event()
  cancelled = asyncio.Event()
  complete_tool = asyncio.Event()
  transferred = asyncio.Event()
  transfer_delay_done = asyncio.Event()
  cancelled_before_delay = False
  sent: list[tuple[bool, types.Content]] = []

  async def _record_send_content(self, content, *, partial=False) -> None:
    sent.append((transferred.is_set(), content))

  async def late_lookup() -> str:
    started.set()
    try:
      await complete_tool.wait()
    except asyncio.CancelledError:
      cancelled.set()
      raise
    return 'late'

  async def late_stream() -> AsyncGenerator[Any, None]:
    started.set()
    try:
      await complete_tool.wait()
      yield {'late': True}
      await asyncio.Event().wait()
    except asyncio.CancelledError:
      cancelled.set()
      raise

  if streaming:
    tool: Any = late_stream
    call_name = 'late_stream'
  else:
    scheduled = FunctionTool(func=late_lookup)
    scheduled.response_scheduling = types.FunctionResponseScheduling.SILENT
    tool = scheduled
    call_name = 'late_lookup'

  root_agent = _late_tool_agents(tool, call_name)
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(
      app_name='app', agent=root_agent, session_service=session_service
  )
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        if event.actions and event.actions.transfer_to_agent:
          transferred.set()
        if transfer_delay_done.is_set():
          return

  original_sleep = asyncio.sleep

  async def _mock_sleep(delay: float, *args: Any, **kwargs: Any) -> None:
    nonlocal cancelled_before_delay
    if delay == base_llm_flow.DEFAULT_TRANSFER_AGENT_DELAY:
      # Ensure the background tool task has started.
      await started.wait()
      # Record whether the tool was cancelled BEFORE the transfer delay began.
      cancelled_before_delay = cancelled.is_set()
      # Signal the tool to complete if it was not cancelled (as in the unfixed code).
      complete_tool.set()
      # Yield to let any uncancelled tool task run and attempt to send.
      await original_sleep(0)
      transfer_delay_done.set()
      return
    await original_sleep(delay, *args, **kwargs)

  with (
      mock.patch.object(
          testing_utils.MockLlmConnection, '_send_content', _record_send_content
      ),
      mock.patch(
          'google.adk.live._live_llm_flow.asyncio.sleep',
          side_effect=_mock_sleep,
      ),
  ):
    try:
      await asyncio.wait_for(_consume(), timeout=5.0)
    except asyncio.TimeoutError:
      pass

  forwarded = [
      part.function_response.name
      for after_transfer, content in sent
      if after_transfer
      for part in content.parts or []
      if part.function_response
  ]
  return started.is_set(), cancelled_before_delay, forwarded


@pytest.mark.asyncio
async def test_handoff_stops_tools_before_the_transfer_delay():
  """A tool in flight during handoff is cancelled before the transfer delay."""
  started, cancelled_before_delay, forwarded = (
      await _handoff_with_background_tool()
  )

  assert started
  assert (
      cancelled_before_delay
  ), 'background tool task was not cancelled before the transfer delay began'
  assert 'late_lookup' not in forwarded, (
      "the handing-off agent's tool response was forwarded during the transfer"
      ' delay'
  )


@pytest.mark.asyncio
async def test_handoff_stops_streaming_tools_before_the_transfer_delay():
  """A streaming tool in flight during handoff is cancelled before the transfer delay."""
  started, cancelled_before_delay, forwarded = (
      await _handoff_with_background_tool(streaming=True)
  )

  assert started
  assert (
      cancelled_before_delay
  ), 'streaming tool task was not cancelled before the transfer delay began'
  assert (
      'late_stream' not in forwarded
  ), "the handing-off agent's streaming tool yielded during the transfer delay"


@pytest.mark.asyncio
async def test_restart_stops_tools_before_the_restarted_session_connects():
  """A tool running at a restart is cancelled before the session reconnects."""
  started = asyncio.Event()
  cancelled = asyncio.Event()
  restarted = asyncio.Event()
  cancelled_before_restart = False

  async def slow_lookup() -> str:
    started.set()
    try:
      await asyncio.Event().wait()
    except asyncio.CancelledError:
      cancelled.set()
      raise
    return 'late'

  original_connect = testing_utils.MockModel.connect
  connects = 0

  @asynccontextmanager
  async def _connect(
      self: testing_utils.MockModel, llm_request: Any
  ) -> AsyncGenerator[Any, None]:
    nonlocal connects, cancelled_before_restart
    connects += 1
    if connects > 1:
      cancelled_before_restart = cancelled.is_set()
      restarted.set()
      # One response, so the turn sees an event and can stop.
      yield testing_utils.MockLlmConnection([
          LlmResponse(
              content=types.Content(
                  role='model', parts=[types.Part.from_text(text='restarted')]
              )
          )
      ])
      return
    async with original_connect(self, llm_request) as connection:
      yield connection

  original_receive = _live_llm_flow.receive_from_model

  async def _receive_then_restart(
      *args: Any, **kwargs: Any
  ) -> AsyncGenerator[Event, None]:
    async with aclosing(original_receive(*args, **kwargs)) as agen:
      async for event in agen:
        yield event
        if event.get_function_calls():
          # Restart only once the tool is running, so it is in flight.
          await started.wait()
          yield _flow_utils.ReconnectSentinel(
              mode=_flow_utils.ReconnectMode.RESTART
          )
          return

  with (
      mock.patch.object(testing_utils.MockModel, 'connect', _connect),
      mock.patch.object(
          _live_llm_flow, 'receive_from_model', _receive_then_restart
      ),
  ):
    await _run_live_turn(
        [slow_lookup],
        calls=['slow_lookup'],
        stop_when=lambda _: restarted.is_set(),
    )

  assert restarted.is_set(), 'the live session did not restart'
  assert (
      cancelled_before_restart
  ), 'the tool was not cancelled before the restarted session connected'


@pytest.mark.asyncio
async def test_handoff_stops_reading_the_parent_model(
    monkeypatch: pytest.MonkeyPatch,
):
  """The parent's receive stream is not read while the sub agent runs."""
  monkeypatch.setattr(_live_llm_flow, 'DEFAULT_TRANSFER_AGENT_DELAY', 0)
  sub_agent_running = asyncio.Event()
  parent_read = asyncio.Event()

  def report() -> str:
    """The sub agent's own tool, proving it took over the queue."""
    return 'sub agent is live'

  sub_agent = Agent(
      name='sub_agent',
      model=testing_utils.MockModel.create([_call('report')]),
      tools=[report],
  )
  transfer = LlmResponse(
      content=types.Content(
          role='model',
          parts=[
              types.Part.from_function_call(
                  name='transfer_to_agent', args={'agent_name': 'sub_agent'}
              )
          ],
      ),
      turn_complete=False,
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([transfer]),
      sub_agents=[sub_agent],
  )

  class _ParentConnection(testing_utils.MockLlmConnection):

    async def receive(self) -> AsyncGenerator[LlmResponse, None]:
      yield transfer
      # The parent model sends another event once the sub agent is running.
      await sub_agent_running.wait()
      parent_read.set()
      yield LlmResponse(
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='parent')]
          )
      )
      await self._closed.wait()

  original_connect = testing_utils.MockModel.connect

  @asynccontextmanager
  async def _connect(
      self: testing_utils.MockModel, llm_request: Any
  ) -> AsyncGenerator[Any, None]:
    if self is root_agent.model:
      yield _ParentConnection([])
      return
    sub_agent_running.set()
    async with original_connect(self, llm_request) as connection:
      yield connection

  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(
      app_name='app', agent=root_agent, session_service=session_service
  )
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        if event.author == 'sub_agent' and event.get_function_responses():
          return

  monkeypatch.setattr(testing_utils.MockModel, 'connect', _connect)
  await asyncio.wait_for(_consume(), timeout=5.0)

  assert sub_agent_running.is_set()
  assert (
      not parent_read.is_set()
  ), "the parent's receive stream was read while the sub agent ran"


def _blocked_lookup() -> tuple[Callable[..., Any], Callable[..., Any]]:
  """A `lookup` tool that blocks, and a coroutine that lets it finish."""
  release = asyncio.Event()
  lookup_task: asyncio.Task[Any] | None = None

  async def lookup() -> str:
    nonlocal lookup_task
    lookup_task = asyncio.current_task()
    await release.wait()
    return 'found'

  async def finish_lookup() -> None:
    release.set()
    if lookup_task is not None:
      await lookup_task

  return lookup, finish_lookup


@pytest.mark.asyncio
async def test_handoff_saves_responses_of_finished_calls(
    monkeypatch: pytest.MonkeyPatch,
):
  """A call finishing at a handoff still has its response saved."""
  lookup, finish_lookup = _blocked_lookup()
  original_stop = _live_llm_flow.stop_background_tool_tasks

  async def stop(invocation_context: InvocationContext) -> None:
    # The flow has stopped taking responses, so only the drain can save it.
    await finish_lookup()
    await original_stop(invocation_context)

  monkeypatch.setattr(_live_llm_flow, 'stop_background_tool_tasks', stop)
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(
      app_name='app',
      agent=_late_tool_agents(lookup, 'lookup'),
      session_service=session_service,
  )
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )
  names: list[str] = []

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        names.extend(r.name for r in event.get_function_responses())
        if event.author == 'sub_agent' and event.get_function_responses():
          return

  await asyncio.wait_for(_consume(), timeout=5.0)

  assert names == ['transfer_to_agent', 'lookup', 'report']


@pytest.mark.asyncio
async def test_task_completed_saves_responses_of_finished_calls(
    monkeypatch: pytest.MonkeyPatch,
):
  """A call finishing at `task_completed` still has its response saved."""
  lookup, finish_lookup = _blocked_lookup()
  original_sleep = asyncio.sleep

  async def sleep(delay: float, *args: Any, **kwargs: Any) -> None:
    # The flow has stopped taking responses, so only the drain can save it.
    if delay == _live_llm_flow.DEFAULT_TASK_COMPLETION_DELAY:
      await finish_lookup()
    await original_sleep(delay, *args, **kwargs)

  monkeypatch.setattr(_live_llm_flow.asyncio, 'sleep', sleep)

  def task_completed() -> str:
    return _task_completed()

  events, ended = await _run_live_turn(
      [lookup, task_completed], calls=['lookup', 'task_completed']
  )

  assert ended
  assert [r.name for e in events for r in e.get_function_responses()] == [
      'task_completed',
      'lookup',
  ]


@pytest.mark.asyncio
async def test_task_completed_stops_reading_the_model(
    monkeypatch: pytest.MonkeyPatch,
):
  """The receive stream is not read during the task completion delay."""
  monkeypatch.setattr(_live_llm_flow, 'DEFAULT_TASK_COMPLETION_DELAY', 0.05)
  delaying = asyncio.Event()
  read_during_delay = False
  original_sleep = asyncio.sleep

  async def sleep(delay: float, *args: Any, **kwargs: Any) -> None:
    if delay == _live_llm_flow.DEFAULT_TASK_COMPLETION_DELAY:
      delaying.set()
    await original_sleep(delay, *args, **kwargs)

  class _Connection(testing_utils.MockLlmConnection):

    async def receive(self) -> AsyncGenerator[LlmResponse, None]:
      nonlocal read_during_delay
      yield _call('task_completed')
      await delaying.wait()
      read_during_delay = True
      yield LlmResponse(
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='late')]
          )
      )
      await self._closed.wait()

  @asynccontextmanager
  async def _connect(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
    yield _Connection([])

  monkeypatch.setattr(_live_llm_flow.asyncio, 'sleep', sleep)
  monkeypatch.setattr(testing_utils.MockModel, 'connect', _connect)

  def task_completed() -> str:
    return _task_completed()

  _, ended = await _run_live_turn([task_completed], calls=[])

  assert ended
  assert delaying.is_set()
  assert not read_during_delay, 'the receive stream was read during the delay'


@pytest.mark.asyncio
async def test_tool_call_finishes_when_the_live_run_ends():
  """A tool call still running when the run ends finishes and is saved."""
  waiting = asyncio.Event()
  cancelled = asyncio.Event()

  async def slow_lookup() -> str:
    try:
      # Finish only once the ended run is waiting for this call.
      await waiting.wait()
    except asyncio.CancelledError:
      cancelled.set()
      raise
    return 'done'

  original_wait = _live_llm_flow.wait_for_tool_calls_to_finish

  async def _wait_for_tool_calls_to_finish(*args: Any, **kwargs: Any) -> None:
    waiting.set()
    await original_wait(*args, **kwargs)

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([_call('slow_lookup')]),
      tools=[slow_lookup],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(app_name='app', agent=agent, session_service=session_service)
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )

  events: list[Event] = []

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        events.append(event)
        if event.get_function_calls():
          live_request_queue.close()

  with mock.patch.object(
      _live_llm_flow,
      'wait_for_tool_calls_to_finish',
      _wait_for_tool_calls_to_finish,
  ):
    await asyncio.wait_for(_consume(), timeout=5.0)

  assert not cancelled.is_set()
  assert [
      response.name
      for event in events
      for response in event.get_function_responses()
  ] == ['slow_lookup']


@pytest.mark.asyncio
async def test_connection_error_saves_responses_of_finished_calls(
    monkeypatch: pytest.MonkeyPatch,
):
  """A call that finished before the connection drops has its response saved."""
  lookup, finish_lookup = _blocked_lookup()

  class _Connection(testing_utils.MockLlmConnection):

    async def receive(self) -> AsyncGenerator[LlmResponse, None]:
      yield _call('lookup')
      # The flow has stopped taking responses, so only the drain can save it.
      await finish_lookup()
      raise ConnectionClosed(None, None)

  @asynccontextmanager
  async def _connect(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
    yield _Connection([])

  monkeypatch.setattr(testing_utils.MockModel, 'connect', _connect)
  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([]),
      tools=[lookup],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(app_name='app', agent=agent, session_service=session_service)
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )
  names: list[str] = []

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        names.extend(r.name for r in event.get_function_responses())

  with pytest.raises(ConnectionClosed):
    await asyncio.wait_for(_consume(), timeout=5.0)

  assert names == ['lookup']


@pytest.mark.asyncio
async def test_model_event_arrives_while_a_tool_call_runs():
  """The model keeps streaming while a default tool call runs."""
  release = asyncio.Event()

  async def slow_lookup() -> str:
    await release.wait()
    return 'found'

  text = LlmResponse(
      content=types.Content(
          role='model', parts=[types.Part.from_text(text='still here')]
      )
  )
  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create([_call('slow_lookup'), text]),
      tools=[slow_lookup],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(app_name='app', agent=agent, session_service=session_service)
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      types.Blob(data=b'question', mime_type='audio/pcm')
  )
  seen: list[str] = []

  async def _consume() -> None:
    async with aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['TEXT']),
        )
    ) as agen:
      async for event in agen:
        if event.get_function_calls():
          seen.append('call')
        elif event.get_function_responses():
          seen.append('response')
          return
        elif event.content and event.content.parts[0].text == 'still here':
          seen.append('text')
          release.set()

  await asyncio.wait_for(_consume(), timeout=5.0)

  assert seen == ['call', 'text', 'response']


@pytest.mark.asyncio
async def test_stop_streaming_propagates_outer_cancelled_error():
  """Cancelling the caller while stop_streaming awaits a stubborn task propagates CancelledError."""

  def stop_streaming(function_name: str) -> None:
    del function_name

  agent = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      tools=[stop_streaming],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )

  stubborn_cancelled = asyncio.Event()
  release_stubborn = asyncio.Event()

  async def _stubborn_task() -> None:
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      stubborn_cancelled.set()
      while not release_stubborn.is_set():
        try:
          await release_stubborn.wait()
        except asyncio.CancelledError:
          pass
      raise

  target_task = asyncio.create_task(_stubborn_task())
  invocation_context._add_background_tool(
      ActiveBackgroundTool(
          tool_name='monitor',
          function_call_id='call_1',
          task=target_task,
          is_generator=True,
      )
  )

  stop_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part.from_function_call(
                  name='stop_streaming', args={'function_name': 'monitor'}
              )
          ],
      ),
  )
  tools_dict = {'stop_streaming': FunctionTool(func=stop_streaming)}

  caller_task = asyncio.create_task(
      functions.handle_function_calls_live(
          invocation_context, stop_event, tools_dict
      )
  )
  await stubborn_cancelled.wait()
  caller_task.cancel()

  try:
    with pytest.raises(asyncio.CancelledError):
      await caller_task
  finally:
    release_stubborn.set()
    try:
      await target_task
    except asyncio.CancelledError:
      pass


@pytest.mark.asyncio
async def test_stop_streaming_reraises_target_task_exception():
  """If the streaming tool task raised an exception on cancel, stop_streaming re-raises it."""

  def stop_streaming(function_name: str) -> None:
    del function_name

  agent = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      tools=[stop_streaming],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )

  async def _failing_task() -> None:
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      raise RuntimeError('streaming tool crashed on cancel')

  target_task = asyncio.create_task(_failing_task())
  invocation_context._add_background_tool(
      ActiveBackgroundTool(
          tool_name='monitor',
          function_call_id='call_1',
          task=target_task,
          is_generator=True,
      )
  )

  stop_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part.from_function_call(
                  name='stop_streaming', args={'function_name': 'monitor'}
              )
          ],
      ),
  )
  tools_dict = {'stop_streaming': FunctionTool(func=stop_streaming)}

  with pytest.raises(RuntimeError, match='streaming tool crashed on cancel'):
    await functions.handle_function_calls_live(
        invocation_context, stop_event, tools_dict
    )


async def _call_stop_streaming(
    invocation_context: InvocationContext, agent: Agent
) -> dict[str, Any]:
  """Runs a stop_streaming call for the monitor and returns its response."""

  def stop_streaming(function_name: str) -> None:
    del function_name

  stop_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part.from_function_call(
                  name='stop_streaming', args={'function_name': _MONITOR}
              )
          ],
      ),
  )
  event = await functions.handle_function_calls_live(
      invocation_context,
      stop_event,
      {'stop_streaming': FunctionTool(func=stop_streaming)},
  )
  assert event is not None and event.content and event.content.parts
  response = event.content.parts[0].function_response
  assert response is not None and response.response is not None
  return response.response


@pytest.mark.asyncio
async def test_stop_streaming_stops_a_tool_set_through_deprecated_field():
  """stop_streaming stops a task registered through active_streaming_tools."""
  agent = Agent(name='root_agent', model='gemini-2.0-flash')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  task = asyncio.create_task(asyncio.sleep(10))
  with pytest.warns(DeprecationWarning):
    invocation_context.active_streaming_tools = {
        _MONITOR: ActiveStreamingTool(task=task)
    }

  response = await _call_stop_streaming(invocation_context, agent)

  assert task.cancelled()
  assert 'Successfully stopped' in response['status']
  assert not invocation_context._active_background_tools


@pytest.mark.asyncio
async def test_stop_streaming_skips_an_entry_with_a_cleared_task():
  """An entry whose task was cleared counts as not running."""
  agent = Agent(name='root_agent', model='gemini-2.0-flash')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  with pytest.warns(DeprecationWarning):
    invocation_context.active_streaming_tools = {
        _MONITOR: ActiveStreamingTool(stream=LiveRequestQueue())
    }

  response = await _call_stop_streaming(invocation_context, agent)

  assert 'No active streaming function' in response['status']
