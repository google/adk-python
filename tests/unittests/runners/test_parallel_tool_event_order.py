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

"""Tests that parallel tool results reload in the order they were appended."""

import asyncio
from collections.abc import AsyncGenerator
import contextlib
from pathlib import Path
from typing import Any

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.events.event import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.tools.tool_context import ToolContext
from google.adk.workflow import node
from google.genai import types
import pytest

_SESSION: dict[str, Any] = {'user_id': 'user', 'session_id': 'session'}

# Longer than one tick of the coarsest system clock (about 16 ms on Windows),
# so events appended one after the other never share a timestamp.
_TICK = 0.04


class _ScriptedLlm(BaseLlm):
  """Calls the tools named in the user's message, then says it is done."""

  model: str = 'scripted'

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    await asyncio.sleep(_TICK)
    last_part = llm_request.contents[-1].parts[-1]
    if last_part.function_response:
      parts = [types.Part.from_text(text='done')]
    else:
      parts = [
          types.Part.from_function_call(name=name, args={})
          for name in last_part.text.split()
      ]
    yield LlmResponse(content=types.Content(role='model', parts=parts))


@pytest.fixture(params=['memory', 'sqlite', 'database'])
async def session_service(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncGenerator[BaseSessionService, None]:
  path = tmp_path / 'sessions.db'
  if request.param == 'memory':
    yield InMemorySessionService()
  elif request.param == 'sqlite':
    yield SqliteSessionService(str(path))
  else:
    service = DatabaseSessionService(f'sqlite+aiosqlite:///{path.as_posix()}')
    yield service
    await service.close()


async def quick(tool_context: ToolContext) -> str:
  """Finishes first."""
  tool_context.state['phase'] = 'quick'
  return 'quick result'


@node
async def child(ctx: Context):
  """Appends an event of its own while the other tool is already done."""
  await asyncio.sleep(_TICK)
  ctx.state['phase'] = 'child'
  yield 'child output'


async def slow(tool_context: ToolContext) -> str:
  """Runs a child node, then sets the state again."""
  await tool_context.run_node(child, node_input='go')
  await asyncio.sleep(_TICK)
  tool_context.state['phase'] = 'slow'
  return 'slow result'


async def pending(tool_context: ToolContext) -> None:
  """Runs a child node and leaves its own response for later."""
  await tool_context.run_node(child, node_input='go')
  await asyncio.sleep(_TICK)


async def failing(tool_context: ToolContext) -> None:
  """Runs a child node, then raises."""
  await tool_context.run_node(child, node_input='go')
  await asyncio.sleep(_TICK)
  raise RuntimeError('tool failed')


async def later(tool_context: ToolContext) -> str:
  """Changes the state in a later turn."""
  tool_context.state['phase'] = 'later'
  return 'later result'


def _create_runner(session_service: BaseSessionService) -> Runner:
  agent = LlmAgent(
      name='agent',
      model=_ScriptedLlm(),
      tools=[
          FunctionTool(quick),
          FunctionTool(slow),
          LongRunningFunctionTool(pending),
          FunctionTool(failing),
          FunctionTool(later),
      ],
  )
  return Runner(
      app=App(name='app', root_agent=agent), session_service=session_service
  )


async def _run_turn(runner: Runner, message: str) -> list[Event]:
  """Runs one turn; its events are yielded in the order they are appended."""
  events = []
  async for event in runner.run_async(
      **_SESSION, new_message=types.UserContent(message)
  ):
    events.append(event)
  await asyncio.sleep(_TICK)
  return events


# The calls of the first turn, the error it ends with, and the final `phase`.
_BATCHES = pytest.mark.parametrize(
    'calls, error, final_phase',
    [
        pytest.param('quick slow', None, 'slow', id='both_return'),
        pytest.param('quick pending', None, 'quick', id='one_long_running'),
        pytest.param('quick failing', RuntimeError, 'quick', id='one_raises'),
    ],
)


@_BATCHES
@pytest.mark.asyncio
async def test_parallel_tool_events_reload_in_append_order(
    session_service: BaseSessionService,
    calls: str,
    error: type[Exception] | None,
    final_phase: str,
) -> None:
  """The tool result is saved after a child's event and reloads after it."""
  runner = _create_runner(session_service)
  await session_service.create_session(app_name='app', **_SESSION)

  yielded: list[Event] = []
  with pytest.raises(error) if error else contextlib.nullcontext():
    async for event in runner.run_async(
        **_SESSION, new_message=types.UserContent(calls)
    ):
      yielded.append(event)

  session = await session_service.get_session(app_name='app', **_SESSION)
  appended_ids = [event.id for event in yielded]
  reloaded_ids = [e.id for e in session.events if e.author != 'user']
  assert reloaded_ids[: len(appended_ids)] == appended_ids
  assert session.state['phase'] == final_phase

  # An incremental read that starts at the child's event also gets the result.
  start = next(
      i
      for i, event in enumerate(yielded)
      if event.actions.state_delta.get('phase') == 'child'
  )
  recent = await session_service.get_session(
      app_name='app',
      **_SESSION,
      config=GetSessionConfig(after_timestamp=yielded[start].timestamp),
  )
  recent_ids = [event.id for event in recent.events]
  assert recent_ids[: len(appended_ids) - start] == appended_ids[start:]


@_BATCHES
@pytest.mark.asyncio
async def test_rewind_after_parallel_tools_restores_latest_state(
    session_service: BaseSessionService,
    calls: str,
    error: type[Exception] | None,
    final_phase: str,
) -> None:
  """Rewinding a later turn restores the state the parallel tools left."""
  runner = _create_runner(session_service)
  await session_service.create_session(app_name='app', **_SESSION)
  with pytest.raises(error) if error else contextlib.nullcontext():
    await _run_turn(runner, calls)
  await asyncio.sleep(_TICK)
  later_events = await _run_turn(runner, 'later')

  await runner.rewind_async(
      **_SESSION, rewind_before_invocation_id=later_events[0].invocation_id
  )

  session = await session_service.get_session(app_name='app', **_SESSION)
  assert session.state['phase'] == final_phase
