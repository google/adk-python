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

"""Tests for a plain turn that another turn overlaps on one session store."""

from __future__ import annotations

import asyncio

from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.errors import StaleSessionError
from google.adk.events.event import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.adk.tools.function_tool import FunctionTool
from google.genai import types
import pytest

_APP = "app"
_USER = "user"
_TOOL = "delete_item"


class _ScriptedLlm(BaseLlm):
  """Calls the tool, then answers with text once the tool has a result."""

  model: str = "scripted"

  async def generate_content_async(self, llm_request, stream=False):
    answered = any(
        part.function_response and part.function_response.name == _TOOL
        for content in llm_request.contents
        for part in content.parts or []
    )
    call = types.FunctionCall(name=_TOOL, args={"item_id": "item-3"})
    part = (
        types.Part(text="done") if answered else types.Part(function_call=call)
    )
    yield LlmResponse(content=types.Content(role="model", parts=[part]))


_SERVICES = {
    "database": lambda path: DatabaseSessionService(
        db_url=f"sqlite+aiosqlite:///{path}"
    ),
    "sqlite": lambda path: SqliteSessionService(db_path=str(path)),
}


def _plain_runner(session_service, tool: _CountingTool) -> Runner:
  agent = LlmAgent(
      name="agent",
      model=_ScriptedLlm(),
      tools=[FunctionTool(tool.delete_item)],
  )
  return Runner(
      app_name=_APP,
      agent=agent,
      session_service=session_service,
  )


async def _send(
    runner: Runner,
    session_id: str,
    part: types.Part,
    run_config: RunConfig | None = None,
) -> list[Event]:
  message = types.Content(role="user", parts=[part])
  return [
      event
      async for event in runner.run_async(
          user_id=_USER,
          session_id=session_id,
          new_message=message,
          run_config=run_config,
      )
  ]


class _CountingTool:
  """A tool without state writes that stops a turn that keeps calling it."""

  def __init__(self, wait_for: asyncio.Event | None = None) -> None:
    self.executions = 0
    self.started = asyncio.Event()
    self._wait_for = wait_for

  async def delete_item(self, item_id: str) -> dict[str, str]:
    self.executions += 1
    if self.executions > 3:
      raise RuntimeError("the turn called the tool a fourth time")
    self.started.set()
    if self._wait_for:
      await asyncio.wait_for(self._wait_for.wait(), timeout=10)
    return {"deleted": item_id}


@pytest.mark.asyncio
@pytest.mark.parametrize("service", sorted(_SERVICES))
async def test_plain_turn_overlapped_by_another_runs_its_tool_once(
    service, tmp_path
):
  path = tmp_path / "sessions.db"
  # Turn A's tool returns once turn B's tool has started, so B's events are
  # stored before A appends its result. Turn B's tool returns once turn A is
  # over, so the only result turn A can read is its own.
  turn_a_over = asyncio.Event()
  tool_b = _CountingTool(wait_for=turn_a_over)
  tool_a = _CountingTool(wait_for=tool_b.started)
  runner_a = _plain_runner(_SERVICES[service](path), tool_a)
  runner_b = _plain_runner(_SERVICES[service](path), tool_b)
  session = await runner_a.session_service.create_session(
      app_name=_APP, user_id=_USER
  )

  turn_a = asyncio.create_task(
      _send(runner_a, session.id, types.Part(text="delete item-3"))
  )
  turn_a.add_done_callback(lambda _: turn_a_over.set())
  await tool_a.started.wait()
  turn_b = asyncio.create_task(
      _send(runner_b, session.id, types.Part(text="and item-3 again"))
  )
  result_a, _ = await asyncio.gather(turn_a, turn_b, return_exceptions=True)
  await runner_a.close()
  await runner_b.close()

  # The overlapped turn may fail fast or finish. It must not repeat its tool.
  assert tool_a.executions == 1
  assert isinstance(result_a, StaleSessionError) or (
      not isinstance(result_a, BaseException)
      and result_a[-1].content.parts[0].text == "done"
  )
