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

"""Tests for resuming an invocation with RunConfig.get_session_config set."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest import mock

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.workflow import START
from google.adk.workflow import Workflow
from google.genai import types
import pytest

from .. import testing_utils

_IDS = {"user_id": "user", "session_id": "session"}


@pytest.fixture(params=["in_memory", "sqlite", "database"])
async def session_service(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[BaseSessionService]:
  if request.param == "in_memory":
    yield InMemorySessionService()
  elif request.param == "sqlite":
    yield SqliteSessionService(str(tmp_path / "sessions.db"))
  else:
    path = (tmp_path / "sessions.db").as_posix()
    async with DatabaseSessionService(f"sqlite+aiosqlite:///{path}") as service:
      yield service


async def _new_runner(
    service: BaseSessionService, root: Any, *, resumable: bool = False
) -> Runner:
  await service.create_session(app_name="app", **_IDS)
  config = ResumabilityConfig(is_resumable=True) if resumable else None
  app = App(name="app", root_agent=root, resumability_config=config)
  return Runner(app=app, session_service=service)


async def _get_session(service: BaseSessionService) -> Session:
  session = await service.get_session(app_name="app", **_IDS)
  assert session is not None
  return session


async def _run(
    runner: Runner,
    message: types.Content | None = None,
    window: GetSessionConfig | None = None,
    **kwargs: Any,
) -> list[Event]:
  return [
      event
      async for event in runner.run_async(
          **_IDS,
          new_message=message,
          run_config=RunConfig(get_session_config=window),
          **kwargs,
      )
  ]


def _answer(call_id: str, name: str, response: dict[str, Any]) -> types.Content:
  function_response = types.FunctionResponse(
      id=call_id, name=name, response=response
  )
  return types.Content(
      role="user", parts=[types.Part(function_response=function_response)]
  )


_APPROVAL = _answer("approval", "adk_request_input", {"result": "yes"})


def _call_id(events: list[Event], name: str) -> str:
  for event in events:
    for call in event.get_function_calls():
      if call.name == name:
        assert call.id
        return call.id
  raise AssertionError(f"No call to {name}.")


def _approval_workflow(
    ran: list[str], seen: list[str] | None = None
) -> Workflow:
  """Charges, asks for approval, then ships."""

  def charge(ctx: Context) -> str:
    ran.append("charge")
    ctx.state["charges"] = ctx.state.get("charges", 0) + 1
    return "receipt"

  def approve(node_input: str):
    yield RequestInput(interrupt_id="approval", message="Ship it?")

  def ship(ctx: Context, node_input: str) -> str:
    ran.append("ship")
    if seen is not None:
      for event in ctx.session.events:
        for part in (event.content and event.content.parts) or []:
          if part.text:
            seen.append(part.text)
    return "shipped"

  return Workflow(name="order", edges=[(START, charge, approve, ship)])


async def _append_notes(service: BaseSessionService, count: int) -> None:
  session = await _get_session(service)
  for i in range(count):
    note = Event(
        invocation_id=f"note-{i}",
        author="user",
        content=types.UserContent(f"note {i}"),
    )
    await service.append_event(session, note)


@pytest.mark.parametrize("num_recent_events", [0, 1, 2])
@pytest.mark.parametrize("resumable", [False, True])
async def test_finished_node_is_not_rerun(
    session_service: BaseSessionService, resumable: bool, num_recent_events: int
):
  """Answering a request for input replays the nodes outside the window."""
  ran: list[str] = []
  runner = await _new_runner(
      session_service, _approval_workflow(ran), resumable=resumable
  )
  await _run(runner, types.UserContent("order"))

  window = GetSessionConfig(num_recent_events=num_recent_events)
  await _run(runner, _APPROVAL, window)

  assert ran == ["charge", "ship"]
  assert (await _get_session(session_service)).state["charges"] == 1


async def test_finished_node_is_not_rerun_with_after_timestamp(
    session_service: BaseSessionService,
):
  """A window that starts after the invocation did is extended as well."""
  ran: list[str] = []
  runner = await _new_runner(session_service, _approval_workflow(ran))
  await _run(runner, types.UserContent("order"))
  last_event = (await _get_session(session_service)).events[-1]

  window = GetSessionConfig(after_timestamp=last_event.timestamp + 0.001)
  await _run(runner, _APPROVAL, window)

  assert ran == ["charge", "ship"]


async def test_pause_outside_the_window_can_be_answered(
    session_service: BaseSessionService,
):
  """Later turns that push the pause out of the window do not strand it."""
  ran: list[str] = []
  runner = await _new_runner(session_service, _approval_workflow(ran))
  await _run(runner, types.UserContent("order"))
  await _append_notes(session_service, 5)

  await _run(runner, _APPROVAL, GetSessionConfig(num_recent_events=3))

  assert ran == ["charge", "ship"]


async def test_failed_invocation_resumed_by_id(
    session_service: BaseSessionService,
):
  """Resuming by invocation id alone keeps the finished node and the input."""
  ran: list[str] = []

  def charge(node_input: types.Content) -> str:
    ran.append(f"charge {node_input.parts[0].text}")
    return "receipt"

  def ship(node_input: str) -> str:
    ran.append(f"ship {node_input}")
    if len(ran) == 2:
      raise ConnectionError("carrier down")
    return "shipped"

  workflow = Workflow(name="order", edges=[(START, charge, ship)])
  runner = await _new_runner(session_service, workflow, resumable=True)
  with pytest.raises(ConnectionError):
    await _run(runner, types.UserContent("order"))
  invocation_id = (await _get_session(session_service)).events[0].invocation_id

  window = GetSessionConfig(num_recent_events=1)
  await _run(runner, None, window, invocation_id=invocation_id)

  assert ran == ["charge order", "ship receipt", "ship receipt"]


async def test_second_text_reply_to_a_paused_task(
    session_service: BaseSessionService,
):
  """An earlier reply in the window is not taken for the invocation's start."""
  ran: list[str] = []

  def charge() -> str:
    ran.append("charge")
    return "receipt"

  def ship(node_input: Any) -> str:
    ran.append("ship")
    return "shipped"

  finish = types.Part.from_function_call(
      name="finish_task", args={"result": "blue, large"}
  )
  intake = LlmAgent(
      name="intake",
      mode="task",
      model=testing_utils.MockModel.create(["Colour?", "Size?", finish]),
  )
  workflow = Workflow(name="order", edges=[(START, charge, intake, ship)])
  runner = await _new_runner(session_service, workflow)
  await _run(runner, types.UserContent("order"))
  await _run(runner, types.UserContent("blue"))

  await _run(
      runner, types.UserContent("large"), GetSessionConfig(num_recent_events=2)
  )

  assert ran == ["charge", "ship"]


async def test_llm_root_confirmation(session_service: BaseSessionService):
  """A root LlmAgent finds the call behind a confirmation."""
  ran: list[str] = []

  def lookup() -> dict[str, str]:
    ran.append("lookup")
    return {"file": "a.txt"}

  def delete() -> dict[str, bool]:
    ran.append("delete")
    return {"ok": True}

  model = testing_utils.MockModel.create([
      types.Part.from_function_call(name="lookup", args={}),
      types.Part.from_function_call(name="delete", args={}),
      "done",
  ])
  tools = [lookup, FunctionTool(delete, require_confirmation=True)]
  agent = LlmAgent(name="root", model=model, tools=tools)
  runner = await _new_runner(session_service, agent)
  events = await _run(runner, types.UserContent("clean up"))
  call_id = _call_id(events, "adk_request_confirmation")

  await _run(
      runner,
      _answer(call_id, "adk_request_confirmation", {"confirmed": True}),
      GetSessionConfig(num_recent_events=1),
  )

  assert ran == ["lookup", "delete"]


async def test_composite_root(session_service: BaseSessionService):
  """A resumable SequentialAgent continues with the paused sub-agent."""
  ran: list[str] = []

  def ask() -> None:
    ran.append("ask")

  first_model = testing_utils.MockModel.create(["paid", "paid again"])
  second_model = testing_utils.MockModel.create(
      [types.Part.from_function_call(name="ask", args={}), "done"]
  )
  root = SequentialAgent(
      name="root",
      sub_agents=[
          LlmAgent(name="first", model=first_model),
          LlmAgent(
              name="second",
              model=second_model,
              tools=[LongRunningFunctionTool(ask)],
          ),
      ],
  )
  runner = await _new_runner(session_service, root, resumable=True)
  events = await _run(runner, types.UserContent("go"))
  await _append_notes(session_service, 3)

  await _run(
      runner,
      _answer(_call_id(events, "ask"), "ask", {"answer": "yes"}),
      GetSessionConfig(num_recent_events=3),
  )

  assert ran == ["ask"]
  assert len(first_model.requests) == 1
  assert len(second_model.requests) == 2


async def test_events_before_the_resumed_invocation_stay_out(
    session_service: BaseSessionService,
):
  """A resume extends the window to its own invocation, not to everything."""
  seen: list[str] = []
  runner = await _new_runner(session_service, _approval_workflow([], seen))
  await _append_notes(session_service, 3)
  await _run(runner, types.UserContent("order"))

  await _run(runner, _APPROVAL, GetSessionConfig(num_recent_events=1))

  assert "order" in seen
  assert not [text for text in seen if text.startswith("note")]


async def test_rewound_pause_stays_unanswerable(
    session_service: BaseSessionService,
):
  """Extending the window does not bring a rewound invocation back."""
  ran: list[str] = []
  runner = await _new_runner(session_service, _approval_workflow(ran))
  await _run(runner, types.UserContent("order"))
  invocation_id = (await _get_session(session_service)).events[0].invocation_id
  await runner.rewind_async(**_IDS, rewind_before_invocation_id=invocation_id)

  with pytest.raises(ValueError, match="Function call not found"):
    await _run(runner, _APPROVAL, GetSessionConfig(num_recent_events=1))

  assert ran == ["charge"]


async def test_new_turn_reads_only_the_window(
    session_service: BaseSessionService,
):
  """A turn that resumes nothing never reads the full history."""
  model = testing_utils.MockModel.create(["hi"])
  runner = await _new_runner(
      session_service, LlmAgent(name="root", model=model)
  )
  await _append_notes(session_service, 5)
  window = GetSessionConfig(num_recent_events=2)

  with mock.patch.object(
      session_service, "get_session", wraps=session_service.get_session
  ) as get_session:
    await _run(runner, types.UserContent("hello"), window)

  assert [call.kwargs["config"] for call in get_session.call_args_list] == [
      window
  ]
  assert len(model.requests[0].contents) == 3
