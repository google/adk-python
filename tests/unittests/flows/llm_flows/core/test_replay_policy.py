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

"""Tests for per-tool resume replay policy (`replay='safe' | 'unsafe'`)."""

from __future__ import annotations

from typing import Any

from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.flows.llm_flows.tools._functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.genai import types
import pytest

from .... import testing_utils

_EXPECTED_INTERRUPTED_RESPONSE = {
    "error": "Tool execution was interrupted.",
    "outcome": "unknown",
    "guidance": "Check whether the operation took effect before retrying.",
}


class _SimulatedCrashError(BaseException):
  """Simulates process termination after persisting the model tool call."""


class _DummyTool(BaseTool):

  def __init__(self, *, replay: Any = "safe") -> None:
    super().__init__(
        name="dummy_tool",
        description="Dummy tool for testing.",
        replay=replay,
    )


def test_tool_replay_policy_defaults_and_validation() -> None:
  def _fn() -> dict[str, str]:
    return {"ok": "yes"}

  assert _DummyTool().replay == "safe"
  assert FunctionTool(func=_fn).replay == "safe"
  assert FunctionTool(func=_fn, replay="unsafe").replay == "unsafe"

  with pytest.raises(ValueError, match="replay"):
    _DummyTool(replay="invalid")

  with pytest.raises(ValueError, match="replay"):
    FunctionTool(func=_fn, replay="invalid")  # type: ignore[arg-type]


async def _run_and_crash_before_tool_response(
    agent: LlmAgent,
    app_name: str,
    prompt: str,
) -> tuple[testing_utils.InMemoryRunner, str]:
  """Runs until the model emits its function calls and simulated crash hits."""
  app = App(
      name=app_name,
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)
  inv_id: str | None = None
  with pytest.raises(_SimulatedCrashError):
    async for event in runner.runner.run_async(
        user_id=runner.session.user_id,
        session_id=runner.session.id,
        new_message=testing_utils.UserContent(prompt),
    ):
      inv_id = event.invocation_id

  assert inv_id is not None
  return runner, inv_id


@pytest.mark.asyncio
async def test_unsafe_tool_is_not_replayed_on_resume() -> None:
  executions: list[str] = []
  crashed = False

  def submit_order(order_id: str) -> dict[str, str]:
    """Submits an order once."""
    nonlocal crashed
    executions.append(order_id)
    if not crashed:
      crashed = True
      raise _SimulatedCrashError("process killed before saving result")
    return {"submitted": order_id}

  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name="submit_order", args={"order_id": "ord-1"}
          ),
          "Order submission status is unknown.",
      ]
  )
  agent = LlmAgent(
      name="order_agent",
      model=model,
      tools=[FunctionTool(func=submit_order, replay="unsafe")],
  )
  runner, inv_id = await _run_and_crash_before_tool_response(
      agent, "unsafe_replay_app", "Submit ord-1"
  )
  assert executions == ["ord-1"]

  resumed_events = await runner.run_async(invocation_id=inv_id)

  assert executions == ["ord-1"]
  tool_responses = [
      fr for ev in resumed_events for fr in ev.get_function_responses()
  ]
  assert len(tool_responses) == 1
  assert tool_responses[0].name == "submit_order"
  assert tool_responses[0].response == _EXPECTED_INTERRUPTED_RESPONSE

  # Original call id must be preserved on the synthesized FunctionResponse.
  original_calls = [
      fc
      for ev in runner.session.events
      for fc in ev.get_function_calls()
      if fc.name == "submit_order"
  ]
  assert len(original_calls) == 1
  assert tool_responses[0].id == original_calls[0].id

  texts = [
      part.text
      for ev in resumed_events
      if ev.content and ev.content.parts
      for part in ev.content.parts
      if part.text
  ]
  assert texts == ["Order submission status is unknown."]


@pytest.mark.asyncio
async def test_safe_tool_still_replays_by_default_on_resume() -> None:
  executions: list[str] = []
  crashed = False

  def lookup_order(order_id: str) -> dict[str, str]:
    """Looks up an order."""
    nonlocal crashed
    executions.append(order_id)
    if not crashed:
      crashed = True
      raise _SimulatedCrashError("process killed before saving result")
    return {"status": "pending", "order_id": order_id}

  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name="lookup_order", args={"order_id": "ord-2"}
          ),
          "Order ord-2 is pending.",
      ]
  )
  agent = LlmAgent(
      name="lookup_agent",
      model=model,
      tools=[FunctionTool(func=lookup_order)],
  )
  runner, inv_id = await _run_and_crash_before_tool_response(
      agent, "safe_replay_app", "Check ord-2"
  )
  assert executions == ["ord-2"]

  resumed_events = await runner.run_async(invocation_id=inv_id)

  assert executions == ["ord-2", "ord-2"]
  tool_responses = [
      fr for ev in resumed_events for fr in ev.get_function_responses()
  ]
  assert len(tool_responses) == 1
  assert tool_responses[0].name == "lookup_order"
  assert tool_responses[0].response == {
      "status": "pending",
      "order_id": "ord-2",
  }


@pytest.mark.asyncio
async def test_mixed_batch_replays_safe_and_interrupts_unsafe_once() -> None:
  lookup_calls: list[str] = []
  submit_calls: list[str] = []
  crashed = False

  def lookup_order(order_id: str) -> dict[str, str]:
    """Looks up an order."""
    lookup_calls.append(order_id)
    return {"status": "ready"}

  def submit_order(order_id: str) -> dict[str, str]:
    """Submits an order."""
    nonlocal crashed
    submit_calls.append(order_id)
    if not crashed:
      crashed = True
      raise _SimulatedCrashError("process killed during mixed batch")
    return {"submitted": order_id}

  model = testing_utils.MockModel.create(
      responses=[
          [
              types.Part.from_function_call(
                  name="lookup_order", args={"order_id": "ord-3"}
              ),
              types.Part.from_function_call(
                  name="submit_order", args={"order_id": "ord-3"}
              ),
          ],
          "Checked ord-3; submit needs verification.",
          "No duplicate work done.",
      ]
  )
  agent = LlmAgent(
      name="mixed_agent",
      model=model,
      tools=[
          FunctionTool(func=lookup_order),
          FunctionTool(func=submit_order, replay="unsafe"),
      ],
  )
  runner, inv_id = await _run_and_crash_before_tool_response(
      agent, "mixed_replay_app", "Lookup and submit ord-3"
  )
  assert submit_calls == ["ord-3"]

  resumed_events = await runner.run_async(invocation_id=inv_id)

  assert lookup_calls.count("ord-3") >= 1
  assert submit_calls == ["ord-3"]
  responses_by_name = {
      fr.name: fr.response
      for ev in resumed_events
      for fr in ev.get_function_responses()
  }
  assert responses_by_name["lookup_order"] == {"status": "ready"}
  assert responses_by_name["submit_order"] == _EXPECTED_INTERRUPTED_RESPONSE

  # Resume a fresh turn in the same session: interruption response must not repeat.
  resumed_turn = await runner.run_async("What happened?")
  assert [fr for ev in resumed_turn for fr in ev.get_function_responses()] == []
  assert submit_calls == ["ord-3"]


@pytest.mark.asyncio
async def test_partial_batch_interrupts_only_unexecuted_unsafe_call() -> None:
  lookup_calls: list[str] = []
  submit_calls: list[str] = []

  def lookup_order(order_id: str) -> dict[str, str]:
    """Looks up an order."""
    lookup_calls.append(order_id)
    return {"status": "ready"}

  def submit_order(order_id: str) -> dict[str, str]:
    """Submits an order."""
    submit_calls.append(order_id)
    return {"submitted": order_id}

  model = testing_utils.MockModel.create(
      responses=["Lookup succeeded; submission interrupted."]
  )
  agent = LlmAgent(
      name="partial_agent",
      model=model,
      tools=[
          FunctionTool(func=lookup_order),
          FunctionTool(func=submit_order, replay="unsafe"),
      ],
  )
  app = App(
      name="partial_batch_unsafe_app",
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)
  inv_id = "inv-partial-1"
  session_service = runner.runner.session_service
  app_name = runner.runner.app_name
  user_id = runner.session.user_id
  session_id = runner.session.id

  from google.adk.events.event import Event

  await session_service.append_event(
      session=runner.session,
      event=Event(
          invocation_id=inv_id,
          author="user",
          content=testing_utils.UserContent("Lookup and submit"),
      ),
  )
  await session_service.append_event(
      session=runner.session,
      event=Event(
          invocation_id=inv_id,
          author="partial_agent",
          content=types.Content(
              role="model",
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          id="c1", name="lookup_order", args={"order_id": "o1"}
                      )
                  ),
                  types.Part(
                      function_call=types.FunctionCall(
                          id="c2", name="submit_order", args={"order_id": "o1"}
                      )
                  ),
              ],
          ),
      ),
  )
  lookup_part = types.Part.from_function_response(
      name="lookup_order", response={"status": "ready"}
  )
  assert lookup_part.function_response is not None
  lookup_part.function_response.id = "c1"
  await session_service.append_event(
      session=runner.session,
      event=Event(
          invocation_id=inv_id,
          author="user",
          content=types.Content(role="user", parts=[lookup_part]),
      ),
  )
  resumed_events = await runner.run_async(invocation_id=inv_id)

  assert lookup_calls == []
  assert submit_calls == []
  tool_responses = [
      fr for ev in resumed_events for fr in ev.get_function_responses()
  ]
  assert len(tool_responses) == 1
  assert tool_responses[0].id == "c2"
  assert tool_responses[0].name == "submit_order"
  assert tool_responses[0].response == _EXPECTED_INTERRUPTED_RESPONSE
  refreshed = await session_service.get_session(
      app_name=app_name, user_id=user_id, session_id=session_id
  )
  assert refreshed is not None
  all_responses = [
      fr for ev in refreshed.events for fr in ev.get_function_responses()
  ]
  assert {(fr.id, fr.name) for fr in all_responses} == {
      ("c1", "lookup_order"),
      ("c2", "submit_order"),
  }


def test_decide_resume_marks_euc_and_sub_branch_continuations() -> None:
  from unittest import mock

  from google.adk.events.event import Event
  from google.adk.flows.llm_flows.core._resume import decide_resume
  from google.adk.flows.llm_flows.core._resume import ResumeAction
  from google.adk.flows.llm_flows.tools._functions import REQUEST_EUC_FUNCTION_CALL_NAME
  from google.adk.utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME

  call_event = Event(
      author="agent",
      invocation_id="inv-1",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="c1", name="submit_order", args={}
                  )
              ),
              types.Part(
                  function_call=types.FunctionCall(
                      id="c2", name="other_unsafe", args={}
                  )
              ),
          ],
      ),
  )
  euc_req = Event(
      author="agent",
      invocation_id="inv-1",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="auth-1",
                      name=REQUEST_EUC_FUNCTION_CALL_NAME,
                      args={"function_call_id": "c1"},
                  )
              )
          ],
      ),
  )
  euc_resp = Event(
      author="user",
      invocation_id="inv-1",
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id="auth-1",
                      name=REQUEST_EUC_FUNCTION_CALL_NAME,
                      response={"token": "ok"},
                  )
              )
          ],
      ),
  )
  ctx = mock.Mock()
  ctx.is_resumable = True
  ctx.agent.name = "agent"
  ctx.should_pause_invocation.return_value = False

  decision = decide_resume(
      ctx, [call_event, euc_req, euc_resp], {"submit_order": object()}
  )
  assert decision.action is ResumeAction.REPLAY_CALLS
  assert decision.explicit_continuation_ids == frozenset({"c1"})
  assert not decision.explicit_continuation_all

  sub_resp = Event(
      author="user",
      invocation_id="inv-1",
      branch="root.submit_order@c1",
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id="inp-1",
                      name=REQUEST_INPUT_FUNCTION_CALL_NAME,
                      response={"value": "yes"},
                  )
              )
          ],
      ),
  )
  sub_decision = decide_resume(
      ctx, [call_event, sub_resp], {"submit_order": object()}
  )
  assert sub_decision.action is ResumeAction.REPLAY_CALLS
  assert sub_decision.explicit_continuation_ids == frozenset({"c1"})
  assert not sub_decision.explicit_continuation_all


@pytest.mark.asyncio
async def test_unsafe_tool_still_executes_after_explicit_confirmation() -> None:
  executions: list[str] = []

  def submit_order(order_id: str) -> dict[str, str]:
    """Submits an order after confirmation."""
    executions.append(order_id)
    return {"submitted": order_id}

  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name="submit_order", args={"order_id": "ord-4"}
          ),
          "Confirmed and submitted ord-4.",
      ]
  )
  agent = LlmAgent(
      name="confirm_agent",
      model=model,
      tools=[
          FunctionTool(
              func=submit_order,
              require_confirmation=True,
              replay="unsafe",
          )
      ],
  )
  app = App(
      name="confirm_unsafe_app",
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)
  turn1_events = await runner.run_async("Submit ord-4")
  assert executions == []

  confirm_calls = [
      fc
      for ev in turn1_events
      for fc in ev.get_function_calls()
      if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
  ]
  assert len(confirm_calls) == 1
  confirm_part = types.Part.from_function_response(
      name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
      response={"confirmed": True},
  )
  assert confirm_part.function_response is not None
  confirm_part.function_response.id = confirm_calls[0].id

  turn2_events = await runner.run_async(testing_utils.UserContent(confirm_part))
  assert executions == ["ord-4"]
  tool_responses = [
      fr
      for ev in turn2_events
      for fr in ev.get_function_responses()
      if fr.name == "submit_order"
  ]
  assert len(tool_responses) == 1
  assert tool_responses[0].response == {"submitted": "ord-4"}
