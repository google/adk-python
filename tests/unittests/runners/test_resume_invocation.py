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
"""Tests for edge cases of resuming invocations."""

import asyncio
import copy
from typing import AsyncGenerator

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.loop_agent import LoopAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.genai import types
from google.genai.types import FunctionResponse
from google.genai.types import Part
import pytest

from .. import testing_utils


def transfer_call_part(agent_name: str) -> Part:
  return Part.from_function_call(
      name="transfer_to_agent", args={"agent_name": agent_name}
  )


TRANSFER_RESPONSE_PART = Part.from_function_response(
    name="transfer_to_agent", response={"result": None}
)


def test_tool():
  """A test tool; returns None to simulate a pending long-running operation."""
  return None


test_tool.__test__ = False


@pytest.mark.xfail(
    reason=(
        "Tests implementation details that are different in V2 and will be"
        " deprecated."
    )
)
@pytest.mark.asyncio
async def test_resume_invocation_from_sub_agent():
  """A test case for an edge case, where an invocation-to-resume starts from a sub-agent.

  For example:
    invocation1: root_agent -> sub_agent (sub_agent completes normally)
    invocation2: sub_agent calls long_running_tool -> pauses
    resume invocation2: sub_agent gets function response -> responds
  """
  # Step 1: Setup
  long_running_test_tool = LongRunningFunctionTool(func=test_tool)
  sub_agent = LlmAgent(
      name="sub_agent",
      model=testing_utils.MockModel.create(
          responses=[
              "first response from sub_agent",
              Part.from_function_call(name="test_tool", args={}),
              "response from sub_agent after resume",
          ]
      ),
      tools=[long_running_test_tool],
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part(sub_agent.name)]
      ),
      sub_agents=[sub_agent],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  # Step 2: Run the first invocation
  # root_agent transfers to sub_agent, sub_agent responds normally.
  invocation_1_events = await runner.run_async("test user query")
  inv1_behavioral = [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(invocation_1_events)
      )
      if not isinstance(e[1], dict)
  ]
  assert inv1_behavioral == [
      (
          root_agent.name,
          transfer_call_part(sub_agent.name),
      ),
      (
          root_agent.name,
          TRANSFER_RESPONSE_PART,
      ),
      (
          root_agent.name,
          testing_utils.END_OF_AGENT,
      ),
      (
          sub_agent.name,
          "first response from sub_agent",
      ),
      (
          sub_agent.name,
          testing_utils.END_OF_AGENT,
      ),
  ]

  # Step 3: Run the second invocation
  # sub_agent is now active. It calls long_running_tool, which pauses.
  invocation_2_events = await runner.run_async("test user query 2")
  inv2_behavioral = [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(invocation_2_events)
      )
      if not isinstance(e[1], dict)
  ]
  assert inv2_behavioral == [
      # execute_tools yields the interrupt event with long_running_tool_ids.
      (
          sub_agent.name,
          Part.from_function_call(name="test_tool", args={}),
      ),
  ]

  # Find the function_call_id for resume.
  invocation_2_function_call_id = None
  for ev in invocation_2_events:
    if (
        ev.content
        and ev.content.parts
        and ev.content.parts[0].function_call
        and ev.content.parts[0].function_call.name == "test_tool"
    ):
      invocation_2_function_call_id = ev.content.parts[0].function_call.id
      break
  assert invocation_2_function_call_id is not None

  # Step 4: Resume the second invocation with function response.
  resumed_invocation_2_events = await runner.run_async(
      invocation_id=invocation_2_events[0].invocation_id,
      new_message=testing_utils.UserContent(
          Part(
              function_response=FunctionResponse(
                  id=invocation_2_function_call_id,
                  name="test_tool",
                  response={"result": "test tool update"},
              )
          ),
      ),
  )
  resumed_inv2_behavioral = [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(resumed_invocation_2_events)
      )
      if not isinstance(e[1], dict)
  ]
  assert resumed_inv2_behavioral == [
      # execute_tools yields the function response from resume.
      (
          sub_agent.name,
          Part.from_function_response(
              name="test_tool",
              response={"result": "test tool update"},
          ),
      ),
      (
          sub_agent.name,
          "response from sub_agent after resume",
      ),
      (sub_agent.name, testing_utils.END_OF_AGENT),
  ]


@pytest.mark.skip(
    reason=(
        "Cross-invocation resume (resuming a non-latest invocation) is not"
        " supported by the Mesh-based LlmAgent. The Mesh's output aggregation"
        " in node_output_utils.py collects events from multiple invocations,"
        " causing CallLlmResult to be wrapped in a list."
    )
)
@pytest.mark.asyncio
async def test_resume_any_invocation():
  """A test case for resuming a previous invocation instead of the last one."""
  # Step 1: Setup
  long_running_test_tool = LongRunningFunctionTool(
      func=test_tool,
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[
              Part.from_function_call(name="test_tool", args={}),
              "llm response in invocation 2",
              Part.from_function_call(name="test_tool", args={}),
              "llm response after resuming invocation 1",
          ]
      ),
      tools=[long_running_test_tool],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  # Step 2: Run the first invocation, which pauses on the long running function.
  invocation_1_events = await runner.run_async("test user query")
  inv1_behavioral = [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(invocation_1_events)
      )
      if not isinstance(e[1], dict)
  ]
  assert inv1_behavioral == [
      (
          root_agent.name,
          Part.from_function_call(name="test_tool", args={}),
      ),
  ]

  # Find the function_call_id for resume.
  invocation_1_function_call_id = None
  for ev in invocation_1_events:
    if (
        ev.content
        and ev.content.parts
        and ev.content.parts[0].function_call
        and ev.content.parts[0].function_call.name == "test_tool"
    ):
      invocation_1_function_call_id = ev.content.parts[0].function_call.id
      break
  assert invocation_1_function_call_id is not None

  # Step 3: Run the second invocation, expect it to finish normally.
  invocation_2_events = await runner.run_async(
      "test user query 2",
  )
  inv2_behavioral = [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(invocation_2_events)
      )
      if not isinstance(e[1], dict)
  ]
  assert inv2_behavioral == [
      (
          root_agent.name,
          "llm response in invocation 2",
      ),
      (root_agent.name, testing_utils.END_OF_AGENT),
  ]

  # Step 4: Run the third invocation, which also pauses on the long running
  # function.
  invocation_3_events = await runner.run_async(
      "test user query 3",
  )
  inv3_behavioral = [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(invocation_3_events)
      )
      if not isinstance(e[1], dict)
  ]
  assert inv3_behavioral == [
      (
          root_agent.name,
          Part.from_function_call(name="test_tool", args={}),
      ),
  ]

  # Step 5: Resume the first invocation with long running function response.
  resumed_invocation_1_events = await runner.run_async(
      invocation_id=invocation_1_events[0].invocation_id,
      new_message=testing_utils.UserContent(
          Part(
              function_response=FunctionResponse(
                  id=invocation_1_function_call_id,
                  name="test_tool",
                  response={"result": "test tool update"},
              )
          ),
      ),
  )
  resumed_inv1_behavioral = [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(resumed_invocation_1_events)
      )
      if not isinstance(e[1], dict)
  ]
  assert resumed_inv1_behavioral == [
      (
          root_agent.name,
          "llm response after resuming invocation 1",
      ),
      (root_agent.name, testing_utils.END_OF_AGENT),
  ]


@pytest.mark.asyncio
async def test_resume_runs_only_the_parallel_call_that_never_ran():
  """The client answers one of two parallel calls that never ran, then resumes."""
  runs = []
  crash = True

  def ask() -> str:
    runs.append("ask")
    return "asked"

  def fetch() -> str:
    runs.append("fetch")
    return "fetched"

  def crash_before_tools(tool, args, tool_context):
    if crash:
      raise RuntimeError("process stopped before the tools ran")
    return None

  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=LlmAgent(
              name="root_agent",
              model=testing_utils.MockModel.create(
                  responses=[
                      [
                          Part.from_function_call(name="ask", args={}),
                          Part.from_function_call(name="fetch", args={}),
                      ],
                      "done",
                  ]
              ),
              tools=[ask, fetch],
              before_tool_callback=crash_before_tools,
          ),
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )
  with pytest.raises(RuntimeError):
    await runner.run_async("test user query")
  crash = False
  ask_call = next(
      fc
      for event in runner.session.events
      for fc in event.get_function_calls()
      if fc.name == "ask"
  )

  events = await runner.run_async(
      new_message=testing_utils.UserContent(
          Part(
              function_response=FunctionResponse(
                  id=ask_call.id, name="ask", response={"result": "client"}
              )
          )
      )
  )

  assert runs == ["fetch"]
  assert any(
      part.text == "done"
      for event in events
      if event.content
      for part in event.content.parts or []
  )


@pytest.mark.asyncio
async def test_resumable_parallel_agent_escalation_short_circuits_persisted_run():
  """Runner persists fast+escalating events and marks the parent run complete."""

  class _ParallelEscalationTestingAgent(BaseAgent):
    """A testing agent that emits a single event after a delay."""

    delay: float = 0
    response_text: str = ""
    escalate: bool = False
    emit_follow_up_after_first_event: bool = False

    def _create_event(
        self,
        ctx: InvocationContext,
        text: str,
        *,
        escalate: bool = False,
    ) -> Event:
      return Event(
          author=self.name,
          branch=ctx.branch,
          invocation_id=ctx.invocation_id,
          content=types.Content(role="model", parts=[types.Part(text=text)]),
          actions=EventActions(escalate=True) if escalate else EventActions(),
      )

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      await asyncio.sleep(self.delay)
      yield self._create_event(ctx, self.response_text, escalate=self.escalate)
      if self.emit_follow_up_after_first_event:
        yield self._create_event(ctx, "This event should not be emitted.")

  fast_agent = _ParallelEscalationTestingAgent(
      name="fast_agent",
      delay=0.05,
      response_text="fast response",
  )
  escalating_agent = _ParallelEscalationTestingAgent(
      name="escalating_agent",
      delay=0.1,
      response_text="escalating response",
      escalate=True,
      emit_follow_up_after_first_event=True,
  )
  slow_agent = _ParallelEscalationTestingAgent(
      name="slow_agent",
      delay=0.5,
      response_text="slow response",
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=ParallelAgent(
              name="root_agent",
              sub_agents=[fast_agent, escalating_agent, slow_agent],
          ),
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  invocation_events = await runner.run_async("test user query")
  simplified_events = testing_utils.simplify_resumable_app_events(
      copy.deepcopy(invocation_events)
  )

  assert simplified_events == [
      ("root_agent", {}),
      ("fast_agent", "fast response"),
      ("escalating_agent", "escalating response"),
      ("root_agent", testing_utils.END_OF_AGENT),
  ]

  session = await runner.runner.session_service.get_session(
      app_name=runner.app_name,
      user_id="test_user",
      session_id=runner.session_id,
  )
  persisted_events = [
      event
      for event in session.events
      if event.invocation_id == invocation_events[0].invocation_id
      and event.author != "user"
  ]
  assert (
      testing_utils.simplify_resumable_app_events(
          copy.deepcopy(persisted_events)
      )
      == simplified_events
  )
  assert all(event.author != "slow_agent" for event in persisted_events)

  # A completed resumable invocation should not restart cancelled siblings.
  assert not await runner.run_async(
      invocation_id=invocation_events[0].invocation_id
  )


def _build_paused_child_app(
    root_kind: str, num_calls: int = 1
) -> tuple[App, LlmAgent]:
  """Builds an app whose LlmAgent `child` pauses on long-running tool calls."""
  child = LlmAgent(
      name="child",
      model=testing_utils.MockModel.create(
          responses=[
              [
                  Part.from_function_call(name="test_tool", args={})
                  for _ in range(num_calls)
              ],
              "child response after resume",
          ]
      ),
      tools=[LongRunningFunctionTool(func=test_tool)],
  )
  if root_kind == "llm":
    root_agent = child
  elif root_kind == "sequential":
    root_agent = SequentialAgent(name="root_agent", sub_agents=[child])
  elif root_kind == "parallel":
    root_agent = ParallelAgent(name="root_agent", sub_agents=[child])
  else:
    root_agent = LoopAgent(
        name="root_agent", sub_agents=[child], max_iterations=1
    )
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  return app, child


async def _pause_child(
    runner: testing_utils.InMemoryRunner, num_calls: int = 1
) -> tuple[str, list[str]]:
  """Runs a first turn and returns (invocation_id, paused function_call_ids)."""
  events = await runner.run_async("test user query")
  function_calls = [fc for event in events for fc in event.get_function_calls()]
  assert [fc.name for fc in function_calls] == ["test_tool"] * num_calls
  return events[0].invocation_id, [fc.id for fc in function_calls]


async def _resume(
    runner: testing_utils.InMemoryRunner,
    invocation_id: str,
    *,
    new_message: types.Content | None = None,
    state_delta: dict[str, str] | None = None,
) -> list[Event]:
  return [
      event
      async for event in runner.runner.run_async(
          user_id=runner.session.user_id,
          session_id=runner.session.id,
          invocation_id=invocation_id,
          new_message=new_message,
          state_delta=state_delta,
      )
  ]


def _function_response(*function_call_ids: str) -> types.Content:
  return types.Content(
      role="user",
      parts=[
          Part(
              function_response=FunctionResponse(
                  id=function_call_id,
                  name="test_tool",
                  response={"result": "done"},
              )
          )
          for function_call_id in function_call_ids
      ],
  )


def _texts(events: list[Event]) -> list[str]:
  return [
      part.text
      for event in events
      if event.content and event.content.parts
      for part in event.content.parts
      if part.text
  ]


_ROOT_KINDS = ["llm", "sequential", "parallel", "loop"]

# Resumes that answer none of the paused calls.
_UNANSWERED_RESUMES = {
    "state_delta": [{"state_delta": {"k": "v"}}],
    "state_delta_twice": [
        {"state_delta": {"k": "v1"}},
        {"state_delta": {"k": "v"}},
    ],
    "no_input": [{}],
    "text": [{
        "new_message": types.Content(
            role="user", parts=[Part(text="still there?")]
        )
    }],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_kind", list(_UNANSWERED_RESUMES))
@pytest.mark.parametrize("root_kind", _ROOT_KINDS)
async def test_unanswered_resume_keeps_paused_child_resumable(
    root_kind: str, resume_kind: str
):
  """A resume that answers no call keeps the child paused for a later answer."""
  app, child = _build_paused_child_app(root_kind)
  runner = testing_utils.InMemoryRunner(app=app)
  invocation_id, function_call_ids = await _pause_child(runner)

  for resume_kwargs in _UNANSWERED_RESUMES[resume_kind]:
    events = await _resume(runner, invocation_id, **resume_kwargs)

    # Nothing answered the paused call, so the child must not call the model,
    # and no agent may end the paused invocation.
    assert child.model.response_index == 0
    assert not _texts(events)
    assert not any(event.actions.end_of_agent for event in events)
  if resume_kind.startswith("state_delta"):
    assert runner.session.state["k"] == "v"

  events = await _resume(
      runner, invocation_id, new_message=_function_response(*function_call_ids)
  )

  assert _texts(events) == ["child response after resume"]


async def _answer_calls_one_by_one(
    root_kind: str, *, state_delta_before_each: bool
) -> list[list[str]]:
  """Pauses on two calls, answers them one at a time, returns texts per step."""
  app, _ = _build_paused_child_app(root_kind, num_calls=2)
  runner = testing_utils.InMemoryRunner(app=app)
  invocation_id, function_call_ids = await _pause_child(runner, num_calls=2)
  texts = []
  for function_call_id in function_call_ids:
    if state_delta_before_each:
      events = await _resume(runner, invocation_id, state_delta={"k": "v"})
      assert not _texts(events)
      assert not any(event.actions.end_of_agent for event in events)
    events = await _resume(
        runner, invocation_id, new_message=_function_response(function_call_id)
    )
    texts.append(_texts(events))
  return texts


@pytest.mark.asyncio
@pytest.mark.parametrize("root_kind", _ROOT_KINDS)
async def test_state_delta_only_resumes_with_multiple_pending_calls(
    root_kind: str,
):
  """Delta-only resumes between answers don't change how the calls resume."""
  with_deltas = await _answer_calls_one_by_one(
      root_kind, state_delta_before_each=True
  )
  without_deltas = await _answer_calls_one_by_one(
      root_kind, state_delta_before_each=False
  )

  assert with_deltas == without_deltas
  assert with_deltas[-1] == ["child response after resume"]


@pytest.mark.asyncio
@pytest.mark.parametrize("root_kind", _ROOT_KINDS)
async def test_function_response_resume_with_state_delta(root_kind: str):
  """A function response resume that also carries a delta still completes."""
  app, _ = _build_paused_child_app(root_kind)
  runner = testing_utils.InMemoryRunner(app=app)
  invocation_id, function_call_ids = await _pause_child(runner)

  events = await _resume(
      runner,
      invocation_id,
      new_message=_function_response(*function_call_ids),
      state_delta={"k": "v"},
  )

  assert _texts(events) == ["child response after resume"]
  assert runner.session.state["k"] == "v"


@pytest.mark.asyncio
@pytest.mark.parametrize("root_kind", _ROOT_KINDS)
async def test_function_response_resume_of_paused_child(root_kind: str):
  """A plain function response resume completes the paused child."""
  app, _ = _build_paused_child_app(root_kind)
  runner = testing_utils.InMemoryRunner(app=app)
  invocation_id, function_call_ids = await _pause_child(runner)

  events = await _resume(
      runner, invocation_id, new_message=_function_response(*function_call_ids)
  )

  assert _texts(events) == ["child response after resume"]


async def _wait_for_paused_call(callback_context, llm_request):
  """Holds the sibling's model call until the paused call is in the session."""
  while not any(
      event.get_function_calls() for event in callback_context.session.events
  ):
    await asyncio.sleep(0)


def _build_app_with_sibling_branch(layout: str) -> tuple[App, LlmAgent]:
  """Pauses `child` while a sibling's events land on another branch after it."""
  child = LlmAgent(
      name="child",
      model=testing_utils.MockModel.create(
          responses=[
              Part.from_function_call(name="test_tool", args={}),
              "child response after resume",
          ]
      ),
      tools=[LongRunningFunctionTool(func=test_tool)],
  )
  sibling = LlmAgent(
      name="sibling",
      model=testing_utils.MockModel.create(responses=["sibling"]),
      before_model_callback=_wait_for_paused_call,
  )
  if layout == "sequential_in_parallel":
    root_agent = ParallelAgent(
        name="root_agent",
        sub_agents=[SequentialAgent(name="seq", sub_agents=[child]), sibling],
    )
  elif layout == "loop_in_parallel":
    root_agent = ParallelAgent(
        name="root_agent",
        sub_agents=[
            LoopAgent(name="loop", sub_agents=[child], max_iterations=1),
            sibling,
        ],
    )
  elif layout == "parallel_in_sequential":
    root_agent = SequentialAgent(
        name="root_agent",
        sub_agents=[ParallelAgent(name="par", sub_agents=[child, sibling])],
    )
  else:
    root_agent = LoopAgent(
        name="root_agent",
        sub_agents=[ParallelAgent(name="par", sub_agents=[child, sibling])],
        max_iterations=1,
    )
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  return app, child


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_kind", list(_UNANSWERED_RESUMES))
@pytest.mark.parametrize(
    "layout",
    [
        "sequential_in_parallel",
        "loop_in_parallel",
        "parallel_in_sequential",
        "parallel_in_loop",
    ],
)
async def test_unanswered_resume_with_sibling_branch_events(
    layout: str, resume_kind: str
):
  """Events a sibling branch adds after the paused call don't end the pause."""
  app, child = _build_app_with_sibling_branch(layout)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async("test user query")
  [function_call] = [
      fc for event in events for fc in event.get_function_calls()
  ]
  call_index = next(
      i
      for i, event in enumerate(runner.session.events)
      if event.get_function_calls()
  )
  sibling_branch = next(
      event.branch
      for event in runner.session.events
      if event.author == "sibling"
  )
  assert any(
      event.branch == sibling_branch
      for event in runner.session.events[call_index + 1 :]
  )
  assert sibling_branch != runner.session.events[call_index].branch
  invocation_id = events[0].invocation_id

  for resume_kwargs in _UNANSWERED_RESUMES[resume_kind]:
    events = await _resume(runner, invocation_id, **resume_kwargs)

    assert child.model.response_index == 0
    assert not _texts(events)
    assert not any(event.actions.end_of_agent for event in events)

  events = await _resume(
      runner, invocation_id, new_message=_function_response(function_call.id)
  )

  assert _texts(events) == ["child response after resume"]


def _build_parallel_in_root_app(
    root_kind: str, num_paused: int
) -> tuple[App, LlmAgent]:
  """Builds root(par(a, b), after) where the first `num_paused` of a, b pause."""
  parallel_children = []
  for i, name in enumerate(["a", "b"]):
    if i < num_paused:
      parallel_children.append(
          LlmAgent(
              name=name,
              model=testing_utils.MockModel.create(
                  responses=[
                      Part.from_function_call(name="test_tool", args={}),
                      f"{name} done",
                  ]
              ),
              tools=[LongRunningFunctionTool(func=test_tool)],
          )
      )
    else:
      parallel_children.append(
          LlmAgent(
              name=name,
              model=testing_utils.MockModel.create(responses=[f"{name} done"]),
          )
      )
  after = LlmAgent(
      name="after",
      model=testing_utils.MockModel.create(responses=["after done"]),
  )
  sub_agents = [ParallelAgent(name="par", sub_agents=parallel_children), after]
  if root_kind == "sequential":
    root_agent = SequentialAgent(name="root_agent", sub_agents=sub_agents)
  else:
    root_agent = LoopAgent(
        name="root_agent", sub_agents=sub_agents, max_iterations=1
    )
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  return app, after


def _root_ended(events: list[Event]) -> bool:
  return any(
      event.author == "root_agent" and event.actions.end_of_agent
      for event in events
  )


@pytest.mark.asyncio
@pytest.mark.parametrize("root_kind", ["sequential", "loop"])
async def test_nested_parallel_children_complete_without_pause(root_kind: str):
  """A nested ParallelAgent whose children all finish lets the root complete."""
  app, after = _build_parallel_in_root_app(root_kind, num_paused=0)
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async("test user query")

  assert sorted(_texts(events)) == ["a done", "after done", "b done"]
  assert after.model.response_index == 0
  assert _root_ended(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("num_paused", [1, 2])
@pytest.mark.parametrize("root_kind", ["sequential", "loop"])
async def test_nested_parallel_completes_once_paused_children_answered(
    root_kind: str, num_paused: int
):
  """The root waits for every paused parallel child, then runs `after`."""
  app, after = _build_parallel_in_root_app(root_kind, num_paused)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async("test user query")
  function_calls = [fc for event in events for fc in event.get_function_calls()]
  assert len(function_calls) == num_paused
  assert after.model.response_index == -1
  assert not _root_ended(events)
  invocation_id = events[0].invocation_id

  # A delta-only resume must not unpause the root either.
  events = await _resume(runner, invocation_id, state_delta={"k": "v"})
  assert not _texts(events)
  assert not _root_ended(events)

  for i, function_call in enumerate(function_calls):
    events = await _resume(
        runner, invocation_id, new_message=_function_response(function_call.id)
    )
    if i < len(function_calls) - 1:
      assert after.model.response_index == -1
      assert not _root_ended(events)

  assert _texts(events)[-1] == "after done"
  assert after.model.response_index == 0
  assert _root_ended(events)


@pytest.mark.parametrize("workflow_agent_cls", [SequentialAgent, LoopAgent])
@pytest.mark.asyncio
async def test_answering_one_of_two_long_running_calls_keeps_workflow_paused(
    workflow_agent_cls,
):
  """A sub-agent still waiting on a call keeps its workflow paused."""
  first_agent = LlmAgent(
      name="first_agent",
      model=testing_utils.MockModel.create(
          responses=[
              [
                  Part.from_function_call(name="test_tool", args={}),
                  Part.from_function_call(name="test_tool", args={}),
              ],
              "first agent done",
          ]
      ),
      tools=[LongRunningFunctionTool(func=test_tool)],
  )
  next_agent = LlmAgent(
      name="next_agent",
      model=testing_utils.MockModel.create(responses=["next agent done"]),
  )
  kwargs = {"max_iterations": 1} if workflow_agent_cls is LoopAgent else {}
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=workflow_agent_cls(
              name="root_agent",
              sub_agents=[first_agent, next_agent],
              **kwargs,
          ),
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )
  _, (first_call_id, second_call_id) = await _pause_child(runner, num_calls=2)

  # The second call is still unanswered, so nothing may run yet.
  assert not await runner.run_async(
      new_message=_function_response(first_call_id)
  )

  events = await runner.run_async(
      new_message=_function_response(second_call_id)
  )
  assert [
      (event.author, part.text)
      for event in events
      if event.content and event.content.parts
      for part in event.content.parts
      if part.text
  ] == [("first_agent", "first agent done"), ("next_agent", "next agent done")]
  assert events[-1].author == "root_agent"
  assert events[-1].actions.end_of_agent
