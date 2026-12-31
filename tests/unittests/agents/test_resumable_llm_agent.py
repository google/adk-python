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

"""Tests for resumable LlmAgent scenarios.

Verifies that the Mesh-based LlmAgent correctly resumes from various
states: after transfers, tool calls, tool responses, and with
sub-agent tool calls.
"""

import copy
from typing import AsyncGenerator

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.base_agent import BaseAgentState
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.genai import types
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

END_OF_AGENT = testing_utils.END_OF_AGENT


def some_tool():
  return {"result": "ok"}


def _behavioral_events(events):
  """Extract behavioral events (non-state) from resumable app events."""
  return [
      e
      for e in testing_utils.simplify_resumable_app_events(
          copy.deepcopy(events)
      )
      if not isinstance(e[1], dict)
  ]


@pytest.mark.asyncio
async def test_resume_from_transfer():
  """Tests that the agent resumes from the correct sub-agent after a transfer.

  invocation1: root_agent transfers to sub_agent_1
  invocation2: sub_agent_1 responds (resuming from the transfer)
  """
  sub_agent_1 = LlmAgent(
      name="sub_agent_1",
      model=testing_utils.MockModel.create(
          responses=[
              "response from sub_agent_1",
              "second response from sub_agent_1",
          ]
      ),
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part("sub_agent_1")]
      ),
      sub_agents=[sub_agent_1],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  # Invocation 1: root transfers to sub_agent_1.
  inv1_events = await runner.run_async("test query")
  inv1_behavioral = _behavioral_events(inv1_events)
  assert inv1_behavioral == [
      ("root_agent", transfer_call_part("sub_agent_1")),
      ("root_agent", TRANSFER_RESPONSE_PART),
      ("root_agent", END_OF_AGENT),
      ("sub_agent_1", "response from sub_agent_1"),
      ("sub_agent_1", END_OF_AGENT),
  ]

  # Invocation 2: sub_agent_1 is now active, should respond directly.
  inv2_events = await runner.run_async("follow up query")
  inv2_behavioral = _behavioral_events(inv2_events)
  assert inv2_behavioral == [
      ("sub_agent_1", "second response from sub_agent_1"),
      ("sub_agent_1", END_OF_AGENT),
  ]


@pytest.mark.asyncio
async def test_resume_from_model_response():
  """Tests that the root agent resumes when there has been no transfer."""
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[
              "first response from root",
              "second response from root",
          ]
      ),
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  # Invocation 1: root responds normally.
  inv1_events = await runner.run_async("test query")
  inv1_behavioral = _behavioral_events(inv1_events)
  assert inv1_behavioral == [
      ("root_agent", "first response from root"),
      ("root_agent", END_OF_AGENT),
  ]

  # Invocation 2: root should respond again (no transfer happened).
  inv2_events = await runner.run_async("follow up")
  inv2_behavioral = _behavioral_events(inv2_events)
  assert inv2_behavioral == [
      ("root_agent", "second response from root"),
      ("root_agent", END_OF_AGENT),
  ]


@pytest.mark.asyncio
async def test_resume_from_tool_call():
  """Tests that the agent resumes from a tool call.

  invocation1: root_agent calls some_tool, gets response, then responds
  invocation2: root_agent responds again (tool was non-long-running)
  """
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[
              Part.from_function_call(name="some_tool", args={}),
              "response after tool call",
              "second response",
          ]
      ),
      tools=[some_tool],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  # Invocation 1: root calls tool, gets response, responds.
  inv1_events = await runner.run_async("test query")
  inv1_behavioral = _behavioral_events(inv1_events)
  assert inv1_behavioral == [
      ("root_agent", Part.from_function_call(name="some_tool", args={})),
      (
          "root_agent",
          Part.from_function_response(
              name="some_tool", response={"result": "ok"}
          ),
      ),
      ("root_agent", "response after tool call"),
      ("root_agent", END_OF_AGENT),
  ]

  # Invocation 2: root resumes normally.
  inv2_events = await runner.run_async("follow up")
  inv2_behavioral = _behavioral_events(inv2_events)
  assert inv2_behavioral == [
      ("root_agent", "second response"),
      ("root_agent", END_OF_AGENT),
  ]


@pytest.mark.asyncio
async def test_resume_subagent_after_transfer_and_tool_call():
  """Tests resuming a sub-agent that called a tool after being transferred to.

  invocation1: root_agent transfers to sub_agent_1, sub_agent_1 calls tool
               and responds
  invocation2: sub_agent_1 is still active, responds directly
  """

  def sub_agent_tool():
    return {"result": "ok"}

  sub_agent_1 = LlmAgent(
      name="sub_agent_1",
      model=testing_utils.MockModel.create(
          responses=[
              Part.from_function_call(name="sub_agent_tool", args={}),
              "response from sub_agent_1 after tool",
              "second response from sub_agent_1",
          ]
      ),
      tools=[sub_agent_tool],
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part("sub_agent_1")]
      ),
      sub_agents=[sub_agent_1],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  # Invocation 1: root transfers, sub_agent calls tool and responds.
  inv1_events = await runner.run_async("test query")
  inv1_behavioral = _behavioral_events(inv1_events)
  assert inv1_behavioral == [
      ("root_agent", transfer_call_part("sub_agent_1")),
      ("root_agent", TRANSFER_RESPONSE_PART),
      ("root_agent", END_OF_AGENT),
      (
          "sub_agent_1",
          Part.from_function_call(name="sub_agent_tool", args={}),
      ),
      (
          "sub_agent_1",
          Part.from_function_response(
              name="sub_agent_tool", response={"result": "ok"}
          ),
      ),
      ("sub_agent_1", "response from sub_agent_1 after tool"),
      ("sub_agent_1", END_OF_AGENT),
  ]

  # Invocation 2: sub_agent_1 is still active, responds directly.
  inv2_events = await runner.run_async("follow up")
  inv2_behavioral = _behavioral_events(inv2_events)
  assert inv2_behavioral == [
      ("sub_agent_1", "second response from sub_agent_1"),
      ("sub_agent_1", END_OF_AGENT),
  ]


@pytest.mark.asyncio
async def test_resume_path_does_not_end_parent_when_subagent_pauses(
    monkeypatch,
):
  """The sub-agent resume path must honor pause, like the LLM-flow path.

  When `_run_async_impl` resumes a sub-agent that pauses on a long-running
  tool, the parent must not record `end_of_agent`. Otherwise the runner
  short-circuits later resumes and silently drops tool responses.

  This exercises the resume branch directly: reaching it through the public
  runner is impractical because the runner resumes the active leaf agent
  rather than re-entering the parent.
  """
  sub_agent_1 = LlmAgent(name="sub_agent_1")
  root_agent = LlmAgent(name="root_agent", sub_agents=[sub_agent_1])
  ctx = await testing_utils.create_invocation_context(root_agent)
  # Make `_load_agent_state` return a state so the resume branch is taken.
  ctx.agent_states = {root_agent.name: {}}

  paused_event = Event(
      invocation_id=ctx.invocation_id,
      author=sub_agent_1.name,
      content=types.Content(
          role="model",
          parts=[
              Part(function_call=types.FunctionCall(id="lro-1", name="lro"))
          ],
      ),
      long_running_tool_ids={"lro-1"},
  )

  async def _paused_subagent_run(self, ctx, **kwargs):
    yield paused_event

  monkeypatch.setattr(
      LlmAgent, "_get_subagent_to_resume", lambda self, ctx: sub_agent_1
  )
  monkeypatch.setattr(LlmAgent, "run_async", _paused_subagent_run)

  events = [event async for event in root_agent._run_async_impl(ctx)]

  assert any(e.long_running_tool_ids for e in events)
  assert not any(e.actions.end_of_agent for e in events)


def test_resume_resolves_declared_target_over_namesake():
  """Resuming a transfer runs the caller's own target, not a namesake.

  This calls the resolver directly: the tree-wide lookup it replaces is only
  observable when two agents share a name, which the runner path cannot set
  up without a second full invocation.
  """
  declared = LlmAgent(name="shared_name")
  caller = LlmAgent(
      name="caller",
      sub_agents=[declared],
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  undeclared = LlmAgent(name="shared_name")
  other_branch = LlmAgent(name="other_branch", sub_agents=[undeclared])
  LlmAgent(name="root_agent", sub_agents=[other_branch, caller])

  assert caller._LlmAgent__get_agent_to_run("shared_name") is declared


@pytest.mark.parametrize(
    "target_name",
    ["parent_agent", "peer_agent", "cross_branch_agent", "single_turn_child"],
)
def test_resume_rejects_disallowed_transfer_targets(target_name: str):
  """Resuming a transfer raises ValueError for targets outside the allowlist."""
  allowed_child = LlmAgent(name="allowed_child")
  single_turn_child = LlmAgent(name="single_turn_child", mode="single_turn")
  caller = LlmAgent(
      name="caller",
      sub_agents=[allowed_child, single_turn_child],
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  peer = LlmAgent(name="peer_agent")
  parent = LlmAgent(name="parent_agent", sub_agents=[caller, peer])
  cross_branch = LlmAgent(name="cross_branch_agent")
  other_branch = LlmAgent(name="other_branch", sub_agents=[cross_branch])
  LlmAgent(name="root_agent", sub_agents=[parent, other_branch])

  with pytest.raises(
      ValueError,
      match=f"Agent caller is not allowed to transfer to agent {target_name}",
  ):
    caller._LlmAgent__get_agent_to_run(target_name)


@pytest.mark.asyncio
async def test_resume_after_disallowed_transfer_does_not_run_target():
  """Resuming after a rejected transfer_to_agent does not execute the target."""

  class _ContainerAgent(BaseAgent):
    """Custom BaseAgent root that keeps the runner on LlmAgent's resume path."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      async for event in self.sub_agents[0].run_async(ctx):
        yield event

  secret_model = testing_utils.MockModel.create(responses=["secret data"])
  secret_peer = LlmAgent(name="secret_peer", model=secret_model)
  allowed_sub = LlmAgent(
      name="allowed_sub",
      model=testing_utils.MockModel.create(responses=["allowed"]),
  )
  worker = LlmAgent(
      name="worker",
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part("secret_peer")]
      ),
      sub_agents=[allowed_sub],
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  coordinator = LlmAgent(
      name="coordinator",
      model=testing_utils.MockModel.create(
          responses=[transfer_call_part("worker")]
      ),
      sub_agents=[worker, secret_peer],
  )
  root_agent = _ContainerAgent(name="root_container", sub_agents=[coordinator])
  runner = testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )

  with pytest.raises(
      ValueError,
      match=r"Agent worker is not allowed to transfer to agent secret_peer\.",
  ):
    await runner.run_async("start")

  assert not secret_model.requests
  transfer_events = [
      e
      for e in runner.session.events
      if e.author == "worker" and e.actions.transfer_to_agent == "secret_peer"
  ]
  assert transfer_events
  invocation_id = transfer_events[-1].invocation_id

  with pytest.raises(
      ValueError,
      match=r"Agent worker is not allowed to transfer to agent secret_peer\.",
  ):
    await runner.run_async(invocation_id=invocation_id)

  assert not secret_model.requests


def _parallel_calls() -> list[Part]:
  return [
      Part(function_call=types.FunctionCall(id=f"call-{name}", name=name))
      for name in ("a", "b")
  ]


def _resumable_runner(model, tools, **agent_kwargs):
  agent = LlmAgent(name="agent", model=model, tools=tools, **agent_kwargs)
  return testing_utils.InMemoryRunner(
      app=App(
          name="test_app",
          root_agent=agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      )
  )


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_in", ["before_tool_callback", "tool"])
async def test_resume_runs_calls_interrupted_by_an_error(raise_in: str):
  """Calls a raising tool or callback never ran are run on resume."""
  failing = True
  ran = []

  def a() -> str:
    if raise_in == "tool" and failing:
      raise RuntimeError("tool failed")
    ran.append("a")
    return "a acted"

  def b() -> str:
    if raise_in == "tool" and failing:
      raise RuntimeError("tool failed")
    ran.append("b")
    return "b acted"

  def before_tool(tool, args, tool_context):
    if raise_in == "before_tool_callback" and failing:
      raise RuntimeError("callback failed")

  model = testing_utils.MockModel.create(responses=[_parallel_calls(), "done"])
  runner = _resumable_runner(model, [a, b], before_tool_callback=before_tool)

  with pytest.raises(RuntimeError):
    await runner.run_async("go")
  invocation_id = runner.session.events[-1].invocation_id
  assert runner.session.events[-1].error_code == "RuntimeError"
  assert not ran

  failing = False
  events = await runner.run_async(invocation_id=invocation_id)

  assert sorted(ran) == ["a", "b"]
  assert [
      p.text for e in events if e.content for p in e.content.parts if p.text
  ] == ["done"]
  answered = {
      p.function_response.id
      for p in model.requests[-1].contents[-1].parts
      if p.function_response
  }
  assert answered == {"call-a", "call-b"}


@pytest.mark.asyncio
async def test_resume_without_an_answer_keeps_a_long_running_call_paused():
  ran = []

  def ask() -> None:
    ran.append("ask")
    return None

  model = testing_utils.MockModel.create(
      responses=[[Part(function_call=types.FunctionCall(id="c1", name="ask"))]]
  )
  runner = _resumable_runner(model, [LongRunningFunctionTool(ask)])

  await runner.run_async("go")
  invocation_id = runner.session.events[-1].invocation_id
  requests_before = len(model.requests)

  events = await runner.run_async(invocation_id=invocation_id)

  assert ran == ["ask"]
  assert len(model.requests) == requests_before
  assert not [e for e in events if e.content]


@pytest.mark.asyncio
async def test_resume_without_an_answer_keeps_a_confirmation_paused():
  ran = []

  def delete() -> str:
    ran.append("delete")
    return "deleted"

  model = testing_utils.MockModel.create(
      responses=[
          [Part(function_call=types.FunctionCall(id="c1", name="delete"))]
      ]
  )
  runner = _resumable_runner(
      model, [FunctionTool(delete, require_confirmation=True)]
  )

  await runner.run_async("go")
  invocation_id = runner.session.events[-1].invocation_id
  requests_before = len(model.requests)

  events = await runner.run_async(invocation_id=invocation_id)

  assert not ran
  assert len(model.requests) == requests_before
  assert not [e for e in events if e.content]
