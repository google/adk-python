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

"""Tests for using Workflow as an LlmAgent sub-agent (issue #8530)."""

from __future__ import annotations

from typing import Any
from typing import cast

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import Agent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.request_input import RequestInput
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.utils.agent_info import get_agents_dict
from google.adk.workflow import node
from google.adk.workflow import START
from google.adk.workflow import Workflow
from google.genai import types
from google.genai.types import Part
import pytest

from tests.unittests import testing_utils


def _transfer_call_part(agent_name: str) -> Part:
  return Part.from_function_call(
      name='transfer_to_agent', args={'agent_name': agent_name}
  )


_TRANSFER_RESPONSE_PART = Part.from_function_response(
    name='transfer_to_agent', response={'result': None}
)


def test_workflow_sub_agent_tree_parent_lookup_and_clone() -> None:
  """Verify tree linkage, find_agent, single-parent guard, and recursive clone."""
  inner_agent = Agent(name='inner_agent')
  wf = Workflow(
      name='order_workflow',
      description='Processes multi-step customer orders.',
      edges=[(START, inner_agent)],
  )
  root = Agent(name='coordinator', sub_agents=[wf])

  assert wf.parent_agent is root
  assert wf.root_agent is root
  assert root.find_agent('order_workflow') is wf
  assert root.find_sub_agent('order_workflow') is wf
  graph_inner = wf.find_agent('inner_agent')
  assert graph_inner is not None
  assert root.find_agent('inner_agent') is graph_inner

  # Single-parent invariant matches BaseAgent
  with pytest.raises(ValueError, match='already has a parent agent'):
    Agent(name='other_parent', sub_agents=[wf])

  # Clone preserves distinct Workflow & inner graph nodes and rebinds parent_agent
  cloned_root = root.clone(update={'name': 'cloned_coordinator'})
  cloned_wf = cloned_root.sub_agents[0]
  assert isinstance(cloned_wf, Workflow)
  assert cloned_wf is not wf
  assert cloned_wf.parent_agent is cloned_root
  assert cloned_wf.root_agent is cloned_root
  assert cloned_wf.find_agent('inner_agent') is not graph_inner

  with pytest.raises(ValueError, match='Cannot update `parent_agent`'):
    wf.clone(update={'parent_agent': root})
  with pytest.raises(ValueError, match='Cannot update nonexistent fields'):
    wf.clone(update={'nonexistent_field': 123})


@pytest.mark.parametrize('is_resumable', [True, False])
def test_llm_agent_transfer_to_workflow_and_next_turn_routing(
    is_resumable: bool,
) -> None:
  """Coordinator transfers to Workflow sub-agent; next user turn returns to coordinator."""
  responses: Any = [
      _transfer_call_part('pipeline_wf'),
      'step_1_done',
      'step_2_done',
      'coordinator_turn_2',
  ]
  mock_model = testing_utils.MockModel.create(responses=responses)
  step_1 = Agent(name='step_1', model=mock_model)
  step_2 = Agent(name='step_2', model=mock_model)
  pipeline_wf = Workflow(
      name='pipeline_wf',
      description='Runs step_1 then step_2.',
      edges=[(START, step_1), (step_1, step_2)],
  )
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[pipeline_wf],
  )
  app = App(
      name='test_app',
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: root_agent transfers to pipeline_wf -> runs step_1 and step_2
  events_t1 = testing_utils.simplify_events(runner.run('run pipeline'))
  assert events_t1 == [
      ('root_agent', _transfer_call_part('pipeline_wf')),
      ('root_agent', _TRANSFER_RESPONSE_PART),
      ('step_1', 'step_1_done'),
      ('step_2', 'step_2_done'),
  ]

  # Turn 2: conversation returns to root_agent (does not stick inside step_2)
  events_t2 = testing_utils.simplify_events(runner.run('next question'))
  assert events_t2 == [
      ('root_agent', 'coordinator_turn_2'),
  ]


def test_peer_agent_transfer_to_sibling_workflow_and_peer_restriction() -> None:
  """Peer LlmAgent can transfer to a sibling Workflow unless disallowed."""
  responses: Any = [
      _transfer_call_part('triage_agent'),
      _transfer_call_part('fulfillment_wf'),
      'fulfilled',
  ]
  mock_model = testing_utils.MockModel.create(responses=responses)
  worker = Agent(name='worker', model=mock_model)
  fulfillment_wf = Workflow(
      name='fulfillment_wf',
      description='Fulfills orders.',
      edges=[(START, worker)],
  )
  triage_agent = Agent(name='triage_agent', model=mock_model)
  root = Agent(
      name='root_agent',
      model=mock_model,
      sub_agents=[triage_agent, fulfillment_wf],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name='test_app', root_agent=root)
  )

  events = testing_utils.simplify_events(runner.run('order item'))
  assert events == [
      ('root_agent', _transfer_call_part('triage_agent')),
      ('root_agent', _TRANSFER_RESPONSE_PART),
      ('triage_agent', _transfer_call_part('fulfillment_wf')),
      ('triage_agent', _TRANSFER_RESPONSE_PART),
      ('worker', 'fulfilled'),
  ]


@pytest.mark.asyncio
async def test_workflow_sub_agent_hitl_request_input_pause_and_resume() -> None:
  """Workflow sub-agent pauses on RequestInput and resumes downstream graph steps."""

  @node(rerun_on_resume=False)
  async def ask_approval(*, ctx: Context, node_input: Any) -> Any:
    del ctx, node_input
    yield RequestInput(
        interrupt_id='approve-order-1',
        message='Approve order #42?',
    )

  @node
  async def finalize_order(*, ctx: Context, node_input: Any) -> str:
    del ctx
    return f'finalized:{node_input}'

  approval_wf = Workflow(
      name='approval_wf',
      description='Requests approval and finalizes order.',
      edges=[(START, ask_approval), (ask_approval, finalize_order)],
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(
          responses=[_transfer_call_part('approval_wf')]
      ),
      sub_agents=[approval_wf],
  )

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='u1', session_id='s1'
  )
  runner = Runner(
      app=App(
          name='test_app',
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      ),
      session_service=session_service,
  )

  # Turn 1: transfers to approval_wf and pauses at ask_approval
  events1 = [
      e
      async for e in runner.run_async(
          user_id='u1',
          session_id='s1',
          new_message=types.Content(
              role='user', parts=[Part(text='process order')]
          ),
      )
  ]
  interrupt_events = [e for e in events1 if e.long_running_tool_ids]
  assert len(interrupt_events) == 1
  fc = interrupt_events[0].get_function_calls()[0]
  assert fc.id == 'approve-order-1'

  # Turn 2: answer RequestInput -> workflow resumes ask_approval and runs finalize_order
  resume_msg = types.Content(
      role='user',
      parts=[
          Part(
              function_response=types.FunctionResponse(
                  id='approve-order-1',
                  name=fc.name,
                  response={'decision': 'approved'},
              )
          )
      ],
  )
  events2 = [
      e
      async for e in runner.run_async(
          user_id='u1',
          session_id='s1',
          new_message=resume_msg,
      )
  ]
  outputs = [e.output for e in events2 if e.output is not None]
  assert "finalized:{'decision': 'approved'}" in outputs


@pytest.mark.asyncio
async def test_workflow_sub_agent_lro_llm_node_pause_and_downstream_resume() -> (
    None
):
  """LRO pause in an LlmAgent inside a Workflow sub-agent resumes and runs downstream nodes."""

  def request_signoff() -> None:
    return None

  lro_tool = LongRunningFunctionTool(request_signoff)
  step_a_responses: Any = [
      Part(
          function_call=types.FunctionCall(
              name='request_signoff', args={}, id='lro-signoff-1'
          )
      ),
      'step_a_approved',
  ]
  step_a = Agent(
      name='step_a',
      tools=[lro_tool],
      model=testing_utils.MockModel.create(responses=step_a_responses),
  )
  step_b = Agent(
      name='step_b',
      model=testing_utils.MockModel.create(responses=['step_b_completed']),
  )
  wf = Workflow(
      name='signoff_wf',
      description='Two-step signoff workflow.',
      edges=[(START, step_a), (step_a, step_b)],
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(
          responses=[_transfer_call_part('signoff_wf')]
      ),
      sub_agents=[wf],
  )

  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name='test_app', user_id='u1', session_id='s1'
  )
  runner = Runner(
      app=App(
          name='test_app',
          root_agent=root_agent,
          resumability_config=ResumabilityConfig(is_resumable=True),
      ),
      session_service=session_service,
  )

  # Turn 1: pauses at step_a's LRO call
  events1 = [
      e
      async for e in runner.run_async(
          user_id='u1',
          session_id='s1',
          new_message=types.Content(role='user', parts=[Part(text='go')]),
      )
  ]
  assert any(
      'lro-signoff-1' in (e.long_running_tool_ids or set()) for e in events1
  )

  # Turn 2: respond to LRO -> step_a finishes AND downstream step_b runs!
  events2 = [
      e
      async for e in runner.run_async(
          user_id='u1',
          session_id='s1',
          new_message=types.Content(
              role='user',
              parts=[
                  Part(
                      function_response=types.FunctionResponse(
                          id='lro-signoff-1',
                          name='request_signoff',
                          response={'signed': True},
                      )
                  )
              ],
          ),
      )
  ]
  simplified2 = testing_utils.simplify_events(events2)
  assert ('step_a', 'step_a_approved') in simplified2
  assert ('step_b', 'step_b_completed') in simplified2


@pytest.mark.asyncio
async def test_get_agents_dict_and_legacy_run_async_bridge() -> None:
  """get_agents_dict and legacy SequentialAgent.run_async handle Workflow sub-agents."""
  leaf = Agent(
      name='leaf_llm',
      model=testing_utils.MockModel.create(responses=['from_leaf']),
  )
  wf = Workflow(name='inner_wf', edges=[(START, leaf)])
  root = Agent(
      name='root_llm',
      model=testing_utils.MockModel.create(responses=['from_root']),
      sub_agents=[wf],
  )

  agents_map = await get_agents_dict(root)
  assert set(agents_map.keys()) == {'root_llm', 'leaf_llm'}
  assert agents_map['root_llm'].sub_agents == ['leaf_llm']

  # Legacy SequentialAgent calls `sub_agent.run_async(ctx)` directly
  seq = SequentialAgent(name='legacy_seq', sub_agents=[wf.clone()])
  runner = testing_utils.InMemoryRunner(cast(Any, seq))
  events = testing_utils.simplify_events(await runner.run_async('hello'))
  assert ('leaf_llm', 'from_leaf') in events
