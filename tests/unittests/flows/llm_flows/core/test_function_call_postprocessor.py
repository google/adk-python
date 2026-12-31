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

"""Unit tests for flows.llm_flows.core._function_call_postprocessor."""

from __future__ import annotations

from contextlib import aclosing
from unittest import mock

from google.adk.agents.llm_agent import Agent
from google.adk.agents.loop_agent import LoopAgent
from google.adk.auth.auth_tool import AuthConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.flows.llm_flows.core import _function_call_postprocessor
from google.adk.flows.llm_flows.tools import _batch_executor
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .... import testing_utils


def _make_agent_tree():
  root = Agent(name='root')
  child1 = Agent(name='child1')
  child2 = Agent(name='child2')

  child1.parent_agent = root
  child2.parent_agent = root
  root.sub_agents = [child1, child2]
  return root, child1, child2


@pytest.mark.asyncio
async def test_transfer_to_sibling_disallowed_raises_value_error():
  """Transfer to sibling raises ValueError when disallow_transfer_to_peers is True."""
  _, child1, _ = _make_agent_tree()
  caller = child1
  caller.disallow_transfer_to_peers = True
  ctx = await testing_utils.create_invocation_context(caller)

  with pytest.raises(
      ValueError, match='child1 is not allowed to transfer to agent child2'
  ):
    _function_call_postprocessor.get_agent_to_run(ctx, 'child2')


@pytest.mark.asyncio
async def test_transfer_to_sibling_allowed_returns_agent():
  """Transfer to sibling returns the agent when disallow_transfer_to_peers is False."""
  _, child1, _ = _make_agent_tree()
  caller = child1
  caller.disallow_transfer_to_peers = False
  ctx = await testing_utils.create_invocation_context(caller)

  agent = _function_call_postprocessor.get_agent_to_run(ctx, 'child2')

  assert agent is not None
  assert agent.name == 'child2'


@pytest.mark.asyncio
async def test_transfer_to_unknown_agent_raises_value_error():
  """Transfer to unknown agent name raises ValueError."""
  _, child1, _ = _make_agent_tree()
  caller = child1
  ctx = await testing_utils.create_invocation_context(caller)

  with pytest.raises(ValueError, match='not found in the agent tree'):
    _function_call_postprocessor.get_agent_to_run(ctx, 'not_in_tree')


@pytest.mark.asyncio
async def test_transfer_to_self_allowed_when_peers_disallowed():
  """Transfer to self is allowed even when disallow_transfer_to_peers is True."""
  _, child1, _ = _make_agent_tree()
  caller = child1
  caller.disallow_transfer_to_peers = True
  ctx = await testing_utils.create_invocation_context(caller)

  agent = _function_call_postprocessor.get_agent_to_run(ctx, 'child1')

  assert agent is not None
  assert agent.name == 'child1'


@pytest.mark.asyncio
async def test_transfer_to_sibling_from_non_llm_agent_allowed():
  """Transfer to sibling is allowed when the caller is not an LlmAgent."""
  root = Agent(name='root')
  child1 = LoopAgent(name='child1')
  child2 = Agent(name='child2')

  child1.parent_agent = root
  child2.parent_agent = root
  root.sub_agents = [child1, child2]

  ctx = await testing_utils.create_invocation_context(child1)

  agent = _function_call_postprocessor.get_agent_to_run(ctx, 'child2')

  assert agent is not None
  assert agent.name == 'child2'


@pytest.mark.asyncio
async def test_transfer_to_unoffered_agent_raises_value_error():
  """Transfer to an agent that is only reachable through the tree is rejected."""
  _, child1, child2 = _make_agent_tree()
  grandchild2 = Agent(name='grandchild2')
  grandchild2.parent_agent = child2
  child2.sub_agents = [grandchild2]
  ctx = await testing_utils.create_invocation_context(child1)

  with pytest.raises(
      ValueError, match='child1 is not allowed to transfer to agent grandchild2'
  ):
    _function_call_postprocessor.get_agent_to_run(ctx, 'grandchild2')


@pytest.mark.asyncio
async def test_transfer_to_duplicate_name_returns_declared_target():
  """Transfer resolves the declared target, not a same-named agent elsewhere."""
  undeclared = Agent(name='shared_name')
  other_branch = Agent(name='other_branch', sub_agents=[undeclared])
  declared = Agent(name='shared_name')
  caller = Agent(
      name='caller',
      sub_agents=[declared],
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )
  Agent(name='root', sub_agents=[other_branch, caller])
  ctx = await testing_utils.create_invocation_context(caller)

  agent = _function_call_postprocessor.get_agent_to_run(ctx, 'shared_name')

  assert agent is declared


@pytest.mark.asyncio
async def test_transfer_to_self_returns_caller_when_name_is_duplicated():
  """Transfer to self returns the caller, not a same-named agent elsewhere."""
  namesake = Agent(name='caller')
  other_branch = Agent(name='other_branch', sub_agents=[namesake])
  caller = Agent(name='caller')
  Agent(name='root', sub_agents=[other_branch, caller])
  ctx = await testing_utils.create_invocation_context(caller)

  agent = _function_call_postprocessor.get_agent_to_run(ctx, 'caller')

  assert agent is caller


@pytest.mark.asyncio
async def test_transfer_to_parent_disallowed_raises_value_error():
  """Transfer to parent raises ValueError when disallow_transfer_to_parent is True."""
  _, child1, _ = _make_agent_tree()
  child1.disallow_transfer_to_parent = True
  ctx = await testing_utils.create_invocation_context(child1)

  with pytest.raises(
      ValueError, match='child1 is not allowed to transfer to agent root'
  ):
    _function_call_postprocessor.get_agent_to_run(ctx, 'root')


@pytest.mark.asyncio
async def test_transfer_to_parent_allowed_returns_agent():
  """Transfer to parent returns the agent when it is not disallowed."""
  _, child1, _ = _make_agent_tree()
  ctx = await testing_utils.create_invocation_context(child1)

  agent = _function_call_postprocessor.get_agent_to_run(ctx, 'root')

  assert agent is not None
  assert agent.name == 'root'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'is_error, abort_when, transfer, expected_stashed',
    [
        (True, 'before_yield', False, True),
        (True, 'at_yield', False, True),
        (True, 'never', False, False),
        (False, 'at_yield', False, True),
        (False, 'never', False, False),
        (False, 'at_yield', True, False),
        (False, 'complete', False, False),
    ],
)
async def test_postprocessor_abort_stashing(
    is_error: bool, abort_when: str, transfer: bool, expected_stashed: bool
):
  """Postprocessor stashes unpersisted plain responses only while aborting."""
  ctx = await testing_utils.create_invocation_context(Agent(name='agent'))
  event = Event(
      invocation_id=ctx.invocation_id,
      author='agent',
      content=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id='call-1', name='fast', response={'ok': True}
                  )
              )
          ],
      ),
      actions=(
          EventActions(transfer_to_agent='other')
          if transfer
          else EventActions(state_delta={'saved': True})
      ),
  )

  async def fake_handle(_ic, _fc_event, _tools_dict):
    if is_error:
      err = RuntimeError('boom')
      setattr(err, _batch_executor._KEPT_FUNCTION_RESPONSE_EVENT_ATTR, event)
      if abort_when == 'before_yield':
        ctx.abort()
      raise err
    return event

  fc_event = Event(invocation_id=ctx.invocation_id, author='agent')
  with mock.patch(
      'google.adk.flows.llm_flows.functions.handle_function_calls_async',
      side_effect=fake_handle,
  ):
    agen = _function_call_postprocessor.postprocess_handle_function_calls_async(
        ctx, fc_event, mock.MagicMock()
    )
    if abort_when == 'before_yield':
      with pytest.raises(RuntimeError, match='boom'):
        assert [ev async for ev in agen] == []
    elif abort_when == 'complete':
      async with aclosing(agen) as stream:
        assert [ev async for ev in stream] == [event]
    else:
      async with aclosing(agen) as stream:
        assert await anext(stream) == event
        if abort_when == 'at_yield':
          ctx.abort()

  assert ctx._abort_state.drain_kept_events() == (
      [event] if expected_stashed else []
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('other_kind', ['auth_with_state', 'transfer'])
async def test_postprocessor_mixed_batch_stashes_only_plain_deltas_on_abort(
    other_kind: str,
):
  """Mixed batch closed while aborting keeps only plain tool results and deltas."""

  async def fast_tool(tool_context: ToolContext) -> dict[str, str]:
    tool_context.state['shared'] = 'plain'
    return {'ok': 'plain'}

  async def other_tool(tool_context: ToolContext) -> dict[str, str]:
    tool_context.state['shared'] = 'other'
    tool_context.state['other_only'] = 'leaked'
    if other_kind == 'auth_with_state':
      tool_context.request_credential(
          AuthConfig.model_validate(
              {'authScheme': {'type': 'http', 'scheme': 'bearer'}}
          )
      )
    else:
      tool_context.actions.transfer_to_agent = 'sub'
    return {'ok': 'other'}

  agent = Agent(name='agent', tools=[fast_tool, other_tool])
  ctx = await testing_utils.create_invocation_context(agent)
  llm_request = mock.MagicMock()
  llm_request.tools_dict = {
      'fast_tool': FunctionTool(fast_tool),
      'other_tool': FunctionTool(other_tool),
  }
  fc_event = Event(
      invocation_id=ctx.invocation_id,
      author='agent',
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id='c1', name='fast_tool', args={}
                  )
              ),
              types.Part(
                  function_call=types.FunctionCall(
                      id='c2', name='other_tool', args={}
                  )
              ),
          ],
      ),
  )

  async with aclosing(
      _function_call_postprocessor.postprocess_handle_function_calls_async(
          ctx, fc_event, llm_request
      )
  ) as agen:
    await anext(agen)
    ctx.abort()

  stashed = ctx._abort_state.drain_kept_events()
  assert len(stashed) == 1
  assert [(fr.id, fr.name) for fr in stashed[0].get_function_responses()] == [
      ('c1', 'fast_tool')
  ]
  assert stashed[0].actions.state_delta == {'shared': 'plain'}
  assert not stashed[0].actions.requested_auth_configs
  assert stashed[0].actions.transfer_to_agent is None
