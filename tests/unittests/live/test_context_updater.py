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

from __future__ import annotations

import logging
from unittest import mock

from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.flows.llm_flows._base_llm_processor import BaseLlmRequestProcessor
from google.adk.flows.llm_flows.auto_flow import AutoFlow
from google.adk.flows.llm_flows.single_flow import SingleFlow
from google.adk.live import _context_updater
from google.adk.live.live_request_queue import LiveRequestQueue
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.adk.models.llm_request import LlmRequest
from google.adk.planners.plan_re_act_planner import PlanReActPlanner
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.load_artifacts_tool import load_artifacts_tool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .. import testing_utils

_MODEL = 'gemini-3.8-live'

# A change to each field, as session state or as an outside value.
_CHANGES = {
    'system_instruction': {'stage': 'transfer'},
    'tools': {'verified': True},
}


def lookup_account() -> str:
  return 'ok'


def verify_identity() -> str:
  return 'ok'


def transfer_funds() -> str:
  return 'ok'


def _read(context, outside: dict, key: str):
  """Reads a value from session state, falling back to an outside value."""
  state = context.state if context else {}
  return state.get(key, outside.get(key))


class _AccountTools(BaseToolset):
  """Lists transfer_funds once the caller is verified, else verify_identity.

  Lists no tools once the account is closed.
  """

  def __init__(self, outside: dict):
    super().__init__(disable_invocation_cache=True)
    self._outside = outside

  async def get_tools(self, readonly_context=None):
    if _read(readonly_context, self._outside, 'closed'):
      return []
    if _read(readonly_context, self._outside, 'verified'):
      return [FunctionTool(lookup_account), FunctionTool(transfer_funds)]
    return [FunctionTool(lookup_account), FunctionTool(verify_identity)]


class _ConnectionWithoutUpdates(BaseLlmConnection):
  """A connection that does not implement send_context_update."""

  async def send_history(self, history):
    pass

  async def send_content(self, content):
    pass

  async def send_realtime(self, blob):
    pass

  async def receive(self):
    return
    yield

  async def close(self):
    pass


class _PolicyProcessor(BaseLlmRequestProcessor):
  name = 'policy'

  async def run_async(self, invocation_context, llm_request):
    llm_request.append_instructions(['Follow the bank policy.'])
    return
    yield


def _agent(outside: dict | None = None, **kwargs) -> LlmAgent:
  """Returns an agent whose instruction and tools read state and `outside`."""
  outside = {} if outside is None else outside
  return LlmAgent(
      name='bank',
      model=_MODEL,
      instruction=lambda c: f'Stage: {_read(c, outside, "stage") or "greeting"}',
      tools=[_AccountTools(outside)],
      **kwargs,
  )


async def _context(outside: dict | None = None, **kwargs):
  return await testing_utils.create_invocation_context(
      _agent(outside, **kwargs)
  )


async def _connected_request(ctx, flow=None) -> LlmRequest:
  llm_request = LlmRequest(model=_MODEL)
  async for _ in (flow or SingleFlow())._preprocess_async(
      ctx, llm_request, live=True
  ):
    pass
  return llm_request


async def _save_state(ctx, state_delta) -> None:
  await ctx.session_service.append_event(
      ctx.session,
      Event(author='bank', actions=EventActions(state_delta=state_delta)),
  )


def _updater(ctx, llm_request, connection, flow=None):
  return _context_updater.ContextUpdater(
      flow=flow or SingleFlow(),
      llm_connection=connection,
      invocation_context=ctx,
      llm_request=llm_request,
  )


async def _connected_updater(ctx, connection):
  """Returns an updater for an open connection, past its initial check."""
  llm_request = await _connected_request(ctx)
  updater = _updater(ctx, llm_request, connection)
  await updater.update_context()
  return updater, llm_request


def _tool_names(tools) -> set[str]:
  return {d.name for tool in tools or [] for d in tool.function_declarations}


def _sent(connection, field: str) -> str | set[str] | None:
  """Returns the value of `field` in the last update sent."""
  value = connection.send_context_update.await_args.kwargs[field]
  return _tool_names(value) if field == 'tools' and value else value


def _changed_value(field: str) -> str:
  return (
      'Stage: transfer' if field == 'system_instruction' else 'transfer_funds'
  )


def _spy_build(**kwargs):
  return mock.patch.object(
      _context_updater,
      '_build_live_context',
      return_value=LlmRequest(),
      **kwargs,
  )


@pytest.mark.parametrize('field', list(_CHANGES))
class TestUpdateContextTriggers:
  """The instruction or tools are sent when state changes or a turn ends."""

  async def test_sends_change_after_state_change(self, field):
    ctx = await _context()
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, _CHANGES[field])

    await updater.update_context()

    assert _changed_value(field) in _sent(connection, field)

  async def test_sends_change_after_turn_end(self, field):
    outside = {}
    ctx = await _context(outside)
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    outside.update(_CHANGES[field])
    updater.mark_turn_ended()

    await updater.update_context()

    assert _changed_value(field) in _sent(connection, field)

  async def test_sends_nothing_before_state_change_or_turn_end(self, field):
    outside = {}
    ctx = await _context(outside)
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    outside.update(_CHANGES[field])

    await updater.update_context()

    connection.send_context_update.assert_not_awaited()


class _UncomparableValue:
  """A state value whose equality check raises, like a NumPy array's."""

  def __eq__(self, other):
    raise ValueError('ambiguous')


class TestUpdateContextPayload:

  async def test_sends_new_tool_instruction_after_turn_end(self):
    ctx = await testing_utils.create_invocation_context(
        LlmAgent(name='bank', model=_MODEL, tools=[load_artifacts_tool])
    )
    ctx.live_request_queue = LiveRequestQueue()

    async def save(filename):
      await ctx.artifact_service.save_artifact(
          app_name=ctx.app_name,
          user_id=ctx.user_id,
          session_id=ctx.session.id,
          filename=filename,
          artifact=types.Part.from_text(text='data'),
      )

    await save('statement.txt')
    connection = mock.AsyncMock()
    updater, llm_request = await _connected_updater(ctx, connection)
    await save('receipt.txt')
    updater.mark_turn_ended()

    await updater.update_context()

    assert 'statement.txt' in llm_request.config.system_instruction
    assert 'receipt.txt' in _sent(connection, 'system_instruction')

  async def test_sends_nothing_when_context_unchanged(self):
    ctx = await _context()
    connection = mock.AsyncMock()

    await _connected_updater(ctx, connection)

    connection.send_context_update.assert_not_awaited()

  @pytest.mark.parametrize(
      'changed, unchanged',
      [('system_instruction', 'tools'), ('tools', 'system_instruction')],
  )
  async def test_sends_none_for_unchanged_field(self, changed, unchanged):
    ctx = await _context()
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, _CHANGES[changed])

    await updater.update_context()

    assert _sent(connection, unchanged) is None

  async def test_sends_empty_tools_when_all_tools_removed(self):
    """None means unchanged, so removing every tool sends an empty list."""
    ctx = await _context()
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'closed': True})

    await updater.update_context()

    assert connection.send_context_update.await_args.kwargs['tools'] == []

  async def test_updates_request_after_send(self):
    """A reconnect builds its setup from the request."""
    ctx = await _context()
    updater, llm_request = await _connected_updater(ctx, mock.AsyncMock())
    await _save_state(ctx, {'stage': 'transfer', 'verified': True})

    await updater.update_context()

    assert 'Stage: transfer' in llm_request.config.system_instruction
    assert 'transfer_funds' in _tool_names(llm_request.config.tools)
    assert 'transfer_funds' in llm_request.tools_dict

  async def test_does_not_resend_sent_context(self):
    ctx = await _context()
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'stage': 'transfer'})
    await updater.update_context()
    updater.mark_turn_ended()

    await updater.update_context()

    connection.send_context_update.assert_awaited_once()


class TestUpdateContextRebuilds:
  """A rebuild runs only when state changed or a turn ended."""

  async def test_rebuilds_after_nested_state_write(self):
    agent = LlmAgent(
        name='bank',
        model=_MODEL,
        instruction=lambda c: f'Language: {c.state["prefs"]["language"]}',
    )
    ctx = await testing_utils.create_invocation_context(agent)
    ctx.session.state['prefs'] = {'language': 'English'}
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    tool_state = ToolContext(ctx).state
    tool_state['prefs']['language'] = 'French'
    assert tool_state.has_delta()
    await _save_state(ctx, dict(tool_state._delta))

    await updater.update_context()

    assert 'Language: French' in _sent(connection, 'system_instruction')

  async def test_skips_rebuild_when_events_do_not_change_state(self):
    ctx = await _context()
    updater = _updater(ctx, LlmRequest(), mock.AsyncMock())

    with _spy_build() as build:
      await updater.update_context()
      build.reset_mock()
      await ctx.session_service.append_event(ctx.session, Event(author='bank'))
      await updater.update_context()

    build.assert_not_awaited()

  async def test_rebuilds_when_state_comparison_raises(self):
    ctx = await _context()
    # Same keys before and after, so the values are compared.
    ctx.session.state.update(
        {'data': _UncomparableValue(), 'stage': 'greeting'}
    )
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'stage': 'transfer'})

    await updater.update_context()

    assert 'Stage: transfer' in _sent(connection, 'system_instruction')

  async def test_rebuilds_after_turn_end_reported_during_rebuild(self):
    ctx = await _context()
    updater = _updater(ctx, LlmRequest(), mock.AsyncMock())

    async def _build_while_turn_ends(*args, **kwargs):
      updater.mark_turn_ended()
      return LlmRequest()

    with _spy_build(side_effect=_build_while_turn_ends) as build:
      await updater.update_context()
      build.reset_mock()
      await updater.update_context()

    build.assert_awaited_once()


class TestUpdateContextDisabled:

  async def test_run_config_flag_disables_updates(self):
    ctx = await _context()
    ctx.run_config = RunConfig(enable_live_context_updates=False)
    connection = mock.AsyncMock()

    await _updater(ctx, LlmRequest(), connection).update_context()

    connection.send_context_update.assert_not_awaited()

  async def test_unknown_request_processor_disables_updates(self):
    ctx = await _context()
    connection = mock.AsyncMock()
    flow = SingleFlow()
    flow.insert_request_processor_after('instructions', _PolicyProcessor())

    await _updater(ctx, LlmRequest(), connection, flow).update_context()

    connection.send_context_update.assert_not_awaited()

  async def test_unknown_request_processor_logs_info(self, caplog):
    ctx = await _context()
    flow = SingleFlow()
    flow.insert_request_processor_after('instructions', _PolicyProcessor())

    with caplog.at_level(logging.INFO):
      _updater(ctx, LlmRequest(), mock.AsyncMock(), flow)

    assert any(
        'policy' in record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
    )

  async def test_connection_without_send_context_update_disables_updates(
      self, caplog
  ):
    ctx = await _context()

    with caplog.at_level(logging.INFO):
      updater, llm_request = await _connected_updater(
          ctx, _ConnectionWithoutUpdates()
      )
    await _save_state(ctx, {'stage': 'transfer'})
    await updater.update_context()

    assert any(
        'send_context_update' in record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
    )
    assert 'Stage: greeting' in llm_request.config.system_instruction

  async def test_cfc_disables_updates(self):
    ctx = await _context()
    ctx.run_config = RunConfig(support_cfc=True)
    connection = mock.AsyncMock()
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'stage': 'transfer'})

    await updater.update_context()

    connection.send_context_update.assert_not_awaited()

  def test_built_in_request_processors_are_known(self):
    assert _context_updater._unknown_processors(AutoFlow()) == []


class TestUpdateContextErrors:

  async def test_unsupported_connection_disables_updates(self):
    ctx = await _context()
    connection = mock.AsyncMock()
    connection.send_context_update.side_effect = RuntimeError
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'stage': 'transfer'})
    await updater.update_context()
    await _save_state(ctx, {'verified': True})

    await updater.update_context()

    connection.send_context_update.assert_awaited_once()

  async def test_unsupported_connection_keeps_request(self):
    ctx = await _context()
    connection = mock.AsyncMock()
    connection.send_context_update.side_effect = RuntimeError
    updater, llm_request = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'stage': 'transfer'})

    await updater.update_context()

    assert 'Stage: greeting' in llm_request.config.system_instruction

  async def test_unsupported_connection_logs_warning(self, caplog):
    ctx = await _context()
    connection = mock.AsyncMock()
    connection.send_context_update.side_effect = RuntimeError
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'stage': 'transfer'})

    with caplog.at_level(logging.WARNING):
      await updater.update_context()

    assert any(record.levelno == logging.WARNING for record in caplog.records)

  async def test_retries_after_send_error(self):
    ctx = await _context()
    connection = mock.AsyncMock()
    connection.send_context_update.side_effect = ConnectionError
    updater, _ = await _connected_updater(ctx, connection)
    await _save_state(ctx, {'stage': 'transfer'})
    await updater.update_context()
    await _save_state(ctx, {'verified': True})

    await updater.update_context()

    assert connection.send_context_update.await_count == 2

  async def test_retries_after_rebuild_error(self):
    ctx = await _context()
    updater = _updater(ctx, LlmRequest(), mock.AsyncMock())

    with _spy_build(side_effect=ValueError) as build:
      await updater.update_context()
      build.reset_mock()
      await _save_state(ctx, {'stage': 'transfer'})
      await updater.update_context()

    build.assert_awaited_once()


class TestBuildLiveContext:

  @pytest.mark.parametrize(
      'flow, agent_options',
      [
          (SingleFlow, {}),
          (SingleFlow, {'planner': PlanReActPlanner()}),
          (SingleFlow, {'static_instruction': 'You are a bank assistant.'}),
          (AutoFlow, {'sub_agents': [LlmAgent(name='teller', model=_MODEL)]}),
      ],
      ids=['plain', 'planner', 'static_instruction', 'transfer'],
  )
  async def test_matches_connected_request_for_unchanged_state(
      self, flow, agent_options
  ):
    ctx = await _context(**agent_options)
    llm_request = await _connected_request(ctx, flow())

    scratch = await _context_updater._build_live_context(
        flow(), ctx, llm_request
    )

    assert (scratch.config.system_instruction, scratch.config.tools) == (
        llm_request.config.system_instruction,
        llm_request.config.tools,
    )

  async def test_does_not_modify_request(self):
    ctx = await _context()
    llm_request = await _connected_request(ctx)
    instruction = llm_request.config.system_instruction
    await _save_state(ctx, {'stage': 'transfer'})

    await _context_updater._build_live_context(SingleFlow(), ctx, llm_request)

    assert llm_request.config.system_instruction == instruction
