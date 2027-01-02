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

"""Testings for the SequentialAgent."""

from typing import AsyncGenerator
from unittest.mock import patch

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.loop_agent import LoopAgent
from google.adk.agents.loop_agent import LoopAgentState
from google.adk.apps import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
import pytest
from typing_extensions import override

from .. import testing_utils

END_OF_AGENT = testing_utils.END_OF_AGENT


class _TestingAgent(BaseAgent):

  @override
  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=types.Content(
            parts=[types.Part(text=f'Hello, async {self.name}!')]
        ),
    )

  @override
  async def _run_live_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=types.Content(
            parts=[types.Part(text=f'Hello, live {self.name}!')]
        ),
    )


class _TestingAgentWithEscalateAction(BaseAgent):

  @override
  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=types.Content(
            parts=[types.Part(text=f'Hello, async {self.name}!')]
        ),
        actions=EventActions(escalate=True),
    )
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=types.Content(
            parts=[types.Part(text='I have done my job after escalation!!')]
        ),
    )


class _TestingAgentEscalatingOnThirdRun(BaseAgent):
  """Escalates on its third run so that an uncapped loop still terminates."""

  runs: int = 0

  @override
  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    self.runs += 1
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=types.Content(parts=[types.Part(text=f'Run {self.runs}!')]),
        actions=EventActions(escalate=self.runs == 3),
    )


async def _create_parent_invocation_context(
    test_name: str, agent: BaseAgent, resumable: bool = False
) -> InvocationContext:
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  return InvocationContext(
      invocation_id=f'{test_name}_invocation_id',
      agent=agent,
      session=session,
      session_service=session_service,
      resumability_config=ResumabilityConfig(is_resumable=resumable),
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('resumable', [True, False])
async def test_run_async(request: pytest.FixtureRequest, resumable: bool):
  agent = _TestingAgent(name=f'{request.function.__name__}_test_agent')
  loop_agent = LoopAgent(
      name=f'{request.function.__name__}_test_loop_agent',
      max_iterations=2,
      sub_agents=[
          agent,
      ],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent, resumable=resumable
  )
  events = [e async for e in loop_agent.run_async(parent_ctx)]

  simplified_events = testing_utils.simplify_resumable_app_events(events)
  if resumable:
    expected_events = [
        (
            loop_agent.name,
            {'current_sub_agent': agent.name, 'times_looped': 0},
        ),
        (agent.name, f'Hello, async {agent.name}!'),
        (
            loop_agent.name,
            {'current_sub_agent': agent.name, 'times_looped': 1},
        ),
        (agent.name, f'Hello, async {agent.name}!'),
        (loop_agent.name, END_OF_AGENT),
    ]
  else:
    expected_events = [
        (agent.name, f'Hello, async {agent.name}!'),
        (agent.name, f'Hello, async {agent.name}!'),
    ]
  assert simplified_events == expected_events


@pytest.mark.asyncio
async def test_resume_async(request: pytest.FixtureRequest):
  agent_1 = _TestingAgent(name=f'{request.function.__name__}_test_agent_1')
  agent_2 = _TestingAgent(name=f'{request.function.__name__}_test_agent_2')
  loop_agent = LoopAgent(
      name=f'{request.function.__name__}_test_loop_agent',
      max_iterations=2,
      sub_agents=[
          agent_1,
          agent_2,
      ],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent, resumable=True
  )
  parent_ctx.agent_states[loop_agent.name] = LoopAgentState(
      current_sub_agent=agent_2.name, times_looped=1
  ).model_dump(mode='json')

  events = [e async for e in loop_agent.run_async(parent_ctx)]

  simplified_events = testing_utils.simplify_resumable_app_events(events)
  expected_events = [
      (agent_2.name, f'Hello, async {agent_2.name}!'),
      (loop_agent.name, END_OF_AGENT),
  ]
  assert simplified_events == expected_events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'max_iterations, expected_runs',
    [(0, 0), (-1, 0), (None, 3), (2, 2)],
)
async def test_run_async_number_of_passes(
    request: pytest.FixtureRequest,
    max_iterations: int | None,
    expected_runs: int,
):
  agent = _TestingAgentEscalatingOnThirdRun(
      name=f'{request.function.__name__}_test_agent'
  )
  loop_agent = LoopAgent(
      name=f'{request.function.__name__}_test_loop_agent',
      max_iterations=max_iterations,
      sub_agents=[agent],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent
  )

  async for _ in loop_agent.run_async(parent_ctx):
    pass

  assert agent.runs == expected_runs


@pytest.mark.asyncio
async def test_run_async_skip_if_no_sub_agent(request: pytest.FixtureRequest):
  loop_agent = LoopAgent(
      name=f'{request.function.__name__}_test_loop_agent',
      max_iterations=2,
      sub_agents=[],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent
  )
  events = [e async for e in loop_agent.run_async(parent_ctx)]
  assert not events


@pytest.mark.asyncio
@pytest.mark.parametrize('resumable', [True, False])
async def test_run_async_with_escalate_action(
    request: pytest.FixtureRequest, resumable: bool
):
  non_escalating_agent = _TestingAgent(
      name=f'{request.function.__name__}_test_non_escalating_agent'
  )
  escalating_agent = _TestingAgentWithEscalateAction(
      name=f'{request.function.__name__}_test_escalating_agent'
  )
  ignored_agent = _TestingAgent(
      name=f'{request.function.__name__}_test_ignored_agent'
  )
  loop_agent = LoopAgent(
      name=f'{request.function.__name__}_test_loop_agent',
      sub_agents=[non_escalating_agent, escalating_agent, ignored_agent],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent, resumable=resumable
  )
  events = [e async for e in loop_agent.run_async(parent_ctx)]

  simplified_events = testing_utils.simplify_resumable_app_events(events)

  if resumable:
    expected_events = [
        (
            loop_agent.name,
            {
                'current_sub_agent': non_escalating_agent.name,
                'times_looped': 0,
            },
        ),
        (
            non_escalating_agent.name,
            f'Hello, async {non_escalating_agent.name}!',
        ),
        (
            loop_agent.name,
            {'current_sub_agent': escalating_agent.name, 'times_looped': 0},
        ),
        (
            escalating_agent.name,
            f'Hello, async {escalating_agent.name}!',
        ),
        (
            escalating_agent.name,
            'I have done my job after escalation!!',
        ),
        (loop_agent.name, END_OF_AGENT),
    ]
  else:
    expected_events = [
        (
            non_escalating_agent.name,
            f'Hello, async {non_escalating_agent.name}!',
        ),
        (
            escalating_agent.name,
            f'Hello, async {escalating_agent.name}!',
        ),
        (
            escalating_agent.name,
            'I have done my job after escalation!!',
        ),
    ]
  assert simplified_events == expected_events


@pytest.mark.asyncio
async def test_run_async_with_pause_preserves_sub_agent_state(
    request: pytest.FixtureRequest,
):
  """Test that the sub-agent state is preserved when the loop agent pauses."""
  agent = _TestingAgent(name=f'{request.function.__name__}_test_agent')
  loop_agent = LoopAgent(
      name=f'{request.function.__name__}_test_loop_agent',
      max_iterations=2,
      sub_agents=[agent],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent, resumable=True
  )

  # Set some dummy state for the sub-agent
  parent_ctx.agent_states[agent.name] = {'some_key': 'some_value'}

  # Mock should_pause_invocation to return True for the agent's event
  def mock_should_pause(event):
    return event.author == agent.name

  with patch.object(
      InvocationContext,
      'should_pause_invocation',
      side_effect=mock_should_pause,
  ):
    async for _ in loop_agent.run_async(parent_ctx):
      pass  # Consume the async generator

  # Verify that the sub-agent state was NOT reset
  assert agent.name in parent_ctx.agent_states
  assert parent_ctx.agent_states[agent.name] == {'some_key': 'some_value'}


def test_deprecation_mentions_sub_agent_limitation():
  with pytest.warns(DeprecationWarning, match='sub-agent'):
    LoopAgent(name='deprecated_loop', sub_agents=[])


@pytest.mark.asyncio
async def test_non_resumable_loop_agent_stops_immediately_on_pause_event(
    request: pytest.FixtureRequest,
):
  """A non-resumable LoopAgent stops at the first event that pauses it."""
  agent_1 = _TestingAgent(name=f'{request.function.__name__}_agent_1')
  agent_2 = _TestingAgent(name=f'{request.function.__name__}_agent_2')
  loop_agent = LoopAgent(
      name=f'{request.function.__name__}_loop_agent',
      max_iterations=3,
      sub_agents=[agent_1, agent_2],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent, resumable=False
  )

  with patch.object(
      InvocationContext,
      'should_pause_invocation',
      side_effect=lambda event: event.author == agent_1.name,
  ):
    events = [e async for e in loop_agent.run_async(parent_ctx)]

  assert testing_utils.simplify_resumable_app_events(events) == [
      (agent_1.name, f'Hello, async {agent_1.name}!'),
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['before', 'after'])
@pytest.mark.parametrize('use_plugin', [False, True])
async def test_callback_escalation_stops_loop(
    phase: str, use_plugin: bool
) -> None:
  """An action-only escalate from a callback or plugin stops the loop."""

  def escalate(callback_context: CallbackContext) -> None:
    callback_context.actions.escalate = True

  class _EscalatePlugin(BasePlugin):

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> None:
      if agent.name == 'worker' and phase == 'before':
        escalate(callback_context)

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> None:
      if agent.name == 'worker' and phase == 'after':
        escalate(callback_context)

  callback = None if use_plugin else escalate
  child = _TestingAgent(
      name='worker',
      before_agent_callback=callback if phase == 'before' else None,
      after_agent_callback=callback if phase == 'after' else None,
  )
  loop = LoopAgent(name='loop', sub_agents=[child], max_iterations=3)
  ctx = await _create_parent_invocation_context('callback_escalation', loop)
  if use_plugin:
    ctx.plugin_manager = PluginManager(plugins=[_EscalatePlugin(name='esc')])

  events = [event async for event in loop.run_async(ctx)]

  # The worker runs once; a before-callback escalate does not skip its body.
  shapes = [
      (e.author, bool(e.content), bool(e.actions.escalate)) for e in events
  ]
  expected = [('worker', True, False), ('worker', False, True)]
  assert shapes == (expected[::-1] if phase == 'before' else expected)


@pytest.mark.asyncio
async def test_run_async_stops_when_sub_agent_sets_end_invocation(request):
  """Stops remaining sub-agents and iterations when a sub-agent sets end_invocation."""

  class _StopAgent(BaseAgent):

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      ctx.end_invocation = True
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          content=types.Content(parts=[types.Part(text='stopped')]),
      )

  sub_agent_1 = _StopAgent(name='sub_agent_1')
  sub_agent_2 = _TestingAgent(name='sub_agent_2')
  loop_agent = LoopAgent(
      name='loop_agent',
      sub_agents=[sub_agent_1, sub_agent_2],
      max_iterations=3,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent
  )

  events = [e async for e in loop_agent.run_async(parent_ctx)]

  assert len(events) == 1
  assert events[0].author == 'sub_agent_1'
  assert parent_ctx.end_invocation is True


@pytest.mark.asyncio
async def test_run_async_continues_when_before_agent_callback_returns_content(
    request,
):
  """before_agent_callback returning content skips only that sub-agent, not the loop."""

  def _skip_callback(callback_context):
    return types.Content(parts=[types.Part(text='skipped')])

  sub_agent_1 = _TestingAgent(
      name='sub_agent_1',
      before_agent_callback=_skip_callback,
  )
  sub_agent_2 = _TestingAgent(name='sub_agent_2')
  loop_agent = LoopAgent(
      name='loop_agent',
      sub_agents=[sub_agent_1, sub_agent_2],
      max_iterations=2,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, loop_agent
  )

  events = [e async for e in loop_agent.run_async(parent_ctx)]

  assert [e.author for e in events] == [
      'sub_agent_1',
      'sub_agent_2',
      'sub_agent_1',
      'sub_agent_2',
  ]
  assert parent_ctx.end_invocation is False
