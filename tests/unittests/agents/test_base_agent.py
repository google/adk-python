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

"""Testings for the BaseAgent."""

import abc
import asyncio
from enum import Enum
from functools import partial
import logging
from typing import AsyncGenerator
from unittest import mock
import warnings

from google.adk.agents import CallbackType as AgentCallbackType
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.base_agent import BaseAgentState
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import ResumabilityConfig
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.ui_widget import UiWidget
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.utils.context_utils import Aclosing
from google.adk.workflow import BaseNode
from google.genai import types
import pytest
import pytest_mock
from typing_extensions import override

from .. import testing_utils


def _before_agent_callback_noop(callback_context: CallbackContext) -> None:
  pass


async def _async_before_agent_callback_noop(
    callback_context: CallbackContext,
) -> None:
  pass


def _before_agent_callback_bypass_agent(
    callback_context: CallbackContext,
) -> types.Content:
  return types.Content(parts=[types.Part(text='agent run is bypassed.')])


async def _async_before_agent_callback_bypass_agent(
    callback_context: CallbackContext,
) -> types.Content:
  return types.Content(parts=[types.Part(text='agent run is bypassed.')])


def _after_agent_callback_noop(callback_context: CallbackContext) -> None:
  pass


async def _async_after_agent_callback_noop(
    callback_context: CallbackContext,
) -> None:
  pass


def _after_agent_callback_append_agent_reply(
    callback_context: CallbackContext,
) -> types.Content:
  return types.Content(
      parts=[types.Part(text='Agent reply from after agent callback.')]
  )


async def _async_after_agent_callback_append_agent_reply(
    callback_context: CallbackContext,
) -> types.Content:
  return types.Content(
      parts=[types.Part(text='Agent reply from after agent callback.')]
  )


class MockPlugin(BasePlugin):
  before_agent_text = 'before_agent_text from MockPlugin'
  after_agent_text = 'after_agent_text from MockPlugin'

  def __init__(self, name='mock_plugin'):
    self.name = name
    self.enable_before_agent_callback = False
    self.enable_after_agent_callback = False

  async def before_agent_callback(
      self, *, agent: BaseAgent, callback_context: CallbackContext
  ) -> types.Content | None:
    if not self.enable_before_agent_callback:
      return None
    return types.Content(parts=[types.Part(text=self.before_agent_text)])

  async def after_agent_callback(
      self, *, agent: BaseAgent, callback_context: CallbackContext
  ) -> types.Content | None:
    if not self.enable_after_agent_callback:
      return None
    return types.Content(parts=[types.Part(text=self.after_agent_text)])


@pytest.fixture
def mock_plugin():
  return MockPlugin()


class _IncompleteAgent(BaseAgent):
  pass


class _TestingAgent(BaseAgent):

  @override
  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        author=self.name,
        branch=ctx.branch,
        invocation_id=ctx.invocation_id,
        content=types.Content(parts=[types.Part(text='Hello, world!')]),
    )

  @override
  async def _run_live_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        branch=ctx.branch,
        content=types.Content(parts=[types.Part(text='Hello, live!')]),
    )


async def _create_parent_invocation_context(
    test_name: str,
    agent: BaseAgent,
    branch: str | None = None,
    plugins: list[BasePlugin] = [],
) -> InvocationContext:
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  return InvocationContext(
      invocation_id=f'{test_name}_invocation_id',
      branch=branch,
      agent=agent,
      session=session,
      session_service=session_service,
      plugin_manager=PluginManager(plugins=plugins),
  )


def test_invalid_agent_name():
  with pytest.raises(ValueError):
    _ = _TestingAgent(name='not an identifier')


def test_user_agent_name_validation():
  """Verifies that 'user' is rejected but capitalized variations are allowed."""
  with pytest.raises(ValueError, match='Agent name cannot be `user`'):
    _ = _TestingAgent(name='user')

  agent_capitalized = _TestingAgent(name='User')
  assert agent_capitalized.name == 'User'

  agent_all_caps = _TestingAgent(name='USER')
  assert agent_all_caps.name == 'USER'


def test_base_agent_iter_static_children_yields_sub_agents():
  """BaseAgent._iter_static_children yields direct sub-agents in order."""
  sub1 = _TestingAgent(name='sub1')
  sub2 = _TestingAgent(name='sub2')
  parent = _TestingAgent(name='parent', sub_agents=[sub1, sub2])

  assert list(parent._iter_static_children()) == [sub1, sub2]


@pytest.mark.asyncio
async def test_run_async(request: pytest.FixtureRequest):
  agent = _TestingAgent(name=f'{request.function.__name__}_test_agent')
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  events = [e async for e in agent.run_async(parent_ctx)]

  assert len(events) == 1
  assert events[0].author == agent.name
  assert events[0].content.parts[0].text == 'Hello, world!'


@pytest.mark.asyncio
async def test_run_async_with_branch(request: pytest.FixtureRequest):
  agent = _TestingAgent(name=f'{request.function.__name__}_test_agent')
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent, branch='parent_branch'
  )

  events = [e async for e in agent.run_async(parent_ctx)]

  assert len(events) == 1
  assert events[0].author == agent.name
  assert events[0].content.parts[0].text == 'Hello, world!'
  assert events[0].branch == 'parent_branch'


@pytest.mark.asyncio
async def test_run_async_before_agent_callback_noop(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
) -> types.Content | None:
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=_before_agent_callback_noop,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_run_async_impl = mocker.spy(agent, BaseAgent._run_async_impl.__name__)
  spy_before_agent_callback = mocker.spy(agent, 'before_agent_callback')

  # Act
  _ = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_before_agent_callback.assert_called_once()
  _, kwargs = spy_before_agent_callback.call_args
  assert 'callback_context' in kwargs
  assert isinstance(kwargs['callback_context'], CallbackContext)

  spy_run_async_impl.assert_called_once()


@pytest.mark.asyncio
async def test_agent_callbacks_receive_current_callback_info(
    request: pytest.FixtureRequest,
):
  """Agent callback lists see their callback type only while running."""
  observations = []
  callback_contexts = []

  def first_before_callback(callback_context: CallbackContext) -> None:
    observations.append(callback_context.callback_info.type)
    callback_contexts.append(callback_context)

  def second_before_callback(callback_context: CallbackContext) -> None:
    observations.append(callback_context.callback_info.type)

  def after_callback(callback_context: CallbackContext) -> None:
    observations.append(callback_context.callback_info.type)
    callback_contexts.append(callback_context)

  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=[first_before_callback, second_before_callback],
      after_agent_callback=after_callback,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  _ = [event async for event in agent.run_async(parent_ctx)]

  assert observations == [
      AgentCallbackType.BEFORE_AGENT,
      AgentCallbackType.BEFORE_AGENT,
      AgentCallbackType.AFTER_AGENT,
  ]
  assert all(context.callback_info is None for context in callback_contexts)


@pytest.mark.asyncio
async def test_run_async_before_agent_callback_use_plugin(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    mock_plugin: MockPlugin,
):
  """Test that the before agent callback uses the plugin response if both plugin callback and canonical agent callbacks are present."""
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=_before_agent_callback_bypass_agent,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent, plugins=[mock_plugin]
  )
  mock_plugin.enable_before_agent_callback = True
  spy_run_async_impl = mocker.spy(agent, BaseAgent._run_async_impl.__name__)
  spy_before_agent_callback = mocker.spy(agent, 'before_agent_callback')

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_before_agent_callback.assert_not_called()
  spy_run_async_impl.assert_not_called()

  assert len(events) == 1
  assert events[0].content.parts[0].text == MockPlugin.before_agent_text


@pytest.mark.asyncio
async def test_run_async_with_async_before_agent_callback_noop(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
) -> types.Content | None:
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=_async_before_agent_callback_noop,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_run_async_impl = mocker.spy(agent, BaseAgent._run_async_impl.__name__)
  spy_before_agent_callback = mocker.spy(agent, 'before_agent_callback')

  # Act
  _ = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_before_agent_callback.assert_called_once()
  _, kwargs = spy_before_agent_callback.call_args
  assert 'callback_context' in kwargs
  assert isinstance(kwargs['callback_context'], CallbackContext)

  spy_run_async_impl.assert_called_once()


@pytest.mark.asyncio
async def test_run_async_before_agent_callback_bypass_agent(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
):
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=_before_agent_callback_bypass_agent,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_run_async_impl = mocker.spy(agent, BaseAgent._run_async_impl.__name__)
  spy_before_agent_callback = mocker.spy(agent, 'before_agent_callback')

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_before_agent_callback.assert_called_once()
  spy_run_async_impl.assert_not_called()

  assert len(events) == 1
  assert events[0].content.parts[0].text == 'agent run is bypassed.'


@pytest.mark.asyncio
async def test_run_async_with_async_before_agent_callback_bypass_agent(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
):
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=_async_before_agent_callback_bypass_agent,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_run_async_impl = mocker.spy(agent, BaseAgent._run_async_impl.__name__)
  spy_before_agent_callback = mocker.spy(agent, 'before_agent_callback')

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_before_agent_callback.assert_called_once()
  spy_run_async_impl.assert_not_called()

  assert len(events) == 1
  assert events[0].content.parts[0].text == 'agent run is bypassed.'


@pytest.mark.asyncio
async def test_run_async_before_agent_callback_content_carries_nested_write(
    request: pytest.FixtureRequest,
):
  """The event built from returned content carries the write to storage."""

  def callback(callback_context: CallbackContext) -> types.Content:
    callback_context.state['cfg']['b'] = 2
    return types.Content(parts=[types.Part(text='agent run is bypassed.')])

  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=callback,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  parent_ctx.session.state['cfg'] = {'a': 1}

  events = [e async for e in agent.run_async(parent_ctx)]

  assert len(events) == 1
  assert events[0].actions.state_delta == {'cfg': {'a': 1, 'b': 2}}


class CallbackType(Enum):
  SYNC = 1
  ASYNC = 2


def test_canonical_agent_callbacks_preserve_list_identity_without_warnings():
  before_callbacks = [_before_agent_callback_noop]
  after_callbacks = [_after_agent_callback_noop]
  agent = _TestingAgent(
      name='test_agent',
      before_agent_callback=before_callbacks,
      after_agent_callback=after_callbacks,
  )

  with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter('always')
    canonical_before_callbacks = agent.canonical_before_agent_callbacks
    canonical_after_callbacks = agent.canonical_after_agent_callbacks

  assert canonical_before_callbacks is agent.before_agent_callback
  assert canonical_after_callbacks is agent.after_agent_callback
  assert caught_warnings == []


async def mock_async_agent_cb_side_effect(
    callback_context: CallbackContext,
    ret_value=None,
):
  if ret_value:
    return types.Content(parts=[types.Part(text=ret_value)])
  return None


def mock_sync_agent_cb_side_effect(
    callback_context: CallbackContext,
    ret_value=None,
):
  if ret_value:
    return types.Content(parts=[types.Part(text=ret_value)])
  return None


BEFORE_AGENT_CALLBACK_PARAMS = [
    pytest.param(
        [
            (None, CallbackType.SYNC),
            ('callback_2_response', CallbackType.ASYNC),
            ('callback_3_response', CallbackType.SYNC),
            (None, CallbackType.ASYNC),
        ],
        ['callback_2_response'],
        [1, 1, 0, 0],
        id='middle_async_callback_returns',
    ),
    pytest.param(
        [
            (None, CallbackType.SYNC),
            (None, CallbackType.ASYNC),
            (None, CallbackType.SYNC),
            (None, CallbackType.ASYNC),
        ],
        ['Hello, world!'],
        [1, 1, 1, 1],
        id='all_callbacks_return_none',
    ),
    pytest.param(
        [
            ('callback_1_response', CallbackType.SYNC),
            ('callback_2_response', CallbackType.ASYNC),
        ],
        ['callback_1_response'],
        [1, 0],
        id='first_sync_callback_returns',
    ),
]

AFTER_AGENT_CALLBACK_PARAMS = [
    pytest.param(
        [
            (None, CallbackType.SYNC),
            ('callback_2_response', CallbackType.ASYNC),
            ('callback_3_response', CallbackType.SYNC),
            (None, CallbackType.ASYNC),
        ],
        ['Hello, world!', 'callback_2_response'],
        [1, 1, 0, 0],
        id='middle_async_callback_returns',
    ),
    pytest.param(
        [
            (None, CallbackType.SYNC),
            (None, CallbackType.ASYNC),
            (None, CallbackType.SYNC),
            (None, CallbackType.ASYNC),
        ],
        ['Hello, world!'],
        [1, 1, 1, 1],
        id='all_callbacks_return_none',
    ),
    pytest.param(
        [
            ('callback_1_response', CallbackType.SYNC),
            ('callback_2_response', CallbackType.ASYNC),
        ],
        ['Hello, world!', 'callback_1_response'],
        [1, 0],
        id='first_sync_callback_returns',
    ),
]


@pytest.mark.parametrize(
    'callbacks, expected_responses, expected_calls',
    BEFORE_AGENT_CALLBACK_PARAMS,
)
@pytest.mark.asyncio
async def test_before_agent_callbacks_chain(
    callbacks: list[tuple[str, int]],
    expected_responses: list[str],
    expected_calls: list[int],
    request: pytest.FixtureRequest,
):
  mock_cbs = []
  for response, callback_type in callbacks:

    if callback_type == CallbackType.ASYNC:
      mock_cb = mock.AsyncMock(
          side_effect=partial(
              mock_async_agent_cb_side_effect, ret_value=response
          )
      )
    else:
      mock_cb = mock.Mock(
          side_effect=partial(
              mock_sync_agent_cb_side_effect, ret_value=response
          )
      )
    mock_cbs.append(mock_cb)

  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=[mock_cb for mock_cb in mock_cbs],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  result = [e async for e in agent.run_async(parent_ctx)]
  assert testing_utils.simplify_events(result) == [
      (f'{request.function.__name__}_test_agent', response)
      for response in expected_responses
  ]

  # Assert that the callbacks were called the expected number of times
  for i, mock_cb in enumerate(mock_cbs):
    expected_calls_count = expected_calls[i]
    if expected_calls_count == 1:
      if isinstance(mock_cb, mock.AsyncMock):
        mock_cb.assert_awaited_once()
      else:
        mock_cb.assert_called_once()
    elif expected_calls_count == 0:
      if isinstance(mock_cb, mock.AsyncMock):
        mock_cb.assert_not_awaited()
      else:
        mock_cb.assert_not_called()
    else:
      if isinstance(mock_cb, mock.AsyncMock):
        mock_cb.assert_awaited(expected_calls_count)
      else:
        mock_cb.assert_called(expected_calls_count)


@pytest.mark.parametrize(
    'callbacks, expected_responses, expected_calls',
    AFTER_AGENT_CALLBACK_PARAMS,
)
@pytest.mark.asyncio
async def test_after_agent_callbacks_chain(
    callbacks: list[tuple[str, int]],
    expected_responses: list[str],
    expected_calls: list[int],
    request: pytest.FixtureRequest,
):
  mock_cbs = []
  for response, callback_type in callbacks:

    if callback_type == CallbackType.ASYNC:
      mock_cb = mock.AsyncMock(
          side_effect=partial(
              mock_async_agent_cb_side_effect, ret_value=response
          )
      )
    else:
      mock_cb = mock.Mock(
          side_effect=partial(
              mock_sync_agent_cb_side_effect, ret_value=response
          )
      )
    mock_cbs.append(mock_cb)

  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      after_agent_callback=[mock_cb for mock_cb in mock_cbs],
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  result = [e async for e in agent.run_async(parent_ctx)]
  assert testing_utils.simplify_events(result) == [
      (f'{request.function.__name__}_test_agent', response)
      for response in expected_responses
  ]

  # Assert that the callbacks were called the expected number of times
  for i, mock_cb in enumerate(mock_cbs):
    expected_calls_count = expected_calls[i]
    if expected_calls_count == 1:
      if isinstance(mock_cb, mock.AsyncMock):
        mock_cb.assert_awaited_once()
      else:
        mock_cb.assert_called_once()
    elif expected_calls_count == 0:
      if isinstance(mock_cb, mock.AsyncMock):
        mock_cb.assert_not_awaited()
      else:
        mock_cb.assert_not_called()
    else:
      if isinstance(mock_cb, mock.AsyncMock):
        mock_cb.assert_awaited(expected_calls_count)
      else:
        mock_cb.assert_called(expected_calls_count)


@pytest.mark.asyncio
async def test_run_async_after_agent_callback_use_plugin(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    mock_plugin: MockPlugin,
):
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      after_agent_callback=_after_agent_callback_noop,
  )
  mock_plugin.enable_after_agent_callback = True
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent, plugins=[mock_plugin]
  )
  spy_after_agent_callback = mocker.spy(agent, 'after_agent_callback')

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_after_agent_callback.assert_not_called()
  # The first event is regular model response, the second event is
  # after_agent_callback response.
  assert len(events) == 2
  assert events[1].content.parts[0].text == mock_plugin.after_agent_text


@pytest.mark.asyncio
async def test_run_async_after_agent_callback_noop(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
):
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      after_agent_callback=_after_agent_callback_noop,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_after_agent_callback = mocker.spy(agent, 'after_agent_callback')

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_after_agent_callback.assert_called_once()
  _, kwargs = spy_after_agent_callback.call_args
  assert 'callback_context' in kwargs
  assert isinstance(kwargs['callback_context'], CallbackContext)
  assert len(events) == 1


@pytest.mark.asyncio
async def test_run_async_with_async_after_agent_callback_noop(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
):
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      after_agent_callback=_async_after_agent_callback_noop,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_after_agent_callback = mocker.spy(agent, 'after_agent_callback')

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  spy_after_agent_callback.assert_called_once()
  _, kwargs = spy_after_agent_callback.call_args
  assert 'callback_context' in kwargs
  assert isinstance(kwargs['callback_context'], CallbackContext)
  assert len(events) == 1


@pytest.mark.asyncio
async def test_run_async_after_agent_callback_append_reply(
    request: pytest.FixtureRequest,
):
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      after_agent_callback=_after_agent_callback_append_agent_reply,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  assert len(events) == 2
  assert events[1].author == agent.name
  assert (
      events[1].content.parts[0].text
      == 'Agent reply from after agent callback.'
  )


@pytest.mark.asyncio
async def test_run_async_with_async_after_agent_callback_append_reply(
    request: pytest.FixtureRequest,
):
  # Arrange
  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      after_agent_callback=_async_after_agent_callback_append_agent_reply,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  # Act
  events = [e async for e in agent.run_async(parent_ctx)]

  # Assert
  assert len(events) == 2
  assert events[1].author == agent.name
  assert (
      events[1].content.parts[0].text
      == 'Agent reply from after agent callback.'
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('callback_field', 'filename', 'artifact_event_idx', 'reply_event_idx'),
    [
        ('before_agent_callback', 'before_agent.txt', 0, 1),
        ('after_agent_callback', 'after_agent.txt', 1, 0),
    ],
)
async def test_run_async_agent_callback_records_artifact_delta(
    request: pytest.FixtureRequest,
    callback_field: str,
    filename: str,
    artifact_event_idx: int,
    reply_event_idx: int,
) -> None:
  async def _save_artifact(callback_context: CallbackContext) -> None:
    await callback_context.save_artifact(
        filename, types.Part.from_text(text=f'saved in {callback_field}')
    )

  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=(
          _save_artifact if callback_field == 'before_agent_callback' else None
      ),
      after_agent_callback=(
          _save_artifact if callback_field == 'after_agent_callback' else None
      ),
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  parent_ctx.artifact_service = InMemoryArtifactService()

  events = [e async for e in agent.run_async(parent_ctx)]

  assert len(events) == 2
  assert events[artifact_event_idx].author == agent.name
  assert events[artifact_event_idx].content is None
  assert events[artifact_event_idx].actions.artifact_delta == {filename: 0}
  assert events[reply_event_idx].content == types.Content(
      parts=[types.Part(text='Hello, world!')]
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['before', 'after'])
@pytest.mark.parametrize(
    ('field', 'value'),
    [
        (None, None),
        ('escalate', True),
        ('transfer_to_agent', 'helper'),
        ('skip_summarization', True),
        ('render_ui_widgets', [UiWidget(id='result', provider='mcp')]),
    ],
)
async def test_run_async_agent_callback_emits_action_only_event(
    request: pytest.FixtureRequest,
    phase: str,
    field: str | None,
    value: object,
) -> None:
  """A callback that only sets actions emits them; a no-op emits nothing."""

  def _callback(callback_context: CallbackContext) -> None:
    # Reads of nested state and of actions must not count as changes.
    _ = dict(callback_context.state['nested'])
    _ = callback_context.actions
    if field:
      setattr(callback_context.actions, field, value)

  agent = _TestingAgent(
      name=f'{request.function.__name__}_test_agent',
      before_agent_callback=_callback if phase == 'before' else None,
      after_agent_callback=_callback if phase == 'after' else None,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  parent_ctx.session.state['nested'] = {'k': 'v'}

  events = [e async for e in agent.run_async(parent_ctx)]

  reply = types.Content(parts=[types.Part(text='Hello, world!')])
  if field is None:
    assert [e.content for e in events] == [reply]
    return
  action_idx = 0 if phase == 'before' else 1
  assert len(events) == 2
  assert events[action_idx].author == agent.name
  assert events[action_idx].content is None
  assert events[action_idx].actions == EventActions(**{field: value})
  assert events[1 - action_idx].content == reply


@pytest.mark.asyncio
@pytest.mark.parametrize('method_name', ['run_async', 'run_live'])
@pytest.mark.parametrize('exit_type', ['cancelled', 'generator_exit'])
async def test_after_agent_callback_runs_on_cancellation_or_exit(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    method_name: str,
    exit_type: str,
):
  """after_agent_callback executes for side-effects when execution is cancelled or closed."""

  class _InterruptibleAgent(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(author=self.name, invocation_id=ctx.invocation_id)
      await asyncio.sleep(100)

    async def _run_live_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(author=self.name, invocation_id=ctx.invocation_id)
      await asyncio.sleep(100)

  callback_completed = False

  async def _async_callback(callback_context: CallbackContext) -> None:
    nonlocal callback_completed
    await asyncio.sleep(0.01)
    callback_completed = True

  agent = _InterruptibleAgent(
      name=f'{request.function.__name__}_agent',
      after_agent_callback=_async_callback,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_callback = mocker.spy(agent, 'after_agent_callback')

  agen = getattr(agent, method_name)(parent_ctx)
  _ = await anext(agen)

  if exit_type == 'cancelled':

    async def _consume() -> None:
      async for _ in agen:
        pass

    task = asyncio.create_task(_consume())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task

    assert callback_completed
    spy_callback.assert_called_once()
  else:
    await agen.aclose()
    assert not callback_completed
    spy_callback.assert_not_called()


@pytest.mark.asyncio
async def test_after_agent_callback_error_does_not_mask_cancellation(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
):
  """Exceptions raised by after_agent_callback are logged and do not mask cancellation."""

  def _failing_callback(callback_context: CallbackContext) -> None:
    del callback_context
    raise RuntimeError('cleanup failed in callback')

  class _CancellingAgent(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(author=self.name, invocation_id=ctx.invocation_id)
      await asyncio.sleep(100)

  agent = _CancellingAgent(
      name=f'{request.function.__name__}_agent',
      after_agent_callback=_failing_callback,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  mock_logger = mocker.patch('google.adk.agents.base_agent.logger.exception')

  agen = agent.run_async(parent_ctx)
  _ = await anext(agen)

  async def _consume() -> None:
    async for _ in agen:
      pass

  task = asyncio.create_task(_consume())
  await asyncio.sleep(0)
  task.cancel()

  with pytest.raises(asyncio.CancelledError):
    await task

  mock_logger.assert_called_once()


@pytest.mark.asyncio
async def test_after_agent_callback_cancellation_does_not_hang(
    request: pytest.FixtureRequest,
):
  """A hanging after_agent_callback remains cancellable if cancelled again."""

  async def _hanging_callback(callback_context: CallbackContext) -> None:
    del callback_context
    await asyncio.sleep(100)

  class _HangingAgent(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(author=self.name, invocation_id=ctx.invocation_id)
      await asyncio.sleep(100)

  agent = _HangingAgent(
      name=f'{request.function.__name__}_agent',
      after_agent_callback=_hanging_callback,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  agen = agent.run_async(parent_ctx)
  _ = await anext(agen)

  async def _consume() -> None:
    async for _ in agen:
      pass

  task = asyncio.create_task(_consume())
  await asyncio.sleep(0)
  task.cancel()  # Cancels the agent sleep, entering after_agent_callback.
  await asyncio.sleep(0)
  task.cancel()  # Cancels the hanging after_agent_callback await.

  with pytest.raises(asyncio.CancelledError):
    await task


@pytest.mark.asyncio
@pytest.mark.parametrize('method_name', ['run_async', 'run_live'])
async def test_after_agent_callback_not_called_on_cancellation_during_before_callback(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    method_name: str,
):
  """Cancellation during before_agent_callback does not trigger after_agent_callback."""

  async def _slow_before_callback(
      callback_context: CallbackContext,
  ) -> None:
    del callback_context
    await asyncio.sleep(100)

  agent = _TestingAgent(
      name=f'{request.function.__name__}_agent',
      before_agent_callback=_slow_before_callback,
      after_agent_callback=_after_agent_callback_noop,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_after_callback = mocker.spy(agent, 'after_agent_callback')

  agen = getattr(agent, method_name)(parent_ctx)

  async def _consume() -> None:
    async for _ in agen:
      pass

  task = asyncio.create_task(_consume())
  await asyncio.sleep(0)  # Advances into _slow_before_callback
  task.cancel()

  with pytest.raises(asyncio.CancelledError):
    await task

  spy_after_callback.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('method_name', ['run_async', 'run_live'])
@pytest.mark.parametrize('exit_type', ['cancelled', 'aclose'])
async def test_after_agent_callback_called_on_cancellation_at_before_callback_event(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    method_name: str,
    exit_type: str,
):
  """Cancellation after yielding before_agent_callback event still triggers after_agent_callback."""

  def _state_before_callback(
      callback_context: CallbackContext,
  ) -> None:
    callback_context.state['before_ran'] = True

  class _SleepAgent(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(author=self.name, invocation_id=ctx.invocation_id)
      await asyncio.sleep(100)

    async def _run_live_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(author=self.name, invocation_id=ctx.invocation_id)
      await asyncio.sleep(100)

  agent = _SleepAgent(
      name=f'{request.function.__name__}_agent',
      before_agent_callback=_state_before_callback,
      after_agent_callback=_after_agent_callback_noop,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_after_callback = mocker.spy(agent, 'after_agent_callback')

  agen = getattr(agent, method_name)(parent_ctx)
  first_event = await anext(agen)
  assert first_event.actions.state_delta['before_ran'] is True

  if exit_type == 'cancelled':

    async def _consume() -> None:
      async for _ in agen:
        pass

    task = asyncio.create_task(_consume())
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
      await task

    spy_after_callback.assert_called_once()
  else:
    await agen.aclose()
    spy_after_callback.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('method_name', ['run_async', 'run_live'])
@pytest.mark.parametrize(
    'short_circuit_source', ['before_callback', 'in_agent']
)
async def test_after_agent_callback_suppressed_on_end_invocation(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    method_name: str,
    short_circuit_source: str,
):
  """Short-circuited invocations with end_invocation=True do not trigger after_agent_callback."""

  class _ShortCircuitAgent(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      if short_circuit_source == 'in_agent':
        ctx.end_invocation = True
      yield Event(
          author=self.name,
          invocation_id=ctx.invocation_id,
          content=types.Content(parts=[types.Part(text='event')]),
      )

    async def _run_live_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      if short_circuit_source == 'in_agent':
        ctx.end_invocation = True
      yield Event(
          author=self.name,
          invocation_id=ctx.invocation_id,
          content=types.Content(parts=[types.Part(text='event')]),
      )

  agent = _ShortCircuitAgent(
      name=f'{request.function.__name__}_agent',
      before_agent_callback=(
          _before_agent_callback_bypass_agent
          if short_circuit_source == 'before_callback'
          else None
      ),
      after_agent_callback=_after_agent_callback_append_agent_reply,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_callback = mocker.spy(agent, 'after_agent_callback')

  agen = getattr(agent, method_name)(parent_ctx)
  _ = await anext(agen)
  await agen.aclose()

  spy_callback.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('method_name', ['run_async', 'run_live'])
async def test_after_agent_callback_not_called_twice_on_generator_exit(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    method_name: str,
):
  """Closing the generator after yielding the callback event does not re-run after_agent_callback."""
  agent = _TestingAgent(
      name=f'{request.function.__name__}_agent',
      after_agent_callback=_after_agent_callback_append_agent_reply,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_callback = mocker.spy(agent, 'after_agent_callback')

  agen = getattr(agent, method_name)(parent_ctx)
  _ = await anext(agen)
  callback_event = await anext(agen)
  assert (
      callback_event.content.parts[0].text
      == 'Agent reply from after agent callback.'
  )

  await agen.aclose()
  spy_callback.assert_called_once()


@pytest.mark.asyncio
async def test_run_async_incomplete_agent(request: pytest.FixtureRequest):
  agent = _IncompleteAgent(name=f'{request.function.__name__}_test_agent')
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  with pytest.raises(NotImplementedError):
    [e async for e in agent.run_async(parent_ctx)]


@pytest.mark.asyncio
async def test_run_live(request: pytest.FixtureRequest):
  agent = _TestingAgent(name=f'{request.function.__name__}_test_agent')
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  events = [e async for e in agent.run_live(parent_ctx)]

  assert len(events) == 1
  assert events[0].author == agent.name
  assert events[0].content.parts[0].text == 'Hello, live!'


@pytest.mark.asyncio
async def test_run_live_with_branch(request: pytest.FixtureRequest):
  agent = _TestingAgent(name=f'{request.function.__name__}_test_agent')
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent, branch='parent_branch'
  )

  events = [e async for e in agent.run_live(parent_ctx)]

  assert len(events) == 1
  assert events[0].author == agent.name
  assert events[0].content.parts[0].text == 'Hello, live!'
  assert events[0].branch == 'parent_branch'


@pytest.mark.asyncio
@pytest.mark.parametrize('entrypoint', ['run_async', 'run_live'])
@pytest.mark.parametrize('end_invocation', [False, True])
async def test_after_agent_callbacks_respect_end_invocation(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    entrypoint: str,
    end_invocation: bool,
):
  """Ending either execution mode skips plugin and agent after callbacks."""

  class _EndingAgent(_TestingAgent):

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      async for event in super()._run_async_impl(ctx):
        yield event
      ctx.end_invocation = end_invocation

    @override
    async def _run_live_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      async for event in super()._run_live_impl(ctx):
        yield event
      ctx.end_invocation = end_invocation

  plugin = MockPlugin()
  agent = _EndingAgent(
      name='agent',
      after_agent_callback=_after_agent_callback_append_agent_reply,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent, plugins=[plugin]
  )
  plugin_callback = mocker.spy(plugin, 'after_agent_callback')
  agent_callback = mocker.spy(agent, 'after_agent_callback')

  events = [event async for event in getattr(agent, entrypoint)(parent_ctx)]

  if end_invocation:
    plugin_callback.assert_not_called()
    agent_callback.assert_not_called()
    assert len(events) == 1
  else:
    plugin_callback.assert_called_once()
    agent_callback.assert_called_once()
    assert len(events) == 2
    assert events[-1].content.parts[0].text == (
        'Agent reply from after agent callback.'
    )


@pytest.mark.asyncio
async def test_run_live_incomplete_agent(request: pytest.FixtureRequest):
  agent = _IncompleteAgent(name=f'{request.function.__name__}_test_agent')
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )

  with pytest.raises(NotImplementedError):
    [e async for e in agent.run_live(parent_ctx)]


def test_set_parent_agent_for_sub_agents(request: pytest.FixtureRequest):
  sub_agents: list[BaseAgent] = [
      _TestingAgent(name=f'{request.function.__name__}_sub_agent_1'),
      _TestingAgent(name=f'{request.function.__name__}_sub_agent_2'),
  ]
  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=sub_agents,
  )

  for sub_agent in sub_agents:
    assert sub_agent.parent_agent == parent


def test_find_agent(request: pytest.FixtureRequest):
  grand_sub_agent_1 = _TestingAgent(
      name=f'{request.function.__name__}__grand_sub_agent_1'
  )
  grand_sub_agent_2 = _TestingAgent(
      name=f'{request.function.__name__}__grand_sub_agent_2'
  )
  sub_agent_1 = _TestingAgent(
      name=f'{request.function.__name__}_sub_agent_1',
      sub_agents=[grand_sub_agent_1],
  )
  sub_agent_2 = _TestingAgent(
      name=f'{request.function.__name__}_sub_agent_2',
      sub_agents=[grand_sub_agent_2],
  )
  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=[sub_agent_1, sub_agent_2],
  )

  assert parent.find_agent(parent.name) == parent
  assert parent.find_agent(sub_agent_1.name) == sub_agent_1
  assert parent.find_agent(sub_agent_2.name) == sub_agent_2
  assert parent.find_agent(grand_sub_agent_1.name) == grand_sub_agent_1
  assert parent.find_agent(grand_sub_agent_2.name) == grand_sub_agent_2
  assert sub_agent_1.find_agent(grand_sub_agent_1.name) == grand_sub_agent_1
  assert sub_agent_1.find_agent(grand_sub_agent_2.name) is None
  assert sub_agent_2.find_agent(grand_sub_agent_1.name) is None
  assert sub_agent_2.find_agent(sub_agent_2.name) == sub_agent_2
  assert parent.find_agent('not_exist') is None


def test_find_sub_agent(request: pytest.FixtureRequest):
  grand_sub_agent_1 = _TestingAgent(
      name=f'{request.function.__name__}__grand_sub_agent_1'
  )
  grand_sub_agent_2 = _TestingAgent(
      name=f'{request.function.__name__}__grand_sub_agent_2'
  )
  sub_agent_1 = _TestingAgent(
      name=f'{request.function.__name__}_sub_agent_1',
      sub_agents=[grand_sub_agent_1],
  )
  sub_agent_2 = _TestingAgent(
      name=f'{request.function.__name__}_sub_agent_2',
      sub_agents=[grand_sub_agent_2],
  )
  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=[sub_agent_1, sub_agent_2],
  )

  assert parent.find_sub_agent(sub_agent_1.name) == sub_agent_1
  assert parent.find_sub_agent(sub_agent_2.name) == sub_agent_2
  assert parent.find_sub_agent(grand_sub_agent_1.name) == grand_sub_agent_1
  assert parent.find_sub_agent(grand_sub_agent_2.name) == grand_sub_agent_2
  assert sub_agent_1.find_sub_agent(grand_sub_agent_1.name) == grand_sub_agent_1
  assert sub_agent_1.find_sub_agent(grand_sub_agent_2.name) is None
  assert sub_agent_2.find_sub_agent(grand_sub_agent_1.name) is None
  assert sub_agent_2.find_sub_agent(grand_sub_agent_2.name) == grand_sub_agent_2
  assert parent.find_sub_agent(parent.name) is None
  assert parent.find_sub_agent('not_exist') is None


def test_root_agent(request: pytest.FixtureRequest):
  grand_sub_agent_1 = _TestingAgent(
      name=f'{request.function.__name__}__grand_sub_agent_1'
  )
  grand_sub_agent_2 = _TestingAgent(
      name=f'{request.function.__name__}__grand_sub_agent_2'
  )
  sub_agent_1 = _TestingAgent(
      name=f'{request.function.__name__}_sub_agent_1',
      sub_agents=[grand_sub_agent_1],
  )
  sub_agent_2 = _TestingAgent(
      name=f'{request.function.__name__}_sub_agent_2',
      sub_agents=[grand_sub_agent_2],
  )
  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=[sub_agent_1, sub_agent_2],
  )

  assert parent.root_agent == parent
  assert sub_agent_1.root_agent == parent
  assert sub_agent_2.root_agent == parent
  assert grand_sub_agent_1.root_agent == parent
  assert grand_sub_agent_2.root_agent == parent


def test_set_parent_agent_for_sub_agent_twice(
    request: pytest.FixtureRequest,
):
  sub_agent = _TestingAgent(name=f'{request.function.__name__}_sub_agent')
  _ = _TestingAgent(
      name=f'{request.function.__name__}_parent_1',
      sub_agents=[sub_agent],
  )
  with pytest.raises(ValueError):
    _ = _TestingAgent(
        name=f'{request.function.__name__}_parent_2',
        sub_agents=[sub_agent],
    )


def test_repr_omits_parent_agent(request: pytest.FixtureRequest):
  """An agent's repr shows its sub-agents but not its parent."""
  sub_agents: list[BaseAgent] = [
      _TestingAgent(name=f'{request.function.__name__}_sub_agent_{i}')
      for i in range(3)
  ]
  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=sub_agents,
  )

  assert 'parent_agent=' not in repr(sub_agents[0])
  assert repr(parent).count(f"name='{parent.name}'") == 1
  assert all(f"name='{a.name}'" in repr(parent) for a in sub_agents)


def test_validate_sub_agents_unique_names_single_duplicate(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
):
  """Test that duplicate sub-agent names logs a warning."""
  duplicate_name = f'{request.function.__name__}_duplicate_agent'
  sub_agent_1 = _TestingAgent(name=duplicate_name)
  sub_agent_2 = _TestingAgent(name=duplicate_name)

  with caplog.at_level(logging.WARNING):
    _ = _TestingAgent(
        name=f'{request.function.__name__}_parent',
        sub_agents=[sub_agent_1, sub_agent_2],
    )
  assert f'Found duplicate agent names: `{duplicate_name}`' in caplog.text


def test_validate_sub_agents_unique_names_multiple_duplicates(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
):
  """Test that multiple duplicate sub-agent names are all reported."""
  duplicate_name_1 = f'{request.function.__name__}_duplicate_1'
  duplicate_name_2 = f'{request.function.__name__}_duplicate_2'

  sub_agents = [
      _TestingAgent(name=duplicate_name_1),
      _TestingAgent(name=f'{request.function.__name__}_unique'),
      _TestingAgent(name=duplicate_name_1),  # First duplicate
      _TestingAgent(name=duplicate_name_2),
      _TestingAgent(name=duplicate_name_2),  # Second duplicate
  ]

  with caplog.at_level(logging.WARNING):
    _ = _TestingAgent(
        name=f'{request.function.__name__}_parent',
        sub_agents=sub_agents,
    )

  # Verify each duplicate name appears exactly once in the error message
  assert caplog.text.count(duplicate_name_1) == 1
  assert caplog.text.count(duplicate_name_2) == 1
  # Verify both duplicate names are present
  assert duplicate_name_1 in caplog.text
  assert duplicate_name_2 in caplog.text


def test_validate_sub_agents_unique_names_triple_duplicate(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
):
  """Test that a name appearing three times is reported only once."""
  duplicate_name = f'{request.function.__name__}_triple_duplicate'

  sub_agents = [
      _TestingAgent(name=duplicate_name),
      _TestingAgent(name=f'{request.function.__name__}_unique'),
      _TestingAgent(name=duplicate_name),  # Second occurrence
      _TestingAgent(name=duplicate_name),  # Third occurrence
  ]

  with caplog.at_level(logging.WARNING):
    _ = _TestingAgent(
        name=f'{request.function.__name__}_parent',
        sub_agents=sub_agents,
    )

  # Verify the duplicate name appears exactly once in the error message
  # (not three times even though it appears three times in the list)
  assert caplog.text.count(duplicate_name) == 1
  assert duplicate_name in caplog.text


def test_validate_sub_agents_unique_names_no_duplicates(
    request: pytest.FixtureRequest,
):
  """Test that unique sub-agent names pass validation."""
  sub_agents = [
      _TestingAgent(name=f'{request.function.__name__}_sub_agent_1'),
      _TestingAgent(name=f'{request.function.__name__}_sub_agent_2'),
      _TestingAgent(name=f'{request.function.__name__}_sub_agent_3'),
  ]

  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=sub_agents,
  )

  assert len(parent.sub_agents) == 3
  assert parent.sub_agents[0].name == f'{request.function.__name__}_sub_agent_1'
  assert parent.sub_agents[1].name == f'{request.function.__name__}_sub_agent_2'
  assert parent.sub_agents[2].name == f'{request.function.__name__}_sub_agent_3'


def test_validate_sub_agents_unique_names_across_parents(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """Cousins under different parents that share a name must warn."""
  shared = f'{request.function.__name__}_shared'
  left = _TestingAgent(
      name=f'{request.function.__name__}_left',
      sub_agents=[_TestingAgent(name=shared)],
  )
  right = _TestingAgent(
      name=f'{request.function.__name__}_right',
      sub_agents=[_TestingAgent(name=shared)],
  )

  with caplog.at_level(logging.WARNING):
    root = _TestingAgent(
        name=f'{request.function.__name__}_root',
        sub_agents=[left, right],
    )

  assert f'Found duplicate agent names: `{shared}`' in caplog.text
  assert 'unique names' in caplog.text
  # First DFS match wins; the other cousin is unreachable by name.
  found = root.find_agent(shared)
  assert found is not None
  assert found is left.sub_agents[0]


def test_validate_sub_agents_unique_names_parent_shares_name_with_descendant(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """A parent sharing a name with a descendant must warn."""
  shared = f'{request.function.__name__}_shared'
  grandchild = _TestingAgent(name=shared)
  child = _TestingAgent(
      name=f'{request.function.__name__}_child',
      sub_agents=[grandchild],
  )

  with caplog.at_level(logging.WARNING):
    root = _TestingAgent(
        name=shared,
        sub_agents=[child],
    )

  assert f'Found duplicate agent names: `{shared}`' in caplog.text
  assert 'unique names' in caplog.text
  # Parent matches first in DFS; the descendant is shadowed.
  found = root.find_agent(shared)
  assert found is root


def test_validate_sub_agents_unique_names_tolerates_mock_without_sub_agents(
    request: pytest.FixtureRequest,
) -> None:
  """Mocks standing in for sub-agents without sub_agents must survive."""
  mock_agent = mock.MagicMock(spec=BaseAgent)
  mock_agent.name = f'{request.function.__name__}_mock'
  mock_agent.parent_agent = None
  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=[mock_agent],
  )
  assert len(parent.sub_agents) == 1


def test_validate_sub_agents_unique_names_direct_call_backward_compatibility(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """Direct invocation without validation context stays backward compatible."""
  shared = f'{request.function.__name__}_shared'
  sub_agents: list[BaseAgent] = [
      _TestingAgent(name=shared),
      _TestingAgent(name=shared),
  ]
  with caplog.at_level(logging.WARNING):
    result = BaseAgent.validate_sub_agents_unique_names(sub_agents)

  assert result == sub_agents
  assert f'Found duplicate agent names: `{shared}`' in caplog.text


def test_validate_sub_agents_unique_names_cousins_warn_with_internal_duplicates(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """Cousin collisions must warn even when a subtree has internal duplicates."""
  internal_dup = f'{request.function.__name__}_internal_dup'
  cousin_shared = f'{request.function.__name__}_cousin_shared'
  left = _TestingAgent(
      name=f'{request.function.__name__}_left',
      sub_agents=[
          _TestingAgent(name=internal_dup),
          _TestingAgent(name=internal_dup),
          _TestingAgent(name=cousin_shared),
      ],
  )
  right = _TestingAgent(
      name=f'{request.function.__name__}_right',
      sub_agents=[_TestingAgent(name=cousin_shared)],
  )

  with caplog.at_level(logging.WARNING):
    caplog.clear()
    _ = _TestingAgent(
        name=f'{request.function.__name__}_root',
        sub_agents=[left, right],
    )
  assert internal_dup not in caplog.text
  assert f'Found duplicate agent names: `{cousin_shared}`' in caplog.text


def test_validate_sub_agents_ancestor_does_not_rewarn_child_internal_duplicates(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """Ancestors must not re-warn on duplicates internal to a child branch."""
  shared = f'{request.function.__name__}_shared'
  child = _TestingAgent(
      name=f'{request.function.__name__}_child',
      sub_agents=[
          _TestingAgent(name=shared),
          _TestingAgent(name=shared),
      ],
  )

  caplog.clear()
  with caplog.at_level(logging.WARNING):
    root = _TestingAgent(
        name=f'{request.function.__name__}_root',
        sub_agents=[child],
    )
  assert root.sub_agents == [child]
  assert f'Found duplicate agent names: `{shared}`' not in caplog.text


def test_validate_sub_agents_unique_names_same_instance_twice_warns(
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """Passing the same agent instance twice to the validator must warn."""
  name = f'{request.function.__name__}_agent'
  agent: BaseAgent = _TestingAgent(name=name)
  with caplog.at_level(logging.WARNING):
    BaseAgent.validate_sub_agents_unique_names([agent, agent])
  assert f'Found duplicate agent names: `{name}`' in caplog.text


def test_validate_sub_agents_unique_names_empty_list(
    request: pytest.FixtureRequest,
):
  """Test that empty sub-agents list passes validation."""
  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=[],
  )

  assert len(parent.sub_agents) == 0


@pytest.mark.parametrize('agent_class', [BaseNode, BaseAgent, LlmAgent])
def test_agent_classes_are_abstract(agent_class: type[BaseNode]):
  """Each class reaches `abc.ABC` through an explicitly declared base.

  Subclasses declare `@abc.abstractmethod` without inheriting `abc.ABC`
  themselves. Static type checkers only honor that when a base says `abc.ABC`
  in source, because they do not see `ABCMeta` through pydantic's
  `ModelMetaclass`. Losing it makes those subclasses look concrete and their
  abstract methods look like they return `None`.
  """
  assert issubclass(agent_class, abc.ABC)


def test_abstract_subclass_cannot_be_instantiated():
  """A subclass that leaves an abstract method unimplemented still raises."""

  class _Incomplete(LlmAgent):

    @abc.abstractmethod
    def summarize(self) -> str:
      """Left unimplemented on purpose."""

  with pytest.raises(TypeError, match='abstract'):
    _Incomplete(name='incomplete')


@pytest.mark.asyncio
async def test_run_impl_aclose_closes_inner_run_async_generator(
    request: pytest.FixtureRequest,
):
  """Closing _run_impl early deterministically closes inner run_async."""
  cleaned_up = False

  class _CleanupTrackingAgent(BaseAgent):
    """Agent that tracks whether _run_async_impl cleanup ran."""

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      nonlocal cleaned_up
      try:
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(parts=[types.Part(text='first')]),
        )
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(parts=[types.Part(text='second')]),
        )
      finally:
        await asyncio.sleep(0)
        cleaned_up = True

  agent = _CleanupTrackingAgent(name=f'{request.function.__name__}_agent')
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  ctx = Context(parent_ctx, node=agent)

  async with Aclosing(agent.run(ctx=ctx, node_input=None)) as agen:
    event = await anext(agen)
    assert event.content.parts[0].text == 'first'

  assert cleaned_up


if __name__ == '__main__':
  pytest.main([__file__])


class _TestAgentState(BaseAgentState):
  test_field: str = ''


@pytest.mark.asyncio
async def test_load_agent_state_not_resumable():
  agent = BaseAgent(name='test_agent')
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  ctx = InvocationContext(
      invocation_id='test_invocation',
      agent=agent,
      session=session,
      session_service=session_service,
  )

  # Test case 1: resumability_config is None
  state = agent._load_agent_state(ctx, _TestAgentState)
  assert state is None

  # Test case 2: is_resumable is False
  ctx.resumability_config = ResumabilityConfig(is_resumable=False)
  state = agent._load_agent_state(ctx, _TestAgentState)
  assert state is None

  # Test case 3: agent_states is None
  ctx.agent_states = None
  state = agent._load_agent_state(ctx, _TestAgentState)
  assert state is None


@pytest.mark.asyncio
async def test_load_agent_state_with_resume():
  agent = BaseAgent(name='test_agent')
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  ctx = InvocationContext(
      invocation_id='test_invocation',
      agent=agent,
      session=session,
      session_service=session_service,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )

  # Test case 1: agent state not in context
  state = agent._load_agent_state(ctx, _TestAgentState)
  assert state is None

  # Test case 2: agent state in context
  persisted_state = _TestAgentState(test_field='resumed')
  ctx.agent_states[agent.name] = persisted_state.model_dump(mode='json')

  state = agent._load_agent_state(ctx, _TestAgentState)
  assert state == persisted_state


@pytest.mark.asyncio
async def test_create_agent_state_event():
  agent = BaseAgent(name='test_agent')
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  ctx = InvocationContext(
      invocation_id='test_invocation',
      agent=agent,
      session=session,
      session_service=session_service,
  )

  ctx.branch = 'test_branch'

  # Test case 1: set agent state in context
  state = _TestAgentState(test_field='checkpoint')
  ctx.set_agent_state(agent.name, agent_state=state)
  event = agent._create_agent_state_event(ctx)
  assert event is not None
  assert event.invocation_id == ctx.invocation_id
  assert event.author == agent.name
  assert event.branch == 'test_branch'
  assert event.actions is not None
  assert event.actions.agent_state is not None
  assert event.actions.agent_state == state.model_dump(mode='json')
  assert not event.actions.end_of_agent

  # Test case 2: set end_of_agent in context
  ctx.set_agent_state(agent.name, end_of_agent=True)
  event = agent._create_agent_state_event(ctx)
  assert event is not None
  assert event.invocation_id == ctx.invocation_id
  assert event.author == agent.name
  assert event.branch == 'test_branch'
  assert event.actions is not None
  assert event.actions.end_of_agent
  assert event.actions.agent_state is None

  # Test case 3: reset agent state and end_of_agent in context
  ctx.set_agent_state(agent.name)
  event = agent._create_agent_state_event(ctx)
  assert event is not None
  assert event.actions.agent_state is None
  assert not event.actions.end_of_agent


_OMITTED = object()

# (field name, name of the canonical property that resolves it)
_CANONICAL_CALLBACK_PROPERTIES = [
    ('before_agent_callback', 'canonical_before_agent_callbacks'),
    ('after_agent_callback', 'canonical_after_agent_callbacks'),
]


@pytest.mark.parametrize(
    'field_name, property_name', _CANONICAL_CALLBACK_PROPERTIES
)
@pytest.mark.parametrize('value', [_OMITTED, None], ids=['omitted', 'none'])
def test_canonical_agent_callbacks_unset_resolves_to_empty_list(
    field_name, property_name, value
):
  """Callers iterate the canonical list directly, so it is never None."""
  kwargs = {} if value is _OMITTED else {field_name: value}
  agent = _TestingAgent(name='test_agent', **kwargs)

  assert getattr(agent, property_name) == []


@pytest.mark.parametrize(
    'field_name, property_name', _CANONICAL_CALLBACK_PROPERTIES
)
def test_canonical_agent_callbacks_single_callable_resolves_to_one_element_list(
    field_name, property_name
):
  """A bare callable is wrapped so callers only ever handle the list form."""
  agent = _TestingAgent(
      name='test_agent', **{field_name: _before_agent_callback_noop}
  )

  assert getattr(agent, property_name) == [_before_agent_callback_noop]


@pytest.mark.parametrize(
    'field_name, property_name', _CANONICAL_CALLBACK_PROPERTIES
)
def test_canonical_agent_callbacks_list_keeps_declaration_order(
    field_name, property_name
):
  """Order matters: the chain stops at the first callback that answers."""
  callbacks = [
      _before_agent_callback_noop,
      _async_before_agent_callback_noop,
  ]
  agent = _TestingAgent(name='test_agent', **{field_name: callbacks})

  assert getattr(agent, property_name) == [
      _before_agent_callback_noop,
      _async_before_agent_callback_noop,
  ]


def test_find_agent_prefers_self_over_same_named_descendant(
    request: pytest.FixtureRequest,
):
  """find_agent matches self first; only find_sub_agent skips self."""
  shared_name = f'{request.function.__name__}_shared_name'
  descendant = _TestingAgent(name=shared_name)
  agent = _TestingAgent(name=shared_name, sub_agents=[descendant])

  assert agent.find_agent(shared_name) is agent
  assert agent.find_sub_agent(shared_name) is descendant


def test_find_agent_with_duplicate_sub_agent_names_returns_the_first(
    request: pytest.FixtureRequest,
):
  """Duplicate names only warn; the earlier sub-agent shadows the later."""
  duplicate_name = f'{request.function.__name__}_duplicate'
  first = _TestingAgent(name=duplicate_name, description='first')
  second = _TestingAgent(name=duplicate_name, description='second')

  parent = _TestingAgent(
      name=f'{request.function.__name__}_parent',
      sub_agents=[first, second],
  )

  assert parent.sub_agents[0] is first
  assert parent.sub_agents[1] is second
  assert first.parent_agent is parent
  assert second.parent_agent is parent
  assert parent.find_agent(duplicate_name) is first


@pytest.mark.asyncio
@pytest.mark.parametrize('method_name', ['run_async', 'run_live'])
async def test_before_agent_callback_bypass_skips_after_callback(
    request: pytest.FixtureRequest,
    mocker: pytest_mock.MockerFixture,
    method_name: str,
):
  """A before_agent_callback that returns content skips after_agent_callback."""
  agent = _TestingAgent(
      name=f'{request.function.__name__}_agent',
      before_agent_callback=_before_agent_callback_bypass_agent,
      after_agent_callback=_after_agent_callback_append_agent_reply,
  )
  parent_ctx = await _create_parent_invocation_context(
      request.function.__name__, agent
  )
  spy_after = mocker.spy(agent, 'after_agent_callback')

  events = [e async for e in getattr(agent, method_name)(parent_ctx)]

  assert len(events) == 1
  assert events[0].content.parts[0].text == 'agent run is bypassed.'
  spy_after.assert_not_called()
