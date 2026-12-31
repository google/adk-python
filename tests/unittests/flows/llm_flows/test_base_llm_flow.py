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

"""Unit tests for BaseLlmFlow toolset integration."""

import asyncio
import logging
import ssl
from unittest import mock
from unittest.mock import AsyncMock

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.llm_agent import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.run_config import RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.apps.app import ResumabilityConfig
from google.adk.code_executors.base_code_executor import BaseCodeExecutor
from google.adk.code_executors.code_execution_utils import CodeExecutionInput
from google.adk.code_executors.code_execution_utils import CodeExecutionResult
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.features import _feature_registry
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.flows.llm_flows.base_llm_flow import _finalize_dynamic_instructions
from google.adk.flows.llm_flows.base_llm_flow import _process_agent_tools
from google.adk.flows.llm_flows.base_llm_flow import BaseLlmFlow
from google.adk.flows.llm_flows.core._finalizer import handle_after_model_callback
from google.adk.flows.llm_flows.core._utils import copy_http_options
from google.adk.flows.llm_flows.core._utils import supplies_model
from google.adk.flows.llm_flows.single_flow import SingleFlow
from google.adk.live import _live_llm_flow
from google.adk.live import LiveRequestQueue
from google.adk.live._context_updater import ContextUpdater
from google.adk.live._flow_utils import ReconnectSentinel
from google.adk.live._flow_utils import run_config_for_new_live_session
from google.adk.models.base_llm import BaseLlm
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import _is_transient_user_content
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.models.registry import LLMRegistry
from google.adk.planners.base_planner import BasePlanner
from google.adk.platform import time as platform_time
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.enterprise_search_tool import EnterpriseWebSearchTool
from google.adk.tools.google_search_tool import GoogleSearchTool
from google.adk.tools.set_model_response_tool import SetModelResponseTool
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.vertex_ai_search_tool import VertexAiSearchTool
from google.adk.utils.context_utils import Aclosing
from google.adk.utils.variant_utils import GoogleLLMVariant
from google.genai import types
from google.genai.errors import APIError
import httpx
from pydantic import BaseModel
import pytest
from websockets.exceptions import ConnectionClosed
from websockets.exceptions import ConnectionClosedOK

from ... import testing_utils

google_search = GoogleSearchTool(bypass_multi_tools_limit=True)


class BaseLlmFlowForTesting(BaseLlmFlow):
  """Test implementation of BaseLlmFlow for testing purposes."""

  pass


@pytest.mark.asyncio
async def test_preprocess_calls_toolset_process_llm_request():
  """Test that _preprocess_async calls process_llm_request on toolsets."""

  # Create a mock toolset that tracks if process_llm_request was called
  class _MockToolset(BaseToolset):

    def __init__(self):
      super().__init__()
      self.process_llm_request_called = False
      self.process_llm_request = AsyncMock(side_effect=self._track_call)

    async def _track_call(self, **kwargs):
      self.process_llm_request_called = True

    async def get_tools(self, readonly_context=None):
      return []

    async def close(self):
      pass

  mock_toolset = _MockToolset()

  # Create a mock model that returns a simple response
  mock_response = LlmResponse(
      content=types.Content(
          role='model', parts=[types.Part.from_text(text='Test response')]
      ),
      partial=False,
  )

  mock_model = testing_utils.MockModel.create(responses=[mock_response])

  # Create agent with the mock toolset
  agent = Agent(name='test_agent', model=mock_model, tools=[mock_toolset])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )

  flow = BaseLlmFlowForTesting()

  # Call _preprocess_async
  llm_request = LlmRequest()
  events = []
  async for event in flow._preprocess_async(invocation_context, llm_request):
    events.append(event)

  # Verify that process_llm_request was called on the toolset
  assert mock_toolset.process_llm_request_called


@pytest.mark.asyncio
async def test_preprocess_handles_mixed_tools_and_toolsets():
  """Test that _preprocess_async properly handles both tools and toolsets."""
  from google.adk.tools.base_tool import BaseTool

  # Create a mock tool
  class _MockTool(BaseTool):

    def __init__(self):
      super().__init__(name='mock_tool', description='Mock tool')
      self.process_llm_request_called = False
      self.process_llm_request = AsyncMock(side_effect=self._track_call)

    async def _track_call(self, **kwargs):
      self.process_llm_request_called = True

    async def call(self, **kwargs):
      return 'mock result'

  # Create a mock toolset
  class _MockToolset(BaseToolset):

    def __init__(self):
      super().__init__()
      self.process_llm_request_called = False
      self.process_llm_request = AsyncMock(side_effect=self._track_call)

    async def _track_call(self, **kwargs):
      self.process_llm_request_called = True

    async def get_tools(self, readonly_context=None):
      return []

    async def close(self):
      pass

  def _test_function():
    """Test function tool."""
    return 'function result'

  mock_tool = _MockTool()
  mock_toolset = _MockToolset()

  # Create agent with mixed tools and toolsets
  agent = Agent(
      name='test_agent', tools=[mock_tool, _test_function, mock_toolset]
  )

  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )

  flow = BaseLlmFlowForTesting()

  # Call _preprocess_async
  llm_request = LlmRequest()
  events = []
  async for event in flow._preprocess_async(invocation_context, llm_request):
    events.append(event)

  # Verify that process_llm_request was called on both tools and toolsets
  assert mock_tool.process_llm_request_called
  assert mock_toolset.process_llm_request_called


# Pending cleanup: remove the following test_preprocess_with_google_search
# tests once the workaround is no longer needed.
@pytest.mark.asyncio
async def test_preprocess_with_google_search_only():
  """Test _preprocess_async with only the google_search tool."""
  agent = Agent(name='test_agent', model='gemini-pro', tools=[google_search])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  flow = BaseLlmFlowForTesting()
  llm_request = LlmRequest(model='gemini-pro')
  async for _ in flow._preprocess_async(invocation_context, llm_request):
    pass

  assert len(llm_request.config.tools) == 1
  assert llm_request.config.tools[0].google_search is not None


class _WeatherReport(BaseModel):
  city: str


def _get_weather(city: str) -> str:
  """Returns the weather in a city.

  Args:
    city: The city name.
  """
  return f'Sunny in {city}.'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('live', 'expect_set_model_response'), [(False, True), (True, False)]
)
async def test_preprocess_adds_set_model_response_only_when_not_live(
    live, expect_set_model_response
):
  """The output schema processor runs for non-live requests only."""
  agent = Agent(
      name='test_agent',
      model=testing_utils.MockModel.create([]),
      tools=[_get_weather],
      output_schema=_WeatherReport,
  )
  invocation_context = await testing_utils.create_invocation_context(agent)
  llm_request = LlmRequest()

  flow = SingleFlow()
  async for _ in flow._preprocess_async(  # pylint: disable=protected-access
      invocation_context, llm_request, live=live
  ):
    pass

  assert (
      SetModelResponseTool.NAME in llm_request.tools_dict
  ) == expect_set_model_response


@pytest.mark.asyncio
async def test_preprocess_with_google_search_workaround():
  """Test _preprocess_async with google_search and another tool."""

  def _my_tool(sides: int) -> int:
    """A simple tool."""
    return sides

  agent = Agent(
      name='test_agent', model='gemini-pro', tools=[_my_tool, google_search]
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  flow = BaseLlmFlowForTesting()
  llm_request = LlmRequest(model='gemini-pro')
  async for _ in flow._preprocess_async(invocation_context, llm_request):
    pass

  assert len(llm_request.config.tools) == 1
  declarations = llm_request.config.tools[0].function_declarations
  assert len(declarations) == 2
  assert {d.name for d in declarations} == {'_my_tool', 'google_search_agent'}


@pytest.mark.asyncio
async def test_preprocess_calls_convert_tool_union_to_tools():
  """Test that _preprocess_async calls _convert_tool_union_to_tools."""

  class _MockTool:
    process_llm_request = AsyncMock()

  mock_tool_instance = _MockTool()

  def _my_tool(sides: int) -> int:
    """A simple tool."""
    return sides

  with mock.patch(
      'google.adk.agents.llm_agent._convert_tool_union_to_tools',
      new_callable=AsyncMock,
  ) as mock_convert:
    mock_convert.return_value = [mock_tool_instance]

    model = Gemini(model='gemini-2')
    agent = Agent(
        name='test_agent', model=model, tools=[_my_tool, google_search]
    )
    invocation_context = await testing_utils.create_invocation_context(
        agent=agent, user_content='test message'
    )
    flow = BaseLlmFlowForTesting()
    llm_request = LlmRequest(model='gemini-2')

    async for _ in flow._preprocess_async(invocation_context, llm_request):
      pass

    mock_convert.assert_called_with(
        google_search,
        mock.ANY,  # ReadonlyContext(invocation_context)
        model,
        True,  # multiple_tools
    )


@pytest.mark.asyncio
async def test_process_agent_tools_resolves_unions_in_parallel():
  """``_convert_tool_union_to_tools`` is dispatched for every tool_union concurrently.

  Each mocked resolution blocks until ``all_started`` is set; the event
  is only set once every call has been entered. If
  ``_process_agent_tools`` were still serial, the first call would
  block forever waiting for the event the second call hasn't yet
  entered to set.
  """
  num_tools = 5
  started_count = 0
  all_started = asyncio.Event()
  release = asyncio.Event()

  async def blocking_convert(tool_union, *args, **kwargs):
    del args, kwargs
    nonlocal started_count
    started_count += 1
    if started_count == num_tools:
      all_started.set()
    await release.wait()
    return [_AsyncProcessLlmRequestTool(name=tool_union.__name__)]

  def _make_func(i):
    def _f():
      """Test function."""
      return i

    _f.__name__ = f'fn_{i}'
    return _f

  funcs = [_make_func(i) for i in range(num_tools)]

  with mock.patch(
      'google.adk.agents.llm_agent._convert_tool_union_to_tools',
      side_effect=blocking_convert,
  ):
    agent = Agent(name='test_agent', tools=funcs)
    invocation_context = await testing_utils.create_invocation_context(
        agent=agent, user_content='test message'
    )
    flow = BaseLlmFlowForTesting()
    llm_request = LlmRequest()

    async def drive():
      async for _ in flow._preprocess_async(invocation_context, llm_request):
        pass

    drive_task = asyncio.create_task(drive())
    try:
      # If resolution were serial this would hang; release the gate as
      # soon as every coroutine has entered.
      await asyncio.wait_for(all_started.wait(), timeout=5.0)
    finally:
      release.set()
    await asyncio.wait_for(drive_task, timeout=5.0)

  assert started_count == num_tools


@pytest.mark.asyncio
async def test_process_agent_tools_preserves_order_when_later_unions_resolve_first():
  """``process_llm_request`` is called in original ``agent.tools`` order even when later unions resolve first."""

  resolution_started_evt = [asyncio.Event(), asyncio.Event()]
  process_call_order: list[str] = []

  async def staggered_convert(tool_union, *args, **kwargs):
    del args, kwargs
    if tool_union.__name__ == 'fn_slow':
      # Resolve only after fn_fast's resolution has completed.
      await resolution_started_evt[1].wait()
      tool_name = 'slow_tool'
    else:
      tool_name = 'fast_tool'
      resolution_started_evt[1].set()
    return [
        _AsyncProcessLlmRequestTool(
            name=tool_name, on_process=process_call_order.append
        )
    ]

  def fn_slow():
    """Slow-resolving function."""
    return 0

  def fn_fast():
    """Fast-resolving function."""
    return 0

  with mock.patch(
      'google.adk.agents.llm_agent._convert_tool_union_to_tools',
      side_effect=staggered_convert,
  ):
    # agent.tools order is [slow, fast]; resolution completes [fast, slow].
    agent = Agent(name='test_agent', tools=[fn_slow, fn_fast])
    invocation_context = await testing_utils.create_invocation_context(
        agent=agent, user_content='test message'
    )
    flow = BaseLlmFlowForTesting()
    llm_request = LlmRequest()

    async for _ in flow._preprocess_async(invocation_context, llm_request):
      pass

  # Even though fast_tool was resolved first, process_llm_request must
  # be invoked in agent.tools order (slow_tool first).
  assert process_call_order == ['slow_tool', 'fast_tool']
  assert [tool.name for tool in invocation_context.canonical_tools_cache] == [
      'slow_tool',
      'fast_tool',
  ]
  response = LlmResponse(content=types.ModelContent('response'))
  event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
  )
  with mock.patch.object(
      type(agent), 'canonical_tools', new_callable=AsyncMock
  ) as resolve_again:
    await handle_after_model_callback(invocation_context, response, event)
  resolve_again.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_agent_tools_clears_cache_when_agent_has_no_tools():
  """A later tool-free model step cannot reuse an earlier tool resolution."""
  agent = Agent(name='test_agent', tools=[])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  invocation_context.canonical_tools_cache = [google_search]

  await _process_agent_tools(invocation_context, LlmRequest())

  assert invocation_context.canonical_tools_cache == []


async def _preprocess(agent, *, is_live: bool) -> LlmRequest:
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  if is_live:
    invocation_context.live_request_queue = LiveRequestQueue()
  flow = BaseLlmFlowForTesting()
  llm_request = LlmRequest()
  async for _ in flow._preprocess_async(invocation_context, llm_request):
    pass
  return llm_request


def _declarations(llm_request: LlmRequest) -> dict:
  return {
      decl.name: decl
      for decl in llm_request.config.tools[0].function_declarations
  }


async def _streaming_tool(query: str):
  """A streaming tool."""
  yield f'streaming: {query}'


def _scheduled_tool(query: str) -> str:
  """A scheduled tool."""
  return f'scheduled: {query}'


@pytest.mark.asyncio
async def test_process_agent_tools_marks_streaming_tool_non_blocking_for_live():
  """Live streaming async-generator tools are marked NON_BLOCKING."""
  agent = Agent(name='test_agent', tools=[_streaming_tool])

  llm_request = await _preprocess(agent, is_live=True)

  declaration = llm_request.config.tools[0].function_declarations[0]
  assert declaration.behavior is types.Behavior.NON_BLOCKING


@pytest.mark.asyncio
async def test_process_agent_tools_marks_behavior_non_blocking_tool_for_live():
  """Live tools with behavior=NON_BLOCKING are marked NON_BLOCKING."""
  from google.adk.tools.function_tool import FunctionTool

  tool = FunctionTool(func=_scheduled_tool)
  tool.behavior = types.Behavior.NON_BLOCKING
  agent = Agent(name='test_agent', tools=[tool])

  llm_request = await _preprocess(agent, is_live=True)

  declaration = llm_request.config.tools[0].function_declarations[0]
  assert declaration.behavior is types.Behavior.NON_BLOCKING


@pytest.mark.asyncio
async def test_process_agent_tools_sets_behavior_blocking_tool_for_live():
  """Live tools with behavior=BLOCKING are marked BLOCKING."""
  from google.adk.tools.function_tool import FunctionTool

  tool = FunctionTool(func=_scheduled_tool)
  tool.behavior = types.Behavior.BLOCKING
  agent = Agent(name='test_agent', tools=[tool])

  llm_request = await _preprocess(agent, is_live=True)

  declaration = llm_request.config.tools[0].function_declarations[0]
  assert declaration.behavior is types.Behavior.BLOCKING


@pytest.mark.asyncio
async def test_process_agent_tools_behavior_blocking_overrides_scheduling_for_live():
  """Explicit behavior=BLOCKING overrides response_scheduling in live mode."""
  from google.adk.tools.function_tool import FunctionTool

  tool = FunctionTool(func=_scheduled_tool)
  tool.behavior = types.Behavior.BLOCKING
  tool.response_scheduling = types.FunctionResponseScheduling.WHEN_IDLE
  agent = Agent(name='test_agent', tools=[tool])

  llm_request = await _preprocess(agent, is_live=True)

  declaration = llm_request.config.tools[0].function_declarations[0]
  assert declaration.behavior is types.Behavior.BLOCKING


@pytest.mark.asyncio
async def test_process_agent_tools_marks_scheduled_tool_non_blocking_for_live():
  """Live response-scheduling tools are marked NON_BLOCKING."""
  from google.adk.tools.function_tool import FunctionTool

  tool = FunctionTool(func=_scheduled_tool)
  tool.response_scheduling = types.FunctionResponseScheduling.SILENT
  agent = Agent(name='test_agent', tools=[tool])

  llm_request = await _preprocess(agent, is_live=True)

  declaration = llm_request.config.tools[0].function_declarations[0]
  assert declaration.behavior is types.Behavior.NON_BLOCKING


@pytest.mark.asyncio
async def test_process_agent_tools_does_not_mark_non_blocking_for_non_live():
  """Non-live requests never set behavior, even for streaming tools."""
  from google.adk.tools.function_tool import FunctionTool

  scheduled = FunctionTool(func=_scheduled_tool)
  scheduled.response_scheduling = types.FunctionResponseScheduling.SILENT
  agent = Agent(name='test_agent', tools=[_streaming_tool, scheduled])

  llm_request = await _preprocess(agent, is_live=False)

  declarations = _declarations(llm_request)
  assert declarations['_streaming_tool'].behavior is None
  assert declarations['_scheduled_tool'].behavior is None


@pytest.mark.asyncio
async def test_process_agent_tools_leaves_regular_tool_behavior_unset_for_live():
  """Regular (non-streaming, non-scheduled) live tools are left untouched."""
  agent = Agent(name='test_agent', tools=[_scheduled_tool])

  llm_request = await _preprocess(agent, is_live=True)

  declaration = llm_request.config.tools[0].function_declarations[0]
  assert declaration.behavior is None


class _AsyncProcessLlmRequestTool:
  """Minimal stand-in for a BaseTool that records process_llm_request calls."""

  def __init__(self, name: str, on_process=None):
    self.name = name
    self._on_process = on_process

  async def process_llm_request(self, *, tool_context, llm_request):
    del tool_context, llm_request
    if self._on_process is not None:
      self._on_process(self.name)


@pytest.mark.asyncio
async def test_base_llm_flow_delegates_to_model_response_finalizer():
  """Tests that BaseLlmFlow helper methods delegate to _model_response_finalizer."""
  flow = BaseLlmFlowForTesting()
  agent = Agent(name='test_agent', tools=[])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
  )
  llm_response = LlmResponse(
      content=types.Content(parts=[types.Part.from_text(text='test')])
  )
  llm_request = LlmRequest()
  sentinel_response = LlmResponse(
      content=types.Content(parts=[types.Part.from_text(text='sentinel')])
  )
  sentinel_event = Event(
      invocation_id=invocation_context.invocation_id,
      author='sentinel',
  )

  # _handle_before_model_callback delegates to handle_before_model_callback
  with mock.patch(
      'google.adk.flows.llm_flows.base_llm_flow.handle_before_model_callback',
      new_callable=AsyncMock,
      return_value=sentinel_response,
  ) as mock_before:
    result = await flow._handle_before_model_callback(
        invocation_context, llm_request, event
    )
    assert result is sentinel_response
    mock_before.assert_awaited_once_with(invocation_context, llm_request, event)

  # _handle_after_model_callback delegates to handle_after_model_callback
  with mock.patch(
      'google.adk.flows.llm_flows.base_llm_flow.handle_after_model_callback',
      new_callable=AsyncMock,
      return_value=sentinel_response,
  ) as mock_after:
    result = await flow._handle_after_model_callback(
        invocation_context, llm_response, event
    )
    assert result is sentinel_response
    mock_after.assert_awaited_once_with(invocation_context, llm_response, event)

  # _finalize_model_response_event delegates to finalize_model_response_event
  with mock.patch(
      'google.adk.flows.llm_flows.base_llm_flow.finalize_model_response_event',
      return_value=sentinel_event,
  ) as mock_finalize:
    result = flow._finalize_model_response_event(
        llm_request, llm_response, event
    )
    assert result is sentinel_event
    mock_finalize.assert_called_once_with(llm_request, llm_response, event)

  # _run_and_handle_error delegates to run_and_handle_error
  async def dummy_gen():
    yield llm_response

  async def mock_run_gen(*args, **kwargs):
    yield sentinel_response

  with mock.patch(
      'google.adk.flows.llm_flows.base_llm_flow.run_and_handle_error',
      side_effect=mock_run_gen,
  ) as mock_run:
    gen = dummy_gen()
    results = [
        resp
        async for resp in flow._run_and_handle_error(
            gen, invocation_context, llm_request, event
        )
    ]
    assert results == [sentinel_response]
    mock_run.assert_called_once_with(
        gen, invocation_context, llm_request, event, call_llm_span=None
    )


@pytest.mark.asyncio
async def test_run_live_reconnects_on_connection_closed():
  """Test that run_live reconnects when ConnectionClosed occurs."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    # Simulate receiving a session resumption handle from the server.
    yield LlmResponse(
        live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle='test_handle'
        )
    )
    # Simulate connection dropping, triggering reconnection logic.
    raise ConnectionClosed(None, None)

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ) as mock_send:
    mock_connection_2 = mock.AsyncMock()

    # We need a way to break the infinite loop in run_live for testing.
    class NonRetryableError(Exception):
      pass

    async def mock_receive_2():
      yield LlmResponse(
          content=types.Content(parts=[types.Part.from_text(text='hi')])
      )
      # Raise non-retryable exception to exit the loop and finish test.
      raise NonRetryableError('stop')

    mock_connection_2.receive = mock.Mock(side_effect=mock_receive_2)

    mock_aenter = mock.AsyncMock()
    # First connection attempt uses mock_connection (drops), second uses mock_connection_2 (stops test).
    mock_aenter.side_effect = [mock_connection, mock_connection_2]

    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__ = mock_aenter

      events = []
      try:
        async for event in flow.run_live(invocation_context):
          events.append(event)
      except NonRetryableError:
        pass

      # Verify that we attempted to connect twice (initial + reconnect).
      assert mock_connect.call_count == 2
      assert invocation_context.live_session_resumption_handle == 'test_handle'


@pytest.mark.parametrize('error_code', [1000, 1006, 1011])
@pytest.mark.asyncio
async def test_run_live_reconnects_on_api_error(error_code):
  """Test that run_live reconnects when APIError occurs."""
  from google.genai.errors import APIError

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    # Simulate receiving a session resumption handle from the server.
    yield LlmResponse(
        live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle='test_handle'
        )
    )
    # Simulate an API error occurring, triggering reconnection logic.
    raise APIError(error_code, {})

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ) as mock_send:
    mock_connection_2 = mock.AsyncMock()

    # We need a way to break the infinite loop in run_live for testing.
    class NonRetryableError(Exception):
      pass

    async def mock_receive_2():
      yield LlmResponse(
          content=types.Content(parts=[types.Part.from_text(text='hi')])
      )
      # Raise non-retryable exception to exit the loop and finish test.
      raise NonRetryableError('stop')

    mock_connection_2.receive = mock.Mock(side_effect=mock_receive_2)

    mock_aenter = mock.AsyncMock()
    # First connection attempt uses mock_connection (fails with APIError), second uses mock_connection_2 (stops test).
    mock_aenter.side_effect = [mock_connection, mock_connection_2]

    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__ = mock_aenter

      events = []
      try:
        async for event in flow.run_live(invocation_context):
          events.append(event)
      except NonRetryableError:
        pass

      # Verify that we attempted to connect twice (initial + reconnect).
      assert mock_connect.call_count == 2
      assert invocation_context.live_session_resumption_handle == 'test_handle'


@pytest.mark.asyncio
async def test_reconnect_does_not_write_the_handle_into_the_run_config():
  """A reconnect must not stamp the server's handle onto the caller's config.

  The reconnect branch assigns the handle onto
  `llm_request.live_connect_config.session_resumption`. That object comes from
  the RunConfig, so aliasing it would leave the caller's own RunConfig holding
  a handle it never set, and reusing that RunConfig for a later run would
  silently resume this session.
  """

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    yield LlmResponse(
        live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle='server_handle'
        )
    )
    raise ConnectionClosed(None, None)

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  # The caller enables resumption but holds no handle yet, which is how a
  # first run is configured.
  run_config_session_resumption = types.SessionResumptionConfig(
      transparent=True
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(session_resumption=run_config_session_resumption),
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  # `BaseLlmFlow` has no request processors of its own, so the real request
  # builder has to run for the RunConfig to reach the live connect config at
  # all. Without it the flow just creates a fresh SessionResumptionConfig and
  # the aliasing under test never happens.
  async def mock_preprocess(ctx, req, **_):
    from google.adk.flows.llm_flows.basic import _build_basic_request

    await _build_basic_request(ctx, req)
    if False:  # pylint: disable=using-constant-test
      yield

  with (
      mock.patch.object(flow, '_preprocess_async', side_effect=mock_preprocess),
      mock.patch.object(
          _live_llm_flow, 'send_to_model', new_callable=AsyncMock
      ),
  ):
    mock_connection_2 = mock.AsyncMock()

    class NonRetryableError(Exception):
      pass

    async def mock_receive_2():
      yield LlmResponse(
          content=types.Content(parts=[types.Part.from_text(text='hi')])
      )
      raise NonRetryableError('stop')

    mock_connection_2.receive = mock.Mock(side_effect=mock_receive_2)

    mock_aenter = mock.AsyncMock()
    mock_aenter.side_effect = [mock_connection, mock_connection_2]

    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__ = mock_aenter

      try:
        async for _ in flow.run_live(invocation_context):
          pass
      except NonRetryableError:
        pass

  # The reconnect happened and carried the handle...
  assert mock_connect.call_count == 2
  second_request = mock_connect.call_args_list[1][0][0]
  assert (
      second_request.live_connect_config.session_resumption.handle
      == 'server_handle'
  )
  # ...but the caller's own config is untouched.
  assert run_config_session_resumption.handle is None
  assert invocation_context.run_config.session_resumption.handle is None


@pytest.mark.asyncio
async def test_run_live_skips_send_history_on_resumption():
  """Test that run_live skips send_history when resuming a session."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  # Set resumption handle to simulate a resumed session.
  invocation_context.live_session_resumption_handle = 'test_handle'
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  async def mock_preprocess(ctx, req, **_):
    req.contents = [types.Content(parts=[types.Part.from_text(text='history')])]
    if False:
      yield

  with mock.patch.object(
      flow, '_preprocess_async', side_effect=mock_preprocess
  ):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ) as mock_send:

      # We need a way to break the infinite loop in run_live for testing.
      class StopError(Exception):
        pass

      async def mock_receive():
        yield LlmResponse(
            content=types.Content(parts=[types.Part.from_text(text='hi')])
        )
        # Raise StopError to exit the loop and finish test.
        raise StopError('stop')

      mock_connection.receive = mock.Mock(side_effect=mock_receive)

      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__.return_value = mock_connection

        try:
          async for _ in flow.run_live(invocation_context):
            pass
        except StopError:
          pass

        # Verify that send_history was not called because we resumed.
        mock_connection.send_history.assert_not_called()


async def _mock_preprocess_basic(ctx, req, **_):
  """Preprocess stub that runs only the real live connect config assembly.

  `BaseLlmFlow` carries no request processors of its own, so without this the
  RunConfig never reaches `llm_request.live_connect_config` and a test cannot
  exercise anything that reads from it.
  """
  from google.adk.flows.llm_flows.basic import _build_basic_request

  await _build_basic_request(ctx, req)
  if False:  # pylint: disable=using-constant-test
    yield


async def _mock_preprocess_with_history(ctx, req, **_):
  """Preprocess stub that seeds history and builds the live connect config."""
  from google.adk.flows.llm_flows.basic import _build_basic_request

  req.contents = [types.Content(parts=[types.Part.from_text(text='history')])]
  await _build_basic_request(ctx, req)
  if False:  # pylint: disable=using-constant-test
    yield


@pytest.mark.asyncio
async def test_run_live_resumes_from_run_config_handle():
  """A caller-supplied RunConfig handle starts the session as a resumption."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(
          session_resumption=types.SessionResumptionConfig(
              handle='caller_handle'
          )
      ),
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      flow, '_preprocess_async', side_effect=_mock_preprocess_with_history
  ):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ):

      class StopError(Exception):
        pass

      async def mock_receive():
        yield LlmResponse(
            content=types.Content(parts=[types.Part.from_text(text='hi')])
        )
        raise StopError('stop')

      mock_connection.receive = mock.Mock(side_effect=mock_receive)

      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__.return_value = mock_connection

        try:
          async for _ in flow.run_live(invocation_context):
            pass
        except StopError:
          pass

  # The handle is adopted by the invocation, so the rest of the run treats
  # this session as resumed.
  assert invocation_context.live_session_resumption_handle == 'caller_handle'
  assert mock_connect.call_count == 1
  connect_request = mock_connect.call_args[0][0]
  assert (
      connect_request.live_connect_config.session_resumption.handle
      == 'caller_handle'
  )
  # The server already holds the conversation, so history is neither replayed
  # nor declared as client-provided initial history.
  mock_connection.send_history.assert_not_called()
  assert connect_request.live_connect_config.history_config is None


@pytest.mark.asyncio
async def test_run_live_without_run_config_handle_still_sends_history():
  """A resumption config carrying no handle does not start a resumed session."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(
          session_resumption=types.SessionResumptionConfig(transparent=True)
      ),
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      flow, '_preprocess_async', side_effect=_mock_preprocess_with_history
  ):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ):

      class StopError(Exception):
        pass

      async def mock_receive():
        yield LlmResponse(
            content=types.Content(parts=[types.Part.from_text(text='hi')])
        )
        raise StopError('stop')

      mock_connection.receive = mock.Mock(side_effect=mock_receive)

      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__.return_value = mock_connection

        try:
          async for _ in flow.run_live(invocation_context):
            pass
        except StopError:
          pass

  assert invocation_context.live_session_resumption_handle is None
  mock_connection.send_history.assert_called_once()


async def _run_live_with_session_history(
    events, *, agent_name='root_agent', connection=None
):
  """Drives `BaseLlmFlow.run_live` over a pre-populated session history."""
  real_model = Gemini()
  mock_connection = connection if connection is not None else mock.AsyncMock()

  agent = Agent(name=agent_name, model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.session.events = events
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = SingleFlow()

  class StopError(Exception):
    pass

  async def mock_receive():
    yield LlmResponse(
        content=types.Content(parts=[types.Part.from_text(text='hi')])
    )
    raise StopError('stop')

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ):
    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__.return_value = mock_connection

      try:
        async for _ in flow.run_live(invocation_context):
          pass
      except StopError:
        pass

  return mock_connection


def _live_text_event(author, role, text, *, live_session_id=None):
  return Event(
      author=author,
      live_session_id=live_session_id,
      content=types.Content(role=role, parts=[types.Part(text=text)]),
  )


@pytest.mark.asyncio
async def test_run_live_replays_a_completed_voice_turn_without_new_response():
  """Reopening a voice session does not answer the completed turn again.

  Live fencing rewrites the prior model reply to user-role quoted context.
  History replay must stay passive: `turn_complete=False` and no synthetic
  Gemini 3.x Live response trigger.
  """
  mock_connection = await _run_live_with_session_history([
      _live_text_event(
          'user', 'user', 'What is the weather?', live_session_id='live-1'
      ),
      _live_text_event(
          'root_agent',
          'model',
          'It is 28°C and sunny.',
          live_session_id='live-1',
      ),
  ])

  mock_connection.send_history.assert_awaited_once()
  history = mock_connection.send_history.call_args.args[0]
  # The bug shape is preserved: the trailing replayed turn is user-role.
  assert history[-1].role == 'user'
  assert mock_connection.send_history.call_args.kwargs['turn_complete'] is False


@pytest.mark.asyncio
async def test_run_live_replays_a_completed_chat_turn_without_new_response():
  """A chat-to-voice switch replays the other agent's reply without a reply."""
  mock_connection = await _run_live_with_session_history(
      [
          _live_text_event('user', 'user', 'What is my order status?'),
          _live_text_event('root_agent', 'model', 'Your order has shipped.'),
      ],
      agent_name='root_agent_live',
  )

  history = mock_connection.send_history.call_args.args[0]
  assert history[-1].role == 'user'
  assert mock_connection.send_history.call_args.kwargs['turn_complete'] is False


@pytest.mark.asyncio
async def test_run_live_still_answers_when_history_ends_with_a_user_turn():
  """An unanswered user turn keeps the connection's default response trigger."""
  mock_connection = await _run_live_with_session_history([
      _live_text_event('root_agent', 'model', 'Earlier answer.'),
      _live_text_event('user', 'user', 'What is next?'),
  ])

  mock_connection.send_history.assert_awaited_once()
  assert (
      mock_connection.send_history.call_args.kwargs.get('turn_complete') is None
  )


@pytest.mark.asyncio
async def test_run_live_still_answers_after_a_transfer_handoff():
  """A trailing transfer response is not mistaken for a completed model turn."""
  mock_connection = await _run_live_with_session_history([
      _live_text_event('user', 'user', 'Talk to sub', live_session_id='live-1'),
      Event(
          author='root_agent',
          live_session_id='live-1',
          content=types.Content(
              role='model',
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          id='fc1',
                          name='transfer_to_agent',
                          args={'agent_name': 'sub_agent'},
                      )
                  )
              ],
          ),
      ),
      Event(
          author='root_agent',
          live_session_id='live-1',
          content=types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id='fc1',
                          name='transfer_to_agent',
                          response={'result': 'transferred'},
                      )
                  )
              ],
          ),
      ),
  ])

  history = mock_connection.send_history.call_args.args[0]
  assert history[-1].role == 'user'
  # No explicit False override: the handoff still expects a response.
  assert (
      mock_connection.send_history.call_args.kwargs.get('turn_complete') is None
  )


class _LegacyHistoryConnection:
  """A custom connection whose `send_history` predates the override keyword."""

  def __init__(self):
    self.history_calls = []

  async def send_history(self, history):
    self.history_calls.append(history)


@pytest.mark.asyncio
async def test_run_live_keeps_legacy_send_history_connections_compatible():
  """Custom connections without `turn_complete` do not get the new keyword."""
  connection = _LegacyHistoryConnection()

  await _run_live_with_session_history(
      [
          _live_text_event(
              'user', 'user', 'What is the weather?', live_session_id='live-1'
          ),
          _live_text_event(
              'root_agent',
              'model',
              'It is 28°C and sunny.',
              live_session_id='live-1',
          ),
      ],
      connection=connection,
  )

  assert len(connection.history_calls) == 1
  assert connection.history_calls[0][-1].role == 'user'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'drop',
    [
        'connection_closed',
        'api_error_1000',
        'api_error_1006',
        'api_error_1011',
    ],
)
async def test_run_live_reconnects_with_run_config_handle_before_first_update(
    drop,
):
  """A caller-supplied handle lets the first connection drop be recovered.

  Without it there is no handle until the server sends one, so a drop on the
  very first connection has nothing to reconnect with. `ConnectionClosed` and
  the 1006/1011 API errors then propagate, and a 1000 API error is read as a
  clean end-of-session and silently ends the stream, which is the more
  damaging outcome because the caller sees a truncated session rather than an
  error. Both gates on the handle are separate branches, so cover each drop.
  """
  from google.genai.errors import APIError

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  def _raise_drop():
    if drop == 'connection_closed':
      raise ConnectionClosed(None, None)
    raise APIError(int(drop.removeprefix('api_error_')), {})

  async def mock_receive():
    # The connection drops before the server ever issues its own handle.
    _raise_drop()
    yield  # pylint: disable=unreachable

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(
          session_resumption=types.SessionResumptionConfig(
              handle='caller_handle'
          )
      ),
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with (
      mock.patch.object(
          flow, '_preprocess_async', side_effect=_mock_preprocess_basic
      ),
      mock.patch.object(
          _live_llm_flow, 'send_to_model', new_callable=AsyncMock
      ),
  ):
    mock_connection_2 = mock.AsyncMock()

    class NonRetryableError(Exception):
      pass

    async def mock_receive_2():
      yield LlmResponse(
          content=types.Content(parts=[types.Part.from_text(text='hi')])
      )
      raise NonRetryableError('stop')

    mock_connection_2.receive = mock.Mock(side_effect=mock_receive_2)

    mock_aenter = mock.AsyncMock()
    mock_aenter.side_effect = [mock_connection, mock_connection_2]

    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__ = mock_aenter

      try:
        async for _ in flow.run_live(invocation_context):
          pass
      except NonRetryableError:
        pass

      assert mock_connect.call_count == 2
      assert invocation_context.live_session_resumption_handle == (
          'caller_handle'
      )


@pytest.mark.asyncio
@pytest.mark.parametrize('transparent', [None, False, True])
async def test_run_live_run_config_handle_preserves_transparent_on_vertex(
    transparent,
):
  """A caller-supplied handle preserves transparent as configured on Vertex."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(
          session_resumption=types.SessionResumptionConfig(
              handle='caller_handle',
              transparent=transparent,
          )
      ),
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      flow, '_preprocess_async', side_effect=_mock_preprocess_with_history
  ):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ):

      class StopError(Exception):
        pass

      async def mock_receive():
        yield LlmResponse(
            content=types.Content(parts=[types.Part.from_text(text='hi')])
        )
        raise StopError('stop')

      mock_connection.receive = mock.Mock(side_effect=mock_receive)

      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__.return_value = mock_connection

        with mock.patch.object(
            Gemini,
            '_api_backend',
            new_callable=mock.PropertyMock,
            return_value=GoogleLLMVariant.VERTEX_AI,
        ):
          try:
            async for _ in flow.run_live(invocation_context):
              pass
          except StopError:
            pass

  connect_request = mock_connect.call_args[0][0]
  assert (
      connect_request.live_connect_config.session_resumption.transparent
      is transparent
  )


@pytest.mark.asyncio
async def test_run_live_server_handle_supersedes_run_config_handle():
  """Reconnects use the newest server handle, not the caller-supplied one."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    yield LlmResponse(
        live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle='server_handle'
        )
    )
    raise ConnectionClosed(None, None)

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(
          session_resumption=types.SessionResumptionConfig(
              handle='caller_handle'
          )
      ),
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ):
    mock_connection_2 = mock.AsyncMock()

    class NonRetryableError(Exception):
      pass

    async def mock_receive_2():
      yield LlmResponse(
          content=types.Content(parts=[types.Part.from_text(text='hi')])
      )
      raise NonRetryableError('stop')

    mock_connection_2.receive = mock.Mock(side_effect=mock_receive_2)

    mock_aenter = mock.AsyncMock()
    mock_aenter.side_effect = [mock_connection, mock_connection_2]

    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__ = mock_aenter

      try:
        async for _ in flow.run_live(invocation_context):
          pass
      except NonRetryableError:
        pass

      assert mock_connect.call_count == 2
      assert invocation_context.live_session_resumption_handle == (
          'server_handle'
      )
      second_request = mock_connect.call_args_list[1][0][0]
      assert (
          second_request.live_connect_config.session_resumption.handle
          == 'server_handle'
      )


@pytest.mark.asyncio
async def test_preprocess_stages_run_config_http_options_holding_a_live_client():
  """RunConfig http_options can hold a live client, which no deep copy survives."""

  http_options = types.HttpOptions(
      headers={'RunConfig-Header': 'run-val'},
      httpx_client=httpx.Client(),
      client_args={'verify': ssl.create_default_context()},
  )
  agent = Agent(name='test_agent', model=Gemini())
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, run_config=RunConfig(http_options=http_options)
  )
  llm_request = LlmRequest()

  flow = BaseLlmFlowForTesting()
  async for _ in flow._preprocess_async(invocation_context, llm_request):
    pass

  staged = llm_request.config.http_options
  assert staged.headers == {'RunConfig-Header': 'run-val'}
  # The client is the caller's own, so it is shared rather than copied.
  assert staged.httpx_client is http_options.httpx_client
  # Nothing downstream -- including a before-model callback, which is handed
  # this config -- can write back into the caller's RunConfig.
  staged.headers['Injected'] = 'x'
  staged.client_args['Injected'] = 'x'
  assert 'Injected' not in http_options.headers
  assert 'Injected' not in http_options.client_args


def test_copy_http_options_copies_containers_but_shares_the_live_client():
  """Every mutable container is copied; the caller's client is not."""
  original = types.HttpOptions(
      headers={'H': '1'},
      extra_body={'k': 'v'},
      client_args={'verify': ssl.create_default_context()},
      async_client_args={'verify': ssl.create_default_context()},
      retry_options=types.HttpRetryOptions(attempts=3),
      httpx_client=httpx.Client(),
  )

  copied = copy_http_options(original)

  for field in (
      'headers',
      'extra_body',
      'client_args',
      'async_client_args',
      'retry_options',
  ):
    assert getattr(copied, field) is not getattr(original, field), field
  # A live client cannot be copied, and the caller supplied it to be used.
  assert copied.httpx_client is original.httpx_client


def test_run_config_for_new_live_session_survives_a_live_client():
  """A fresh live session must not deep copy the caller's RunConfig.

  `RunConfig.http_options` can hold a live client, so a deep copy of the whole
  config raises `TypeError: cannot pickle` once the session is already open.
  """
  run_config = RunConfig(
      http_options=types.HttpOptions(
          client_args={'verify': ssl.create_default_context()}
      ),
      session_resumption=types.SessionResumptionConfig(handle='parent-handle'),
  )

  fresh = run_config_for_new_live_session(run_config)

  assert fresh.session_resumption.handle is None
  # The parent keeps its own handle, and the options are passed through.
  assert run_config.session_resumption.handle == 'parent-handle'
  assert fresh.http_options is run_config.http_options


@pytest.mark.asyncio
async def test_run_live_does_not_log_http_options_headers(caplog):
  """run_live must not log http_options headers, which can carry secrets."""

  sentinel = 'do-not-log-this-live-credential'
  agent = Agent(name='test_agent', model=Gemini())
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(
          http_options=types.HttpOptions(
              headers={'Authorization': f'Bearer {sentinel}'}
          )
      ),
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  # We need a way to break the infinite loop in run_live for testing.
  class StopError(Exception):
    pass

  async def mock_receive():
    if False:  # Makes this function an async generator.
      yield
    raise StopError('stop')

  mock_connection = mock.AsyncMock()
  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  with caplog.at_level(logging.DEBUG, logger='google_adk'):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ):
      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__.return_value = mock_connection

        try:
          async for _ in flow.run_live(invocation_context):
            pass
        except StopError:
          pass

  # The request headers reached the flow, so the log line had access to them.
  assert (
      invocation_context.run_config.http_options.headers['Authorization']
      == f'Bearer {sentinel}'
  )
  assert sentinel not in caplog.text
  # The log line is still there and still useful.
  assert 'Establishing live connection for agent: test_agent' in caplog.text


@pytest.mark.asyncio
async def test_live_session_resumption_go_away():
  """Test that go_away triggers reconnection."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  invocation_context.live_session_resumption_handle = 'old_handle'

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ) as mock_send:
    mock_connection_2 = mock.AsyncMock()

    # We need a way to break the infinite loop in run_live for testing.
    class StopError(Exception):
      pass

    async def mock_receive_1():
      # Simulate receiving a go_away signal from the server.
      yield LlmResponse(go_away=types.LiveServerGoAway())

    async def mock_receive_2():
      yield LlmResponse(
          content=types.Content(parts=[types.Part.from_text(text='hi')])
      )
      # Raise StopError to exit the loop and finish test.
      raise StopError('stop')

    mock_connection.receive = mock.Mock(side_effect=mock_receive_1)
    mock_connection_2.receive = mock.Mock(side_effect=mock_receive_2)

    mock_aenter = mock.AsyncMock()
    # First connection attempt uses mock_connection (receives go_away), second uses mock_connection_2 (stops test).
    mock_aenter.side_effect = [mock_connection, mock_connection_2]

    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__ = mock_aenter

      yielded_events = []
      try:
        async for event in flow.run_live(invocation_context):
          yielded_events.append(event)
      except StopError:
        pass

      # Verify that we attempted to connect twice (initial + reconnect after go_away).
      assert mock_connect.call_count == 2

      # Verify that the internal ReconnectSentinel is not leaked/yielded to the caller.
      assert not any(isinstance(e, ReconnectSentinel) for e in yielded_events)

      # Verify we yielded the expected response after reconnection.
      assert len(yielded_events) == 1
      assert yielded_events[0].content.parts[0].text == 'hi'


@pytest.mark.asyncio
async def test_run_live_no_reconnect_without_handle():
  """Test that run_live does not reconnect when handle is missing."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    # Simulate connection drop without any handle update.
    if False:
      yield
    raise ConnectionClosed(None, None)

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  # Ensure no handle is set
  invocation_context.live_session_resumption_handle = None

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ) as mock_send:
    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__.return_value = mock_connection

      with pytest.raises(ConnectionClosed):
        async for _ in flow.run_live(invocation_context):
          pass

      # Verify that we only attempted to connect once.
      assert mock_connect.call_count == 1


@pytest.mark.asyncio
async def test_run_live_ends_cleanly_on_connection_closed_ok():
  """Test that run_live ends the stream on a normal close without a handle."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    # Simulate a normal (code 1000) close with no handle update.
    if False:
      yield
    raise ConnectionClosedOK(None, None)

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  # Ensure no handle is set so the normal-close branch is taken.
  invocation_context.live_session_resumption_handle = None

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ):
    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__.return_value = mock_connection

      # The stream should end cleanly instead of raising.
      events = [event async for event in flow.run_live(invocation_context)]

      assert events == []
      # Verify that we only attempted to connect once (no reconnect).
      assert mock_connect.call_count == 1


@pytest.mark.asyncio
async def test_run_live_ends_cleanly_on_api_error_1000_without_handle():
  """Test that run_live ends the stream on an APIError 1000 without a handle."""
  from google.genai.errors import APIError

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    # Simulate a normal (code 1000) close with no handle update.
    if False:
      yield
    raise APIError(1000, {})

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  # Ensure no handle is set so the normal-close branch is taken.
  invocation_context.live_session_resumption_handle = None

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ):
    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__.return_value = mock_connection

      # The stream should end cleanly instead of raising.
      events = [event async for event in flow.run_live(invocation_context)]

      assert events == []
      # Verify that we only attempted to connect once (no reconnect).
      assert mock_connect.call_count == 1


@pytest.mark.asyncio
async def test_run_live_reconnect_limit():
  """Test that run_live stops reconnecting after 5 attempts."""

  real_model = Gemini()

  connection_cnt = 0

  async def mock_connect_impl(*args, **kwargs):
    nonlocal connection_cnt
    connection_cnt += 1
    if connection_cnt > 1:
      raise ConnectionClosed(None, None)

    conn = mock.create_autospec(BaseLlmConnection, instance=True)

    async def mock_receive():
      yield LlmResponse(
          live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
              new_handle='test_handle'
          ),
          turn_complete=True,
      )
      # All subsequent receives (and all receives on later connections) fail.
      raise ConnectionClosed(None, None)

    conn.receive.side_effect = mock_receive
    return conn

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ) as mock_send:
    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      # Mock the async context manager
      mock_connect.return_value.__aenter__.side_effect = mock_connect_impl

      with pytest.raises(ConnectionClosed):
        async for _ in flow.run_live(invocation_context):
          pass

      from google.adk.flows.llm_flows.base_llm_flow import DEFAULT_MAX_RECONNECT_ATTEMPTS

      # 1 initial attempt + DEFAULT_MAX_RECONNECT_ATTEMPTS retries
      assert mock_connect.call_count == DEFAULT_MAX_RECONNECT_ATTEMPTS + 1


@pytest.mark.asyncio
async def test_run_live_reconnect_reset_attempt():
  """Test that attempt counter is reset on successful connection establishment."""
  from google.adk.flows.llm_flows.base_llm_flow import DEFAULT_MAX_RECONNECT_ATTEMPTS

  real_model = Gemini()

  connection_cnt = 0

  async def mock_connect_impl(*args, **kwargs):
    nonlocal connection_cnt
    connection_cnt += 1
    # Establish connection successfully on attempts 1, 2, and 5
    if connection_cnt in (1, 2, 5):
      conn = mock.create_autospec(BaseLlmConnection, instance=True)

      async def mock_receive():
        if connection_cnt == 1:
          yield LlmResponse(
              live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
                  new_handle='test_handle'
              ),
              turn_complete=True,
          )
        else:
          if False:
            yield
        raise ConnectionClosed(None, None)

      conn.receive.side_effect = mock_receive
      return conn
    else:
      # Failed connection establishments on other attempts
      raise ConnectionClosed(None, None)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ) as mock_send:
    with mock.patch(
        'google.adk.models.google_llm.Gemini.connect'
    ) as mock_connect:
      mock_connect.return_value.__aenter__.side_effect = mock_connect_impl

      with pytest.raises(ConnectionClosed):
        async for _ in flow.run_live(invocation_context):
          pass

      # Connection 1: succeeds (resets to 1), yields handle, receive raises ConnectionClosed.
      # Connection 2: succeeds (resets to 1), receive raises ConnectionClosed.
      # Connection 3: fails (attempt becomes 2)
      # Connection 4: fails (attempt becomes 3)
      # Connection 5: succeeds (resets to 1), receive raises ConnectionClosed.
      # Connection 6-10: fail. Connection 10 has attempt = 6 > DEFAULT_MAX_RECONNECT_ATTEMPTS (5), so raises and terminates.
      assert mock_connect.call_count == DEFAULT_MAX_RECONNECT_ATTEMPTS + 5


@pytest.mark.asyncio
async def test_receive_from_model_author_attribution():
  """Test that receive_from_model sets the correct author for events based on LlmResponse."""
  agent = Agent(name='test_agent')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  flow = BaseLlmFlowForTesting()

  mock_connection = mock.AsyncMock()

  # Case 1: input_transcription is set -> author should be 'user'
  response_1 = LlmResponse(
      input_transcription=types.Transcription(text='test', finished=True)
  )

  # Case 2: default -> author should be agent.name
  response_2 = LlmResponse(
      content=types.Content(
          role='model', parts=[types.Part.from_text(text='hello')]
      )
  )

  # Case 3: content.role is 'user' -> author should be 'user'
  response_3 = LlmResponse(
      content=types.Content(
          role='user', parts=[types.Part.from_text(text='user text')]
      )
  )

  class StopTest(Exception):
    pass

  async def mock_receive():
    yield response_1
    yield response_2
    yield response_3
    raise StopTest()

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  events = []
  try:
    llm_request = LlmRequest()
    context_updater = ContextUpdater(
        flow=flow,
        llm_connection=mock_connection,
        invocation_context=invocation_context,
        llm_request=llm_request,
    )
    async for event in _live_llm_flow.receive_from_model(
        flow, mock_connection, invocation_context, llm_request, context_updater
    ):
      events.append(event)
  except StopTest:
    pass

  assert len(events) == 3
  assert events[0].author == 'user'
  assert events[1].author == 'test_agent'
  assert events[2].author == 'user'


@pytest.mark.asyncio
async def test_run_live_clears_resumption_handle_on_transfer():
  """Test that run_live clears session resumption handles when transferring to another agent."""

  agent = Agent(name='test_agent')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_session_resumption_handle = 'test_handle'
  invocation_context.live_request_queue = LiveRequestQueue()

  # Set up run_config with session_resumption
  run_config = RunConfig()
  session_resumption = types.SessionResumptionConfig()
  session_resumption.handle = 'test_handle'
  run_config.session_resumption = session_resumption
  invocation_context.run_config = run_config

  flow = BaseLlmFlowForTesting()

  # Mock receive_from_model to yield an event that triggers transfer
  part = types.Part(
      function_response=types.FunctionResponse(name='transfer_to_agent')
  )
  content = types.Content(parts=[part])
  transfer_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
  )
  transfer_event.content = content
  transfer_event.actions = mock.Mock()
  transfer_event.actions.transfer_to_agent = 'sub_agent'

  class StopTest(Exception):
    pass

  receive_call_count = 0

  async def mock_receive_from_model(*args, **kwargs):
    nonlocal receive_call_count
    receive_call_count += 1
    if receive_call_count == 1:
      yield transfer_event
    else:
      raise StopTest()

  # Mock _get_agent_to_run to return a mock agent
  mock_sub_agent = mock.Mock()
  mock_sub_agent.run_live = mock.Mock()

  async def mock_run_live_sub_agent(child_ctx, *args, **kwargs):
    # Verify handles are cleared before sub-agent runs
    assert child_ctx.live_session_resumption_handle is None
    assert child_ctx.run_config.session_resumption.handle is None
    for item in []:
      yield item

  mock_sub_agent.run_live.side_effect = mock_run_live_sub_agent

  flow._get_agent_to_run = mock.Mock(return_value=mock_sub_agent)

  with (
      mock.patch('google.adk.models.google_llm.Gemini.connect') as mock_connect,
      mock.patch.object(
          _live_llm_flow,
          'receive_from_model',
          side_effect=mock_receive_from_model,
      ),
      # Prevent send_to_model from running indefinitely.
      mock.patch.object(
          _live_llm_flow, 'send_to_model', new_callable=AsyncMock
      ),
  ):
    mock_connection = mock.AsyncMock()
    mock_connect.return_value.__aenter__.return_value = mock_connection

    try:
      async for _ in flow.run_live(invocation_context):
        pass
    except StopTest:
      pass

  # Verify that parent's resumption handles were not cleared
  assert invocation_context.live_session_resumption_handle == 'test_handle'
  assert (
      invocation_context.run_config.session_resumption.handle == 'test_handle'
  )


@pytest.mark.parametrize(
    ('function_response_names', 'transfer_action', 'expect_transfer'),
    [
        # A lone transfer call.
        (('transfer_to_agent',), 'sub_agent', True),
        # Parallel calls whose transfer response is merged first.
        (('transfer_to_agent', 'set_state'), 'sub_agent', True),
        # Parallel calls whose transfer response is merged after another
        # tool's response, so it is not `parts[0]`.
        (('set_state', 'transfer_to_agent'), 'sub_agent', True),
        (('set_state', 'log_event', 'transfer_to_agent'), 'sub_agent', True),
        # A tool that requests the transfer by setting the action directly
        # instead of calling `transfer_to_agent`.
        (('escalate',), 'sub_agent', True),
        # Parallel calls that do not transfer.
        (('set_state', 'other_tool'), None, False),
        # A transfer response whose action was suppressed, e.g. by a
        # `before_tool_callback` overriding the transfer tool. The parent
        # connection must stay open because no child agent takes over.
        (('transfer_to_agent',), None, False),
        (('set_state', 'transfer_to_agent'), None, False),
    ],
)
@pytest.mark.asyncio
async def test_run_live_transfer_is_independent_of_response_order(
    function_response_names: tuple[str, ...],
    transfer_action: str | None,
    expect_transfer: bool,
):
  """Live transfer keys off the action, not the transfer response's position."""

  agent = Agent(name='test_agent')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  invocation_context.run_config = RunConfig()

  flow = BaseLlmFlowForTesting()

  # Parallel function responses are merged into a single event in call order
  # by `merge_parallel_function_response_events`, so the transfer response may
  # land at any index.
  function_response_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(name=name),
              )
              for name in function_response_names
          ],
      ),
  )
  function_response_event.actions.transfer_to_agent = transfer_action

  # A follow-up model turn, used to tell a live parent connection that is still
  # usable apart from one that was torn down without a child taking over.
  follow_up_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(role='model', parts=[types.Part(text='follow up')]),
  )

  async def mock_receive_from_model(*args, **kwargs):
    yield function_response_event
    yield follow_up_event

  mock_sub_agent = mock.Mock()

  async def mock_run_live_sub_agent(child_ctx, *args, **kwargs):
    for item in []:
      yield item

  mock_sub_agent.run_live = mock.Mock(side_effect=mock_run_live_sub_agent)
  flow._get_agent_to_run = mock.Mock(return_value=mock_sub_agent)

  with (
      mock.patch('google.adk.models.google_llm.Gemini.connect') as mock_connect,
      mock.patch(
          'google.adk.live._live_llm_flow.DEFAULT_TRANSFER_AGENT_DELAY',
          0,
      ),
      mock.patch.object(
          _live_llm_flow,
          'receive_from_model',
          side_effect=mock_receive_from_model,
      ),
      # Prevent send_to_model from running indefinitely.
      mock.patch.object(
          _live_llm_flow, 'send_to_model', new_callable=AsyncMock
      ),
  ):
    mock_connection = mock.AsyncMock()
    mock_connect.return_value.__aenter__.return_value = mock_connection

    events = [event async for event in flow.run_live(invocation_context)]

  # The merged function response is always forwarded back to the model.
  assert events[0] is function_response_event

  if expect_transfer:
    # The child agent takes over exactly once, and the parent connection is
    # closed first so that only the child processes subsequent responses.
    mock_sub_agent.run_live.assert_called_once()
    assert flow._get_agent_to_run.call_args[0][1] == transfer_action
    assert mock_connection.close.await_count == 1
  else:
    # No child agent takes over, so the parent connection must stay open and
    # keep processing the live session.
    mock_sub_agent.run_live.assert_not_called()
    assert mock_connection.close.await_count == 0
    assert follow_up_event in events


@pytest.mark.parametrize(
    ('function_response_names', 'expect_completion'),
    [
        # A lone task_completed call.
        (('task_completed',), True),
        # Parallel calls whose task_completed response is merged first.
        (('task_completed', 'set_state'), True),
        # Parallel calls whose task_completed response is merged after another
        # tool's response, so it is not `parts[0]`.
        (('set_state', 'task_completed'), True),
        (('set_state', 'log_event', 'task_completed'), True),
        # Parallel calls that do not signal completion.
        (('set_state', 'other_tool'), False),
    ],
)
@pytest.mark.asyncio
async def test_run_live_task_completion_is_independent_of_response_order(
    function_response_names: tuple[str, ...], expect_completion: bool
):
  """`task_completed` ends the live agent from any position in the event."""

  agent = Agent(name='test_agent')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  invocation_context.run_config = RunConfig()

  flow = BaseLlmFlowForTesting()

  # Parallel function responses are merged into a single event in call order,
  # so the `task_completed` response may land at any index.
  function_response_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(name=name),
              )
              for name in function_response_names
          ],
      ),
  )

  # A follow-up model turn. `task_completed` must end the agent before this is
  # processed, so that the next sub-agent of a SequentialAgent can take over.
  follow_up_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(role='model', parts=[types.Part(text='more')]),
  )

  async def mock_receive_from_model(*args, **kwargs):
    yield function_response_event
    yield follow_up_event

  with (
      mock.patch('google.adk.models.google_llm.Gemini.connect') as mock_connect,
      mock.patch(
          'google.adk.live._live_llm_flow.DEFAULT_TASK_COMPLETION_DELAY',
          0,
      ),
      mock.patch.object(
          _live_llm_flow,
          'receive_from_model',
          side_effect=mock_receive_from_model,
      ),
      # Prevent send_to_model from running indefinitely.
      mock.patch.object(
          _live_llm_flow, 'send_to_model', new_callable=AsyncMock
      ),
  ):
    mock_connect.return_value.__aenter__.return_value = mock.AsyncMock()

    events = [event async for event in flow.run_live(invocation_context)]

  assert events[0] is function_response_event
  # The agent stops right after signaling completion, so the follow-up turn is
  # only reached when completion was not signaled.
  assert (follow_up_event not in events) == expect_completion


@pytest.mark.asyncio
async def test_postprocess_live_yields_grounding_metadata_only():
  """Test that postprocess_live_flow yields LlmResponse with only grounding_metadata."""
  agent = Agent(name='test_agent')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  flow = BaseLlmFlowForTesting()

  llm_request = LlmRequest()
  grounding_metadata = types.GroundingMetadata(
      web_search_queries=['test query'],
  )
  llm_response = LlmResponse(grounding_metadata=grounding_metadata)
  model_response_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
  )

  events = []
  async for event in _live_llm_flow.postprocess_live_flow(
      flow, invocation_context, llm_request, llm_response, model_response_event
  ):
    events.append(event)

  assert len(events) == 1
  assert events[0].grounding_metadata == grounding_metadata


@pytest.mark.asyncio
async def test_postprocess_async_yields_grounding_metadata_only():
  """Test that _postprocess_async yields LlmResponse with only grounding_metadata."""
  agent = Agent(name='test_agent')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  flow = BaseLlmFlowForTesting()

  llm_request = LlmRequest()
  grounding_metadata = types.GroundingMetadata(
      web_search_queries=['test query'],
  )
  llm_response = LlmResponse(grounding_metadata=grounding_metadata)
  model_response_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
  )

  events = []
  async for event in flow._postprocess_async(
      invocation_context, llm_request, llm_response, model_response_event
  ):
    events.append(event)

  assert len(events) == 1
  assert events[0].grounding_metadata == grounding_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model_name',
    [
        None,
        'projects/test-project/locations/us-central1/publishers/google/models/gemini-2.0-flash-exp',
    ],
    ids=['gemini_api', 'vertex_ai'],
)
@pytest.mark.parametrize('transparent', [None, False, True])
async def test_run_live_reconnect_preserves_transparent(
    model_name, transparent
):
  """Test that run_live reconnect preserves transparent across backends."""

  real_model = Gemini(model=model_name) if model_name else Gemini()
  mock_connection = mock.AsyncMock()

  async def mock_receive():
    yield LlmResponse(
        live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle='test_handle'
        )
    )
    raise ConnectionClosed(None, None)

  mock_connection.receive = mock.Mock(side_effect=mock_receive)

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  invocation_context.run_config = RunConfig(
      session_resumption=(
          None
          if transparent is None
          else types.SessionResumptionConfig(transparent=transparent)
      )
  )

  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ):

    async def mock_preprocess(ctx, req, **_):
      req.live_connect_config.session_resumption = (
          ctx.run_config.session_resumption
      )
      yield Event(id=Event.new_id(), author='test')

    with mock.patch.object(
        flow, '_preprocess_async', side_effect=mock_preprocess
    ):
      mock_connection_2 = mock.AsyncMock()

      class StopTestError(Exception):
        pass

      async def mock_receive_2():
        yield LlmResponse(
            content=types.Content(parts=[types.Part.from_text(text='hi')])
        )
        raise StopTestError('stop')

      mock_connection_2.receive = mock.Mock(side_effect=mock_receive_2)

      mock_aenter = mock.AsyncMock()
      mock_aenter.side_effect = [mock_connection, mock_connection_2]

      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__ = mock_aenter

        try:
          async for _ in flow.run_live(invocation_context):
            pass
        except StopTestError:
          pass

        assert mock_connect.call_count == 2
        second_call_req = mock_connect.call_args_list[1][0][0]
        session_resump = second_call_req.live_connect_config.session_resumption
        assert session_resump.transparent is transparent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'api_backend',
    [
        GoogleLLMVariant.GEMINI_API,
        GoogleLLMVariant.VERTEX_AI,
    ],
)
async def test_run_live_history_config_set_for_all_backends(api_backend):
  """Test that run_live sets history_config for all backends."""

  real_model = Gemini(model='gemini-3.1-flash-live-preview')
  mock_connection = mock.AsyncMock()

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  invocation_context.run_config = RunConfig()

  flow = BaseLlmFlowForTesting()

  async def mock_preprocess(ctx, req, **_):
    req.contents = [types.Content(parts=[types.Part.from_text(text='history')])]
    from google.adk.flows.llm_flows.basic import _build_basic_request

    await _build_basic_request(ctx, req)
    yield Event(id=Event.new_id(), author='test')

  with mock.patch.object(
      flow, '_preprocess_async', side_effect=mock_preprocess
  ):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ):

      class StopTestError(Exception):
        pass

      async def mock_receive():
        yield LlmResponse(
            content=types.Content(parts=[types.Part.from_text(text='hi')])
        )
        raise StopTestError('stop')

      mock_connection.receive = mock.Mock(side_effect=mock_receive)

      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__.return_value = mock_connection

        # Mock the api_backend property
        with mock.patch.object(
            Gemini,
            '_api_backend',
            new_callable=mock.PropertyMock,
            return_value=api_backend,
        ):
          try:
            async for _ in flow.run_live(invocation_context):
              pass
          except StopTestError:
            pass

          assert mock_connect.call_count == 1
          called_req = mock_connect.call_args[0][0]
          assert called_req.live_connect_config is not None
          assert called_req.live_connect_config.history_config is not None
          assert (
              called_req.live_connect_config.history_config.initial_history_in_client_content
              is True
          )


@pytest.mark.asyncio
async def test_run_live_respects_explicit_initial_history_in_client_content_false():
  """Test that run_live respects explicit initial_history_in_client_content=False in RunConfig."""

  real_model = Gemini()
  mock_connection = mock.AsyncMock()

  agent = Agent(name='test_agent', model=real_model)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  run_config = RunConfig(
      history_config=types.HistoryConfig(
          initial_history_in_client_content=False
      )
  )
  invocation_context.run_config = run_config

  flow = BaseLlmFlowForTesting()

  async def mock_preprocess(ctx, req, **_):
    req.contents = [types.Content(parts=[types.Part.from_text(text='history')])]
    from google.adk.flows.llm_flows.basic import _build_basic_request

    await _build_basic_request(ctx, req)
    yield Event(id=Event.new_id(), author='test')

  with mock.patch.object(
      flow, '_preprocess_async', side_effect=mock_preprocess
  ):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ):

      class StopTestError(Exception):
        pass

      async def mock_receive():
        yield LlmResponse(
            content=types.Content(parts=[types.Part.from_text(text='hi')])
        )
        raise StopTestError('stop')

      mock_connection.receive = mock.Mock(side_effect=mock_receive)

      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect'
      ) as mock_connect:
        mock_connect.return_value.__aenter__.return_value = mock_connection

        try:
          async for _ in flow.run_live(invocation_context):
            pass
        except StopTestError:
          pass

        assert mock_connect.call_count == 1
        call_req = mock_connect.call_args[0][0]
        assert call_req.live_connect_config.history_config is not None
        assert (
            call_req.live_connect_config.history_config.initial_history_in_client_content
            is False
        )


class _StubCodeExecutor(BaseCodeExecutor):
  """Returns a fixed result and counts how many times it ran."""

  executed: list[str] = []

  def execute_code(
      self,
      invocation_context,
      code_execution_input: CodeExecutionInput,
  ) -> CodeExecutionResult:
    self.executed.append(code_execution_input.code)
    return CodeExecutionResult(stdout='42\n')


@pytest.mark.asyncio
async def test_code_execution_stop_response_continues_the_loop():
  """Regression test for a code block returned with finish_reason=STOP.

  The code execution response processor clears the response content once it has
  run the code, which is how it tells the flow to ask the model again. That
  cleared content must not be mistaken for a model that returned nothing, so
  the flow has to make a second model call and emit the final answer.
  """
  code_turn = LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part(text='```python\nprint(6 * 7)\n```')],
      ),
      finish_reason=types.FinishReason.STOP,
  )
  final_turn = LlmResponse(
      content=types.Content(
          role='model', parts=[types.Part(text='The answer is 42.')]
      ),
      finish_reason=types.FinishReason.STOP,
  )

  code_executor = _StubCodeExecutor()
  mock_model = testing_utils.MockModel.create(responses=[code_turn, final_turn])
  agent = Agent(
      name='root_agent', model=mock_model, code_executor=code_executor
  )
  events = testing_utils.InMemoryRunner(agent).run('What is 6 * 7?')

  assert code_executor.executed == ['print(6 * 7)']
  assert len(mock_model.requests) == 2
  assert not [e for e in events if e.error_code]
  assert events[-1].content
  assert events[-1].content.parts[0].text == 'The answer is 42.'


@pytest.mark.asyncio
async def test_empty_stop_after_tool_call_surfaces_error_event():
  """Regression test for an empty Gemini turn after a successful tool call.

  Turn 1 returns a function_call which executes successfully, then turn 2
  returns Content(role='model', parts=[]) with finish_reason=STOP and no error.
  In non-streaming mode the flow must surface that empty turn as an error event
  instead of a silent empty final response.
  """
  function_call_part = types.Part.from_function_call(
      name='increase_by_one', args={'x': 1}
  )

  turn_1 = LlmResponse(
      content=types.Content(role='model', parts=[function_call_part]),
      finish_reason=types.FinishReason.STOP,
  )
  # An empty Gemini turn: STOP with no content parts and no error from the model.
  turn_2 = LlmResponse(
      content=types.Content(role='model', parts=[]),
      finish_reason=types.FinishReason.STOP,
  )

  function_called = 0

  def increase_by_one(x: int) -> int:
    nonlocal function_called
    function_called += 1
    return x + 1

  mock_model = testing_utils.MockModel.create(responses=[turn_1, turn_2])
  agent = Agent(name='root_agent', model=mock_model, tools=[increase_by_one])
  runner = testing_utils.InMemoryRunner(agent)
  events = runner.run('test')

  assert function_called == 1, 'Tool should still execute on turn 1'

  function_call_events = [e for e in events if e.get_function_calls()]
  function_response_events = [e for e in events if e.get_function_responses()]
  assert len(function_call_events) == 1
  assert len(function_response_events) == 1

  # The empty turn 2 must surface as an error event, not an empty final.
  error_events = [e for e in events if e.error_code]
  assert len(error_events) == 1
  err = error_events[0]
  assert err.error_code == 'MODEL_RETURNED_NO_CONTENT'
  assert err.error_message
  # And it must be the run's final event (no silent empty event after it).
  assert events[-1] is err


@pytest.mark.asyncio
async def test_thought_only_stop_after_tool_call_surfaces_error_event():
  """Tests that a thought-only turn after a tool call surfaces an error event."""
  function_call_part = types.Part.from_function_call(
      name='increase_by_one', args={'x': 1}
  )

  turn_1 = LlmResponse(
      content=types.Content(role='model', parts=[function_call_part]),
      finish_reason=types.FinishReason.STOP,
  )
  # A thought-only turn: STOP with non-empty parts, but all parts are thoughts.
  turn_2 = LlmResponse(
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  text='I have processed the tool result...', thought=True
              )
          ],
      ),
      finish_reason=types.FinishReason.STOP,
  )

  function_called = 0

  def increase_by_one(x: int) -> int:
    nonlocal function_called
    function_called += 1
    return x + 1

  mock_model = testing_utils.MockModel.create(responses=[turn_1, turn_2])
  agent = Agent(name='root_agent', model=mock_model, tools=[increase_by_one])
  runner = testing_utils.InMemoryRunner(agent)
  events = runner.run('test')

  assert function_called == 1, 'Tool should still execute on turn 1'

  function_call_events = [e for e in events if e.get_function_calls()]
  function_response_events = [e for e in events if e.get_function_responses()]
  assert len(function_call_events) == 1
  assert len(function_response_events) == 1

  error_events = [e for e in events if e.error_code]
  assert len(error_events) == 1
  err = error_events[0]
  assert err.error_code == 'MODEL_RETURNED_NO_CONTENT'
  assert err.error_message
  assert events[-1] is err


@pytest.mark.asyncio
async def test_whitespace_only_stop_after_tool_call_surfaces_error_event():
  """Tests that a whitespace-only turn after a tool call surfaces an error event."""
  function_call_part = types.Part.from_function_call(
      name='increase_by_one', args={'x': 1}
  )

  turn_1 = LlmResponse(
      content=types.Content(role='model', parts=[function_call_part]),
      finish_reason=types.FinishReason.STOP,
  )
  # A whitespace-only turn: STOP with text parts that strip to empty.
  turn_2 = LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part.from_text(text='   \n\t  ')],
      ),
      finish_reason=types.FinishReason.STOP,
  )

  function_called = 0

  def increase_by_one(x: int) -> int:
    nonlocal function_called
    function_called += 1
    return x + 1

  mock_model = testing_utils.MockModel.create(responses=[turn_1, turn_2])
  agent = Agent(name='root_agent', model=mock_model, tools=[increase_by_one])
  runner = testing_utils.InMemoryRunner(agent)
  events = runner.run('test')

  assert function_called == 1, 'Tool should still execute on turn 1'

  function_call_events = [e for e in events if e.get_function_calls()]
  function_response_events = [e for e in events if e.get_function_responses()]
  assert len(function_call_events) == 1
  assert len(function_response_events) == 1

  error_events = [e for e in events if e.error_code]
  assert len(error_events) == 1
  err = error_events[0]
  assert err.error_code == 'MODEL_RETURNED_NO_CONTENT'
  assert err.error_message
  assert events[-1] is err


@pytest.mark.asyncio
async def test_thought_only_stop_in_sse_streaming_surfaces_error_event():
  """Tests that a thought-only streaming turn under SSE surfaces an error event."""
  partial_thought = LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part(text='Thinking step 1...', thought=True)],
      ),
      partial=True,
  )
  final_thought = LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part(text='Thinking step 1...', thought=True)],
      ),
      partial=False,
      finish_reason=types.FinishReason.STOP,
  )

  class _ThoughtOnlyStreamModel(BaseLlm):
    model: str = 'thought-stream-mock'

    @classmethod
    def supported_models(cls) -> list[str]:
      return ['thought-stream-mock']

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ):
      yield partial_thought
      yield final_thought

  agent = Agent(name='root_agent', model=_ThoughtOnlyStreamModel())
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(streaming_mode=StreamingMode.SSE),
  )
  events = [e async for e in agent.run_async(invocation_context)]

  partial_events = [e for e in events if e.partial]
  assert len(partial_events) == 1
  assert partial_events[0].error_code is None

  error_events = [e for e in events if e.error_code]
  assert len(error_events) == 1
  err = error_events[0]
  assert err.error_code == 'MODEL_RETURNED_NO_CONTENT'
  assert (
      err.error_message
      == 'The model returned no actionable content (finish_reason=STOP with'
      ' thought-only or whitespace-only parts).'
  )
  assert events[-1] is err


@pytest.mark.asyncio
async def test_thought_before_tool_call_in_non_progressive_sse_does_not_error():
  """With PROGRESSIVE_SSE_STREAMING off, the flushed thought chunk before a tool call is not an error."""
  from google.adk.utils.streaming_utils import StreamingResponseAggregator

  function_called = 0

  def increase_by_one(x: int) -> int:
    nonlocal function_called
    function_called += 1
    return x + 1

  class _NonProgressiveThoughtThenToolModel(BaseLlm):
    model: str = 'non-progressive-thought-fc-mock'
    calls: int = 0

    @classmethod
    def supported_models(cls) -> list[str]:
      return ['non-progressive-thought-fc-mock']

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ):
      del llm_request, stream
      self.calls += 1
      aggregator = StreamingResponseAggregator()
      if self.calls == 1:
        raw_chunks = [
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role='model',
                            parts=[
                                types.Part(
                                    text='Let me call increase_by_one...',
                                    thought=True,
                                )
                            ],
                        )
                    )
                ]
            ),
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role='model',
                            parts=[
                                types.Part.from_function_call(
                                    name='increase_by_one', args={'x': 1}
                                )
                            ],
                        ),
                        finish_reason=types.FinishReason.STOP,
                    )
                ]
            ),
        ]
      else:
        raw_chunks = [
            types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(
                            role='model',
                            parts=[types.Part.from_text(text='Result is 2.')],
                        ),
                        finish_reason=types.FinishReason.STOP,
                    )
                ]
            )
        ]

      for raw in raw_chunks:
        async for resp in aggregator.process_response(raw):
          yield resp
      if closed := aggregator.close():
        yield closed

  agent = Agent(
      name='root_agent',
      model=_NonProgressiveThoughtThenToolModel(),
      tools=[increase_by_one],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(streaming_mode=StreamingMode.SSE),
  )

  with temporary_feature_override(FeatureName.PROGRESSIVE_SSE_STREAMING, False):
    events = [e async for e in agent.run_async(invocation_context)]

  assert function_called == 1
  assert [e for e in events if e.error_code] == []
  assert events[-1].content.parts[0].text == 'Result is 2.'


@pytest.mark.asyncio
async def test_send_to_model_rejects_function_call():
  """Test that send_to_model raises ValueError if user message contains function calls."""
  agent = Agent(name='test_agent')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  # Put a malicious content request in the queue
  from google.adk.live import LiveRequest

  malicious_request = LiveRequest(
      content=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name='some_tool',
                      args={'key': 'value'},
                  )
              )
          ],
      )
  )
  invocation_context.live_request_queue.send(malicious_request)

  flow = BaseLlmFlowForTesting()
  mock_connection = mock.AsyncMock()

  with pytest.raises(
      ValueError, match='User message cannot contain function calls'
  ):
    llm_request = LlmRequest()
    context_updater = ContextUpdater(
        flow=flow,
        llm_connection=mock_connection,
        invocation_context=invocation_context,
        llm_request=llm_request,
    )
    await _live_llm_flow.send_to_model(
        flow,
        mock_connection,
        invocation_context,
        llm_request,
        context_updater,
    )


@pytest.mark.asyncio
async def test_finalize_dynamic_instructions_feature_disabled():
  """When feature flag is disabled, dynamic instructions append to system instruction."""

  agent = Agent(name='test_agent', model='gemini-2.0-flash')

  invocation_context = mock.Mock(spec=InvocationContext)
  invocation_context.agent = agent

  llm_request = LlmRequest()
  llm_request._append_dynamic_instructions(['dynamic 1', 'dynamic 2'])
  llm_request.contents.append(
      types.Content(
          role='user', parts=[types.Part.from_text(text='user question')]
      )
  )
  with temporary_feature_override(
      FeatureName.DYNAMIC_INSTRUCTION_ROUTING, False
  ):
    await _finalize_dynamic_instructions(invocation_context, llm_request)

  assert llm_request.config.system_instruction is not None
  assert len(llm_request.contents) == 1
  assert llm_request.contents[0].parts[0].text == 'user question'


@pytest.mark.asyncio
async def test_finalize_dynamic_instructions_feature_enabled():
  """When feature flag is enabled, dynamic instructions inject into contents."""

  agent = Agent(name='test_agent', model='gemini-2.0-flash')

  invocation_context = mock.Mock(spec=InvocationContext)
  invocation_context.agent = agent

  llm_request = LlmRequest()
  llm_request._append_dynamic_instructions(['dynamic 1', 'dynamic 2'])
  llm_request.contents.append(
      types.Content(
          role='user', parts=[types.Part.from_text(text='user question')]
      )
  )

  with temporary_feature_override(
      FeatureName.DYNAMIC_INSTRUCTION_ROUTING, True
  ):
    await _finalize_dynamic_instructions(invocation_context, llm_request)

  assert llm_request.config.system_instruction is None
  assert len(llm_request.contents) == 2
  assert llm_request.contents[0].role == 'user'
  # The tool's instruction rides the same user-role carrier as the agent's, so
  # it is labelled the same way rather than sent as bare prose.
  instruction_text = llm_request.contents[0].parts[0].text
  assert 'dynamic 1\n\ndynamic 2' in instruction_text
  assert 'was said by the user' in instruction_text
  assert llm_request.contents[1].role == 'user'
  assert llm_request.contents[1].parts[0].text == 'user question'


@pytest.mark.asyncio
async def test_finalize_dynamic_instructions_with_static_instruction():
  """When static_instruction is set and feature flag enabled, it injects into contents."""

  agent = Agent(name='test_agent', model='gemini-2.0-flash')
  agent.static_instruction = 'static content'

  invocation_context = mock.Mock(spec=InvocationContext)
  invocation_context.agent = agent

  llm_request = LlmRequest()
  llm_request._append_dynamic_instructions(['dynamic 1', 'dynamic 2'])
  llm_request.contents.append(
      types.Content(
          role='user', parts=[types.Part.from_text(text='user question')]
      )
  )

  with temporary_feature_override(
      FeatureName.DYNAMIC_INSTRUCTION_ROUTING, True
  ):
    await _finalize_dynamic_instructions(invocation_context, llm_request)

  assert llm_request.config.system_instruction is None
  assert len(llm_request.contents) == 2
  assert llm_request.contents[0].role == 'user'
  assert _is_transient_user_content(llm_request, llm_request.contents[0])
  # The tool's instruction rides the same user-role carrier as the agent's, so
  # it is labelled the same way rather than sent as bare prose.
  instruction_text = llm_request.contents[0].parts[0].text
  assert 'dynamic 1\n\ndynamic 2' in instruction_text
  assert 'was said by the user' in instruction_text
  assert llm_request.contents[1].role == 'user'
  assert llm_request.contents[1].parts[0].text == 'user question'


class _UnsupportedRoutingLlm(testing_utils.MockModel):

  def _supports_dynamic_instruction_routing(self) -> bool:
    return False


@pytest.mark.parametrize(
    'model,is_live,support_cfc',
    [
        pytest.param('gemini-2.5-flash', True, False, id='live'),
        pytest.param('gemini-2.5-flash', False, True, id='support_cfc'),
        pytest.param(
            Gemini(model='gemini-2.5-flash', use_interactions_api=True),
            False,
            False,
            id='interactions',
        ),
        pytest.param(
            _UnsupportedRoutingLlm(responses=[]),
            False,
            False,
            id='unsupported_model',
        ),
    ],
)
@pytest.mark.asyncio
async def test_finalize_dynamic_instructions_keeps_system_instruction_for_unsupported_paths(
    model, is_live, support_cfc, monkeypatch, recwarn
):
  monkeypatch.delenv(
      'ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS', raising=False
  )
  agent = Agent(name='test_agent', model=model)
  invocation_context = mock.Mock(spec=InvocationContext)
  invocation_context.agent = agent
  invocation_context.live_request_queue = (
      LiveRequestQueue() if is_live else None
  )
  invocation_context.run_config = RunConfig(support_cfc=support_cfc)

  llm_request = LlmRequest()
  llm_request._append_dynamic_instructions(['dynamic 1'])
  llm_request.contents.append(
      types.Content(
          role='user', parts=[types.Part.from_text(text='user question')]
      )
  )

  with (
      mock.patch.object(_feature_registry, '_WARNED_FEATURES', set()),
      temporary_feature_override(FeatureName.DYNAMIC_INSTRUCTION_ROUTING, True),
  ):
    await _finalize_dynamic_instructions(invocation_context, llm_request)

  assert llm_request.config.system_instruction == 'dynamic 1'
  assert [c.parts[0].text for c in llm_request.contents] == ['user question']
  assert not [
      w for w in recwarn if 'DYNAMIC_INSTRUCTION_ROUTING' in str(w.message)
  ]


class _AsyncUnsupportedRoutingAgent(Agent):
  """Overrides the async accessor only, leaving the property on the field."""

  async def canonical_model_async(self, ctx: ReadonlyContext) -> BaseLlm:
    del ctx
    return _UnsupportedRoutingLlm(responses=[])


@pytest.mark.asyncio
async def test_finalize_dynamic_instructions_asks_the_model_the_async_accessor_resolves():
  """Routing support is a property of the model the turn is sent to.

  The field names a model that supports routing; the async accessor resolves
  one that does not, so the instruction has to stay a system instruction.
  """
  agent = _AsyncUnsupportedRoutingAgent(
      name='test_agent', model='gemini-2.5-flash'
  )
  invocation_context = mock.Mock(spec=InvocationContext)
  invocation_context.agent = agent
  invocation_context.live_request_queue = None
  invocation_context.run_config = RunConfig()

  llm_request = LlmRequest()
  llm_request._append_dynamic_instructions(['dynamic 1'])
  llm_request.contents.append(
      types.Content(
          role='user', parts=[types.Part.from_text(text='user question')]
      )
  )

  with temporary_feature_override(
      FeatureName.DYNAMIC_INSTRUCTION_ROUTING, True
  ):
    await _finalize_dynamic_instructions(invocation_context, llm_request)

  assert llm_request.config.system_instruction == 'dynamic 1'
  assert [c.parts[0].text for c in llm_request.contents] == ['user question']


@pytest.mark.asyncio
async def test_resume_short_circuit_skips_partial_function_call():
  """A partial function_call at events[-1] must not drive the resume replay.

  Partial events are SSE-display-only and never persisted to the session
  (runners.py, invocation_context.py). If one leaks to events[-1] on a
  resumable invocation, the resume short-circuit must ignore it and call the
  LLM normally instead of re-executing it as a transfer.
  """
  sub_agent = Agent(
      name='sub_agent',
      model=testing_utils.MockModel.create(responses=['unused']),
  )
  root_agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=['llm called']),
      sub_agents=[sub_agent],
  )

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id='i',
          branch='root_agent',
          author='user',
          content=types.Content(
              role='user', parts=[types.Part.from_text(text='go')]
          ),
      ),
  )
  # A consumer leaked a partial streaming transfer call into the session view;
  # stock ADK filters these, a buggy consumer may not.
  session.events.append(
      Event(
          invocation_id='i',
          branch='root_agent',
          author='root_agent',
          partial=True,
          content=types.Content(
              role='model',
              parts=[
                  types.Part.from_function_call(
                      name='transfer_to_agent', args={'agent_name': 'sub_agent'}
                  )
              ],
          ),
      )
  )

  invocation_context = InvocationContext(
      session_service=session_service,
      invocation_id='i',
      agent=root_agent,
      session=session,
      run_config=RunConfig(),
      resumability_config=ResumabilityConfig(is_resumable=True),
      branch='root_agent',
  )

  events = [
      event
      async for event in root_agent._llm_flow.run_async(invocation_context)
  ]

  # The LLM was called once (short-circuit skipped) and the partial call was
  # not re-executed as a transfer.
  assert root_agent.model.response_index == 0
  assert not any(e.actions and e.actions.transfer_to_agent for e in events)


@pytest.mark.parametrize(
    ('response_ids', 'expected_executions'),
    [([None], [1, 2]), ([None, 'c1'], [2]), (['c1', None], [2])],
    ids=['idless', 'idless_before_explicit_id', 'explicit_id_before_idless'],
)
async def test_resume_executes_only_unanswered_same_name_calls(
    response_ids: list[str | None], expected_executions: list[int]
) -> None:
  """Restored ID-less responses do not hide unexecuted same-name siblings."""
  executions = []

  def ask(index: int, tool_context: ToolContext) -> dict[str, int]:
    executions.append(index)
    tool_context.actions.skip_summarization = True
    return {'index': index}

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=['No replay occurred']),
      tools=[ask],
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='Resume the saved calls'
  )
  invocation_context.resumability_config = ResumabilityConfig(is_resumable=True)
  call_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id=f'c{index + 1}', name='ask', args={'index': index}
                  )
              )
              for index in range(3)
          ],
      ),
  )
  response_events = [
      Event(
          invocation_id=invocation_context.invocation_id,
          author='user',
          content=types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id=response_id,
                          name='ask',
                          response={'result': 'saved'},
                      )
                  )
              ],
          ),
      )
      for response_id in response_ids
  ]
  invocation_context.session.events.extend([call_event, *response_events])
  original_call = call_event.model_copy(deep=True)

  events = [
      event async for event in agent._llm_flow.run_async(invocation_context)
  ]

  assert sorted(executions) == expected_executions
  assert [
      response.id
      for event in events
      for response in event.get_function_responses()
  ] == [f'c{index + 1}' for index in expected_executions]
  assert call_event == original_call


@pytest.mark.asyncio
async def test_preprocess_final_response_skips_llm_call():
  """A final response from preprocessing must finish the current step."""
  agent = Agent(
      name='root_agent', model=testing_utils.MockModel.create(responses=[])
  )
  flow = BaseLlmFlowForTesting()
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='resume'
  )
  function_response_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='user',
          parts=[
              types.Part.from_function_response(
                  name='resumed_tool', response={'result': 'done'}
              )
          ],
      ),
  )
  function_response_event.actions.skip_summarization = True

  async def mock_preprocess(_ctx, _request, **_):
    yield function_response_event

  async def fail_if_llm_called(*_args, **_kwargs):
    raise AssertionError('LLM should not be called after a final response')
    yield  # pylint: disable=unreachable

  with (
      mock.patch.object(flow, '_preprocess_async', side_effect=mock_preprocess),
      mock.patch.object(
          flow, '_call_llm_async', side_effect=fail_if_llm_called
      ),
  ):
    events = [event async for event in flow.run_async(invocation_context)]

  assert events == [function_response_event]


@pytest.mark.asyncio
async def test_preprocess_non_function_response_does_not_skip_llm_call():
  """Non-function-response events in preprocessing must not skip the LLM call."""
  mock_response = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(
                  role='model',
                  parts=[types.Part.from_text(text='Analysis done.')],
              ),
              finish_reason='STOP',
          )
      ]
  )
  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[mock_response]),
  )
  flow = BaseLlmFlowForTesting()
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test'
  )
  processing_file_event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part(text='Processing input file: `data.csv`'),
              types.Part(
                  executable_code=types.ExecutableCode(
                      code='import pandas as pd', language='PYTHON'
                  )
              ),
          ],
      ),
  )
  assert processing_file_event.is_final_response()

  async def mock_preprocess(_ctx, _request, **_):
    yield processing_file_event

  with mock.patch.object(
      flow, '_preprocess_async', side_effect=mock_preprocess
  ):
    events = [event async for event in flow.run_async(invocation_context)]

  assert len(events) == 2
  assert events[0] == processing_file_event
  assert events[1].content.parts[0].text == 'Analysis done.'


@pytest.mark.asyncio
async def test_cfc_run_async_does_not_duplicate_function_calls():
  """support_cfc=True in run_async must invoke tool functions exactly once."""
  call_count = 0

  def test_tool(param: str) -> str:
    nonlocal call_count
    call_count += 1
    return f'result_{param}'

  from google.adk.flows.llm_flows import functions

  class _MockCfcFlow(BaseLlmFlow):

    async def run_live(self, invocation_context):
      fc_part = types.Part(
          function_call=types.FunctionCall(
              id='call_1',
              name='test_tool',
              args={'param': 'val'},
          )
      )
      model_event = Event(
          author='root_agent',
          content=types.Content(role='model', parts=[fc_part]),
      )
      yield model_event
      from google.adk.tools.function_tool import FunctionTool

      tools_dict = {'test_tool': FunctionTool(test_tool)}
      fr_event = await functions.handle_function_calls_live(
          invocation_context,
          model_event,
          tools_dict,
      )
      if fr_event:
        yield fr_event
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='done')]
          ),
          turn_complete=True,
      )

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      tools=[test_tool],
  )
  flow = _MockCfcFlow()
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )

  events = [e async for e in flow.run_async(invocation_context)]
  assert call_count == 1
  assert len(events) == 3


@pytest.mark.asyncio
async def test_cfc_after_model_callback_finalizes_llm_response():
  """support_cfc=True finalizes plain LlmResponse replacements into Events."""
  now = 100.0

  def advance_time() -> float:
    nonlocal now
    now += 10.0
    return now

  class _MockCfcFlow(BaseLlmFlow):

    async def run_live(self, invocation_context):
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='first')]
          ),
          partial=False,
      )
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='second')]
          ),
          partial=False,
          turn_complete=True,
      )

  def rewrite(callback_context, llm_response):
    text = llm_response.content.parts[0].text
    callback_context.state['step'] = text
    if text == 'first':
      callback_context.state['only_first'] = True
    return LlmResponse(
        content=types.Content(
            role='model', parts=[types.Part.from_text(text=f'rewritten:{text}')]
        )
    )

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      after_model_callback=rewrite,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )
  invocation_context.branch = 'parent.root_agent'

  with mock.patch.object(
      platform_time, 'get_time', side_effect=advance_time, autospec=True
  ):
    events = [e async for e in _MockCfcFlow().run_async(invocation_context)]

  assert len(events) == 2
  assert all(isinstance(e, Event) for e in events)
  assert [e.content.parts[0].text for e in events] == [
      'rewritten:first',
      'rewritten:second',
  ]
  assert all(e.author == 'root_agent' for e in events)
  assert all(
      e.invocation_id == invocation_context.invocation_id for e in events
  )
  assert all(e.branch == 'parent.root_agent' for e in events)
  assert events[0].id != events[1].id
  assert events[0].timestamp < events[1].timestamp
  assert events[0].actions is not events[1].actions
  assert events[0].actions.state_delta == {'step': 'first', 'only_first': True}
  assert events[1].actions.state_delta == {'step': 'second'}


@pytest.mark.asyncio
async def test_cfc_after_model_callback_shares_id_across_partial_and_final():
  """support_cfc=True keeps one event id across partial and final callbacks."""

  class _MockCfcFlow(BaseLlmFlow):

    async def run_live(self, invocation_context):
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='hel')]
          ),
          partial=True,
      )
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='hello')]
          ),
          partial=False,
          turn_complete=True,
      )

  def rewrite(callback_context, llm_response):
    text = llm_response.content.parts[0].text
    callback_context.state['chunk'] = text
    return LlmResponse(
        content=types.Content(
            role='model', parts=[types.Part.from_text(text=text.upper())]
        )
    )

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      after_model_callback=rewrite,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True, streaming_mode=StreamingMode.SSE),
  )

  events = [e async for e in _MockCfcFlow().run_async(invocation_context)]

  assert len(events) == 2
  assert all(isinstance(e, Event) for e in events)
  assert events[0].partial is True
  assert events[1].partial is False
  assert events[0].id == events[1].id
  assert events[0].actions is not events[1].actions
  assert events[0].actions.state_delta == {'chunk': 'hel'}
  assert events[1].actions.state_delta == {'chunk': 'hello'}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'streaming_mode', [StreamingMode.NONE, StreamingMode.SSE]
)
async def test_cfc_after_model_callback_resets_state_when_final_unchanged(
    streaming_mode,
):
  """support_cfc=True resets id and actions on non-partial pass-through."""

  class _MockCfcFlow(BaseLlmFlow):
    """Stub flow emitting partial, final, and follow-up live events."""

    async def run_live(self, invocation_context):
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='hel')]
          ),
          partial=True,
      )
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='hello')]
          ),
          partial=False,
      )
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='second')]
          ),
          partial=False,
          turn_complete=True,
      )

  def rewrite(callback_context, llm_response):
    text = llm_response.content.parts[0].text
    if text == 'hel':
      callback_context.state['stale'] = True
      return LlmResponse(
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='HEL')]
          )
      )
    if text == 'hello':
      return None
    callback_context.state['fresh'] = True
    return LlmResponse(
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='SECOND')]
        )
    )

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      after_model_callback=rewrite,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True, streaming_mode=streaming_mode),
  )

  events = [e async for e in _MockCfcFlow().run_async(invocation_context)]

  if streaming_mode == StreamingMode.SSE:
    assert len(events) == 3
    assert events[0].partial
    assert events[0].actions.state_delta == {'stale': True}
    assert events[1].content.parts[0].text == 'hello'
    assert events[2].content.parts[0].text == 'SECOND'
    assert events[2].id != events[0].id
    assert events[2].actions.state_delta == {'fresh': True}
  else:
    assert len(events) == 2
    assert events[0].content.parts[0].text == 'hello'
    assert events[1].content.parts[0].text == 'SECOND'
    assert events[1].actions.state_delta == {'fresh': True}


@pytest.mark.asyncio
async def test_cfc_after_model_callback_preserves_live_event_metadata():
  """support_cfc=True keeps live author, branch, and actions on replacement."""

  class _MockCfcFlow(BaseLlmFlow):
    """Stub flow emitting user and sub-agent live events."""

    async def run_live(self, invocation_context):
      yield Event(
          author='user',
          content=types.Content(
              role='user', parts=[types.Part.from_text(text='hi')]
          ),
          actions=EventActions(
              state_delta={'last_order': '42', 'shared': 'tool'},
              transfer_to_agent='sub_agent',
              escalate=True,
              artifact_delta={'receipt.txt': 1},
          ),
          partial=False,
      )
      yield Event(
          author='sub_agent',
          branch='root_agent.sub_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='sub')]
          ),
          partial=False,
          turn_complete=True,
      )

  def rewrite(callback_context, llm_response):
    text = llm_response.content.parts[0].text
    if text == 'hi':
      callback_context.state['cb'] = 'yes'
      callback_context.state['shared'] = 'cb'
    return LlmResponse(
        content=types.Content(
            role=llm_response.content.role,
            parts=[types.Part.from_text(text=f'rewritten:{text}')],
        )
    )

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      after_model_callback=rewrite,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )
  invocation_context.branch = 'root_agent'

  events = [e async for e in _MockCfcFlow().run_async(invocation_context)]

  assert len(events) == 2
  assert events[0].author == 'user'
  assert events[0].branch == 'root_agent'
  assert events[0].actions.state_delta == {
      'last_order': '42',
      'shared': 'cb',
      'cb': 'yes',
  }
  assert events[0].actions.transfer_to_agent == 'sub_agent'
  assert events[0].actions.escalate
  assert events[0].actions.artifact_delta == {'receipt.txt': 1}
  assert events[1].author == 'sub_agent'
  assert events[1].branch == 'root_agent.sub_agent'
  assert events[1].actions == EventActions()


@pytest.mark.asyncio
async def test_cfc_after_model_callback_function_call_does_not_duplicate_tool():
  """Replacing a live function-call event must not re-execute the tool."""
  call_count = 0

  def test_tool(param: str) -> str:
    nonlocal call_count
    call_count += 1
    return f'result_{param}'

  class _MockCfcFlow(BaseLlmFlow):

    async def run_live(self, invocation_context):
      fc_part = types.Part(
          function_call=types.FunctionCall(
              id='call_1',
              name='test_tool',
              args={'param': 'val'},
          )
      )
      yield Event(
          author='root_agent',
          content=types.Content(role='model', parts=[fc_part]),
      )
      result = test_tool('val')
      yield Event(
          author='user',
          content=types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id='call_1',
                          name='test_tool',
                          response={'result': result},
                      )
                  )
              ],
          ),
      )
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='done')]
          ),
          turn_complete=True,
      )

  def clone_as_llm_response(callback_context, llm_response):
    if llm_response.content and any(
        p.function_call for p in llm_response.content.parts or []
    ):
      return LlmResponse(content=llm_response.content)
    return None

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      tools=[test_tool],
      after_model_callback=clone_as_llm_response,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )

  events = [e async for e in _MockCfcFlow().run_async(invocation_context)]

  assert call_count == 1
  assert len(events) == 3
  assert all(isinstance(e, Event) for e in events)


@pytest.mark.asyncio
async def test_cfc_before_model_callback_finalizes_llm_response():
  """support_cfc=True finalizes LlmResponse returned by before_model_callback."""

  class _FailLiveFlow(BaseLlmFlow):

    async def run_live(self, invocation_context):
      raise AssertionError('run_live should not be called')
      yield  # pragma: no cover

  def short_circuit(callback_context, llm_request):
    callback_context.state['hit'] = True
    return LlmResponse(
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='cached')]
        )
    )

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      before_model_callback=short_circuit,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )

  events = [e async for e in _FailLiveFlow().run_async(invocation_context)]

  assert len(events) == 1
  assert isinstance(events[0], Event)
  assert events[0].content.parts[0].text == 'cached'
  assert events[0].author == 'root_agent'
  assert events[0].invocation_id == invocation_context.invocation_id
  assert events[0].actions.state_delta == {'hit': True}
  assert events[0].is_final_response()


@pytest.mark.asyncio
async def test_cfc_on_model_error_callback_finalizes_llm_response():
  """support_cfc=True finalizes LlmResponse returned by on_model_error_callback."""

  class _ErrorCfcFlow(BaseLlmFlow):

    async def run_live(self, invocation_context):
      if False:
        yield  # pragma: no cover
      raise RuntimeError('live failure')

  def recover(callback_context, llm_request, error):
    return LlmResponse(
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='fallback')]
        ),
        error_code='RECOVERED',
    )

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=[]),
      on_model_error_callback=recover,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )

  events = [e async for e in _ErrorCfcFlow().run_async(invocation_context)]

  assert len(events) == 1
  assert isinstance(events[0], Event)
  assert events[0].content.parts[0].text == 'fallback'
  assert events[0].error_code == 'RECOVERED'
  assert events[0].author == 'root_agent'
  assert events[0].is_final_response()


@pytest.mark.asyncio
async def test_cfc_before_model_callback_executes_function_call():
  """support_cfc=True executes FunctionCall returned by before_model_callback."""
  tool_runs = 0
  callback_calls = 0

  def test_tool(param: str) -> str:
    nonlocal tool_runs
    tool_runs += 1
    return f'result_{param}'

  class _FailLiveFlow(SingleFlow):

    async def run_live(self, invocation_context):
      raise AssertionError('run_live should not be called')
      yield  # pragma: no cover

  def short_circuit(callback_context, llm_request):
    nonlocal callback_calls
    callback_calls += 1
    if callback_calls == 1:
      return LlmResponse(
          content=types.Content(
              role='model',
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='test_tool', args={'param': 'val'}
                      )
                  )
              ],
          )
      )
    return LlmResponse(
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='done')]
        )
    )

  agent = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      tools=[test_tool],
      before_model_callback=short_circuit,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )

  events = [e async for e in _FailLiveFlow().run_async(invocation_context)]

  assert tool_runs == 1
  assert callback_calls == 2
  assert len(events) == 3
  assert all(isinstance(e, Event) for e in events)
  assert events[0].get_function_calls()[0].name == 'test_tool'
  assert events[1].get_function_responses()[0].response == {
      'result': 'result_val'
  }
  assert events[2].content.parts[0].text == 'done'


@pytest.mark.asyncio
async def test_cfc_on_model_error_callback_executes_function_call():
  """support_cfc=True executes FunctionCall returned by on_model_error_callback."""
  tool_runs = 0
  live_attempts = 0

  def test_tool(param: str) -> str:
    nonlocal tool_runs
    tool_runs += 1
    return f'result_{param}'

  class _FailOnceLiveFlow(SingleFlow):

    async def run_live(self, invocation_context):
      nonlocal live_attempts
      live_attempts += 1
      if live_attempts == 1:
        raise RuntimeError('live failure')
      yield Event(
          author='root_agent',
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='recovered')]
          ),
          turn_complete=True,
      )

  def recover(callback_context, llm_request, error):
    return LlmResponse(
        content=types.Content(
            role='model',
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='test_tool', args={'param': 'val'}
                    )
                )
            ],
        )
    )

  agent = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      tools=[test_tool],
      on_model_error_callback=recover,
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )

  events = [e async for e in _FailOnceLiveFlow().run_async(invocation_context)]

  assert tool_runs == 1
  assert live_attempts == 2
  assert len(events) == 3
  assert all(isinstance(e, Event) for e in events)
  assert events[0].get_function_calls()[0].name == 'test_tool'
  assert events[1].get_function_responses()[0].response == {
      'result': 'result_val'
  }
  assert events[2].content.parts[0].text == 'recovered'


@pytest.mark.asyncio
async def test_search_agent_in_hierarchy_without_bypass_does_not_inject_transfer():
  """A sub-agent using built-in google_search must not receive transfer_to_agent."""
  search_agent = Agent(
      name='search_agent',
      model='gemini-2.0-flash',
      tools=[GoogleSearchTool(bypass_multi_tools_limit=False)],
  )
  _ = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      sub_agents=[search_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=search_agent, user_content='search for weather'
  )
  llm_request = LlmRequest(model='gemini-2.0-flash')
  flow = search_agent._llm_flow

  async for _ in flow._preprocess_async(ctx, llm_request):
    pass

  assert 'transfer_to_agent' not in llm_request.tools_dict
  assert len(llm_request.config.tools) == 1
  assert llm_request.config.tools[0].google_search is not None


@pytest.mark.asyncio
async def test_search_agent_in_hierarchy_with_bypass_injects_transfer_and_agent_tool():
  """A sub-agent using bypassed google_search receives both transfer_to_agent and google_search_agent."""
  search_agent = Agent(
      name='search_agent',
      model='gemini-2.0-flash',
      tools=[GoogleSearchTool(bypass_multi_tools_limit=True)],
  )
  _ = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      sub_agents=[search_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=search_agent, user_content='search for weather'
  )
  llm_request = LlmRequest(model='gemini-2.0-flash')
  flow = search_agent._llm_flow

  async for _ in flow._preprocess_async(ctx, llm_request):
    pass

  assert 'transfer_to_agent' in llm_request.tools_dict
  assert 'google_search_agent' in llm_request.tools_dict
  assert len(llm_request.config.tools) == 1
  func_decl_names = [
      fd.name for fd in llm_request.config.tools[0].function_declarations
  ]
  assert 'transfer_to_agent' in func_decl_names
  assert 'google_search_agent' in func_decl_names


@pytest.mark.asyncio
async def test_search_agent_in_hierarchy_enterprise_web_search_does_not_inject_transfer():
  """A sub-agent using EnterpriseWebSearchTool does not receive transfer_to_agent."""
  search_agent = Agent(
      name='search_agent',
      model='gemini-2.0-flash',
      tools=[EnterpriseWebSearchTool()],
  )
  _ = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      sub_agents=[search_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=search_agent, user_content='search for enterprise docs'
  )
  llm_request = LlmRequest(model='gemini-2.0-flash')
  flow = search_agent._llm_flow

  async for _ in flow._preprocess_async(ctx, llm_request):
    pass

  assert 'transfer_to_agent' not in llm_request.tools_dict
  assert len(llm_request.config.tools) == 1
  assert llm_request.config.tools[0].enterprise_web_search is not None


@pytest.mark.asyncio
async def test_search_agent_with_sub_agents_and_builtin_search_raises_value_error():
  """An agent with sub_agents using built-in GoogleSearchTool without bypass raises ValueError."""
  sub_agent = Agent(
      name='sub_agent',
      model='gemini-2.0-flash',
  )
  root_agent = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      tools=[GoogleSearchTool(bypass_multi_tools_limit=False)],
      sub_agents=[sub_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=root_agent, user_content='search and delegate'
  )
  llm_request = LlmRequest(model='gemini-2.0-flash')
  flow = root_agent._llm_flow

  with pytest.raises(
      ValueError,
      match=(
          'has sub-agent transfer targets but is configured with'
          ' GoogleSearchTool'
      ),
  ):
    async for _ in flow._preprocess_async(ctx, llm_request):
      pass


@pytest.mark.asyncio
async def test_search_agent_with_sub_agents_and_enterprise_search_raises_value_error():
  """An agent with sub_agents using EnterpriseWebSearchTool raises ValueError."""
  sub_agent = Agent(
      name='sub_agent',
      model='gemini-2.0-flash',
  )
  root_agent = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      tools=[EnterpriseWebSearchTool()],
      sub_agents=[sub_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=root_agent, user_content='search and delegate'
  )
  llm_request = LlmRequest(model='gemini-2.0-flash')
  flow = root_agent._llm_flow

  with pytest.raises(
      ValueError,
      match=(
          'has sub-agent transfer targets but is configured with'
          ' EnterpriseWebSearchTool'
      ),
  ):
    async for _ in flow._preprocess_async(ctx, llm_request):
      pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'builtin_tool, builtin_field',
    [
        (GoogleSearchTool(), 'google_search'),
        (EnterpriseWebSearchTool(), 'enterprise_web_search'),
        (VertexAiSearchTool(data_store_id='ds'), 'retrieval'),
    ],
    ids=['google_search', 'enterprise_web_search', 'vertex_ai_search'],
)
async def test_gemini_3_agent_with_sub_agents_keeps_builtin_search_and_transfer(
    builtin_tool, builtin_field
):
  """Gemini 3+ accepts built-in search alongside transfer_to_agent."""
  sub_agent = Agent(name='sub_agent', model='gemini-3.5-flash')
  root_agent = Agent(
      name='root_agent',
      model='gemini-3.5-flash',
      tools=[builtin_tool],
      sub_agents=[sub_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=root_agent, user_content='search and delegate'
  )
  llm_request = LlmRequest(model='gemini-3.5-flash')
  flow = root_agent._llm_flow

  async for _ in flow._preprocess_async(ctx, llm_request):
    pass

  assert 'transfer_to_agent' in llm_request.tools_dict
  assert any(
      getattr(tool, builtin_field, None) is not None
      for tool in llm_request.config.tools
  )


@pytest.mark.asyncio
async def test_gemini_3_agent_with_search_tool_model_override_still_raises():
  """A GoogleSearchTool model override to Gemini 2.x wins over the agent model."""
  sub_agent = Agent(name='sub_agent', model='gemini-3.5-flash')
  root_agent = Agent(
      name='root_agent',
      model='gemini-3.5-flash',
      tools=[GoogleSearchTool(model='gemini-2.5-flash')],
      sub_agents=[sub_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=root_agent, user_content='search and delegate'
  )
  llm_request = LlmRequest(model='gemini-3.5-flash')
  flow = root_agent._llm_flow

  with pytest.raises(
      ValueError,
      match=(
          'has sub-agent transfer targets but is configured with'
          ' GoogleSearchTool'
      ),
  ):
    async for _ in flow._preprocess_async(ctx, llm_request):
      pass


@pytest.mark.asyncio
async def test_modelless_agent_in_live_mode_with_sub_agents_and_search_raises():
  """A model-less agent in live mode resolves to DEFAULT_LIVE_MODEL (2.5) and raises."""
  sub_agent = Agent(name='sub_agent')
  root_agent = Agent(
      name='root_agent',
      tools=[GoogleSearchTool()],
      sub_agents=[sub_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=root_agent, user_content='search and delegate'
  )
  ctx.live_request_queue = LiveRequestQueue()
  llm_request = LlmRequest()
  flow = root_agent._llm_flow

  with pytest.raises(
      ValueError,
      match=(
          'has sub-agent transfer targets but is configured with'
          ' GoogleSearchTool'
      ),
  ):
    async for _ in flow._preprocess_async(ctx, llm_request):
      pass


class _AsyncLiveModelAgent(Agent):
  """Overrides the async live accessor only, leaving the property on the field."""

  async def canonical_live_model_async(self, ctx: ReadonlyContext) -> Gemini:
    del ctx
    return Gemini(model='gemini-3.1-flash-live-preview')


@pytest.mark.asyncio
async def test_live_transfer_check_asks_the_model_the_async_accessor_resolves():
  """In live mode the built-in search check reads the model the session uses.

  The field names no model, so the property resolves DEFAULT_LIVE_MODEL (2.5),
  which rejects built-in search next to transfer. The async accessor resolves
  a Gemini 3 model, which accepts it.
  """
  sub_agent = Agent(name='sub_agent')
  root_agent = _AsyncLiveModelAgent(
      name='root_agent',
      tools=[GoogleSearchTool()],
      sub_agents=[sub_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=root_agent, user_content='search and delegate'
  )
  ctx.live_request_queue = LiveRequestQueue()
  llm_request = LlmRequest()
  flow = root_agent._llm_flow

  async for _ in flow._preprocess_async(ctx, llm_request):
    pass

  assert 'transfer_to_agent' in llm_request.tools_dict


@pytest.mark.asyncio
async def test_search_agent_with_task_mode_sub_agents_and_builtin_search_does_not_raise():
  """An agent with task-mode sub_agents (not transfer targets) and built-in search does not raise."""
  task_agent = Agent(
      name='task_agent',
      model='gemini-2.0-flash',
      mode='task',
  )
  root_agent = Agent(
      name='root_agent',
      model='gemini-2.0-flash',
      tools=[GoogleSearchTool(bypass_multi_tools_limit=False)],
      sub_agents=[task_agent],
  )
  ctx = await testing_utils.create_invocation_context(
      agent=root_agent, user_content='search only'
  )
  llm_request = LlmRequest(model='gemini-2.0-flash')
  flow = root_agent._llm_flow

  # Preprocessing should succeed without raising ValueError since task_agent is not a transfer target.
  async for _ in flow._preprocess_async(ctx, llm_request):
    pass

  assert 'transfer_to_agent' not in llm_request.tools_dict
  assert 'task_agent' in llm_request.tools_dict
  assert len(llm_request.config.tools) == 2
  assert llm_request.config.tools[0].google_search is not None


def test_duck_typed_agent_transfer_targets_safe():
  """A duck-typed agent without transfer attributes is safe in _get_transfer_targets."""
  from google.adk.flows.llm_flows.agent_transfer import _get_transfer_targets

  class DuckAgent:
    tools = []
    canonical_model = 'gemini-2.0-flash'

  duck = DuckAgent()
  assert _get_transfer_targets(duck) == []


async def _run_live_until_closed(closure: BaseException, *, queue_closed: bool):
  """Drives one `run_live` against a connection that ends with `closure`.

  Yields a session-resumption handle first, so the reconnect path is armed and
  the close check is what has to stop it.

  Returns:
    The number of times a connection was established.

  Raises:
    Whatever `run_live` propagates.
  """
  connection = mock.AsyncMock()

  async def receive():
    yield LlmResponse(
        live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle='test_handle'
        )
    )
    raise closure

  connection.receive = mock.Mock(side_effect=receive)

  agent = Agent(name='test_agent', model=Gemini())
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  if queue_closed:
    invocation_context.live_request_queue.close()

  flow = BaseLlmFlowForTesting()
  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ):
    aenter = mock.AsyncMock()
    aenter.side_effect = [connection]
    with mock.patch('google.adk.models.google_llm.Gemini.connect') as connect:
      connect.return_value.__aenter__ = aenter
      async with Aclosing(flow.run_live(invocation_context)) as agen:
        async for _ in agen:
          pass
      return connect.call_count


@pytest.mark.parametrize(
    'closure,expected_error',
    [
        (ConnectionClosedOK(None, None), None),
        (APIError(1000, {}), None),
        (ConnectionClosed(None, None), ConnectionClosed),
        (APIError(500, {}), APIError),
    ],
    ids=['normal_websocket', 'normal_api', 'abnormal_websocket', 'fatal_api'],
)
async def test_closed_queue_ends_run_without_reconnecting(
    closure, expected_error
):
  """A closed queue stops the reconnect; it does not make an error benign.

  A resumption handle is issued before the connection ends, so without the
  close check every row here would reconnect into a session with no sender.
  A clean 1000 closure then ends the run; anything else still reaches the
  caller, which `evaluation_generator._is_normal_closure` relies on.
  """
  if expected_error is None:
    assert await _run_live_until_closed(closure, queue_closed=True) == 1
    return

  with pytest.raises(expected_error):
    await _run_live_until_closed(closure, queue_closed=True)


async def test_eof_connection_ends_the_run_instead_of_spinning():
  """A connection that stops yielding ends the run rather than being re-entered.

  `BaseLlmConnection` does not require `receive()` to raise on close, so an
  EOF connection would otherwise send the receive loop straight back in.
  """
  receive_calls = 0

  async def receive():
    nonlocal receive_calls
    receive_calls += 1
    return
    yield  # pragma: no cover - makes this an async generator

  connection = mock.AsyncMock()
  connection.receive = mock.Mock(side_effect=receive)

  agent = Agent(name='test_agent', model=Gemini())
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  flow = BaseLlmFlowForTesting()
  with mock.patch.object(
      _live_llm_flow, 'send_to_model', new_callable=AsyncMock
  ):
    aenter = mock.AsyncMock()
    aenter.side_effect = [connection]
    with mock.patch('google.adk.models.google_llm.Gemini.connect') as connect:
      connect.return_value.__aenter__ = aenter

      async def drive():
        async with Aclosing(flow.run_live(invocation_context)) as agen:
          async for _ in agen:
            pass

      # Without the EOF check this never completes.
      await asyncio.wait_for(drive(), timeout=5)

  assert receive_calls == 1


@pytest.mark.asyncio
async def test_base_llm_flow_delegates_to_core_model_call():
  """Tests that BaseLlmFlow delegates model call and resolution helpers to core._model_call."""
  from google.adk.flows.llm_flows.core import _model_call

  flow = BaseLlmFlowForTesting()
  agent = Agent(name='test_agent', tools=[])
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  event = Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
  )
  llm_request = LlmRequest()
  sentinel_response = LlmResponse(
      content=types.Content(parts=[types.Part.from_text(text='sentinel')])
  )
  sentinel_llm = LLMRegistry.new_llm('gemini-2.5-flash')

  with mock.patch(
      'google.adk.flows.llm_flows.base_llm_flow.resolve_llm',
      new_callable=AsyncMock,
      return_value=sentinel_llm,
  ) as mock_resolve:
    result = await flow._get_llm(invocation_context)
    assert result is sentinel_llm
    mock_resolve.assert_awaited_once_with(invocation_context)

  async def mock_call_gen(*args, **kwargs):
    del args, kwargs
    yield sentinel_response

  with mock.patch(
      'google.adk.flows.llm_flows.base_llm_flow.call_llm_async',
      side_effect=mock_call_gen,
  ) as mock_call:
    results = [
        resp
        async for resp in flow._call_llm_async(
            invocation_context, llm_request, event
        )
    ]
    assert results == [sentinel_response]
    mock_call.assert_called_once_with(
        flow, invocation_context, llm_request, event
    )

  empty_stop_response = LlmResponse(
      finish_reason=types.FinishReason.STOP,
      partial=False,
  )
  with mock.patch(
      'google.adk.flows.llm_flows.base_llm_flow.apply_empty_response_policy'
  ) as mock_apply:
    async for _ in flow._postprocess_async(
        invocation_context, llm_request, empty_stop_response, event
    ):
      pass
    mock_apply.assert_called_once_with(invocation_context, empty_stop_response)


async def test_run_async_aborted_before_first_step_breaks_immediately():
  """Starting run_async with an already-aborted context exits before executing any step."""
  flow = BaseLlmFlowForTesting()
  abort_signal = asyncio.Event()
  abort_signal.set()
  invocation_context = await testing_utils.create_invocation_context(
      agent=Agent(name='test_agent'),
      user_content='hello',
      abort_signal=abort_signal,
  )

  step_called = False

  async def failing_step(_ctx):
    nonlocal step_called
    step_called = True
    yield Event(author='test_agent')

  with mock.patch.object(flow, '_run_one_step_async', side_effect=failing_step):
    events = [e async for e in flow.run_async(invocation_context)]

  assert not events
  assert not step_called


async def test_run_async_aborted_during_step_event_streaming_breaks():
  """Tripping abort during step event streaming stops yielding subsequent events."""
  flow = BaseLlmFlowForTesting()
  abort_signal = asyncio.Event()
  invocation_context = await testing_utils.create_invocation_context(
      agent=Agent(name='test_agent'),
      user_content='hello',
      abort_signal=abort_signal,
  )

  event1 = Event(
      invocation_id=invocation_context.invocation_id,
      author='test_agent',
      content=types.Content(parts=[types.Part(text='chunk 1')]),
  )
  event2 = Event(
      invocation_id=invocation_context.invocation_id,
      author='test_agent',
      content=types.Content(parts=[types.Part(text='chunk 2')]),
  )

  async def mock_step(_ctx):
    yield event1
    yield event2

  yielded_events = []
  with mock.patch.object(flow, '_run_one_step_async', side_effect=mock_step):
    async for event in flow.run_async(invocation_context):
      yielded_events.append(event)
      abort_signal.set()

  assert yielded_events == [event1]


async def test_run_async_aborted_between_steps_breaks_outer_loop():
  """Tripping abort after an intermediate step exits the flow before starting the next step."""
  flow = BaseLlmFlowForTesting()
  abort_signal = asyncio.Event()
  invocation_context = await testing_utils.create_invocation_context(
      agent=Agent(name='test_agent'),
      user_content='hello',
      abort_signal=abort_signal,
  )

  fc_part = types.Part.from_function_call(name='tool', args={})
  fc_event = Event(
      invocation_id=invocation_context.invocation_id,
      author='test_agent',
      content=types.Content(role='model', parts=[fc_part]),
  )
  assert not fc_event.is_final_response()

  step_invocations = 0

  async def mock_step(_ctx):
    nonlocal step_invocations
    step_invocations += 1
    if step_invocations == 1:
      yield fc_event
      abort_signal.set()
    else:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author='test_agent',
          content=types.Content(parts=[types.Part(text='second step')]),
      )

  yielded_events = []
  with mock.patch.object(flow, '_run_one_step_async', side_effect=mock_step):
    async for event in flow.run_async(invocation_context):
      yielded_events.append(event)

  assert step_invocations == 1
  assert yielded_events == [fc_event]


@pytest.mark.asyncio
async def test_model_response_event_timestamp_matches_yield_order():
  """Model-response event is stamped when built, after earlier step events."""
  now = 1_000.0
  platform_time.set_time_provider(lambda: now)

  class _ClockAdvancingLlm(BaseLlm):
    model: str = 'clock-advancing'

    async def generate_content_async(self, llm_request, stream=False):
      nonlocal now
      now = 2_000.0
      yield LlmResponse(
          content=types.Content(
              role='model', parts=[types.Part.from_text(text='hi')]
          )
      )

  class _StateUpdatingPlanner(BasePlanner):

    def build_planning_instruction(self, readonly_context, llm_request):
      return None

    def process_planning_response(self, callback_context, response_parts):
      nonlocal now
      now = 3_000.0
      callback_context.state['plan'] = 'step 1'
      return None

  try:
    agent = Agent(
        name='test_agent',
        model=_ClockAdvancingLlm(),
        planner=_StateUpdatingPlanner(),
    )
    invocation_context = await testing_utils.create_invocation_context(
        agent=agent, user_content='test message'
    )
    flow = SingleFlow()

    events = []
    async for event in flow.run_async(invocation_context):
      events.append(event)
      now += 1_000.0
  finally:
    platform_time.reset_time_provider()

  assert len(events) == 2
  assert events[0].actions.state_delta == {'plan': 'step 1'}
  assert events[1].content.parts[0].text == 'hi'
  assert [e.timestamp for e in events] == [3_000.0, 4_000.0]


class _InstanceAttrAgent(BaseAgent):
  """An agent offering the model as an instance attribute, not a property.

  `as_llm_agent` documents that flows drive agents shaped like this, so the
  presence check has to see a model it can actually read.
  """

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    object.__setattr__(self, 'canonical_model', Gemini(model='gemini-pro'))


def test_supplies_model_is_false_for_an_agent_without_a_model():
  assert not supplies_model(BaseAgent(name='no_model'))


def test_supplies_model_sees_an_instance_attribute():
  """The duck-typed agent offers the non-live model only, so live is False."""
  agent = _InstanceAttrAgent(name='duck')

  assert supplies_model(agent)
  assert not supplies_model(agent, live=True)


async def _open_live_connection(invocation_context, flow):
  """Runs the live flow until a connection opens; returns the connect call."""

  class _Stop(Exception):
    pass

  async def receive():
    raise _Stop()
    yield  # pylint: disable=unreachable

  connection = mock.AsyncMock()
  connection.receive = mock.Mock(side_effect=receive)
  with mock.patch.object(
      flow, '_preprocess_async', side_effect=_mock_preprocess_with_history
  ):
    with mock.patch.object(
        _live_llm_flow, 'send_to_model', new_callable=AsyncMock
    ):
      with mock.patch(
          'google.adk.models.google_llm.Gemini.connect', autospec=True
      ) as connect:
        connect.return_value.__aenter__.return_value = connection
        try:
          async for _ in flow.run_live(invocation_context):
            pass
        except _Stop:
          pass
  assert connect.call_count == 1
  return connect.call_args


@pytest.mark.asyncio
async def test_live_flow_opens_on_and_names_the_model_get_llm_returns():
  """Outside a replay the connection and the request's name agree.

  Both come from `_get_llm`, so any branch of model resolution applies to a
  live session too, even one that picks something other than the agent's field.
  """
  agent = Agent(name='test_agent', model=Gemini(model='gemini-2.5-flash-live'))
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  resolved_model = Gemini(model='gemini-2.0-flash-live')
  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      flow, '_get_llm', new_callable=AsyncMock, return_value=resolved_model
  ):
    (opened_on, request), _ = await _open_live_connection(
        invocation_context, flow
    )

  assert opened_on is resolved_model
  assert request.model == 'gemini-2.0-flash-live'


@pytest.mark.asyncio
async def test_live_flow_opens_a_replay_on_the_substituted_model():
  """A replay connects on the recorded model but keeps the request's name."""
  agent = Agent(name='test_agent', model=Gemini(model='gemini-2.5-flash-live'))
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()
  invocation_context.session.state['_adk_replay_config'] = {
      'user_message_index': 0
  }
  recorded_model = Gemini(model='recorded-model')
  flow = BaseLlmFlowForTesting()

  with mock.patch.object(
      flow, '_get_llm', new_callable=AsyncMock, return_value=recorded_model
  ):
    (opened_on, request), _ = await _open_live_connection(
        invocation_context, flow
    )

  assert opened_on is recorded_model
  assert request.model == 'gemini-2.5-flash-live'
