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

"""Unit tests for _tool_caller."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import contextvars
import enum
from typing import Any
from typing import Callable
from unittest import mock

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.events.event_actions import EventActions
from google.adk.flows.llm_flows import functions
from google.adk.flows.llm_flows.tools import _caller as _tool_caller
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.plugins.base_plugin import ChainedToolResult
from google.adk.telemetry import tracing
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import pytest

from .... import testing_utils


def test_normalize_tool_result() -> None:
  assert _tool_caller._normalize_tool_result({'foo': 'bar'}) == {'foo': 'bar'}
  assert _tool_caller._normalize_tool_result('hello') == {'result': 'hello'}
  assert _tool_caller._normalize_tool_result(123) == {'result': 123}
  assert _tool_caller._normalize_tool_result([1, 2]) == {'result': [1, 2]}


def test_as_callback_result() -> None:
  assert _tool_caller._as_callback_result({'a': 1}) == {'a': 1}


def test_build_function_response_content() -> None:
  tool = BaseTool(name='my_tool', description='desc')
  content = _tool_caller.build_function_response_content(
      tool=tool,
      function_result={'status': 'ok'},
      function_call_id='call-123',
  )
  assert content.role == 'user'
  assert content.parts is not None
  assert len(content.parts) == 1
  fr = content.parts[0].function_response
  assert fr is not None
  assert fr.name == 'my_tool'
  assert fr.id == 'call-123'
  assert fr.response == {'status': 'ok'}


class _Unit(enum.Enum):
  CELSIUS = 'celsius'
  FAHRENHEIT = 'fahrenheit'


@pytest.mark.parametrize(
    ('function_result', 'expected_response'),
    [
        (_Unit.CELSIUS, {'result': 'celsius'}),
        (
            {'unit': _Unit.CELSIUS, 'units': [_Unit.FAHRENHEIT]},
            {'unit': 'celsius', 'units': ['fahrenheit']},
        ),
        ({'by_unit': {_Unit.CELSIUS: 21}}, {'by_unit': {'celsius': 21}}),
        ({'units': (_Unit.CELSIUS,)}, {'units': ('celsius',)}),
        ({'by_pair': {(1, 2): 'x'}}, {'by_pair': {(1, 2): 'x'}}),
    ],
)
def test_build_function_response_content_sends_enum_values(
    function_result: object, expected_response: dict[str, Any]
) -> None:
  tool = BaseTool(name='my_tool', description='desc')
  content = _tool_caller.build_function_response_content(
      tool=tool,
      function_result=function_result,
      function_call_id='call-123',
  )
  assert content.parts is not None
  fr = content.parts[0].function_response
  assert fr is not None
  assert fr.response == expected_response


@pytest.mark.asyncio
async def test_echoed_enum_argument_is_sent_back_as_its_value() -> None:
  def get_unit(unit: _Unit) -> dict[str, Any]:
    return {'unit': unit}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(name='test_agent')
  )

  event = await functions.handle_function_call_list_async(
      invocation_context,
      [
          types.FunctionCall(
              name='get_unit', id='call-1', args={'unit': 'celsius'}
          )
      ],
      {'get_unit': FunctionTool(get_unit)},
  )

  assert event is not None
  assert event.get_function_responses()[0].response == {'unit': 'celsius'}


@pytest.mark.asyncio
async def test_execute_single_prepared_call_runs_tool_runner() -> None:
  tool = BaseTool(name='echo_tool', description='echo')
  tool_context = mock.create_autospec(ToolContext, instance=True)
  tool_context.actions = EventActions()
  tool_context.function_call_id = 'call-1'

  fc = types.FunctionCall(name='echo_tool', id='call-1', args={'val': 42})
  prepared = _tool_caller.PreparedFunctionCall(
      function_call=fc,
      tool=tool,
      tool_context=tool_context,
      function_args={'val': 42},
      contextvars_snapshot=contextvars.copy_context(),
  )

  invocation_context = mock.create_autospec(InvocationContext, instance=True)
  invocation_context.invocation_id = 'inv-1'
  invocation_context.branch = 'main'
  invocation_context.agent = mock.Mock()
  invocation_context.agent.name = 'test_agent'
  invocation_context.plugin_manager = mock.AsyncMock()
  invocation_context.plugin_manager.run_before_tool_callback.return_value = None
  invocation_context.plugin_manager.run_after_tool_callback.return_value = None

  agent = mock.create_autospec(LlmAgent, instance=True)
  agent.name = 'test_agent'
  agent.canonical_before_tool_callbacks = []
  agent.canonical_after_tool_callbacks = []

  runner_called = False

  async def mock_runner() -> dict[str, Any]:
    nonlocal runner_called
    runner_called = True
    return {'val': 84}

  event = await _tool_caller.execute_single_prepared_call(
      invocation_context,
      prepared,
      agent,
      tool_runner=mock_runner,
  )

  assert runner_called
  assert event is not None
  assert event.content is not None
  assert event.content.parts is not None
  fr = event.content.parts[0].function_response
  assert fr is not None
  assert fr.response == {'val': 84}


@pytest.mark.asyncio
async def test_execute_single_prepared_call_lookup_failure() -> None:
  tool = BaseTool(name='missing_tool', description='desc')
  tool_context = mock.create_autospec(ToolContext, instance=True)
  tool_context.actions = EventActions()
  tool_context.function_call_id = 'call-missing'

  fc = types.FunctionCall(name='missing_tool', id='call-missing')
  prepared = _tool_caller.PreparedFunctionCall(
      function_call=fc,
      tool=tool,
      tool_context=tool_context,
      function_args={},
      contextvars_snapshot=contextvars.copy_context(),
      tools_dict={},
      tool_lookup_error=ValueError('Tool missing_tool not found'),
  )

  invocation_context = mock.create_autospec(InvocationContext, instance=True)
  invocation_context.invocation_id = 'inv-1'
  invocation_context.branch = 'main'
  invocation_context.agent = mock.Mock()
  invocation_context.agent.name = 'test_agent'
  invocation_context.plugin_manager = mock.AsyncMock()
  invocation_context.plugin_manager.run_before_tool_callback.return_value = None
  invocation_context.plugin_manager.run_on_tool_error_callback.return_value = (
      None
  )

  after_tool_calls: list[str] = []

  def after_tool(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> None:
    after_tool_calls.append(tool.name)

  agent = mock.create_autospec(LlmAgent, instance=True)
  agent.name = 'test_agent'
  agent.canonical_before_tool_callbacks = []
  agent.canonical_on_tool_error_callbacks = []
  agent.canonical_after_tool_callbacks = [after_tool]

  runner_called = False

  async def mock_runner() -> dict[str, Any]:
    nonlocal runner_called
    runner_called = True
    return {}

  event = await _tool_caller.execute_single_prepared_call(
      invocation_context,
      prepared,
      agent,
      tool_runner=mock_runner,
  )

  # Tool runner must NOT be called on lookup failure
  assert not runner_called
  # Nor the after-tool callbacks: they describe a run that never happened.
  assert not after_tool_calls
  invocation_context.plugin_manager.run_after_tool_callback.assert_not_awaited()
  assert event is not None
  assert event.content is not None
  assert event.content.parts is not None
  fr = event.content.parts[0].function_response
  assert fr is not None
  assert fr.response is not None
  assert 'missing_tool' in fr.response['error']


@pytest.mark.asyncio
async def test_lookup_failure_answerable_by_before_callback() -> None:
  tool = BaseTool(name='missing_tool', description='desc')
  tool_context = mock.create_autospec(ToolContext, instance=True)
  tool_context.actions = EventActions()
  tool_context.function_call_id = 'call-missing'

  fc = types.FunctionCall(name='missing_tool', id='call-missing')
  prepared = _tool_caller.PreparedFunctionCall(
      function_call=fc,
      tool=tool,
      tool_context=tool_context,
      function_args={},
      contextvars_snapshot=contextvars.copy_context(),
      tools_dict={},
      tool_lookup_error=ValueError('Tool missing_tool not found'),
  )

  invocation_context = mock.create_autospec(InvocationContext, instance=True)
  invocation_context.invocation_id = 'inv-1'
  invocation_context.branch = 'main'
  invocation_context.agent = mock.Mock()
  invocation_context.agent.name = 'test_agent'
  invocation_context.plugin_manager = mock.AsyncMock()
  invocation_context.plugin_manager.run_before_tool_callback.return_value = None
  invocation_context.plugin_manager.run_after_tool_callback.return_value = None

  def before_tool(
      tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
  ) -> dict[str, Any]:
    return {'answered': True}

  agent = mock.create_autospec(LlmAgent, instance=True)
  agent.name = 'test_agent'
  agent.canonical_before_tool_callbacks = [before_tool]
  agent.canonical_after_tool_callbacks = []

  runner_called = False

  async def mock_runner() -> dict[str, Any]:
    nonlocal runner_called
    runner_called = True
    return {}

  event = await _tool_caller.execute_single_prepared_call(
      invocation_context,
      prepared,
      agent,
      tool_runner=mock_runner,
  )

  assert not runner_called
  assert event is not None
  assert event.content is not None
  assert event.content.parts is not None
  fr = event.content.parts[0].function_response
  assert fr is not None
  assert fr.response == {'answered': True}


@pytest.mark.asyncio
async def test_tool_callbacks_pair_up_when_nothing_in_the_call_awaits() -> None:
  order: list[str] = []
  bookkeeping: dict[str, Any] = {}
  pairings: list[bool] = []

  def record(value: int) -> dict[str, int]:
    return {'value': value}

  def before_tool(
      tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
  ) -> None:
    bookkeeping['value'] = args['value']
    order.append(f'before:{args["value"]}')

  def after_tool(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> None:
    pairings.append(bookkeeping['value'] == args['value'])
    order.append(f'after:{args["value"]}')

  agent = LlmAgent(
      name='test_agent',
      before_tool_callback=before_tool,
      after_tool_callback=after_tool,
  )
  invocation_context = await testing_utils.create_invocation_context(agent)

  await functions.handle_function_call_list_async(
      invocation_context,
      [
          types.FunctionCall(name='record', id='call-1', args={'value': 1}),
          types.FunctionCall(name='record', id='call-2', args={'value': 2}),
      ],
      {'record': FunctionTool(record)},
  )

  assert order == ['before:1', 'after:1', 'before:2', 'after:2']
  assert pairings == [True, True]


@pytest.mark.asyncio
async def test_awaiting_tool_callbacks_keep_their_state_per_call() -> None:
  order: list[str] = []
  pairings: list[bool] = []

  async def record(value: int) -> dict[str, int]:
    order.append(f'tool-start:{value}')
    await asyncio.sleep(0)
    order.append(f'tool-end:{value}')
    return {'value': value}

  async def before_tool(
      tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
  ) -> None:
    await asyncio.sleep(0)
    tool_context.state['seen'] = args['value']
    order.append(f'before:{args["value"]}')

  async def after_tool(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> None:
    await asyncio.sleep(0)
    pairings.append(tool_context.state['seen'] == args['value'])
    order.append(f'after:{args["value"]}')

  agent = LlmAgent(
      name='test_agent',
      before_tool_callback=before_tool,
      after_tool_callback=after_tool,
  )
  invocation_context = await testing_utils.create_invocation_context(agent)

  await functions.handle_function_call_list_async(
      invocation_context,
      [
          types.FunctionCall(name='record', id='call-1', args={'value': 1}),
          types.FunctionCall(name='record', id='call-2', args={'value': 2}),
      ],
      {'record': FunctionTool(record)},
  )

  assert pairings == [True, True]
  for value in (1, 2):
    assert (
        order.index(f'before:{value}')
        < order.index(f'tool-start:{value}')
        < order.index(f'after:{value}')
    )
  # The tools still overlap; awaiting callbacks must not serialize the batch.
  assert order.index('tool-start:2') < order.index('tool-end:1')


@pytest.fixture(name='span_exporter')
def _span_exporter_fixture() -> Iterator[InMemorySpanExporter]:
  span_exporter = InMemorySpanExporter()
  tracer_provider = TracerProvider()
  tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
  with mock.patch.object(
      tracing.tracer,
      'start_as_current_span',
      tracer_provider.get_tracer(__name__).start_as_current_span,
  ):
    yield span_exporter


@pytest.fixture(name='experimental_telemetry')
def _experimental_telemetry_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv('ADK_EXPERIMENTAL_TELEMETRY', 'true')


def _answer_before_tool(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> dict[str, str]:
  return {'answer': 'from before_tool_callback'}


def _answer_on_tool_error(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> dict[str, str]:
  return {'answer': 'from on_tool_error_callback'}


def _replace_after_tool(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    tool_response: dict[str, Any],
) -> dict[str, str]:
  return {'answer': 'from after_tool_callback'}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('callbacks', 'tool_name', 'expected_source'),
    [
        pytest.param({}, 'answer', None, id='tool_answered'),
        pytest.param(
            {'before_tool_callback': _answer_before_tool},
            'answer',
            'before_tool_callback',
            id='before_tool_callback_answered',
        ),
        pytest.param(
            {'on_tool_error_callback': _answer_on_tool_error},
            'fail',
            'on_tool_error_callback',
            id='on_tool_error_callback_answered_a_failure',
        ),
        pytest.param(
            {'on_tool_error_callback': _answer_on_tool_error},
            'missing',
            'on_tool_error_callback',
            id='on_tool_error_callback_answered_a_missing_tool',
        ),
        pytest.param(
            {'after_tool_callback': _replace_after_tool},
            'answer',
            'after_tool_callback',
            id='after_tool_callback_replaced_the_tool_result',
        ),
        pytest.param(
            {
                'before_tool_callback': _answer_before_tool,
                'after_tool_callback': _replace_after_tool,
            },
            'answer',
            'after_tool_callback',
            id='after_tool_callback_replaced_a_callback_answer',
        ),
    ],
)
async def test_execute_tool_span_names_the_callback_that_answered(
    span_exporter: InMemorySpanExporter,
    experimental_telemetry: None,
    callbacks: dict[str, Callable[..., dict[str, str]]],
    tool_name: str,
    expected_source: str | None,
) -> None:
  def answer() -> dict[str, str]:
    return {'answer': 'from the tool'}

  def fail() -> dict[str, str]:
    raise ValueError('tool failed')

  agent = LlmAgent(name='test_agent', **callbacks)
  invocation_context = await testing_utils.create_invocation_context(agent)

  await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name=tool_name, id='call-1')],
      {'answer': FunctionTool(answer), 'fail': FunctionTool(fail)},
  )

  (span,) = span_exporter.get_finished_spans()
  assert span.name == f'execute_tool {tool_name}'
  attributes = dict(span.attributes or {})
  assert attributes.get('adk.experimental.response.source') == expected_source


class _ReplaceAfterToolPlugin(BasePlugin):

  async def after_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: dict[str, Any],
  ) -> dict[str, str]:
    return {'answer': 'from a plugin'}


class _PassThroughAfterToolPlugin(BasePlugin):

  async def after_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: dict[str, Any],
  ) -> dict[str, Any]:
    return result


@pytest.mark.asyncio
async def test_execute_tool_span_names_a_plugin_after_tool_replacement(
    span_exporter: InMemorySpanExporter,
    experimental_telemetry: None,
) -> None:
  def answer() -> dict[str, str]:
    return {'answer': 'from the tool'}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(name='test_agent'),
      plugins=[_ReplaceAfterToolPlugin(name='replace_after_tool')],
  )

  await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name='answer', id='call-1')],
      {'answer': FunctionTool(answer)},
  )

  (span,) = span_exporter.get_finished_spans()
  attributes = dict(span.attributes or {})
  assert (
      attributes.get('adk.experimental.response.source')
      == 'after_tool_callback'
  )


@pytest.mark.asyncio
async def test_execute_tool_span_not_marked_when_after_tool_returns_its_input(
    span_exporter: InMemorySpanExporter,
    experimental_telemetry: None,
) -> None:
  def answer() -> dict[str, str]:
    return {'answer': 'from the tool'}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(name='test_agent'),
      plugins=[_PassThroughAfterToolPlugin(name='pass_through_after_tool')],
  )

  await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name='answer', id='call-1')],
      {'answer': FunctionTool(answer)},
  )

  (span,) = span_exporter.get_finished_spans()
  assert 'adk.experimental.response.source' not in dict(span.attributes or {})


@pytest.mark.asyncio
async def test_execute_tool_span_has_no_response_source_by_default(
    span_exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.delenv('ADK_EXPERIMENTAL_TELEMETRY', raising=False)
  monkeypatch.delenv('ADK_EXPERIMENTAL_TELEMETRY_FEATURES', raising=False)

  def answer() -> dict[str, str]:
    return {'answer': 'from the tool'}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(name='test_agent', before_tool_callback=_answer_before_tool)
  )

  await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name='answer', id='call-1')],
      {'answer': FunctionTool(answer)},
  )

  (span,) = span_exporter.get_finished_spans()
  assert 'adk.experimental.response.source' not in dict(span.attributes or {})


class _ErrorHookRecorder(BasePlugin):
  """Records the tool calls that started and the errors their hooks received."""

  def __init__(
      self,
      *,
      name: str = 'error_hook_recorder',
      error_response: dict[str, Any] | None = None,
      error_to_raise: BaseException | None = None,
  ) -> None:
    super().__init__(name=name)
    self.started: list[str] = []
    self.errors: list[tuple[str, type[BaseException]]] = []
    self._error_response = error_response
    self._error_to_raise = error_to_raise

  async def before_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
  ) -> dict[str, Any] | None:
    self.started.append(tool.name)
    return None

  async def on_tool_error_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      error: Exception,
  ) -> dict[str, Any] | None:
    self.errors.append((tool.name, type(error)))
    if self._error_to_raise is not None:
      raise self._error_to_raise
    return self._error_response


async def _cancel_while_tool_runs(
    plugin: _ErrorHookRecorder,
) -> testing_utils.MockModel:
  """Runs an agent whose only tool never returns and cancels the run mid-call.

  Args:
    plugin: The plugin installed on the runner.

  Returns:
    The agent's model, whose recorded requests show whether the flow went on
    to call the model again after the tool call.
  """
  tool_started = asyncio.Event()

  async def slow_tool() -> dict[str, str]:
    tool_started.set()
    await asyncio.Event().wait()  # Returns only by being cancelled.
    return {'result': 'unreachable'}

  model = testing_utils.MockModel.create(
      responses=[
          [types.Part.from_function_call(name='slow_tool', args={})],
          'done',
      ]
  )
  agent = LlmAgent(name='agent', model=model, tools=[slow_tool])
  runner = testing_utils.InMemoryRunner(root_agent=agent, plugins=[plugin])

  run = asyncio.create_task(runner.run_async('hi'))
  await tool_started.wait()
  run.cancel()
  with pytest.raises(asyncio.CancelledError):
    await run
  return model


@pytest.mark.asyncio
async def test_call_cancelled_by_failed_sibling_runs_on_tool_error() -> None:
  """A call cancelled because a parallel call failed still reaches its hooks."""
  slow_started = asyncio.Event()

  async def slow_tool() -> dict[str, str]:
    slow_started.set()
    await asyncio.Event().wait()  # Returns only by being cancelled.
    return {'result': 'unreachable'}

  async def failing_tool() -> dict[str, str]:
    await slow_started.wait()
    raise ValueError('boom')

  agent_errors: list[tuple[str, type[BaseException]]] = []

  def on_tool_error(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      error: Exception,
  ) -> dict[str, Any] | None:
    agent_errors.append((tool.name, type(error)))
    return None

  plugin = _ErrorHookRecorder()
  model = testing_utils.MockModel.create(
      responses=[[
          types.Part.from_function_call(name='slow_tool', args={}),
          types.Part.from_function_call(name='failing_tool', args={}),
      ]]
  )
  agent = LlmAgent(
      name='agent',
      model=model,
      tools=[slow_tool, failing_tool],
      on_tool_error_callback=on_tool_error,
  )
  runner = testing_utils.InMemoryRunner(root_agent=agent, plugins=[plugin])

  with pytest.raises(ValueError, match='boom'):
    await runner.run_async('hi')

  assert sorted(plugin.started) == ['failing_tool', 'slow_tool']
  assert sorted(plugin.errors, key=lambda e: e[0]) == [
      ('failing_tool', ValueError),
      ('slow_tool', asyncio.CancelledError),
  ]
  assert sorted(agent_errors, key=lambda e: e[0]) == [
      ('failing_tool', ValueError),
      ('slow_tool', asyncio.CancelledError),
  ]


@pytest.mark.asyncio
async def test_run_cancelled_mid_tool_call_runs_on_tool_error() -> None:
  """Cancelling a run mid-call reaches the error hooks; the run stays cancelled."""
  plugin = _ErrorHookRecorder(error_response={'result': 'recovered'})

  model = await _cancel_while_tool_runs(plugin)

  assert plugin.errors == [('slow_tool', asyncio.CancelledError)]
  # The hook's response was not fed back to the model as the tool result.
  assert len(model.requests) == 1


@pytest.mark.asyncio
async def test_cancelled_call_propagates_when_error_hook_raises() -> None:
  """An error hook that raises must not replace the cancellation."""
  plugin = _ErrorHookRecorder(error_to_raise=RuntimeError('cleanup failed'))

  await _cancel_while_tool_runs(plugin)

  assert plugin.errors == [('slow_tool', asyncio.CancelledError)]


@pytest.mark.asyncio
async def test_cancelled_call_runs_all_plugins_and_agent_callbacks() -> None:
  """On cancellation, all plugins and agent callbacks run despite returns, raises, and re-cancellations."""
  plugin_a = _ErrorHookRecorder(
      name='plugin_a', error_response={'result': 'recovered'}
  )
  plugin_b = _ErrorHookRecorder(
      name='plugin_b', error_to_raise=RuntimeError('plugin b failed')
  )
  plugin_c = _ErrorHookRecorder(
      name='plugin_c', error_to_raise=asyncio.CancelledError()
  )
  plugin_d = _ErrorHookRecorder(name='plugin_d')

  agent_called: list[str] = []

  async def on_agent_tool_error_cancelling(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      error: Exception,
  ) -> dict[str, Any] | None:
    agent_called.append(f'first:{tool.name}')
    raise asyncio.CancelledError()

  def on_agent_tool_error(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      error: Exception,
  ) -> dict[str, Any] | None:
    agent_called.append(f'second:{tool.name}')
    return None

  tool_started = asyncio.Event()

  async def slow_tool() -> dict[str, str]:
    tool_started.set()
    await asyncio.Event().wait()
    return {'result': 'unreachable'}

  model = testing_utils.MockModel.create(
      responses=[
          [types.Part.from_function_call(name='slow_tool', args={})],
          'done',
      ]
  )
  agent = LlmAgent(
      name='agent',
      model=model,
      tools=[slow_tool],
      on_tool_error_callback=[
          on_agent_tool_error_cancelling,
          on_agent_tool_error,
      ],
  )
  runner = testing_utils.InMemoryRunner(
      root_agent=agent, plugins=[plugin_a, plugin_b, plugin_c, plugin_d]
  )

  run = asyncio.create_task(runner.run_async('hi'))
  await tool_started.wait()
  run.cancel()
  with pytest.raises(asyncio.CancelledError):
    await run

  assert plugin_a.errors == [('slow_tool', asyncio.CancelledError)]
  assert plugin_b.errors == [('slow_tool', asyncio.CancelledError)]
  assert plugin_c.errors == [('slow_tool', asyncio.CancelledError)]
  assert plugin_d.errors == [('slow_tool', asyncio.CancelledError)]
  assert agent_called == ['first:slow_tool', 'second:slow_tool']


@pytest.mark.asyncio
async def test_chained_after_tool_plugin_forwards_to_agent_callbacks(
    span_exporter: InMemorySpanExporter,
    experimental_telemetry: None,
) -> None:
  seen: list[tuple[str, dict[str, Any]]] = []

  class _ChainPlugin(BasePlugin):

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> ChainedToolResult:
      del tool, tool_args, tool_context
      seen.append(('plugin', dict(result)))
      return ChainedToolResult({**result, 'sanitized': True})

  def _agent_observer(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> None:
    del tool, args, tool_context
    seen.append(('agent_observer', dict(tool_response)))
    return None

  def answer() -> dict[str, str]:
    return {'answer': 'raw'}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(name='test_agent', after_tool_callback=_agent_observer),
      plugins=[_ChainPlugin(name='chain_plugin')],
  )

  event = await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name='answer', id='call-1')],
      {'answer': FunctionTool(answer)},
  )

  assert event is not None
  fr = event.get_function_responses()[0]
  assert fr.response == {'answer': 'raw', 'sanitized': True}
  assert seen == [
      ('plugin', {'answer': 'raw'}),
      ('agent_observer', {'answer': 'raw', 'sanitized': True}),
  ]
  (span,) = span_exporter.get_finished_spans()
  assert (
      dict(span.attributes or {}).get('adk.experimental.response.source')
      == 'after_tool_callback'
  )


@pytest.mark.asyncio
async def test_chained_agent_after_tool_callbacks_unwrap_and_override() -> None:
  seen: list[dict[str, Any]] = []

  class _ChainPlugin(BasePlugin):

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> ChainedToolResult:
      del tool, tool_args, tool_context
      return ChainedToolResult({**result, 'p': 1})

  async def _agent_chain(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> ChainedToolResult:
    del tool, args, tool_context
    seen.append(dict(tool_response))
    return ChainedToolResult({**tool_response, 'a1': 2})

  def _agent_override(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> dict[str, Any]:
    del tool, args, tool_context
    seen.append(dict(tool_response))
    return {**tool_response, 'a2': 3}

  def answer() -> dict[str, Any]:
    return {'orig': 0}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(
          name='test_agent',
          after_tool_callback=[_agent_chain, _agent_override],
      ),
      plugins=[_ChainPlugin(name='chain_plugin')],
  )

  event = await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name='answer', id='call-1')],
      {'answer': FunctionTool(answer)},
  )

  assert event is not None
  fr = event.get_function_responses()[0]
  assert fr.response == {'orig': 0, 'p': 1, 'a1': 2, 'a2': 3}
  assert seen == [
      {'orig': 0, 'p': 1},
      {'orig': 0, 'p': 1, 'a1': 2},
  ]


@pytest.mark.asyncio
async def test_plain_dict_after_tool_plugin_skips_agent_callbacks() -> None:
  agent_called = False

  def _agent_cb(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> dict[str, Any]:
    nonlocal agent_called
    del tool, args, tool_context, tool_response
    agent_called = True
    return {'answer': 'from agent'}

  def answer() -> dict[str, str]:
    return {'answer': 'from tool'}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(name='test_agent', after_tool_callback=_agent_cb),
      plugins=[_ReplaceAfterToolPlugin(name='replace_plugin')],
  )

  event = await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name='answer', id='call-1')],
      {'answer': FunctionTool(answer)},
  )

  assert event is not None
  assert event.get_function_responses()[0].response == {
      'answer': 'from a plugin'
  }
  assert not agent_called


@pytest.mark.asyncio
async def test_chained_agent_after_tool_callback_forwards_to_agent_observer() -> (
    None
):
  seen: list[tuple[str, dict[str, Any]]] = []

  def _agent_chain(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> ChainedToolResult:
    del tool, args, tool_context
    seen.append(('agent_chain', dict(tool_response)))
    return ChainedToolResult({**tool_response, 'step': 1})

  def _agent_observer(
      tool: BaseTool,
      args: dict[str, Any],
      tool_context: ToolContext,
      tool_response: dict[str, Any],
  ) -> None:
    del tool, args, tool_context
    seen.append(('agent_observer', dict(tool_response)))
    return None

  def answer() -> dict[str, Any]:
    return {'orig': 0}

  invocation_context = await testing_utils.create_invocation_context(
      LlmAgent(
          name='test_agent',
          after_tool_callback=[_agent_chain, _agent_observer],
      ),
  )

  event = await functions.handle_function_call_list_async(
      invocation_context,
      [types.FunctionCall(name='answer', id='call-1')],
      {'answer': FunctionTool(answer)},
  )

  assert event is not None
  assert event.get_function_responses()[0].response == {'orig': 0, 'step': 1}
  assert seen == [
      ('agent_chain', {'orig': 0}),
      ('agent_observer', {'orig': 0, 'step': 1}),
  ]
