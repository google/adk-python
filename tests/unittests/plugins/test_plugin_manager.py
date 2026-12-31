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

"""Unit tests for the PluginManager."""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncGenerator
from unittest.mock import AsyncMock
from unittest.mock import Mock

from google.adk.agents import CallbackInfo
from google.adk.agents import CallbackType
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps.app import App
from google.adk.events.event import Event
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
# Assume the following path to your modules
# You might need to adjust this based on your project structure.
from google.adk.plugins.plugin_manager import PluginCallbackName
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.runners import InMemoryRunner
from google.genai import types
import pytest


# A helper class to use in tests instead of mocks.
# This makes tests more explicit and easier to debug.
class TestPlugin(BasePlugin):
  __test__ = False
  """
  A test plugin that can be configured to return specific values or raise
  exceptions for any callback, and it logs which callbacks were invoked.
  """

  def __init__(self, name: str):
    super().__init__(name)
    # A log to track the names of callbacks that have been called.
    self.call_log: list[PluginCallbackName] = []
    # A map to configure return values for specific callbacks.
    self.return_values: dict[PluginCallbackName, any] = {}
    # A map to configure exceptions to be raised by specific callbacks.
    self.exceptions_to_raise: dict[PluginCallbackName, Exception] = {}
    self.callback_info_log: list[
        tuple[PluginCallbackName, CallbackInfo | None]
    ] = []

  async def _handle_callback(self, name: PluginCallbackName, **kwargs):
    """Generic handler for all callback methods."""
    self.call_log.append(name)
    callback_context = kwargs.get("callback_context")
    if callback_context is None:
      callback_context = kwargs.get("tool_context")
    if callback_context is not None:
      self.callback_info_log.append((name, callback_context.callback_info))
    if name in self.exceptions_to_raise:
      raise self.exceptions_to_raise[name]
    return self.return_values.get(name)

  # Implement all callback methods from the BasePlugin interface.
  async def on_user_message_callback(self, **kwargs):
    return await self._handle_callback("on_user_message_callback", **kwargs)

  async def before_run_callback(self, **kwargs):
    return await self._handle_callback("before_run_callback", **kwargs)

  async def after_run_callback(self, **kwargs):
    return await self._handle_callback("after_run_callback", **kwargs)

  async def on_event_callback(self, **kwargs):
    return await self._handle_callback("on_event_callback", **kwargs)

  async def before_agent_callback(self, **kwargs):
    return await self._handle_callback("before_agent_callback", **kwargs)

  async def after_agent_callback(self, **kwargs):
    return await self._handle_callback("after_agent_callback", **kwargs)

  async def before_tool_callback(self, **kwargs):
    return await self._handle_callback("before_tool_callback", **kwargs)

  async def after_tool_callback(self, **kwargs):
    return await self._handle_callback("after_tool_callback", **kwargs)

  async def on_tool_error_callback(self, **kwargs):
    return await self._handle_callback("on_tool_error_callback", **kwargs)

  async def before_model_callback(self, **kwargs):
    return await self._handle_callback("before_model_callback", **kwargs)

  async def after_model_callback(self, **kwargs):
    return await self._handle_callback("after_model_callback", **kwargs)

  async def on_model_error_callback(self, **kwargs):
    return await self._handle_callback("on_model_error_callback", **kwargs)

  async def on_agent_error_callback(self, **kwargs):
    return await self._handle_callback("on_agent_error_callback", **kwargs)

  async def on_run_error_callback(self, **kwargs):
    return await self._handle_callback("on_run_error_callback", **kwargs)


@pytest.fixture
def service() -> PluginManager:
  """Provides a clean PluginManager instance for each test."""
  return PluginManager()


@pytest.fixture
def plugin1() -> TestPlugin:
  """Provides a clean instance of our test plugin named 'plugin1'."""
  return TestPlugin(name="plugin1")


@pytest.fixture
def plugin2() -> TestPlugin:
  """Provides a clean instance of our test plugin named 'plugin2'."""
  return TestPlugin(name="plugin2")


def test_register_and_get_plugin(service: PluginManager, plugin1: TestPlugin):
  """Tests successful registration and retrieval of a plugin."""
  service.register_plugin(plugin1)

  assert len(service.plugins) == 1
  assert service.plugins[0] is plugin1
  assert service.get_plugin("plugin1") is plugin1


def test_register_duplicate_plugin_name_raises_value_error(
    service: PluginManager, plugin1: TestPlugin
):
  """Tests that registering a plugin with a duplicate name raises an error."""
  plugin1_duplicate = TestPlugin(name="plugin1")
  service.register_plugin(plugin1)

  with pytest.raises(
      ValueError, match="Plugin with name 'plugin1' already registered."
  ):
    service.register_plugin(plugin1_duplicate)


@pytest.mark.asyncio
async def test_early_exit_stops_subsequent_plugins(
    service: PluginManager, plugin1: TestPlugin, plugin2: TestPlugin
):
  """Tests the core "early exit" logic: if a plugin returns a value,

  subsequent plugins for that callback should not be executed.
  """
  # Configure plugin1 to return a value, simulating a cache hit.
  mock_response = Mock(spec=LlmResponse)
  plugin1.return_values["before_run_callback"] = mock_response

  service.register_plugin(plugin1)
  service.register_plugin(plugin2)

  # Execute the callback chain.
  result = await service.run_before_run_callback(invocation_context=Mock())

  # Assert that the final result is the one returned by the first plugin.
  assert result is mock_response
  # Assert that the first plugin was called.
  assert "before_run_callback" in plugin1.call_log
  # CRITICAL: Assert that the second plugin was never called.
  assert "before_run_callback" not in plugin2.call_log


@pytest.mark.asyncio
async def test_normal_flow_all_plugins_are_called(
    service: PluginManager, plugin1: TestPlugin, plugin2: TestPlugin
):
  """Tests that if no plugin returns a value, all plugins in the chain

  are executed in order.
  """
  # By default, plugins are configured to return None.
  service.register_plugin(plugin1)
  service.register_plugin(plugin2)

  result = await service.run_before_run_callback(invocation_context=Mock())

  # The final result should be None as no plugin interrupted the flow.
  assert result is None
  # Both plugins must have been called.
  assert "before_run_callback" in plugin1.call_log
  assert "before_run_callback" in plugin2.call_log


@pytest.mark.asyncio
async def test_plugin_exception_is_wrapped_in_runtime_error(
    service: PluginManager, plugin1: TestPlugin
):
  """Tests that if a plugin callback raises an exception, the PluginManager

  catches it and raises a descriptive RuntimeError.
  """
  # Configure the plugin to raise an error during a specific callback.
  original_exception = ValueError("Something went wrong inside the plugin!")
  plugin1.exceptions_to_raise["before_run_callback"] = original_exception
  service.register_plugin(plugin1)

  with pytest.raises(RuntimeError) as excinfo:
    await service.run_before_run_callback(invocation_context=Mock())

  # Check that the error message is informative.
  assert "Error in plugin 'plugin1'" in str(excinfo.value)
  assert "before_run_callback" in str(excinfo.value)
  # Check that the original exception is chained for better tracebacks.
  assert excinfo.value.__cause__ is original_exception


@pytest.mark.asyncio
async def test_all_callbacks_are_supported(
    service: PluginManager, plugin1: TestPlugin
):
  """Tests that all callbacks defined in the BasePlugin interface are supported

  by the PluginManager.
  """
  service.register_plugin(plugin1)
  mock_context = Mock()
  mock_user_message = Mock()
  mock_invocation_context = Mock()
  mock_invocation_context.session.state = {}
  mock_invocation_context._state_schema = None
  callback_context = CallbackContext(mock_invocation_context)

  # Test all callbacks
  await service.run_on_user_message_callback(
      user_message=mock_user_message, invocation_context=mock_context
  )
  await service.run_before_run_callback(invocation_context=mock_context)
  await service.run_after_run_callback(invocation_context=mock_context)
  await service.run_on_event_callback(
      invocation_context=mock_context, event=mock_context
  )
  await service.run_before_agent_callback(
      agent=mock_context, callback_context=callback_context
  )
  await service.run_after_agent_callback(
      agent=mock_context, callback_context=callback_context
  )
  await service.run_before_tool_callback(
      tool=mock_context, tool_args={}, tool_context=callback_context
  )
  await service.run_after_tool_callback(
      tool=mock_context, tool_args={}, tool_context=callback_context, result={}
  )
  await service.run_on_tool_error_callback(
      tool=mock_context,
      tool_args={},
      tool_context=callback_context,
      error=mock_context,
  )
  await service.run_before_model_callback(
      callback_context=callback_context, llm_request=mock_context
  )
  await service.run_after_model_callback(
      callback_context=callback_context, llm_response=mock_context
  )
  await service.run_on_model_error_callback(
      callback_context=callback_context,
      llm_request=mock_context,
      error=mock_context,
  )
  await service.run_on_agent_error_callback(
      agent=mock_context,
      callback_context=callback_context,
      error=mock_context,
  )
  await service.run_on_run_error_callback(
      invocation_context=mock_context,
      error=mock_context,
  )

  # Verify all callbacks were logged
  expected_callbacks = [
      "on_user_message_callback",
      "before_run_callback",
      "after_run_callback",
      "on_event_callback",
      "before_agent_callback",
      "after_agent_callback",
      "before_tool_callback",
      "after_tool_callback",
      "on_tool_error_callback",
      "before_model_callback",
      "after_model_callback",
      "on_model_error_callback",
      "on_agent_error_callback",
      "on_run_error_callback",
  ]
  assert set(plugin1.call_log) == set(expected_callbacks)
  assert plugin1.callback_info_log == [
      (
          f"{callback_type.value}_callback",
          CallbackInfo(type=callback_type),
      )
      for callback_type in (
          CallbackType.BEFORE_AGENT,
          CallbackType.AFTER_AGENT,
          CallbackType.BEFORE_TOOL,
          CallbackType.AFTER_TOOL,
          CallbackType.ON_TOOL_ERROR,
          CallbackType.BEFORE_MODEL,
          CallbackType.AFTER_MODEL,
          CallbackType.ON_MODEL_ERROR,
          CallbackType.ON_AGENT_ERROR,
      )
  ]


@pytest.mark.asyncio
async def test_plugin_callback_receives_current_callback_info():
  """Callback info names the active plugin callback type only while it runs."""

  class _RecordingPlugin(BasePlugin):

    def __init__(self) -> None:
      super().__init__(name="recording_plugin")
      self.callback_info: CallbackInfo | None = None

    async def before_model_callback(
        self, *, callback_context, llm_request
    ) -> None:
      self.callback_info = callback_context.callback_info

  invocation_context = Mock()
  invocation_context.session.state = {}
  invocation_context._state_schema = None
  callback_context = CallbackContext(invocation_context)
  plugin = _RecordingPlugin()
  service = PluginManager(plugins=[plugin])

  assert callback_context.callback_info is None

  await service.run_before_model_callback(
      callback_context=callback_context,
      llm_request=Mock(),
  )

  assert plugin.callback_info == CallbackInfo(type=CallbackType.BEFORE_MODEL)
  assert callback_context.callback_info is None


@pytest.mark.asyncio
async def test_concurrent_plugin_callbacks_keep_callback_info_isolated():
  """Concurrent callbacks with separate contexts see only their own type."""
  model_started = asyncio.Event()
  tool_started = asyncio.Event()
  model_observed = asyncio.Event()
  observations = []

  class _ConcurrentPlugin(BasePlugin):

    async def before_model_callback(
        self, *, callback_context, llm_request
    ) -> None:
      model_started.set()
      await tool_started.wait()
      observations.append(callback_context.callback_info.type)
      model_observed.set()

    async def before_tool_callback(
        self, *, tool, tool_args, tool_context
    ) -> None:
      await model_started.wait()
      tool_started.set()
      await model_observed.wait()
      observations.append(tool_context.callback_info.type)

  invocation_context = Mock()
  invocation_context.session.state = {}
  invocation_context._state_schema = None
  model_callback_context = CallbackContext(invocation_context)
  tool_callback_context = CallbackContext(invocation_context)
  service = PluginManager(plugins=[_ConcurrentPlugin("concurrent_plugin")])

  await asyncio.gather(
      service.run_before_model_callback(
          callback_context=model_callback_context,
          llm_request=Mock(),
      ),
      service.run_before_tool_callback(
          tool=Mock(),
          tool_args={},
          tool_context=tool_callback_context,
      ),
  )

  assert observations == [
      CallbackType.BEFORE_MODEL,
      CallbackType.BEFORE_TOOL,
  ]
  assert model_callback_context.callback_info is None
  assert tool_callback_context.callback_info is None


@pytest.mark.asyncio
async def test_unmapped_plugin_callbacks_fall_back_to_nullcontext():
  """Unmapped plugin callback names fall back to nullcontext()."""
  observed_infos: list[CallbackInfo | None] = []

  class _CustomPlugin(BasePlugin):

    async def custom_callback(self, *, callback_context) -> None:
      observed_infos.append(callback_context.callback_info)

    async def custom_notification_callback(self, *, callback_context) -> None:
      observed_infos.append(callback_context.callback_info)

  invocation_context = Mock()
  invocation_context.session.state = {}
  invocation_context._state_schema = None
  callback_context = CallbackContext(invocation_context)
  service = PluginManager(plugins=[_CustomPlugin("custom_plugin")])

  await service._run_callbacks(
      "custom_callback",  # type: ignore[arg-type]
      callback_context=callback_context,
  )
  await service._run_notification_callbacks(
      "custom_notification_callback",  # type: ignore[arg-type]
      callback_context=callback_context,
  )

  assert observed_infos == [None, None]
  assert callback_context.callback_info is None


@pytest.mark.asyncio
async def test_close_calls_plugin_close(
    service: PluginManager, plugin1: TestPlugin
):
  """Tests that close calls the close method on registered plugins."""
  plugin1.close = AsyncMock()
  service.register_plugin(plugin1)

  await service.close()

  plugin1.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_raises_runtime_error_on_plugin_exception(
    service: PluginManager, plugin1: TestPlugin
):
  """Tests that close raises a RuntimeError if a plugin's close fails."""
  plugin1.close = AsyncMock(side_effect=ValueError("Shutdown error"))
  service.register_plugin(plugin1)

  with pytest.raises(
      RuntimeError, match="Failed to close plugins: 'plugin1': ValueError"
  ):
    await service.close()

  plugin1.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_closes_remaining_plugins_and_reraises_cancellation():
  """Tests that cancellation propagates only after all plugins are closed."""
  plugins = [TestPlugin(name=f"plugin{i}") for i in range(1, 4)]
  for plugin in plugins:
    plugin.close = AsyncMock()
  plugins[1].close = AsyncMock(side_effect=asyncio.CancelledError())
  service = PluginManager(plugins=plugins)

  with pytest.raises(asyncio.CancelledError):
    await service.close()

  for plugin in plugins:
    plugin.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_closes_remaining_plugins_when_task_is_cancelled():
  """Tests that a real task cancellation still closes the remaining plugins."""
  started = asyncio.Event()

  async def blocking_close():
    started.set()
    await asyncio.sleep(10)

  plugins = [TestPlugin(name=f"plugin{i}") for i in range(1, 4)]
  plugins[0].close = AsyncMock()
  plugins[1].close = blocking_close
  plugins[2].close = AsyncMock()
  service = PluginManager(plugins=plugins)
  task = asyncio.create_task(service.close())
  await started.wait()

  task.cancel()

  with pytest.raises(asyncio.CancelledError):
    await task

  plugins[0].close.assert_awaited_once()
  plugins[2].close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_closes_remaining_plugins_after_plugin_error():
  """Tests that a failing plugin does not stop the remaining ones closing."""
  plugins = [TestPlugin(name=f"plugin{i}") for i in range(1, 4)]
  for plugin in plugins:
    plugin.close = AsyncMock()
  plugins[1].close = AsyncMock(side_effect=ValueError("Shutdown error"))
  service = PluginManager(plugins=plugins)

  with pytest.raises(RuntimeError, match="'plugin2': ValueError"):
    await service.close()

  for plugin in plugins:
    plugin.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_close_with_timeout(plugin1: TestPlugin):
  """Tests that close respects the timeout and raises on failure."""
  service = PluginManager(close_timeout=0.1)

  async def slow_close():
    await asyncio.sleep(0.2)

  plugin1.close = slow_close
  service.register_plugin(plugin1)

  with pytest.raises(RuntimeError) as excinfo:
    await service.close()

  assert "Failed to close plugins: 'plugin1': TimeoutError" in str(
      excinfo.value
  )


@pytest.mark.asyncio
async def test_close_is_noop_after_set_skip_closing_plugins(
    plugin1: TestPlugin,
):
  """Tests that close is a no-op after set_skip_closing_plugins(True)."""
  plugin1.close = AsyncMock()
  service = PluginManager(plugins=[plugin1])
  service.set_skip_closing_plugins(True)

  await service.close()

  plugin1.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_set_skip_closing_plugins_bypasses_close_timeout(
    plugin1: TestPlugin,
):
  """Tests that set_skip_closing_plugins(True) bypasses close timeout."""

  async def slow_close():
    await asyncio.sleep(10)  # Would otherwise time out.

  plugin1.close = slow_close
  service = PluginManager(plugins=[plugin1], close_timeout=0.01)
  service.set_skip_closing_plugins(True)

  # Should return immediately without raising.
  await service.close()


@pytest.mark.asyncio
async def test_set_skip_closing_plugins_false_reverts_to_closing(
    plugin1: TestPlugin,
):
  """Tests that set_skip_closing_plugins(False) re-enables closing."""
  plugin1.close = AsyncMock()
  service = PluginManager(plugins=[plugin1])
  service.set_skip_closing_plugins(True)
  service.set_skip_closing_plugins(False)

  await service.close()

  plugin1.close.assert_awaited_once()


class _ParentPolicyError(Exception):
  """Base domain exception for passthrough tests."""


class _ChildPolicyError(_ParentPolicyError):
  """Subclass domain exception for passthrough tests."""


class _UnrelatedError(Exception):
  """Non-passthrough exception for passthrough tests."""


class _PassthroughPlugin(TestPlugin):
  """Plugin declaring _ParentPolicyError as a passthrough exception."""

  passthrough_exceptions = (_ParentPolicyError,)


class _NoOpAgent(BaseAgent):
  """Minimal offline agent that yields a single text event without LLM calls."""

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=types.Content(parts=[types.Part(text="ok")]),
    )


@pytest.mark.asyncio
async def test_default_passthrough_exceptions_wraps_and_logs_error(
    service: PluginManager,
    plugin1: TestPlugin,
    caplog: pytest.LogCaptureFixture,
):
  """Default empty passthrough_exceptions wraps in RuntimeError and logs ERROR."""
  assert BasePlugin.passthrough_exceptions == ()
  assert plugin1.passthrough_exceptions == ()

  original_exception = _ParentPolicyError("policy denied")
  plugin1.exceptions_to_raise["before_run_callback"] = original_exception
  service.register_plugin(plugin1)

  with caplog.at_level(logging.ERROR, logger="google_adk"):
    with pytest.raises(RuntimeError) as excinfo:
      await service.run_before_run_callback(invocation_context=Mock())

  assert excinfo.value.__cause__ is original_exception
  assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_passthrough_exact_exception_reraises_directly_without_error_log(
    service: PluginManager,
    caplog: pytest.LogCaptureFixture,
):
  """Exact class match re-raises the original exception without ERROR logs."""
  plugin = _PassthroughPlugin(name="passthrough_plugin")
  original_exception = _ParentPolicyError("denied by policy")
  plugin.exceptions_to_raise["before_run_callback"] = original_exception
  service.register_plugin(plugin)

  with caplog.at_level(logging.DEBUG, logger="google_adk"):
    with pytest.raises(_ParentPolicyError) as excinfo:
      await service.run_before_run_callback(invocation_context=Mock())

  assert excinfo.value is original_exception
  assert not any(record.levelno >= logging.ERROR for record in caplog.records)
  assert any(
      record.levelno == logging.DEBUG
      and "passthrough_plugin" in record.getMessage()
      and "_ParentPolicyError" in record.getMessage()
      and "before_run_callback" in record.getMessage()
      for record in caplog.records
  )


@pytest.mark.asyncio
async def test_passthrough_subclass_exception_reraises_directly(
    service: PluginManager,
    caplog: pytest.LogCaptureFixture,
):
  """Subclasses of declared passthrough_exceptions are re-raised directly."""
  plugin = _PassthroughPlugin(name="passthrough_plugin")
  original_exception = _ChildPolicyError("child policy denied")
  plugin.exceptions_to_raise["before_tool_callback"] = original_exception
  service.register_plugin(plugin)

  with caplog.at_level(logging.ERROR, logger="google_adk"):
    with pytest.raises(_ChildPolicyError) as excinfo:
      await service.run_before_tool_callback(
          tool=Mock(), tool_args={}, tool_context=Mock()
      )

  assert excinfo.value is original_exception
  assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_passthrough_instance_level_override(
    service: PluginManager,
    plugin1: TestPlugin,
    caplog: pytest.LogCaptureFixture,
):
  """Instance-level passthrough_exceptions works identically to class-level."""
  plugin1.passthrough_exceptions = (_ParentPolicyError,)
  original_exception = _ParentPolicyError("instance override denied")
  plugin1.exceptions_to_raise["before_run_callback"] = original_exception
  service.register_plugin(plugin1)

  with caplog.at_level(logging.ERROR, logger="google_adk"):
    with pytest.raises(_ParentPolicyError) as excinfo:
      await service.run_before_run_callback(invocation_context=Mock())

  assert excinfo.value is original_exception
  assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_non_matching_exception_still_wrapped_and_logged(
    service: PluginManager,
    caplog: pytest.LogCaptureFixture,
):
  """Non-matching exceptions on a passthrough plugin remain wrapped."""
  plugin = _PassthroughPlugin(name="passthrough_plugin")
  original_exception = _UnrelatedError("unexpected internal bug")
  plugin.exceptions_to_raise["before_run_callback"] = original_exception
  service.register_plugin(plugin)

  with caplog.at_level(logging.ERROR, logger="google_adk"):
    with pytest.raises(RuntimeError) as excinfo:
      await service.run_before_run_callback(invocation_context=Mock())

  assert excinfo.value.__cause__ is original_exception
  assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_passthrough_exception_halts_subsequent_plugins(
    service: PluginManager,
    plugin2: TestPlugin,
):
  """When plugin 1 raises a passthrough exception, plugin 2 is not invoked."""
  plugin1 = _PassthroughPlugin(name="passthrough_plugin")
  original_exception = _ParentPolicyError("halt chain")
  plugin1.exceptions_to_raise["before_run_callback"] = original_exception

  service.register_plugin(plugin1)
  service.register_plugin(plugin2)

  with pytest.raises(_ParentPolicyError) as excinfo:
    await service.run_before_run_callback(invocation_context=Mock())

  assert excinfo.value is original_exception
  assert "before_run_callback" in plugin1.call_log
  assert "before_run_callback" not in plugin2.call_log


@pytest.mark.parametrize(
    "invalid_value",
    [
        _ParentPolicyError,
        [_ParentPolicyError],
        {_ParentPolicyError},
        (BaseException,),
        (KeyboardInterrupt,),
        ("not_an_exception",),
        (int,),
        (_ParentPolicyError, "bad_entry"),
    ],
)
def test_invalid_class_passthrough_exceptions_raises_type_error(invalid_value):
  """Declaring invalid passthrough_exceptions fails fast at class definition."""
  with pytest.raises(TypeError, match="passthrough_exceptions"):

    class _InvalidPlugin(BasePlugin):
      passthrough_exceptions = invalid_value  # type: ignore[assignment]


@pytest.mark.parametrize(
    "invalid_tuple",
    [
        (BaseException,),
        ("not_an_exception",),
        (int,),
        (_ParentPolicyError, 123),
    ],
)
@pytest.mark.asyncio
async def test_invalid_instance_passthrough_tuple_raises_type_error(
    service: PluginManager,
    plugin1: TestPlugin,
    invalid_tuple: tuple[object, ...],
):
  """Invalid entries in an instance-assigned tuple raise TypeError."""
  plugin1.passthrough_exceptions = invalid_tuple  # type: ignore[assignment]
  plugin1.exceptions_to_raise["before_run_callback"] = _ParentPolicyError(
      "boom"
  )
  service.register_plugin(plugin1)

  with pytest.raises(TypeError, match="passthrough_exceptions"):
    await service.run_before_run_callback(invocation_context=Mock())


@pytest.mark.parametrize(
    "override",
    [
        _ParentPolicyError,
        [_ParentPolicyError],
    ],
)
@pytest.mark.asyncio
async def test_non_tuple_instance_passthrough_falls_back_to_wrapping(
    service: PluginManager,
    plugin1: TestPlugin,
    caplog: pytest.LogCaptureFixture,
    override: object,
):
  """Non-tuple instance overrides fall back to default RuntimeError wrapping."""
  plugin1.passthrough_exceptions = override  # type: ignore[assignment]
  original_exception = _ParentPolicyError("non-tuple override")
  plugin1.exceptions_to_raise["before_run_callback"] = original_exception
  service.register_plugin(plugin1)

  with caplog.at_level(logging.ERROR, logger="google_adk"):
    with pytest.raises(RuntimeError) as excinfo:
      await service.run_before_run_callback(invocation_context=Mock())

  assert excinfo.value.__cause__ is original_exception
  assert any(record.levelno == logging.ERROR for record in caplog.records)


@pytest.mark.asyncio
async def test_mock_spec_base_plugin_wraps_exceptions_safely(
    service: PluginManager,
):
  """Mock(spec=BasePlugin) does not fail passthrough inspection."""
  mock_plugin = Mock(spec=BasePlugin)
  mock_plugin.name = "mock_plugin"
  original_exception = ValueError("mock failure")
  mock_plugin.before_run_callback = AsyncMock(side_effect=original_exception)
  service.register_plugin(mock_plugin)

  with pytest.raises(RuntimeError) as excinfo:
    await service.run_before_run_callback(invocation_context=Mock())

  assert excinfo.value.__cause__ is original_exception


@pytest.mark.asyncio
async def test_notification_callbacks_remain_best_effort_with_passthrough(
    service: PluginManager,
    plugin2: TestPlugin,
    caplog: pytest.LogCaptureFixture,
):
  """Notification callbacks stay best-effort even for passthrough exceptions."""
  plugin1 = _PassthroughPlugin(name="passthrough_plugin")
  plugin1.exceptions_to_raise["on_agent_error_callback"] = _ParentPolicyError(
      "agent error hook failed"
  )
  plugin1.exceptions_to_raise["on_run_error_callback"] = _ParentPolicyError(
      "run error hook failed"
  )

  service.register_plugin(plugin1)
  service.register_plugin(plugin2)

  with caplog.at_level(logging.ERROR, logger="google_adk"):
    await service.run_on_agent_error_callback(
        agent=Mock(), callback_context=Mock(), error=RuntimeError("agent boom")
    )
    await service.run_on_run_error_callback(
        invocation_context=Mock(), error=RuntimeError("run boom")
    )

  assert "on_agent_error_callback" in plugin2.call_log
  assert "on_run_error_callback" in plugin2.call_log
  error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
  assert len(error_records) == 2


@pytest.mark.asyncio
async def test_close_behavior_unchanged_with_passthrough_exceptions():
  """close() still aggregates failures into RuntimeError for passthrough types."""
  plugin = _PassthroughPlugin(name="passthrough_plugin")
  plugin.close = AsyncMock(side_effect=_ParentPolicyError("close failed"))
  service = PluginManager(plugins=[plugin])

  with pytest.raises(
      RuntimeError,
      match="Failed to close plugins: 'passthrough_plugin': _ParentPolicyError",
  ):
    await service.close()


@pytest.mark.asyncio
async def test_e2e_in_memory_runner_propagates_passthrough_exception():
  """End-to-end: InMemoryRunner surfaces unwrapped passthrough exceptions."""
  expected_error = _ParentPolicyError("approval required before run")
  observed_run_errors: list[Exception] = []

  class _GuardPlugin(BasePlugin):
    passthrough_exceptions = (_ParentPolicyError,)

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
      raise expected_error

  class _RunErrorRecorder(BasePlugin):

    async def on_run_error_callback(
        self, *, invocation_context: InvocationContext, error: Exception
    ) -> None:
      observed_run_errors.append(error)

  app = App(
      name="passthrough_test_app",
      root_agent=_NoOpAgent(name="noop_agent"),
      plugins=[
          _GuardPlugin(name="guard_plugin"),
          _RunErrorRecorder(name="error_recorder"),
      ],
  )
  runner = InMemoryRunner(app=app)
  session = await runner.session_service.create_session(
      app_name="passthrough_test_app", user_id="test_user"
  )

  with pytest.raises(_ParentPolicyError) as excinfo:
    _ = [
        event
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
        )
    ]

  assert excinfo.value is expected_error
  assert observed_run_errors == [expected_error]
