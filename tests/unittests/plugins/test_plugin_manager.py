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
from unittest.mock import AsyncMock
from unittest.mock import Mock

from google.adk.agents import CallbackInfo
from google.adk.agents import CallbackType
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import ChainedToolResult
from google.adk.plugins.base_plugin import BasePlugin
# Assume the following path to your modules
# You might need to adjust this based on your project structure.
from google.adk.plugins.plugin_manager import PluginCallbackName
from google.adk.plugins.plugin_manager import PluginManager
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


@pytest.mark.asyncio
async def test_after_tool_callback_chains_transformed_results_to_observer():
  """ChainedToolResult updates result and continues to remaining plugins."""
  seen_results: list[tuple[str, dict[str, object]]] = []

  class _TransformPlugin(BasePlugin):

    def __init__(self, name: str, key: str, value: object):
      super().__init__(name)
      self._key = key
      self._value = value

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context
      seen_results.append((self.name, dict(result)))
      return ChainedToolResult({**result, self._key: self._value})

  class _ObserverPlugin(BasePlugin):

    def __init__(self, name: str):
      super().__init__(name)
      self.callback_info: CallbackInfo | None = None

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args
      seen_results.append((self.name, dict(result)))
      self.callback_info = tool_context.callback_info
      return None

  observer = _ObserverPlugin(name="observer")
  manager = PluginManager(
      plugins=[
          _TransformPlugin("clip", "clipped", True),
          _TransformPlugin("redact", "redacted", True),
          observer,
      ]
  )
  mock_invocation_context = Mock()
  mock_invocation_context.session.state = {}
  mock_invocation_context._state_schema = None
  tool_context = CallbackContext(mock_invocation_context)

  result = await manager.run_after_tool_callback(
      tool=Mock(),
      tool_args={},
      tool_context=tool_context,
      result={"raw": "secret"},
  )

  expected = {"raw": "secret", "clipped": True, "redacted": True}
  assert result == ChainedToolResult(expected)
  assert seen_results == [
      ("clip", {"raw": "secret"}),
      ("redact", {"raw": "secret", "clipped": True}),
      ("observer", expected),
  ]
  assert observer.callback_info == CallbackInfo(type=CallbackType.AFTER_TOOL)


@pytest.mark.asyncio
async def test_after_tool_callback_plain_dict_short_circuits_after_chained():
  """Returning a plain dict after ChainedToolResult still exits early."""
  called: list[str] = []

  class _ChainPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context
      called.append(self.name)
      return ChainedToolResult({**result, "chained": True})

  class _StopPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context
      called.append(self.name)
      return {"stopped": True, "saw_chained": result.get("chained")}

  class _NeverCalledPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context, result
      called.append(self.name)
      return None

  manager = PluginManager(
      plugins=[
          _ChainPlugin("chain"),
          _StopPlugin("stop"),
          _NeverCalledPlugin("after"),
      ]
  )
  result = await manager.run_after_tool_callback(
      tool=Mock(),
      tool_args={},
      tool_context=Mock(),
      result={"initial": True},
  )

  assert result == {"stopped": True, "saw_chained": True}
  assert called == ["chain", "stop"]


@pytest.mark.asyncio
async def test_after_tool_callback_wraps_exception_after_chained():
  """Exceptions in downstream plugins after ChainedToolResult remain wrapped."""

  class _ChainPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context
      return ChainedToolResult({**result, "step": 1})

  class _BoomPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context, result
      raise ValueError("downstream boom")

  manager = PluginManager(plugins=[_ChainPlugin("chain"), _BoomPlugin("boom")])
  with pytest.raises(
      RuntimeError,
      match=(
          "Error in plugin 'boom' during 'after_tool_callback' callback:"
          " downstream boom"
      ),
  ):
    await manager.run_after_tool_callback(
        tool=Mock(),
        tool_args={},
        tool_context=Mock(),
        result={"raw": True},
    )


def test_chained_tool_result_validates_dict_payload():
  """ChainedToolResult accepts plain dicts and rejects non-dict/nested inputs."""
  empty = ChainedToolResult({})
  populated = ChainedToolResult({"a": 1})
  assert empty.result == {}
  assert populated.result == {"a": 1}
  assert not hasattr(populated, "__dict__")
  with pytest.raises(AttributeError):
    populated.result = {"b": 2}  # type: ignore[misc]

  for invalid in (None, ChainedToolResult({"a": 1}), ["a"], "text", 123):
    with pytest.raises(
        TypeError, match=r"ChainedToolResult\.result must be a dict"
    ):
      ChainedToolResult(invalid)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_after_tool_callback_handles_none_tool_context():
  """run_after_tool_callback guards _callback_scope when tool_context is None."""
  seen: list[tuple[str, dict[str, object]]] = []

  class _ChainPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context
      seen.append((self.name, dict(result)))
      return ChainedToolResult({**result, "chained": True})

  class _ObserverPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context
      seen.append((self.name, dict(result)))
      return None

  class _StopPlugin(BasePlugin):

    async def after_tool_callback(
        self, *, tool, tool_args, tool_context, result
    ):
      del tool, tool_args, tool_context
      seen.append((self.name, dict(result)))
      return {"stopped": True}

  chain_manager = PluginManager(
      plugins=[_ChainPlugin("chain"), _ObserverPlugin("observer")]
  )
  chained = await chain_manager.run_after_tool_callback(
      tool=Mock(),
      tool_args={},
      tool_context=None,  # type: ignore[arg-type]
      result={"raw": True},
  )
  assert chained == ChainedToolResult({"raw": True, "chained": True})
  assert seen == [
      ("chain", {"raw": True}),
      ("observer", {"raw": True, "chained": True}),
  ]

  seen.clear()
  stop_manager = PluginManager(
      plugins=[
          _ChainPlugin("chain"),
          _StopPlugin("stop"),
          _ObserverPlugin("never"),
      ]
  )
  stopped = await stop_manager.run_after_tool_callback(
      tool=Mock(),
      tool_args={},
      tool_context=None,  # type: ignore[arg-type]
      result={"raw": True},
  )
  assert stopped == {"stopped": True}
  assert seen == [
      ("chain", {"raw": True}),
      ("stop", {"raw": True, "chained": True}),
  ]
