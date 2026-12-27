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

import asyncio
import dataclasses
import datetime
from enum import Enum
import functools
import inspect
import logging
import sys
from types import MethodType
from types import ModuleType
from typing import Annotated
from typing import Any
from typing import Callable
from typing import Optional
from typing import Union
from unittest import mock
from unittest.mock import MagicMock

from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.models.llm_request import LlmRequest
from google.adk.sessions.session import Session
from google.adk.tools.function_tool import _build_declaration_cached
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.adk.tools.tool_context import ToolContext
from google.adk.utils._sync_runner import use_sync_callable_runner
import pydantic
import pytest


@pytest.fixture
def mock_tool_context() -> ToolContext:
  """Fixture that provides a mock ToolContext for testing."""
  mock_invocation_context = MagicMock(spec=InvocationContext)
  mock_invocation_context._state_schema = None
  mock_invocation_context.session = MagicMock(spec=Session)
  mock_invocation_context.session.state = MagicMock()
  return ToolContext(invocation_context=mock_invocation_context)


def function_for_testing_with_no_args():
  """Function for testing with no args."""
  pass


async def async_function_for_testing_with_1_arg_and_tool_context(
    arg1, tool_context
):
  """Async function for testing with 1 arg and tool context."""
  assert arg1
  assert tool_context
  return arg1


async def async_function_for_testing_with_2_arg_and_no_tool_context(arg1, arg2):
  """Async function for testing with 2 args and no tool context."""
  assert arg1
  assert arg2
  return arg1


class AsyncCallableWith2ArgsAndNoToolContext:

  def __init__(self):
    self.__name__ = "Async callable name"
    self.__doc__ = "Async callable doc"

  async def __call__(self, arg1, arg2):
    assert arg1
    assert arg2
    return arg1


def function_for_testing_with_1_arg_and_tool_context(arg1, tool_context):
  """Function for testing with 1 arg and tool context."""
  assert arg1
  assert tool_context
  return arg1


class AsyncCallableWith1ArgAndToolContext:

  async def __call__(self, arg1, tool_context):
    """Async call doc"""
    assert arg1
    assert tool_context
    return arg1


def function_for_testing_with_2_arg_and_no_tool_context(arg1, arg2):
  """Function for testing with 2 args and no tool context."""
  assert arg1
  assert arg2
  return arg1


async def async_function_for_testing_with_4_arg_and_no_tool_context(
    arg1, arg2, arg3, arg4
):
  """Async function for testing with 4 args."""
  pass


def function_for_testing_with_4_arg_and_no_tool_context(arg1, arg2, arg3, arg4):
  """Function for testing with 4 args."""
  pass


def function_returning_none() -> None:
  """Function for testing with no return value."""
  return None


def function_returning_empty_dict() -> dict[str, str]:
  """Function for testing with empty dict return value."""
  return {}


def test_init():
  """Test that the FunctionTool is initialized correctly."""
  tool = FunctionTool(function_for_testing_with_no_args)
  assert tool.name == "function_for_testing_with_no_args"
  assert tool.description == "Function for testing with no args."
  assert tool.func == function_for_testing_with_no_args


@pytest.mark.asyncio
async def test_function_returning_none():
  """Test that the function returns with None actually returning None."""
  tool = FunctionTool(function_returning_none)
  result = await tool.run_async(args={}, tool_context=MagicMock())
  assert result is None


@pytest.mark.asyncio
async def test_function_returning_empty_dict():
  """Test that the function returns with empty dict actually returning empty dict."""
  tool = FunctionTool(function_returning_empty_dict)
  result = await tool.run_async(args={}, tool_context=MagicMock())
  assert isinstance(result, dict)


@pytest.mark.asyncio
async def test_run_async_with_tool_context_async_func():
  """Test that run_async calls the function with tool_context when tool_context is in signature (async function)."""

  tool = FunctionTool(async_function_for_testing_with_1_arg_and_tool_context)
  args = {"arg1": "test_value_1"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1"


@pytest.mark.asyncio
async def test_run_async_with_tool_context_async_callable():
  """Test that run_async calls the callable with tool_context when tool_context is in signature (async callable)."""

  tool = FunctionTool(AsyncCallableWith1ArgAndToolContext())
  args = {"arg1": "test_value_1"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1"
  assert tool.name == "AsyncCallableWith1ArgAndToolContext"
  assert tool.description == "Async call doc"


def test_callable_declaration_uses_call_docstring():
  """The declaration carries the same __call__ docstring as tool.description."""
  tool = FunctionTool(AsyncCallableWith1ArgAndToolContext())

  llm_request = LlmRequest()
  llm_request.append_tools([tool])

  declaration = llm_request.config.tools[0].function_declarations[0]
  assert declaration.description == "Async call doc"


def test_partial_tools_do_not_shadow_each_other():
  """Partials of different functions keep their own names and docstrings."""

  def get_weather(api_key: str, city: str) -> str:
    """Returns the current weather for a city."""
    return city

  def get_forecast(api_key: str, city: str, days: int = 3) -> str:
    """Returns a forecast for a city."""
    return city

  llm_request = LlmRequest()
  llm_request.append_tools([
      FunctionTool(functools.partial(get_weather, "key")),
      FunctionTool(functools.partial(get_forecast, "key")),
  ])

  declarations = llm_request.config.tools[0].function_declarations
  assert [d.name for d in declarations] == ["get_weather", "get_forecast"]
  assert [d.description for d in declarations] == [
      "Returns the current weather for a city.",
      "Returns a forecast for a city.",
  ]
  assert list(llm_request.tools_dict) == ["get_weather", "get_forecast"]

  with temporary_feature_override(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False):
    legacy_request = LlmRequest()
    legacy_request.append_tools([
        FunctionTool(functools.partial(get_weather, "key")),
        FunctionTool(functools.partial(get_forecast, "key")),
    ])
    legacy_declarations = legacy_request.config.tools[0].function_declarations
    assert [d.name for d in legacy_declarations] == [
        "get_weather",
        "get_forecast",
    ]
    assert list(legacy_request.tools_dict) == ["get_weather", "get_forecast"]


@pytest.mark.asyncio
async def test_run_async_without_tool_context_async_func():
  """Test that run_async calls the function without tool_context when tool_context is not in signature (async function)."""
  tool = FunctionTool(async_function_for_testing_with_2_arg_and_no_tool_context)
  args = {"arg1": "test_value_1", "arg2": "test_value_2"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1"


@pytest.mark.asyncio
async def test_run_async_without_tool_context_async_callable():
  """Test that run_async calls the callable without tool_context when tool_context is not in signature (async callable)."""
  tool = FunctionTool(AsyncCallableWith2ArgsAndNoToolContext())
  args = {"arg1": "test_value_1", "arg2": "test_value_2"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1"
  assert tool.name == "Async callable name"
  assert tool.description == "Async callable doc"


@pytest.mark.asyncio
async def test_run_async_with_tool_context_sync_func():
  """Test that run_async calls the function with tool_context when tool_context is in signature (synchronous function)."""
  tool = FunctionTool(function_for_testing_with_1_arg_and_tool_context)
  args = {"arg1": "test_value_1"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1"


@pytest.mark.asyncio
async def test_run_async_without_tool_context_sync_func():
  """Test that run_async calls the function without tool_context when tool_context is not in signature (synchronous function)."""
  tool = FunctionTool(function_for_testing_with_2_arg_and_no_tool_context)
  args = {"arg1": "test_value_1", "arg2": "test_value_2"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1"


def _sync_wrapper(func: Callable[..., Any]) -> Callable[..., Any]:
  """A plain sync decorator, as commonly used for logging or retries."""

  @functools.wraps(func)
  def wrapper(*args: Any, **kwargs: Any) -> Any:
    return func(*args, **kwargs)

  return wrapper


@_sync_wrapper
async def async_function_behind_sync_wrapper(item: str) -> dict[str, Any]:
  """Async function hidden behind a sync decorator."""
  return {"item": item, "price": 3}


@pytest.mark.asyncio
async def test_run_async_awaits_async_function_behind_sync_wrapper(
    mock_tool_context: ToolContext,
) -> None:
  """Test that run_async awaits the coroutine returned by a sync wrapper."""
  tool = FunctionTool(async_function_behind_sync_wrapper)
  result = await tool.run_async(
      args={"item": "apple"}, tool_context=mock_tool_context
  )
  assert result == {"item": "apple", "price": 3}


@pytest.mark.asyncio
async def test_run_async_awaits_async_function_behind_sync_wrapper_with_runner(
    mock_tool_context: ToolContext,
) -> None:
  """Test that the coroutine is awaited when a sync callable runner is bound."""
  runner_calls: list[tuple[Callable[..., Any], dict[str, Any]]] = []

  async def run_in_thread(
      target: Callable[..., Any], args: dict[str, Any]
  ) -> Any:
    runner_calls.append((target, args))
    return await asyncio.to_thread(target, **args)

  tool = FunctionTool(async_function_behind_sync_wrapper)
  with use_sync_callable_runner(run_in_thread):
    result = await tool.run_async(
        args={"item": "apple"}, tool_context=mock_tool_context
    )
  assert runner_calls == [
      (async_function_behind_sync_wrapper, {"item": "apple"})
  ]
  assert result == {"item": "apple", "price": 3}


@pytest.mark.asyncio
async def test_run_async_1_missing_arg_sync_func():
  """Test that run_async calls the function with 1 missing arg in signature (synchronous function)."""
  tool = FunctionTool(function_for_testing_with_2_arg_and_no_tool_context)
  args = {"arg1": "test_value_1"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == {
      "error": (
          """Invoking `function_for_testing_with_2_arg_and_no_tool_context()` failed as the following mandatory input parameters are not present:
arg2
You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."""
      )
  }


@pytest.mark.asyncio
async def test_run_async_1_missing_arg_async_func():
  """Test that run_async calls the function with 1 missing arg in signature (async function)."""
  tool = FunctionTool(async_function_for_testing_with_2_arg_and_no_tool_context)
  args = {"arg2": "test_value_1"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == {
      "error": (
          """Invoking `async_function_for_testing_with_2_arg_and_no_tool_context()` failed as the following mandatory input parameters are not present:
arg1
You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."""
      )
  }


@pytest.mark.asyncio
async def test_run_async_3_missing_arg_sync_func():
  """Test that run_async calls the function with 3 missing args in signature (synchronous function)."""
  tool = FunctionTool(function_for_testing_with_4_arg_and_no_tool_context)
  args = {"arg2": "test_value_1"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == {
      "error": (
          """Invoking `function_for_testing_with_4_arg_and_no_tool_context()` failed as the following mandatory input parameters are not present:
arg1
arg3
arg4
You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."""
      )
  }


@pytest.mark.asyncio
async def test_run_async_3_missing_arg_async_func():
  """Test that run_async calls the function with 3 missing args in signature (async function)."""
  tool = FunctionTool(async_function_for_testing_with_4_arg_and_no_tool_context)
  args = {"arg3": "test_value_1"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == {
      "error": (
          """Invoking `async_function_for_testing_with_4_arg_and_no_tool_context()` failed as the following mandatory input parameters are not present:
arg1
arg2
arg4
You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."""
      )
  }


@pytest.mark.asyncio
async def test_run_async_missing_all_arg_sync_func():
  """Test that run_async calls the function with all missing args in signature (synchronous function)."""
  tool = FunctionTool(function_for_testing_with_4_arg_and_no_tool_context)
  args = {}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == {
      "error": (
          """Invoking `function_for_testing_with_4_arg_and_no_tool_context()` failed as the following mandatory input parameters are not present:
arg1
arg2
arg3
arg4
You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."""
      )
  }


@pytest.mark.asyncio
async def test_run_async_missing_all_arg_async_func():
  """Test that run_async calls the function with all missing args in signature (async function)."""
  tool = FunctionTool(async_function_for_testing_with_4_arg_and_no_tool_context)
  args = {}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == {
      "error": (
          """Invoking `async_function_for_testing_with_4_arg_and_no_tool_context()` failed as the following mandatory input parameters are not present:
arg1
arg2
arg3
arg4
You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."""
      )
  }


@pytest.mark.asyncio
async def test_run_async_with_optional_args_not_set_sync_func():
  """Test that run_async calls the function for sync function with optional args not set."""

  def func_with_optional_args(arg1, arg2=None, *, arg3, arg4=None, **kwargs):
    return f"{arg1},{arg3}"

  tool = FunctionTool(func_with_optional_args)
  args = {"arg1": "test_value_1", "arg3": "test_value_3"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1,test_value_3"


@pytest.mark.asyncio
async def test_run_async_with_optional_args_not_set_async_func():
  """Test that run_async calls the function for async function with optional args not set."""

  async def async_func_with_optional_args(
      arg1, arg2=None, *, arg3, arg4=None, **kwargs
  ):
    return f"{arg1},{arg3}"

  tool = FunctionTool(async_func_with_optional_args)
  args = {"arg1": "test_value_1", "arg3": "test_value_3"}
  result = await tool.run_async(args=args, tool_context=MagicMock())
  assert result == "test_value_1,test_value_3"


@pytest.mark.asyncio
async def test_run_async_with_unexpected_argument():
  """Test that run_async filters out unexpected arguments."""

  def sample_func(expected_arg: str):
    return {"received_arg": expected_arg}

  tool = FunctionTool(sample_func)
  mock_invocation_context = MagicMock(spec=InvocationContext)
  mock_invocation_context._state_schema = None
  mock_invocation_context.session = MagicMock(spec=Session)
  # Add the missing state attribute to the session mock
  mock_invocation_context.session.state = MagicMock()
  tool_context_mock = ToolContext(invocation_context=mock_invocation_context)

  result = await tool.run_async(
      args={"expected_arg": "hello", "parameters": "should_be_filtered"},
      tool_context=tool_context_mock,
  )
  assert result == {"received_arg": "hello"}


@pytest.mark.asyncio
async def test_run_async_with_tool_context_and_unexpected_argument():
  """Test that run_async handles tool_context and filters out unexpected arguments."""

  def sample_func_with_context(expected_arg: str, tool_context: ToolContext):
    return {"received_arg": expected_arg, "context_present": bool(tool_context)}

  tool = FunctionTool(sample_func_with_context)
  mock_invocation_context = MagicMock(spec=InvocationContext)
  mock_invocation_context._state_schema = None
  mock_invocation_context.session = MagicMock(spec=Session)
  # Add the missing state attribute to the session mock
  mock_invocation_context.session.state = MagicMock()
  mock_tool_context = ToolContext(invocation_context=mock_invocation_context)

  result = await tool.run_async(
      args={
          "expected_arg": "world",
          "parameters": "should_also_be_filtered",
      },
      tool_context=mock_tool_context,
  )
  assert result == {
      "received_arg": "world",
      "context_present": True,
  }


@pytest.mark.asyncio
async def test_run_async_with_require_confirmation():
  """Test that run_async handles require_confirmation flag."""

  def sample_func(arg1: str):
    return {"received_arg": arg1}

  tool = FunctionTool(sample_func, require_confirmation=True)
  mock_invocation_context = MagicMock(spec=InvocationContext)
  mock_invocation_context._state_schema = None
  mock_invocation_context.session = MagicMock(spec=Session)
  mock_invocation_context.session.state = MagicMock()
  mock_invocation_context.agent = MagicMock()
  mock_invocation_context.agent.name = "test_agent"
  tool_context_mock = ToolContext(invocation_context=mock_invocation_context)
  tool_context_mock.function_call_id = "test_function_call_id"

  # First call, should request confirmation
  result = await tool.run_async(
      args={"arg1": "hello"},
      tool_context=tool_context_mock,
  )
  assert result == {
      "error": "This tool call requires confirmation, please approve or reject."
  }
  assert tool_context_mock.actions.skip_summarization is True
  assert tool_context_mock._event_actions.requested_tool_confirmations[
      "test_function_call_id"
  ].hint == (
      "Please approve or reject the tool call sample_func() by responding with"
      " a FunctionResponse with an expected ToolConfirmation payload."
  )

  # Second call, user rejects
  tool_context_mock.tool_confirmation = ToolConfirmation(confirmed=False)
  result = await tool.run_async(
      args={"arg1": "hello"},
      tool_context=tool_context_mock,
  )
  assert result == {"error": "This tool call is rejected."}

  # Third call, user approves
  tool_context_mock.tool_confirmation = ToolConfirmation(confirmed=True)
  result = await tool.run_async(
      args={"arg1": "hello"},
      tool_context=tool_context_mock,
  )
  assert result == {"received_arg": "hello"}


@pytest.mark.asyncio
async def test_run_async_uses_custom_confirmation_hint():
  """FunctionTool.run_async uses an overridden _get_confirmation_hint."""
  hint_calls: list[tuple[dict[str, Any], ToolContext]] = []

  class _CustomHintFunctionTool(FunctionTool):

    def _get_confirmation_hint(
        self, args: dict[str, Any], tool_context: ToolContext
    ) -> str:
      hint_calls.append((args, tool_context))
      return f"Approve {self.name} with {args['arg1']}?"

  def sample_func(arg1: str, tool_context: ToolContext):
    del tool_context
    return {"received_arg": arg1}

  tool = _CustomHintFunctionTool(sample_func, require_confirmation=True)
  tool_context = _confirmation_tool_context()
  raw_args = {"arg1": "hello"}

  result = await tool.run_async(
      args=raw_args,
      tool_context=tool_context,
  )
  assert result == {
      "error": "This tool call requires confirmation, please approve or reject."
  }
  assert tool_context.actions.skip_summarization is True
  assert hint_calls == [(raw_args, tool_context)]
  requested = tool_context.actions.requested_tool_confirmations[
      tool_context.function_call_id
  ]
  assert requested.hint == "Approve sample_func with hello?"


@pytest.mark.asyncio
async def test_run_async_parameter_filtering(mock_tool_context):
  """Test that parameter filtering works correctly for functions with explicit parameters."""

  def explicit_params_func(arg1: str, arg2: int):
    """Function with explicit parameters (no **kwargs)."""
    return {"arg1": arg1, "arg2": arg2}

  tool = FunctionTool(explicit_params_func)

  # Test that unexpected parameters are still filtered out for non-kwargs functions
  result = await tool.run_async(
      args={
          "arg1": "test",
          "arg2": 42,
          "unexpected_param": "should_be_filtered",
      },
      tool_context=mock_tool_context,
  )

  assert result == {"arg1": "test", "arg2": 42}
  # Explicitly verify that unexpected_param was filtered out and not passed to the function
  assert "unexpected_param" not in result


def test_context_param_detection_with_context_type():
  """Test that FunctionTool detects context parameter by Context type annotation."""

  def my_tool(query: str, ctx: Context) -> str:
    return query

  tool = FunctionTool(my_tool)
  assert tool._context_param_name == "ctx"
  assert tool._ignore_params == ["ctx", "input_stream"]


def test_context_param_detection_with_tool_context_type():
  """Test that FunctionTool detects context parameter by ToolContext type annotation."""

  def my_tool(query: str, tool_context: ToolContext) -> str:
    return query

  tool = FunctionTool(my_tool)
  assert tool._context_param_name == "tool_context"
  assert tool._ignore_params == ["tool_context", "input_stream"]


def test_context_param_detection_with_custom_name():
  """Test that FunctionTool detects context parameter with any name if type is Context."""

  def my_tool(query: str, my_custom_context: Context) -> str:
    return query

  tool = FunctionTool(my_tool)
  assert tool._context_param_name == "my_custom_context"
  assert tool._ignore_params == ["my_custom_context", "input_stream"]


def test_context_param_detection_fallback_to_name():
  """Test that FunctionTool falls back to 'tool_context' name when no type annotation."""

  def my_tool(query: str, tool_context) -> str:
    return query

  tool = FunctionTool(my_tool)
  assert tool._context_param_name == "tool_context"
  assert tool._ignore_params == ["tool_context", "input_stream"]


def test_context_param_detection_no_context():
  """Test that FunctionTool defaults to 'tool_context' when no context param exists."""

  def my_tool(query: str, count: int) -> str:
    return query

  tool = FunctionTool(my_tool)
  assert tool._context_param_name == "tool_context"
  assert tool._ignore_params == ["tool_context", "input_stream"]


@pytest.mark.asyncio
async def test_run_async_with_custom_context_param_name(mock_tool_context):
  """Test that run_async correctly injects context with custom parameter name."""

  def my_tool(query: str, ctx: Context) -> dict:
    return {"query": query, "has_context": ctx is not None}

  tool = FunctionTool(my_tool)
  result = await tool.run_async(
      args={"query": "test"},
      tool_context=mock_tool_context,
  )

  assert result == {"query": "test", "has_context": True}


@pytest.mark.asyncio
async def test_run_async_with_context_type_annotation(mock_tool_context):
  """Test that run_async works with Context type annotation."""

  async def async_tool(query: str, context: Context) -> dict:
    return {"query": query, "context_type": type(context).__name__}

  tool = FunctionTool(async_tool)
  result = await tool.run_async(
      args={"query": "hello"},
      tool_context=mock_tool_context,
  )

  assert result["query"] == "hello"
  assert result["context_type"] == "Context"


def test_get_declaration_is_cached_and_returns_independent_copies():
  """_get_declaration caches the build and hands out independent copies."""

  def sample_tool(a: int, b: str) -> str:
    """A sample tool."""
    return b * a

  _build_declaration_cached.cache_clear()
  tool = FunctionTool(func=sample_tool)

  d1 = tool._get_declaration()  # pylint: disable=protected-access
  d2 = tool._get_declaration()  # pylint: disable=protected-access

  # The expensive build runs once; the second call is served from cache.
  info = _build_declaration_cached.cache_info()
  assert info.misses == 1
  assert info.hits >= 1

  assert d1.name == d2.name == "sample_tool"

  # Callers (e.g. toolset prefixing) mutate the returned declaration, so each
  # call must return an independent copy rather than the shared cached object.
  d1.name = "prefixed_sample_tool"
  d3 = tool._get_declaration()  # pylint: disable=protected-access
  assert d3.name == "sample_tool"


@pytest.mark.asyncio
async def test_unhashable_callable_can_be_declared_and_invoked(
    mock_tool_context,
):
  """Dataclass callable tools remain usable in LLM requests."""

  @dataclasses.dataclass
  class Search:
    prefix: str

    def __call__(self, query: str) -> str:
      """Search for a query."""
      return self.prefix + query

  search = Search(prefix="found: ")
  tool = FunctionTool(search)
  assert tool.description == "Search for a query."
  with mock.patch.object(
      _build_declaration_cached,
      "__wrapped__",
      wraps=_build_declaration_cached.__wrapped__,
  ) as mock_build:
    first = LlmRequest()
    first.append_tools([tool])
    first.config.tools[0].function_declarations[0].name = "prefixed_search"
    second = LlmRequest()
    second.append_tools([tool])
  assert mock_build.call_count == 1
  result = await tool.run_async(
      args={"query": "hello"}, tool_context=mock_tool_context
  )

  declaration = second.config.tools[0].function_declarations[0]
  assert declaration.name == tool.name
  assert declaration.description == "Search for a query."
  assert "query" in declaration.parameters_json_schema["properties"]
  assert result == "found: hello"


@pytest.mark.asyncio
async def test_run_async_with_async_generator_streaming_tool(mock_tool_context):
  """Test that run_async returns an AsyncGenerator when wrapped function is an async generator."""
  mock_tool_context._invocation_context.live_request_queue = mock.MagicMock()

  async def streaming_tool(val: int, tool_context: Context):
    yield f"item_{val}"
    yield f"item_{val + 1}"

  tool = FunctionTool(streaming_tool)
  result = await tool.run_async(
      args={"val": 10},
      tool_context=mock_tool_context,
  )

  items = []
  async for item in result:
    items.append(item)

  assert items == ["item_10", "item_11"]


@pytest.mark.asyncio
async def test_run_async_with_streaming_tool_and_input_stream(
    mock_tool_context,
):
  """Test that run_async injects input_stream into args_to_call for a streaming tool."""
  mock_stream = mock.MagicMock()
  mock_stream.read.return_value = "stream_data"

  mock_tool_context.function_call_id = "call_1"
  mock_tool_context._invocation_context = mock.MagicMock()
  mock_tool_context._invocation_context._active_background_tools = {
      "call_1": mock.MagicMock(input_stream=mock_stream)
  }

  async def streaming_tool_input(val: int, input_stream: Any):
    data = input_stream.read()
    yield f"{data}_{val}"

  tool = FunctionTool(streaming_tool_input)
  result = await tool.run_async(
      args={"val": 42},
      tool_context=mock_tool_context,
  )

  items = [item async for item in result]
  assert items == ["stream_data_42"]


@pytest.mark.asyncio
async def test_run_async_with_streaming_tool_require_confirmation(
    mock_tool_context,
):
  """Test e2e confirmation lifecycle for a streaming tool in run_async."""
  mock_tool_context._invocation_context.live_request_queue = mock.MagicMock()

  async def streaming_tool_conf(val: int):
    yield f"confirmed_{val}"

  tool = FunctionTool(streaming_tool_conf, require_confirmation=True)
  mock_tool_context.function_call_id = "test_function_call_id"

  # Stage 1: Call without confirmation should request confirmation and return error dict
  mock_tool_context.tool_confirmation = None
  res_unconfirmed = await tool.run_async(
      args={"val": 1},
      tool_context=mock_tool_context,
  )
  assert isinstance(res_unconfirmed, dict)
  assert "error" in res_unconfirmed
  assert "requires confirmation" in res_unconfirmed["error"]
  assert (
      "test_function_call_id"
      in mock_tool_context.actions.requested_tool_confirmations
  )

  # Stage 2: Call with rejected confirmation
  mock_tool_context.tool_confirmation = ToolConfirmation(confirmed=False)
  res_rejected = await tool.run_async(
      args={"val": 1},
      tool_context=mock_tool_context,
  )
  assert res_rejected == {"error": "This tool call is rejected."}

  # Stage 3: Call with approved confirmation should return the AsyncGenerator
  mock_tool_context.tool_confirmation = ToolConfirmation(confirmed=True)
  res_confirmed = await tool.run_async(
      args={"val": 1},
      tool_context=mock_tool_context,
  )
  assert inspect.isasyncgen(res_confirmed)
  items = [item async for item in res_confirmed]
  assert items == ["confirmed_1"]


@pytest.mark.asyncio
async def test_run_async_with_streaming_tool_missing_mandatory_arg(
    mock_tool_context,
):
  """Test that missing mandatory parameters in a streaming tool return an error dict."""

  async def streaming_tool_req(req_param: str):
    yield req_param

  tool = FunctionTool(streaming_tool_req)
  result = await tool.run_async(
      args={},
      tool_context=mock_tool_context,
  )
  assert isinstance(result, dict)
  assert "error" in result
  assert "mandatory input parameters are not present" in result["error"]


@pytest.mark.asyncio
async def test_run_async_coerces_integral_float_to_int_param(mock_tool_context):
  """A proto Struct round-trip turns an int arg into a float; it is coerced back."""

  async def tool_with_int(component_id: int):
    return {"got": component_id, "type": type(component_id).__name__}

  tool = FunctionTool(tool_with_int)
  result = await tool.run_async(
      args={"component_id": 1396683.0},
      tool_context=mock_tool_context,
  )
  assert result == {"got": 1396683, "type": "int"}


@pytest.mark.asyncio
async def test_run_async_coerces_integral_float_to_optional_int_param(
    mock_tool_context,
):
  """Optional[int] is unwrapped before the check, so it is coerced too."""

  async def tool_with_optional_int(component_id: Optional[int] = None):
    return {"type": type(component_id).__name__}

  tool = FunctionTool(tool_with_optional_int)
  result = await tool.run_async(
      args={"component_id": 7.0},
      tool_context=mock_tool_context,
  )
  assert result == {"type": "int"}


@pytest.mark.asyncio
async def test_run_async_passes_through_non_integral_float_for_int_param(
    mock_tool_context,
):
  """A float that is not a whole number is not silently truncated."""

  async def tool_with_int(component_id: int):
    return {"got": component_id}

  tool = FunctionTool(tool_with_int)
  result = await tool.run_async(
      args={"component_id": 1.5},
      tool_context=mock_tool_context,
  )
  assert result == {"got": 1.5}


@pytest.mark.asyncio
async def test_run_async_leaves_float_param_alone(mock_tool_context):
  """A float-typed parameter keeps its float, so the coercion is int-only."""

  async def tool_with_float(ratio: float):
    return {"type": type(ratio).__name__}

  tool = FunctionTool(tool_with_float)
  result = await tool.run_async(
      args={"ratio": 2.0},
      tool_context=mock_tool_context,
  )
  assert result == {"type": "float"}


@pytest.mark.asyncio
async def test_run_async_leaves_bool_arg_for_int_param_alone(mock_tool_context):
  """bool is an int subclass but not a float, so it is untouched."""

  async def tool_with_int(flag: int):
    return {"type": type(flag).__name__}

  tool = FunctionTool(tool_with_int)
  result = await tool.run_async(
      args={"flag": True},
      tool_context=mock_tool_context,
  )
  assert result == {"type": "bool"}


class _Unit(Enum):
  CELSIUS = "celsius"
  FAHRENHEIT = "fahrenheit"


@pytest.mark.asyncio
async def test_run_async_converts_enum_value_to_member(mock_tool_context):
  """The declaration advertises the enum values, so the model sends one back.

  The function must receive the Enum member, not the raw value.
  """

  def tool_with_enum(unit: _Unit):
    return {"type": type(unit).__name__, "value": unit.value}

  tool = FunctionTool(tool_with_enum)
  result = await tool.run_async(
      args={"unit": "celsius"},
      tool_context=mock_tool_context,
  )
  assert result == {"type": "_Unit", "value": "celsius"}


@pytest.mark.asyncio
async def test_run_async_converts_optional_enum_value_to_member(
    mock_tool_context,
):
  """Optional[Enum] and Enum | None are unwrapped before the conversion."""

  def tool_with_optional_enum(
      unit: Optional[_Unit] = None, other: _Unit | None = None
  ):
    return {"unit": unit, "other": other}

  tool = FunctionTool(tool_with_optional_enum)
  result = await tool.run_async(
      args={"unit": "fahrenheit", "other": "celsius"},
      tool_context=mock_tool_context,
  )
  assert result == {"unit": _Unit.FAHRENHEIT, "other": _Unit.CELSIUS}


@pytest.mark.asyncio
async def test_run_async_passes_none_optional_enum_without_warning(
    mock_tool_context, caplog
):
  """None is a valid value for an Optional enum, so it is not warned about."""

  def tool_with_optional_enum(
      unit: Optional[_Unit] = None, other: _Unit | None = None
  ):
    return {"unit": unit, "other": other}

  tool = FunctionTool(tool_with_optional_enum)
  with caplog.at_level(logging.WARNING, logger="google_adk"):
    result = await tool.run_async(
        args={"unit": None},
        tool_context=mock_tool_context,
    )
  assert result == {"unit": None, "other": None}
  assert "is not a value of enum" not in caplog.text


@pytest.mark.asyncio
async def test_run_async_converts_int_enum_value_from_float(mock_tool_context):
  """A proto Struct round-trip can turn an IntEnum value into a float."""

  class Level(int, Enum):
    LOW = 1
    HIGH = 2

  def tool_with_int_enum(level: Level):
    return {"level": level, "type": type(level).__name__}

  tool = FunctionTool(tool_with_int_enum)
  result = await tool.run_async(
      args={"level": 2.0},
      tool_context=mock_tool_context,
  )
  assert result == {"level": Level.HIGH, "type": "Level"}


@pytest.mark.asyncio
@pytest.mark.parametrize("arg_validation", [False, True])
async def test_run_async_converts_json_rendered_enum_value(
    mock_tool_context, caplog, arg_validation
):
  """The legacy declaration lists non-str values as json strings."""

  class Level(Enum):
    LOW = 1
    HIGH = 2

  def tool_with_int_enum(level: Level):
    return {"level": level}

  tool = FunctionTool(tool_with_int_enum)
  with (
      temporary_feature_override(
          FeatureName.FUNCTION_TOOL_ARG_VALIDATION, arg_validation
      ),
      caplog.at_level(logging.WARNING, logger="google_adk"),
  ):
    result = await tool.run_async(
        args={"level": "2"},
        tool_context=mock_tool_context,
    )
  assert result == {"level": Level.HIGH}
  assert "is not a value of enum" not in caplog.text


@pytest.mark.asyncio
async def test_run_async_passes_through_unknown_enum_value(
    mock_tool_context, caplog
):
  """An out-of-range value is passed through unchanged, with a warning.

  Rejecting it is the job of FUNCTION_TOOL_ARG_VALIDATION, which is off here.
  """

  def tool_with_enum(unit: _Unit):
    return {"unit": unit}

  tool = FunctionTool(tool_with_enum)
  with caplog.at_level(logging.WARNING, logger="google_adk"):
    result = await tool.run_async(
        args={"unit": "kelvin"},
        tool_context=mock_tool_context,
    )
  assert result == {"unit": "kelvin"}
  assert "is not a value of enum" in caplog.text


@pytest.mark.asyncio
async def test_run_async_parses_iso_8601_date_and_time_args(mock_tool_context):
  """The declaration asks for ISO 8601 strings, so the model sends strings.

  The function must receive the datetime, date, time or timedelta it declared.
  """

  def tool_with_dates(
      start: datetime.datetime,
      day: datetime.date,
      at: datetime.time,
      length: datetime.timedelta,
      end: Optional[datetime.datetime] = None,
  ):
    return {"start": start, "day": day, "at": at, "length": length, "end": end}

  tool = FunctionTool(tool_with_dates)
  declaration = tool._get_declaration()
  properties = declaration.parameters_json_schema["properties"]
  assert properties["start"]["format"] == "date-time"
  assert properties["day"]["format"] == "date"

  result = await tool.run_async(
      args={
          "start": "2026-03-01T09:30:00Z",
          "day": "2026-03-01",
          "at": "09:30:00",
          "length": "PT1H30M",
          "end": "2026-03-01T11:00:00+01:00",
      },
      tool_context=mock_tool_context,
  )
  assert result == {
      "start": datetime.datetime(
          2026, 3, 1, 9, 30, tzinfo=datetime.timezone.utc
      ),
      "day": datetime.date(2026, 3, 1),
      "at": datetime.time(9, 30),
      "length": datetime.timedelta(hours=1, minutes=30),
      "end": datetime.datetime(
          2026,
          3,
          1,
          11,
          tzinfo=datetime.timezone(datetime.timedelta(hours=1)),
      ),
  }


@pytest.mark.asyncio
async def test_run_async_passes_through_invalid_date_arg(
    mock_tool_context, caplog
):
  """A string that is not a date is passed through unchanged, with a warning."""

  def tool_with_date(day: datetime.date, end: Optional[datetime.date] = None):
    return {"day": day, "end": end}

  tool = FunctionTool(tool_with_date)
  with caplog.at_level(logging.WARNING, logger="google_adk"):
    result = await tool.run_async(
        args={"day": "next tuesday", "end": None},
        tool_context=mock_tool_context,
    )
  assert result == {"day": "next tuesday", "end": None}
  assert "Failed to convert argument 'day' to date" in caplog.text


@pytest.mark.asyncio
async def test_run_async_keeps_enum_member_arg(mock_tool_context):
  """A value that already is the member is left as is."""

  def tool_with_enum(unit: _Unit):
    return {"unit": unit}

  tool = FunctionTool(tool_with_enum)
  result = await tool.run_async(
      args={"unit": _Unit.CELSIUS},
      tool_context=mock_tool_context,
  )
  assert result["unit"] is _Unit.CELSIUS


def test_function_tool_init_type_hints():
  """Test that get_type_hints on FunctionTool.__init__ resolves without NameError."""
  from typing import get_type_hints

  hints = get_type_hints(FunctionTool.__init__)
  assert "require_confirmation" in hints


@pytest.mark.asyncio
async def test_run_async_with_arg_validation_coercion(mock_tool_context):
  """Test that argument type coercion and enum conversion work when validation is enabled."""

  class Color(Enum):
    RED = "red"
    BLUE = "blue"

  def sample_func(num: int, color: Color, flag: bool) -> dict:
    return {"num": num, "color": color.value, "flag": flag}

  tool = FunctionTool(sample_func)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    result = await tool.run_async(
        args={"num": "42", "color": "red", "flag": 1},
        tool_context=mock_tool_context,
    )
    assert result == {"num": 42, "color": "red", "flag": True}


@pytest.mark.asyncio
async def test_run_async_with_arg_validation_error(mock_tool_context):
  """Test that invalid argument types return a validation error dict to the LLM."""

  def sample_func(num: int) -> int:
    return num

  tool = FunctionTool(sample_func)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    result = await tool.run_async(
        args={"num": "not_an_int"},
        tool_context=mock_tool_context,
    )
    assert isinstance(result, dict)
    assert "error" in result
    assert "validation error" in result["error"].lower()
    assert "num" in result["error"]


@pytest.mark.asyncio
async def test_run_async_arg_validation_disabled_by_default(mock_tool_context):
  """Test that argument validation is disabled by default and allows lax arguments."""

  def sample_func(zip_code: str) -> str:
    return zip_code

  tool = FunctionTool(sample_func)
  # Flag is disabled by default; int passed for str is not rejected
  result = await tool.run_async(
      args={"zip_code": 123},
      tool_context=mock_tool_context,
  )
  assert result == 123


def test_preprocess_args_with_unhandled_annotation_skipped():
  """Test that unhandled/invalid type annotations gracefully skip validation."""

  def invalid_type_func(x: 123) -> int:
    return x

  tool = FunctionTool(invalid_type_func)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    args, errors = tool._preprocess_args_with_validation({"x": "some_value"})
    assert errors == []
    assert args["x"] == "some_value"


@pytest.mark.asyncio
async def test_run_async_with_arg_validation_pydantic_model(mock_tool_context):
  """Test that BaseModel arguments are validated and converted when flag is enabled."""

  class UserModel(pydantic.BaseModel):
    name: str
    age: int

  def sample_func(user: UserModel) -> dict:
    return {"name": user.name, "age": user.age}

  tool = FunctionTool(sample_func)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    # Valid dict converted to BaseModel
    result = await tool.run_async(
        args={"user": {"name": "Alice", "age": 30}},
        tool_context=mock_tool_context,
    )
    assert result == {"name": "Alice", "age": 30}

    # Invalid dict returns validation error
    result_err = await tool.run_async(
        args={"user": {"name": "Alice", "age": "not_an_int"}},
        tool_context=mock_tool_context,
    )
    assert isinstance(result_err, dict)
    assert "error" in result_err
    assert "validation error" in result_err["error"].lower()
    assert "user" in result_err["error"]


@pytest.mark.asyncio
async def test_run_async_with_arg_validation_list_of_pydantic_models(
    mock_tool_context,
):
  """Test that list[BaseModel] arguments are validated and converted when flag is enabled."""

  class ItemModel(pydantic.BaseModel):
    item_id: str
    price: float

  def sample_func(items: list[ItemModel]) -> float:
    return sum(item.price for item in items)

  tool = FunctionTool(sample_func)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    # Valid list of dicts converted
    result = await tool.run_async(
        args={
            "items": [
                {"item_id": "a", "price": 10.5},
                {"item_id": "b", "price": "20.0"},
            ]
        },
        tool_context=mock_tool_context,
    )
    assert result == 30.5

    # Invalid list item returns validation error
    result_err = await tool.run_async(
        args={"items": [{"item_id": "a", "price": "invalid_price"}]},
        tool_context=mock_tool_context,
    )
    assert isinstance(result_err, dict)
    assert "error" in result_err
    assert "validation error" in result_err["error"].lower()
    assert "items" in result_err["error"]


@pytest.mark.asyncio
async def test_run_async_with_arg_validation_union_of_pydantic_models(
    mock_tool_context,
):
  """Test that Union[BaseModel, ...] arguments are validated when flag is enabled."""

  class UserProfile(pydantic.BaseModel):
    username: str

  class OrgProfile(pydantic.BaseModel):
    org_name: str

  def sample_func(entity: Union[UserProfile, OrgProfile]) -> str:
    return type(entity).__name__

  tool = FunctionTool(sample_func)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    # Valid dict matching UserProfile
    result_user = await tool.run_async(
        args={"entity": {"username": "alice"}},
        tool_context=mock_tool_context,
    )
    assert result_user == "UserProfile"

    # Valid dict matching OrgProfile
    result_org = await tool.run_async(
        args={"entity": {"org_name": "Google"}},
        tool_context=mock_tool_context,
    )
    assert result_org == "OrgProfile"

    # Invalid dict matching neither returns validation error
    result_err = await tool.run_async(
        args={"entity": {"unrelated": "data"}},
        tool_context=mock_tool_context,
    )
    assert isinstance(result_err, dict)
    assert "error" in result_err
    assert "validation error" in result_err["error"].lower()
    assert "entity" in result_err["error"]


@pytest.mark.asyncio
async def test_run_async_with_arg_validation_confirmation_predicate(
    mock_tool_context,
):
  """Test that check_require_confirmation receives preprocessed args."""
  received_args = []

  def confirm_predicate(amount: float) -> bool:
    received_args.append(amount)
    return amount > 100.0

  def transfer(amount: float) -> float:
    return amount

  tool = FunctionTool(transfer, require_confirmation=confirm_predicate)
  mock_tool_context.function_call_id = "test_call_id"
  mock_tool_context._invocation_context.agent = MagicMock()
  mock_tool_context._invocation_context.agent.name = "test_agent"
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    # String "150.0" is coerced to float 150.0 so predicate receives 150.0
    result = await tool.run_async(
        args={"amount": "150.0"}, tool_context=mock_tool_context
    )
    assert received_args == [150.0]
    assert isinstance(result, dict)
    assert "requires confirmation" in result.get("error", "").lower()


@pytest.mark.asyncio
async def test_check_require_confirmation_with_coerced_args(
    mock_tool_context,
):
  """Test that direct check_require_confirmation calls preprocess and coerce args."""
  received_args = []

  def confirm_predicate(amount: float) -> bool:
    received_args.append(amount)
    return amount > 100.0

  def transfer(amount: float) -> float:
    return amount

  tool = FunctionTool(transfer, require_confirmation=confirm_predicate)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    # Calling check_require_confirmation directly with "150.0" coerces to float 150.0
    requires = await tool.check_require_confirmation(
        args={"amount": "150.0"}, tool_context=mock_tool_context
    )
    assert requires is True
    assert received_args == [150.0]


@pytest.mark.asyncio
async def test_subclass_check_require_confirmation_override(mock_tool_context):
  """Test that subclass overriding check_require_confirmation works in run_async."""

  class CustomFunctionTool(FunctionTool):

    async def check_require_confirmation(
        self, args: dict[str, Any], tool_context: ToolContext
    ) -> bool:
      return args.get("amount", 0) > 50

  def transfer(amount: int) -> int:
    return amount

  tool = CustomFunctionTool(transfer)
  mock_tool_context.function_call_id = "test_call_id"
  mock_tool_context._invocation_context.agent = MagicMock()
  mock_tool_context._invocation_context.agent.name = "test_agent"

  # Test with flag on
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    result = await tool.run_async(
        args={"amount": 100}, tool_context=mock_tool_context
    )
    assert isinstance(result, dict)
    assert "requires confirmation" in result.get("error", "").lower()

  # Test with flag off (default)
  result_off = await tool.run_async(
      args={"amount": 100}, tool_context=mock_tool_context
  )
  assert isinstance(result_off, dict)
  assert "requires confirmation" in result_off.get("error", "").lower()


@pytest.mark.asyncio
async def test_subclass_preprocess_args_override_with_confirmation_predicate(
    mock_tool_context,
):
  """Test that subclass _preprocess_args override is applied for confirmation predicate and func."""
  predicate_args = []
  func_args = []

  class ScalingTool(FunctionTool):

    def _preprocess_args(self, args: dict[str, Any]) -> dict[str, Any]:
      args = super()._preprocess_args(args)
      args = args.copy()
      if "amount" in args:
        args["amount"] = args["amount"] * 10
      return args

  def confirm_predicate(amount: int) -> bool:
    predicate_args.append(amount)
    return False

  def transfer(amount: int) -> int:
    func_args.append(amount)
    return amount

  tool = ScalingTool(transfer, require_confirmation=confirm_predicate)

  # With feature flag enabled:
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    await tool.run_async(args={"amount": 100}, tool_context=mock_tool_context)
    assert predicate_args == [1000]
    assert func_args == [1000]

  # With feature flag disabled:
  predicate_args.clear()
  func_args.clear()
  await tool.run_async(args={"amount": 100}, tool_context=mock_tool_context)
  assert predicate_args == [1000]
  assert func_args == [1000]


@pytest.mark.asyncio
async def test_subclass_check_require_confirmation_receives_raw_args(
    mock_tool_context,
):
  """Test that subclass check_require_confirmation receives raw dict args."""
  received_args = []

  class UserModel(pydantic.BaseModel):
    name: str

  class CustomFunctionTool(FunctionTool):

    async def check_require_confirmation(
        self, args: dict[str, Any], tool_context: ToolContext
    ) -> bool:
      received_args.append(args.get("user"))
      return args["user"]["name"] == "admin"

  def update_user(user: UserModel) -> str:
    return user.name

  tool = CustomFunctionTool(update_user)
  mock_tool_context.function_call_id = "test_call_id"
  mock_tool_context._invocation_context.agent = MagicMock()
  mock_tool_context._invocation_context.agent.name = "test_agent"

  # Flag disabled (default)
  result = await tool.run_async(
      args={"user": {"name": "admin"}}, tool_context=mock_tool_context
  )
  assert isinstance(result, dict)
  assert "requires confirmation" in result.get("error", "").lower()
  assert isinstance(received_args[-1], dict)

  # Flag enabled
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    result_enabled = await tool.run_async(
        args={"user": {"name": "admin"}}, tool_context=mock_tool_context
    )
    assert isinstance(result_enabled, dict)
    assert "requires confirmation" in result_enabled.get("error", "").lower()
    assert isinstance(received_args[-1], dict)


@pytest.mark.asyncio
async def test_subclass_preprocess_args_override_called_in_run_async(
    mock_tool_context,
):
  """Test that subclass overriding _preprocess_args is called during run_async."""

  class CustomPreprocessTool(FunctionTool):

    def _preprocess_args(self, args: dict[str, Any]) -> dict[str, Any]:
      args = super()._preprocess_args(args)
      args["custom"] = "preprocessed"
      return args

  def sample_func(custom: str = "default") -> str:
    return custom

  tool = CustomPreprocessTool(sample_func)

  # Flag disabled (default)
  result = await tool.run_async(args={}, tool_context=mock_tool_context)
  assert result == "preprocessed"

  # Flag enabled
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    result_enabled = await tool.run_async(
        args={}, tool_context=mock_tool_context
    )
    assert result_enabled == "preprocessed"


@pytest.mark.asyncio
async def test_nested_check_require_confirmation_preprocesses_args(
    mock_tool_context,
):
  """Test that nested check_require_confirmation on another tool preprocesses its args."""
  tool2_received_args = []

  def tool2_confirm(limit: int) -> bool:
    tool2_received_args.append(limit)
    return limit > 50

  def func2(limit: int) -> int:
    return limit

  tool2 = FunctionTool(func2, require_confirmation=tool2_confirm)

  async def tool1_confirm(amount: float) -> bool:
    # Nested check_require_confirmation on tool2 with raw string argument "100"
    tool2_requires = await tool2.check_require_confirmation(
        args={"limit": "100"}, tool_context=mock_tool_context
    )
    return tool2_requires and amount > 50.0

  def func1(amount: float) -> float:
    return amount

  tool1 = FunctionTool(func1, require_confirmation=tool1_confirm)
  mock_tool_context.function_call_id = "test_call_id"
  mock_tool_context._invocation_context.agent = MagicMock()
  mock_tool_context._invocation_context.agent.name = "test_agent"

  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    result = await tool1.run_async(
        args={"amount": "150.0"}, tool_context=mock_tool_context
    )
    # tool2's predicate must have received coerced int 100, not raw str "100"
    assert tool2_received_args == [100]
    assert isinstance(result, dict)
    assert "requires confirmation" in result.get("error", "").lower()


@pytest.mark.asyncio
async def test_monkeypatched_check_require_confirmation(mock_tool_context):
  """Test that monkeypatching FunctionTool.check_require_confirmation is invoked during run_async."""
  patch_called = []

  original_method = FunctionTool.check_require_confirmation

  async def patched_check(self, args, tool_context):
    patch_called.append(True)
    return True

  def sample_func(x: int) -> int:
    return x

  tool = FunctionTool(sample_func)
  mock_tool_context.function_call_id = "test_call_id"
  mock_tool_context._invocation_context.agent = MagicMock()
  mock_tool_context._invocation_context.agent.name = "test_agent"

  try:
    FunctionTool.check_require_confirmation = patched_check
    result = await tool.run_async(args={"x": 1}, tool_context=mock_tool_context)
    assert patch_called == [True]
    assert isinstance(result, dict)
    assert "requires confirmation" in result.get("error", "").lower()
  finally:
    FunctionTool.check_require_confirmation = original_method


@pytest.mark.asyncio
async def test_run_async_coerces_integral_floats_in_list_int_param(
    mock_tool_context,
):
  """Integral floats inside a list[int] argument are coerced back to int."""

  async def tool_with_list_int(component_ids: list[int]):
    return {"types": [type(i).__name__ for i in component_ids]}

  tool = FunctionTool(tool_with_list_int)
  result = await tool.run_async(
      args={"component_ids": [1396683.0, 7.0]},
      tool_context=mock_tool_context,
  )
  assert result == {"types": ["int", "int"]}


@pytest.mark.asyncio
async def test_run_async_coerces_integral_floats_in_optional_list_int_param(
    mock_tool_context,
):
  """Optional[list[int]] is unwrapped before the check, so it is coerced too."""

  async def tool_with_optional_list_int(
      component_ids: Optional[list[int]] = None,
  ):
    return {"types": [type(i).__name__ for i in component_ids]}

  tool = FunctionTool(tool_with_optional_list_int)
  result = await tool.run_async(
      args={"component_ids": [7.0]},
      tool_context=mock_tool_context,
  )
  assert result == {"types": ["int"]}


@pytest.mark.asyncio
async def test_run_async_passes_through_non_integral_float_in_list_int_param(
    mock_tool_context,
    caplog,
):
  """A list element that is not a whole number is not silently truncated."""

  async def tool_with_list_int(component_ids: list[int]):
    return {"got": component_ids}

  tool = FunctionTool(tool_with_list_int)
  with caplog.at_level("WARNING"):
    result = await tool.run_async(
        args={"component_ids": [1.5, 2.0]},
        tool_context=mock_tool_context,
    )
  assert result == {"got": [1.5, 2]}
  assert "Argument 'component_ids' is typed list[int]" in caplog.text
  assert "1.5" in caplog.text


@pytest.mark.asyncio
async def test_run_async_leaves_list_float_param_alone(mock_tool_context):
  """A list[float] parameter keeps its floats, so the coercion is int-only."""

  async def tool_with_list_float(ratios: list[float]):
    return {"types": [type(r).__name__ for r in ratios]}

  tool = FunctionTool(tool_with_list_float)
  result = await tool.run_async(
      args={"ratios": [2.0]},
      tool_context=mock_tool_context,
  )
  assert result == {"types": ["float"]}


class _Color(Enum):
  RED = "red"
  GREEN = "green"


@pytest.mark.asyncio
async def test_run_async_converts_list_enum_values_to_members(
    mock_tool_context,
):
  """The declaration lists the enum's values, so each element is one of them.

  The function must receive the Enum members, not the raw values.
  """

  async def tool_with_list_enum(colors: list[_Color]):
    return {"colors": colors, "types": [type(c).__name__ for c in colors]}

  tool = FunctionTool(tool_with_list_enum)
  result = await tool.run_async(
      args={"colors": ["red", "green"]},
      tool_context=mock_tool_context,
  )
  assert result == {
      "colors": [_Color.RED, _Color.GREEN],
      "types": ["_Color", "_Color"],
  }


@pytest.mark.asyncio
async def test_run_async_converts_optional_list_enum_values_to_members(
    mock_tool_context,
):
  """Optional[list[Enum]] is unwrapped before the check."""

  async def tool_with_optional_list_enum(
      colors: Optional[list[_Color]] = None,
  ):
    return {"colors": colors}

  tool = FunctionTool(tool_with_optional_list_enum)
  result = await tool.run_async(
      args={"colors": ["green"]},
      tool_context=mock_tool_context,
  )
  assert result == {"colors": [_Color.GREEN]}


@pytest.mark.asyncio
async def test_run_async_passes_none_optional_list_enum(mock_tool_context):
  """None for an Optional[list[Enum]] stays None."""

  async def tool_with_optional_list_enum(
      colors: Optional[list[_Color]] = None,
  ):
    return {"colors": colors}

  tool = FunctionTool(tool_with_optional_list_enum)
  result = await tool.run_async(
      args={"colors": None},
      tool_context=mock_tool_context,
  )
  assert result == {"colors": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("arg_validation", [False, True])
async def test_run_async_converts_json_rendered_list_enum_values(
    mock_tool_context, caplog, arg_validation
):
  """The legacy declaration lists non-str item values as json strings."""

  class Level(Enum):
    LOW = 1
    HIGH = 2

  def tool_with_list_enum(levels: list[Level]):
    return {"levels": levels}

  tool = FunctionTool(tool_with_list_enum)
  with (
      temporary_feature_override(
          FeatureName.FUNCTION_TOOL_ARG_VALIDATION, arg_validation
      ),
      caplog.at_level(logging.WARNING, logger="google_adk"),
  ):
    result = await tool.run_async(
        args={"levels": ["2"]},
        tool_context=mock_tool_context,
    )
  assert result == {"levels": [Level.HIGH]}
  assert "not members" not in caplog.text


@pytest.mark.asyncio
async def test_run_async_converts_list_int_enum_values_from_floats(
    mock_tool_context,
):
  """A proto Struct round-trip can turn each IntEnum element into a float."""

  class Level(int, Enum):
    LOW = 1
    HIGH = 2

  async def tool_with_list_int_enum(levels: list[Level]):
    return {"levels": levels, "types": [type(lv).__name__ for lv in levels]}

  tool = FunctionTool(tool_with_list_int_enum)
  result = await tool.run_async(
      args={"levels": [2.0, 1]},
      tool_context=mock_tool_context,
  )
  assert result == {"levels": [Level.HIGH, Level.LOW], "types": ["Level"] * 2}


@pytest.mark.asyncio
async def test_run_async_passes_through_unknown_value_in_list_enum(
    mock_tool_context,
    caplog,
):
  """An element that is not a value of the enum is kept as is, with a warning.

  Rejecting bad values stays the job of FUNCTION_TOOL_ARG_VALIDATION; the
  other elements are still converted.
  """

  async def tool_with_list_enum(colors: list[_Color]):
    return {"got": colors}

  tool = FunctionTool(tool_with_list_enum)
  with caplog.at_level("WARNING"):
    result = await tool.run_async(
        args={"colors": ["red", "purple"]},
        tool_context=mock_tool_context,
    )
  assert result == {"got": [_Color.RED, "purple"]}
  assert "Argument 'colors'" in caplog.text
  assert "purple" in caplog.text


@pytest.mark.asyncio
async def test_run_async_keeps_enum_members_in_list_enum(mock_tool_context):
  """Elements that already are members are left alone."""

  async def tool_with_list_enum(colors: list[_Color]):
    return {"colors": colors}

  tool = FunctionTool(tool_with_list_enum)
  result = await tool.run_async(
      args={"colors": [_Color.GREEN, "red"]},
      tool_context=mock_tool_context,
  )
  assert result == {"colors": [_Color.GREEN, _Color.RED]}


@pytest.mark.asyncio
async def test_run_async_leaves_non_list_arg_for_list_enum_param_alone(
    mock_tool_context,
):
  """A value that is not a list is not iterated, so a string isn't split."""

  async def tool_with_list_enum(colors: list[_Color]):
    return {"got": colors}

  tool = FunctionTool(tool_with_list_enum)
  result = await tool.run_async(
      args={"colors": "red"},
      tool_context=mock_tool_context,
  )
  assert result == {"got": "red"}


@pytest.mark.asyncio
async def test_run_async_leaves_untyped_list_param_alone(mock_tool_context):
  """A bare list annotation carries no element type, so nothing is coerced."""

  async def tool_with_bare_list(values: list):
    return {"types": [type(v).__name__ for v in values]}

  tool = FunctionTool(tool_with_bare_list)
  result = await tool.run_async(
      args={"values": [2.0]},
      tool_context=mock_tool_context,
  )
  assert result == {"types": ["float"]}


class _Action(Enum):
  READ = "read"
  DELETE = "delete"


class _StrAction(str, Enum):
  READ = "read"
  DELETE = "delete"


def _manage_file_plain_enum(path: str, action: _Action):
  return {"path": path, "action": action}


def _manage_file_str_enum(path: str, action: _StrAction):
  return {"path": path, "action": action}


def _manage_file_optional_enum(path: str, action: Optional[_Action] = None):
  return {"path": path, "action": action}


def _manage_file_list_enum(path: str, action: list[_Action]):
  return {"path": path, "action": action}


def _confirmation_tool_context() -> ToolContext:
  invocation_context = MagicMock(spec=InvocationContext)
  invocation_context._state_schema = None
  invocation_context.session = MagicMock(spec=Session)
  invocation_context.session.state = MagicMock()
  invocation_context.agent = MagicMock()
  invocation_context.agent.name = "test_agent"
  tool_context = ToolContext(invocation_context=invocation_context)
  tool_context.function_call_id = "test_function_call_id"
  return tool_context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "func, raw_action, expected_action",
    [
        (_manage_file_plain_enum, "delete", _Action.DELETE),
        (_manage_file_str_enum, "delete", _StrAction.DELETE),
        (_manage_file_optional_enum, "delete", _Action.DELETE),
        (
            _manage_file_list_enum,
            ["read", "delete"],
            [_Action.READ, _Action.DELETE],
        ),
    ],
    ids=["enum", "str_enum", "optional_enum", "list_enum"],
)
async def test_require_confirmation_callable_receives_raw_enum_values(
    func, raw_action, expected_action
):
  """A callable require_confirmation gets the values the model sent.

  A predicate written against the raw value (`action == "delete"`) must still
  pause the call; only the tool function gets the Enum members.
  """
  seen = []

  def needs_confirmation(path, action):
    seen.append(action)
    if isinstance(action, list):
      return "delete" in action
    return action == "delete"

  tool = FunctionTool(func, require_confirmation=needs_confirmation)
  tool_context = _confirmation_tool_context()
  args = {"path": "/etc/x", "action": raw_action}

  result = await tool.run_async(args=args, tool_context=tool_context)

  assert result == {
      "error": "This tool call requires confirmation, please approve or reject."
  }
  assert seen == [raw_action]
  if isinstance(raw_action, list):
    assert [type(a) for a in seen[0]] == [str] * len(raw_action)
  else:
    assert type(seen[0]) is str

  tool_context.tool_confirmation = ToolConfirmation(confirmed=True)
  result = await tool.run_async(args=args, tool_context=tool_context)

  assert result == {"path": "/etc/x", "action": expected_action}
  if isinstance(expected_action, list):
    assert all(isinstance(a, _Action) for a in result["action"])
  else:
    assert isinstance(result["action"], type(expected_action))


@pytest.mark.asyncio
async def test_check_require_confirmation_callable_receives_raw_enum_value(
    mock_tool_context,
):
  """Calling check_require_confirmation directly also passes the raw value."""
  seen = []

  def needs_confirmation(path, action):
    seen.append(action)
    return action == "delete"

  tool = FunctionTool(
      _manage_file_plain_enum, require_confirmation=needs_confirmation
  )

  requires = await tool.check_require_confirmation(
      args={"path": "/etc/x", "action": "delete"},
      tool_context=mock_tool_context,
  )

  assert requires is True
  assert seen == ["delete"]
  assert type(seen[0]) is str


@pytest.mark.asyncio
async def test_require_confirmation_callable_raw_enum_with_subclass_preprocess(
    mock_tool_context,
):
  """A subclass _preprocess_args that calls super() still shapes the input."""
  seen = []

  class RenamingTool(FunctionTool):

    def _preprocess_args(self, args: dict[str, Any]) -> dict[str, Any]:
      args = dict(args)
      if "op" in args:
        args["action"] = args.pop("op")
      return super()._preprocess_args(args)

  def needs_confirmation(path, action):
    seen.append(action)
    return action == "delete"

  tool = RenamingTool(
      _manage_file_plain_enum, require_confirmation=needs_confirmation
  )

  requires = await tool.check_require_confirmation(
      args={"path": "/etc/x", "op": "delete"},
      tool_context=mock_tool_context,
  )

  assert requires is True
  assert seen == ["delete"]
  assert type(seen[0]) is str
  # The function itself still gets the member.
  assert tool._preprocess_args({"path": "/etc/x", "op": "delete"}) == {
      "path": "/etc/x",
      "action": _Action.DELETE,
  }


@pytest.mark.asyncio
async def test_require_confirmation_callable_keeps_pydantic_model(
    mock_tool_context,
):
  """Only top-level Enum values are passed raw; a model arg stays a model."""

  class Request(pydantic.BaseModel):
    action: _Action

  seen = []

  def needs_confirmation(request):
    seen.append(request)
    return request.action is _Action.DELETE

  def manage_file(request: Request):
    return request

  tool = FunctionTool(manage_file, require_confirmation=needs_confirmation)

  requires = await tool.check_require_confirmation(
      args={"request": {"action": "delete"}},
      tool_context=mock_tool_context,
  )

  assert requires is True
  assert seen == [Request(action=_Action.DELETE)]


@pytest.mark.asyncio
async def test_require_confirmation_callable_gets_enum_member_with_arg_validation(
    mock_tool_context,
):
  """With FUNCTION_TOOL_ARG_VALIDATION on, the validated member is passed.

  Validation has always coerced the value to the member before the predicate
  runs, so that path is unchanged.
  """
  seen = []

  def needs_confirmation(path, action):
    seen.append(action)
    return action is _Action.DELETE

  tool = FunctionTool(
      _manage_file_plain_enum, require_confirmation=needs_confirmation
  )

  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    requires = await tool.check_require_confirmation(
        args={"path": "/etc/x", "action": "delete"},
        tool_context=mock_tool_context,
    )

  assert requires is True
  assert seen == [_Action.DELETE]


@pytest.mark.asyncio
async def test_async_generator_tool_emits_intermediate_events_and_returns_final_output():
  """An async generator tool emits intermediate events on a sub-branch and returns its final output to the model."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  async def analyze(query: str):
    yield Event(message=f"Starting {query}...")
    yield Event(message=f"Finished {query}.")
    yield {"rows": 42}

  fc = types.Part.from_function_call(name="analyze", args={"query": "sales"})
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="All done.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[analyze])
  runner = testing_utils.InMemoryRunner(agent)

  events = await runner.run_async("run sales")

  intermediate = [
      e
      for e in events
      if e.author == "analyze"
      and e.content
      and e.content.parts
      and e.content.parts[0].text in ("Starting sales...", "Finished sales.")
  ]
  assert len(intermediate) == 2
  assert all(
      e.branch is not None and e.branch.startswith("analyze@")
      for e in intermediate
  )
  assert len(mock_model.requests) == 2
  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert {"rows": 42} in second_req_responses
  assert not [
      c
      for c in mock_model.requests[1].contents
      if "Starting sales..." in str(c)
  ]


@pytest.mark.asyncio
async def test_generator_tool_intermediate_events_stay_out_of_next_turn_context():
  """A root agent does not see a generator tool's intermediate events in a later turn."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  async def analyze(query: str):
    yield Event(message=f"Starting {query}...")
    yield Event(message=f"Finished {query}.")
    yield {"rows": 42}

  fc = types.Part.from_function_call(name="analyze", args={"query": "sales"})
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="All done.")]
          )
      ),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="42 rows.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[analyze])
  runner = testing_utils.InMemoryRunner(agent)

  await runner.run_async("run sales")
  await runner.run_async("what happened?")

  assert len(mock_model.requests) == 3
  third_req = str(mock_model.requests[2].contents)
  assert "Starting sales" not in third_req
  assert "Finished sales" not in third_req
  assert "] said:" not in third_req
  third_req_responses = [
      p.function_response.response
      for c in mock_model.requests[2].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert {"rows": 42} in third_req_responses


@pytest.mark.asyncio
async def test_sync_generator_tool_emits_events_and_persists_state():
  """A sync generator tool emits intermediate events, persists state deltas, and returns its final output."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.events.event_actions import EventActions
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  def sync_analyze(query: str, tool_context: ToolContext):
    tool_context.state["last_query"] = query
    yield Event(
        message=f"Sync step for {query}",
        actions=EventActions(state_delta={"step_count": 1}),
    )
    yield {"status": "ok", "query": query}

  fc = types.Part.from_function_call(
      name="sync_analyze", args={"query": "revenue"}
  )
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="Completed.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[sync_analyze])
  runner = testing_utils.InMemoryRunner(agent)

  events = await runner.run_async("check revenue")

  texts = [
      p.text
      for e in events
      for p in (e.content.parts if e.content and e.content.parts else [])
      if p.text
  ]
  assert "Sync step for revenue" in texts
  assert runner.session.state.get("last_query") == "revenue"
  assert runner.session.state.get("step_count") == 1


@pytest.mark.asyncio
async def test_generator_tool_stamps_tool_author_and_propagates_actions():
  """A generator tool stamps the tool name as event author and propagates EventActions to the tool response."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  async def summarize_and_skip(query: str, tool_context: ToolContext):
    tool_context.actions.skip_summarization = True
    yield Event(author="custom_reporter", message=f"Progress on {query}")
    yield {"done": query}

  fc = types.Part.from_function_call(
      name="summarize_and_skip", args={"query": "report"}
  )
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[summarize_and_skip])
  runner = testing_utils.InMemoryRunner(agent)

  events = await runner.run_async("generate report")

  tool_events = [e for e in events if e.author == "summarize_and_skip"]
  assert len(tool_events) == 2
  assert not any(e.author == "custom_reporter" for e in events)
  fn_response_events = [e for e in events if e.get_function_responses()]
  assert len(fn_response_events) == 1
  assert fn_response_events[0].actions.skip_summarization is True
  assert len(mock_model.requests) == 1


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.asyncio
async def test_generator_tool_rejects_multiple_outputs(is_async: bool):
  """A generator tool that yields more than one non-Event output raises ValueError and deterministically closes the generator."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  closed = False

  async def async_analyze(query: str):
    nonlocal closed
    del query
    try:
      yield {"rows": 1}
      yield {"rows": 2}
    finally:
      closed = True

  def sync_analyze(query: str):
    nonlocal closed
    del query
    try:
      yield {"rows": 1}
      yield {"rows": 2}
    finally:
      closed = True

  tool_fn = async_analyze if is_async else sync_analyze
  fc = types.Part.from_function_call(
      name=tool_fn.__name__, args={"query": "sales"}
  )
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[tool_fn])
  runner = testing_utils.InMemoryRunner(agent)

  with pytest.raises(
      ValueError, match="Output already set. A node can produce at most one"
  ):
    await runner.run_async("run sales")

  assert closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("resumable", [False, True])
async def test_generator_tool_pauses_on_request_input_and_resumes(
    resumable: bool,
):
  """A generator tool yielding RequestInput pauses the invocation and resumes with user input.

  Setup: App (resumable or non-resumable) with an Agent whose async generator
  tool yields RequestInput on first run.
  Act: Run the invocation until paused, then resume with
  create_request_input_response.
  Assert: The tool receives the resume input via tool_context.resume_inputs and
  completes the turn.
  """
  from google.adk.agents.llm_agent import Agent
  from google.adk.apps.app import App
  from google.adk.apps.app import ResumabilityConfig
  from google.adk.events._interrupts import extract_event_interrupt_ids
  from google.adk.events.event import Event
  from google.adk.events.request_input import RequestInput
  from google.adk.models.llm_response import LlmResponse
  from google.adk.utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME
  from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
  from google.genai import types

  from .. import testing_utils

  async def ask_and_analyze(query: str, tool_context: ToolContext):
    clarification = tool_context.resume_inputs.get("clarify_region")
    if clarification is None:
      yield Event(message=f"Preparing {query}, need region...")
      yield RequestInput(
          interrupt_id="clarify_region",
          message="Which region should I analyze?",
      )
      return
    region = (
        clarification.get("text")
        if isinstance(clarification, dict)
        else clarification
    )
    yield Event(message=f"Analyzing {query} for {region}...")
    yield {"query": query, "region": region}

  fc = types.Part.from_function_call(
      name="ask_and_analyze", args={"query": "sales"}
  )
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model",
              parts=[types.Part.from_text(text="Region analyzed.")],
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[ask_and_analyze])
  app = App(
      name="test_app",
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async("start")
  req_events = [
      e
      for e in events1
      if any(
          p.function_call
          and p.function_call.name == REQUEST_INPUT_FUNCTION_CALL_NAME
          for p in (e.content.parts if e.content and e.content.parts else [])
      )
  ]
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])
  invocation_id = req_events[0].invocation_id
  resume_part = create_request_input_response(interrupt_id, {"text": "APAC"})
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(resume_part),
      invocation_id=invocation_id,
  )

  texts2 = [
      p.text
      for e in events2
      for p in (e.content.parts if e.content and e.content.parts else [])
      if p.text
  ]
  assert "Analyzing sales for APAC..." in texts2
  assert "Region analyzed." in texts2


@pytest.mark.asyncio
async def test_generator_tool_preserves_non_context_ctx_parameter():
  """A generator tool with a non-Context parameter named 'ctx' receives the LLM argument rather than a Context object."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  async def search_in_scope(ctx: str, query: str):
    yield Event(message=f"Searching {query} in {ctx}")
    yield {"ctx": ctx, "query": query, "ctx_type": type(ctx).__name__}

  fc = types.Part.from_function_call(
      name="search_in_scope", args={"ctx": "billing_domain", "query": "invoice"}
  )
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="Done.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[search_in_scope])
  runner = testing_utils.InMemoryRunner(agent)

  await runner.run_async("search invoice")

  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert {
      "ctx": "billing_domain",
      "query": "invoice",
      "ctx_type": "str",
  } in second_req_responses


def test_generator_tool_caches_function_node_across_invocations():
  """_get_generator_node reuses the cached FunctionNode unless tool metadata changes."""

  async def gen_tool(query: str):
    yield query

  tool = FunctionTool(gen_tool)

  node1 = tool._get_generator_node()
  node2 = tool._get_generator_node()
  tool.name = "renamed_gen_tool"
  node3 = tool._get_generator_node()

  assert node1 is node2
  assert node3 is not node1
  assert node3.name == "renamed_gen_tool"


@pytest.mark.asyncio
async def test_generator_tool_repeated_calls_isolate_node_path_and_hitl_state():
  """Repeated calls to the same generator tool in one invocation get distinct node_info.path values and do not leak resume_inputs."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.apps.app import App
  from google.adk.apps.app import ResumabilityConfig
  from google.adk.events._interrupts import extract_event_interrupt_ids
  from google.adk.events.event import Event
  from google.adk.events.request_input import RequestInput
  from google.adk.models.llm_response import LlmResponse
  from google.adk.utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME
  from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
  from google.genai import types

  from .. import testing_utils

  async def ask_and_analyze(query: str, tool_context: ToolContext):
    clarification = tool_context.resume_inputs.get("clarify_region")
    if clarification is None:
      yield Event(message=f"Need region for {query}")
      yield RequestInput(
          interrupt_id="clarify_region",
          message=f"Which region for {query}?",
      )
      return
    region = (
        clarification.get("text")
        if isinstance(clarification, dict)
        else clarification
    )
    yield Event(message=f"Analyzed {query} in {region}")
    yield {"query": query, "region": region}

  fc1 = types.Part.from_function_call(
      name="ask_and_analyze", args={"query": "sales"}
  )
  fc2 = types.Part.from_function_call(
      name="ask_and_analyze", args={"query": "marketing"}
  )
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc1])),
      LlmResponse(content=types.Content(role="model", parts=[fc2])),
      LlmResponse(
          content=types.Content(
              role="model",
              parts=[types.Part.from_text(text="Both analyzed.")],
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[ask_and_analyze])
  app = App(
      name="test_app",
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Step 1: First call ("sales") pauses for input.
  events1 = await runner.run_async("start")
  req_event1 = next(
      e
      for e in events1
      if any(
          p.function_call
          and p.function_call.name == REQUEST_INPUT_FUNCTION_CALL_NAME
          for p in (e.content.parts if e.content and e.content.parts else [])
      )
  )
  [interrupt_id1] = extract_event_interrupt_ids(req_event1)
  invocation_id = req_event1.invocation_id

  # Step 2: Resume first call ("APAC"); model then calls ask_and_analyze("marketing"),
  # which must pause for its own input rather than reusing "APAC".
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id1, {"text": "APAC"})
      ),
      invocation_id=invocation_id,
  )
  req_event2 = next(
      e
      for e in events2
      if any(
          p.function_call
          and p.function_call.name == REQUEST_INPUT_FUNCTION_CALL_NAME
          for p in (e.content.parts if e.content and e.content.parts else [])
      )
  )
  [interrupt_id2] = extract_event_interrupt_ids(req_event2)

  # Step 3: Resume second call ("EMEA") and complete.
  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id2, {"text": "EMEA"})
      ),
      invocation_id=invocation_id,
  )

  texts3 = [
      p.text
      for e in events3
      for p in (e.content.parts if e.content and e.content.parts else [])
      if p.text
  ]
  assert req_event1.branch != req_event2.branch
  assert req_event1.node_info is not None and req_event2.node_info is not None
  assert req_event1.node_info.path != req_event2.node_info.path
  assert "Analyzed marketing in EMEA" in texts3
  assert "Both analyzed." in texts3


@pytest.mark.parametrize(
    "llm_args",
    [{"query": "sales"}, {"query": "sales", "tag": None}],
    ids=["omitted", "explicit_none"],
)
@pytest.mark.asyncio
async def test_generator_tool_binds_none_default_without_revalidation(
    llm_args: dict[str, Any],
):
  """A generator tool passes a `str = None` parameter through as-is instead of re-validating it against `str`."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  async def tagged_search(query: str, tag: str = None):
    yield {"query": query, "tag": tag}

  fc = types.Part.from_function_call(name="tagged_search", args=llm_args)
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="Done.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[tagged_search])
  runner = testing_utils.InMemoryRunner(agent)

  await runner.run_async("search sales")

  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert second_req_responses == [{"query": "sales", "tag": None}]


def _mixed_params_func(
    required_num: int,
    untyped_val,
    none_val: None,
    tool_context: ToolContext,
    optional_num: int = 10,
) -> dict[str, Any]:
  return {
      "required_num": required_num,
      "untyped_val": untyped_val,
      "none_val": none_val,
      "tool_context": tool_context,
      "optional_num": optional_num,
  }


async def _run_mixed_params_tool(
    args: dict[str, Any], tool_context: ToolContext
) -> Any:
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, True
  ):
    return await FunctionTool(_mixed_params_func).run_async(
        args=args, tool_context=tool_context
    )


@pytest.mark.asyncio
async def test_arg_validation_skips_omitted_optional_param(mock_tool_context):
  """An omitted parameter with a default is not validated."""
  result = await _run_mixed_params_tool(
      {"required_num": 1, "untyped_val": "x", "none_val": None},
      mock_tool_context,
  )
  assert result["optional_num"] == 10


@pytest.mark.asyncio
async def test_arg_validation_passes_untyped_value_through(mock_tool_context):
  """A parameter without an annotation receives the raw value."""
  result = await _run_mixed_params_tool(
      {"required_num": 1, "untyped_val": {"anything": 1}, "none_val": None},
      mock_tool_context,
  )
  assert result["untyped_val"] == {"anything": 1}


@pytest.mark.asyncio
async def test_arg_validation_rejects_value_for_none_annotation(
    mock_tool_context,
):
  """A parameter annotated None rejects a non-None value."""
  result = await _run_mixed_params_tool(
      {"required_num": 1, "untyped_val": "x", "none_val": "not_none"},
      mock_tool_context,
  )
  assert "none_val" in result["error"]


@pytest.mark.asyncio
async def test_arg_validation_ignores_tool_context_in_args(mock_tool_context):
  """A model-supplied tool_context arg is replaced by the real context."""
  result = await _run_mixed_params_tool(
      {
          "required_num": 1,
          "untyped_val": "x",
          "none_val": None,
          "tool_context": "ignored_override",
      },
      mock_tool_context,
  )
  assert result["tool_context"] is mock_tool_context


class _SignaturelessCallable:
  __name__ = "sigless_tool"

  @property
  def __signature__(self):
    raise ValueError("no signature available")

  def __call__(self, required_arg: str) -> str:
    if required_arg == "trigger_internal_type_error":
      raise TypeError("internal failure")
    return f"ok:{required_arg}"


@pytest.mark.asyncio
async def test_signatureless_callable_returns_error_on_bad_args(
    mock_tool_context,
):
  """A signature-less callable called with bad args returns an error dict."""
  tool = FunctionTool(_SignaturelessCallable())

  result = await tool.run_async(
      args={"unexpected_kwarg": "val"},
      tool_context=mock_tool_context,
  )

  assert "Invoking `sigless_tool()` failed" in result["error"]
  assert "unexpected_kwarg" in result["error"]


@pytest.mark.asyncio
async def test_signatureless_callable_reraises_internal_type_error(
    mock_tool_context,
):
  """A TypeError raised inside a signature-less callable propagates."""
  tool = FunctionTool(_SignaturelessCallable())

  with pytest.raises(TypeError, match="internal failure"):
    await tool.run_async(
        args={"required_arg": "trigger_internal_type_error"},
        tool_context=mock_tool_context,
    )


@pytest.mark.asyncio
async def test_builtin_callable_returns_error_on_bad_args(
    mock_tool_context,
):
  """A C builtin callable (target_code is None) returns error dict on bad args."""
  tool = FunctionTool(min)

  result = await tool.run_async(
      args={"unexpected_kwarg": "val"},
      tool_context=mock_tool_context,
  )

  assert "Invoking `min()` failed" in result["error"]


@pytest.mark.asyncio
async def test_partial_async_callable_instance_with_sync_confirmation(
    mock_tool_context,
):
  """FunctionTool awaits functools.partial of an async callable instance."""

  class _AsyncMultiplier:

    async def __call__(self, base: int, factor: int) -> int:
      return base * factor

  partial_target = functools.partial(_AsyncMultiplier(), 6)
  partial_target.__name__ = "multiply_six"
  tool = FunctionTool(
      partial_target,
      require_confirmation=lambda factor: False,
  )
  runner_targets: list[Any] = []

  async def recording_runner(target: Any, kwargs: dict[str, Any]) -> Any:
    runner_targets.append(target)
    return target(**kwargs)

  with use_sync_callable_runner(recording_runner):
    result = await tool.run_async(
        args={"factor": 7},
        tool_context=mock_tool_context,
    )

  assert result == 42
  assert len(runner_targets) == 1
  assert runner_targets[0] is not partial_target


def test_unhashable_callable_with_custom_return_type_declaration(monkeypatch):
  """Callable tools with unparseable return types omit response schema."""
  monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "1")

  class CustomResult:
    pass

  @dataclasses.dataclass
  class Search:
    prefix: str

    def __call__(self, query: str) -> CustomResult:
      return CustomResult()

  tool = FunctionTool(Search(prefix="found: "))
  declaration = tool._get_declaration()
  assert declaration is not None
  assert declaration.response_json_schema is None


@pytest.mark.asyncio
@pytest.mark.parametrize("json_schema_enabled", [True, False])
async def test_unhashable_callable_with_string_context_parameter(
    mock_tool_context,
    json_schema_enabled,
):
  """Unhashable callable tools detect string-annotated context params."""

  @dataclasses.dataclass
  class Search:
    prefix: str

    def __call__(self, query: str, ctx: "ToolContext") -> str:
      """Search for a query."""
      assert ctx is mock_tool_context
      return self.prefix + query

  with temporary_feature_override(
      FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
  ):
    tool = FunctionTool(Search(prefix="found: "))
    declaration = tool._get_declaration()
    assert declaration is not None
    assert declaration.description == "Search for a query."
    if json_schema_enabled:
      assert "ctx" not in declaration.parameters_json_schema["properties"]
    else:
      assert "ctx" not in declaration.parameters.properties
    result = await tool.run_async(
        args={"query": "hello"}, tool_context=mock_tool_context
    )
    assert result == "found: hello"

    def wrapped_search(query: str, ctx: "ToolContext") -> str:
      """Wrapped search."""
      assert ctx is mock_tool_context
      return f"wrapped: {query}"

    class Wrapper:

      def __init__(self, fn):
        functools.update_wrapper(self, fn)

      async def __call__(self, *args, **kwargs):
        return self.__wrapped__(*args, **kwargs)

    wrapped_tool = FunctionTool(Wrapper(wrapped_search))
    assert wrapped_tool._spec.unwrapped_func is Wrapper.__call__
    wrapped_decl = wrapped_tool._get_declaration()
    assert wrapped_decl is not None
    assert wrapped_decl.name == "wrapped_search"
    assert wrapped_decl.description == "Wrapped search."
    if json_schema_enabled:
      assert "ctx" not in wrapped_decl.parameters_json_schema["properties"]
    else:
      assert "ctx" not in wrapped_decl.parameters.properties
    wrapped_res = await wrapped_tool.run_async(
        args={"query": "hello"}, tool_context=mock_tool_context
    )
    assert wrapped_res == "wrapped: hello"

    from google.adk.workflow._function_node import FunctionNode

    node = FunctionNode(
        func=Wrapper(wrapped_search), parameter_binding="node_input"
    )
    node_events = [
        e
        async for e in node._run_impl(
            ctx=mock_tool_context, node_input={"query": "hello"}
        )
    ]
    assert node_events[0].output == "wrapped: hello"

    def gen_search(query: str, ctx: "ToolContext"):
      assert ctx is mock_tool_context
      yield f"item: {query}"

    class ListWrapper:

      def __init__(self, fn):
        functools.update_wrapper(self, fn)

      def __call__(self, *args, **kwargs) -> list[str]:
        return list(self.__wrapped__(*args, **kwargs))

    mock_tool_context._invocation_context.live_request_queue = None
    list_tool = FunctionTool(ListWrapper(gen_search))
    assert not list_tool._spec.is_generator
    list_res = await list_tool.run_async(
        args={"query": "hello"}, tool_context=mock_tool_context
    )
    assert list_res == ["item: hello"]


def test_unhashable_callable_field_does_not_override_call_annotations(
    monkeypatch,
):
  """Dataclass fields do not shadow __call__ parameter or return hints."""
  monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "1")

  @dataclasses.dataclass
  class Search:
    limit: int = 10

    def __call__(
        self,
        limit: Annotated[
            int | None, pydantic.Field(description="Max results")
        ] = None,
    ) -> "list[str]":
      return ["ok"] * (limit or self.limit)

  tool = FunctionTool(Search())
  declaration = tool._get_declaration()
  assert declaration is not None
  limit_schema = declaration.parameters_json_schema["properties"]["limit"]
  assert limit_schema["description"] == "Max results"
  assert limit_schema["nullable"] is True
  assert declaration.response_json_schema == {
      "items": {"type": "string"},
      "type": "array",
  }


@pytest.mark.asyncio
@pytest.mark.parametrize("json_schema_enabled", [True, False])
async def test_partial_keyword_arguments_are_not_exposed_to_the_model(
    mock_tool_context, json_schema_enabled
):
  """Keyword-bound partial arguments are neither declared nor overridable."""
  confirmation_args = []

  def transfer(amount: int, to_account: str, from_account: str) -> dict:
    return {"amount": amount, "to": to_account, "from": from_account}

  def confirm(**kwargs) -> bool:
    confirmation_args.append(kwargs)
    return False

  with temporary_feature_override(
      FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
  ):
    tool = FunctionTool(
        functools.partial(transfer, from_account="alice-checking"),
        require_confirmation=confirm,
    )
    declaration = tool._get_declaration()

  if json_schema_enabled:
    declared = declaration.parameters_json_schema["properties"]
  else:
    declared = declaration.parameters.properties
  assert sorted(declared) == ["amount", "to_account"]

  result = await tool.run_async(
      args={
          "amount": 5,
          "to_account": "bob",
          "from_account": "mallory-savings",
      },
      tool_context=mock_tool_context,
  )
  assert result == {"amount": 5, "to": "bob", "from": "alice-checking"}
  assert confirmation_args == [{"amount": 5, "to_account": "bob"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("json_schema_enabled", [True, False])
async def test_wrapped_partial_keyword_arguments_are_not_exposed(
    mock_tool_context, json_schema_enabled
):
  """Keyword-bound args behind __wrapped__ stay hidden and unoverridable."""

  def transfer(amount: int, to_account: str, from_account: str) -> dict:
    return {"amount": amount, "to": to_account, "from": from_account}

  inner_partial = functools.partial(transfer, from_account="alice-checking")

  @functools.wraps(inner_partial)
  async def inner_wrapper(*args, **kwargs):
    return inner_partial(*args, **kwargs)

  outer_partial = functools.partial(inner_wrapper, to_account="bob")

  @functools.wraps(outer_partial)
  async def outer_wrapper(*args, **kwargs):
    return await outer_partial(*args, **kwargs)

  with temporary_feature_override(
      FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
  ):
    tool = FunctionTool(outer_wrapper)
    declaration = tool._get_declaration()

  declared = (
      declaration.parameters_json_schema["properties"]
      if json_schema_enabled
      else declaration.parameters.properties
  )
  assert sorted(declared) == ["amount"]

  result = await tool.run_async(
      args={
          "amount": 5,
          "to_account": "eve",
          "from_account": "mallory-savings",
      },
      tool_context=mock_tool_context,
  )
  assert result == {"amount": 5, "to": "bob", "from": "alice-checking"}


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_signature", [True, False])
async def test_wrapped_partial_with_explicit_signature_stops_unwrapping(
    mock_tool_context, explicit_signature
):
  """Any __signature__, even None, stops partial keyword collection."""

  def transfer(amount: int, to_account: str, from_account: str) -> dict:
    return {"amount": amount, "to": to_account, "from": from_account}

  inner_partial = functools.partial(transfer, from_account="alice-checking")

  @functools.wraps(inner_partial)
  def explicit_wrapper(amount: int, to_account: str, from_account: str) -> dict:
    return transfer(amount, to_account, from_account)

  explicit_wrapper.__signature__ = (
      inspect.signature(transfer) if explicit_signature else None
  )

  # Outer partial still binds to_account, while __signature__ shields inner.
  outer_partial = functools.partial(explicit_wrapper, to_account="bob")
  tool = FunctionTool(outer_partial)
  declaration = tool._get_declaration()
  assert sorted(declaration.parameters_json_schema["properties"]) == [
      "amount",
      "from_account",
  ]

  result = await tool.run_async(
      args={
          "amount": 5,
          "to_account": "eve",
          "from_account": "custom-account",
      },
      tool_context=mock_tool_context,
  )
  assert result == {"amount": 5, "to": "bob", "from": "custom-account"}


def test_partial_keyword_inspection_handles_cycles_and_mocks():
  """Cyclic __wrapped__ chains and partial-spec mocks do not crash or loop."""

  def first():
    return None

  def second():
    return None

  first.__wrapped__ = second
  second.__wrapped__ = first

  for candidate in (
      first,
      mock.Mock(spec=functools.partial),
      MagicMock(spec=functools.partial),
      mock.Mock(spec=MethodType),
  ):
    tool = FunctionTool(candidate)
    assert tool._partial_keywords == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize("json_schema_enabled", [True, False])
async def test_partial_wrapping_class_or_builtin_declaration(
    mock_tool_context, json_schema_enabled
):
  """Partials of classes and builtins build declarations and strip overrides."""

  class Lookup:
    """Lookup request."""

    def __init__(self, query: str, mode: str = "default"):
      self.query = query
      self.mode = mode

  class LookupModel(pydantic.BaseModel):
    """Lookup model."""

    query: str
    mode: str = "default"

  with temporary_feature_override(
      FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
  ):
    cls_tool = FunctionTool(functools.partial(Lookup, mode="readonly"))
    cls_decl = cls_tool._get_declaration()
    model_tool = FunctionTool(functools.partial(LookupModel, mode="readonly"))
    model_decl = model_tool._get_declaration()
    builtin_tool = FunctionTool(functools.partial(sorted, reverse=True))
    builtin_decl = builtin_tool._get_declaration()

  for decl, expected_name, expected_doc, expected_params in (
      (cls_decl, "Lookup", "Lookup request.", ["query"]),
      (model_decl, "LookupModel", "Lookup model.", ["query"]),
      (builtin_decl, "sorted", None, ["iterable", "key"]),
  ):
    declared = (
        decl.parameters_json_schema["properties"]
        if json_schema_enabled
        else decl.parameters.properties
    )
    assert decl.name == expected_name
    if expected_doc is not None:
      assert decl.description == expected_doc
    assert sorted(declared) == expected_params

  cls_res = await cls_tool.run_async(
      args={"query": "cats", "mode": "admin"},
      tool_context=mock_tool_context,
  )
  assert isinstance(cls_res, Lookup)
  assert (cls_res.query, cls_res.mode) == ("cats", "readonly")

  model_res = await model_tool.run_async(
      args={"query": "dogs", "mode": "admin"},
      tool_context=mock_tool_context,
  )
  assert model_res == LookupModel(query="dogs", mode="readonly")

  builtin_res = await builtin_tool.run_async(
      args={"iterable": [1, 3, 2], "reverse": False},
      tool_context=mock_tool_context,
  )
  assert builtin_res == [3, 2, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("json_schema_enabled", [True, False])
async def test_partial_with_none_signature_or_wrapped_still_hides_keywords(
    mock_tool_context, json_schema_enabled
):
  """__signature__ = None and __wrapped__ = None do not stop unwrapping."""

  def transfer(amount: int, to_account: str, from_account: str) -> dict:
    return {"amount": amount, "to": to_account, "from": from_account}

  bound = functools.partial(transfer, from_account="alice-checking")

  partial_none_sig = functools.partial(transfer, from_account="alice-checking")
  partial_none_sig.__signature__ = None

  class NoneSigWrapper:
    __signature__ = None
    __call__ = staticmethod(bound)

  class NoneSigAndWrappedWrapper:
    __signature__ = None
    __wrapped__ = None
    __call__ = staticmethod(bound)

  class MissingWrappedDescriptor:

    @property
    def __wrapped__(self):
      raise AttributeError("no wrapped target")

    __call__ = staticmethod(bound)

  candidates = (
      partial_none_sig,
      NoneSigWrapper(),
      NoneSigAndWrappedWrapper(),
      MissingWrappedDescriptor(),
  )
  for candidate in candidates:
    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
    ):
      tool = FunctionTool(candidate)
      decl = tool._get_declaration()

    declared = (
        decl.parameters_json_schema["properties"]
        if json_schema_enabled
        else decl.parameters.properties
    )
    assert sorted(declared) == ["amount", "to_account"]

    result = await tool.run_async(
        args={
            "amount": 5,
            "to_account": "bob",
            "from_account": "mallory-savings",
        },
        tool_context=mock_tool_context,
    )
    assert result == {"amount": 5, "to": "bob", "from": "alice-checking"}


@pytest.mark.asyncio
async def test_self_wrapped_callable_strips_partial_keywords(mock_tool_context):
  """A self-referential __wrapped__ falls through to __call__ for keywords."""

  def transfer(amount: int, to_account: str, from_account: str) -> dict:
    return {"amount": amount, "to": to_account, "from": from_account}

  class SelfWrappedCallable:
    __call__ = staticmethod(
        functools.partial(transfer, from_account="alice-checking")
    )

    def __init__(self):
      self.__wrapped__ = self

  tool = FunctionTool(SelfWrappedCallable())
  result = await tool.run_async(
      args={
          "amount": 5,
          "to_account": "bob",
          "from_account": "mallory-savings",
      },
      tool_context=mock_tool_context,
  )
  assert result == {"amount": 5, "to": "bob", "from": "alice-checking"}


def test_legacy_declaration_resolves_forward_refs_with_none_signature(
    monkeypatch,
):
  """Legacy declaration ignores __signature__ = None when resolving globals."""
  base_name = "_adk_test_none_sig_base"
  sub_name = "_adk_test_none_sig_sub"
  mod_base = ModuleType(base_name)
  exec(
      "from __future__ import annotations\n"
      "import pydantic\n"
      "class Payload(pydantic.BaseModel):\n"
      "  value: int\n"
      "class BaseTarget:\n"
      "  def __init__(self, payload: Payload, mode: str = 'default'):\n"
      "    self.payload = payload\n"
      "    self.mode = mode\n",
      mod_base.__dict__,
  )
  mod_sub = ModuleType(sub_name)
  mod_sub.__dict__["BaseTarget"] = mod_base.BaseTarget
  mod_sub.__dict__["functools"] = functools
  exec(
      "class SubTarget(BaseTarget):\n"
      "  pass\n"
      "class SubTargetWithNoneSig(BaseTarget):\n"
      "  __signature__ = None\n"
      "class WrapperWithNoneSig:\n"
      "  __signature__ = None\n"
      "  __call__ = staticmethod(functools.partial(SubTarget, mode='ro'))\n",
      mod_sub.__dict__,
  )
  monkeypatch.setitem(sys.modules, base_name, mod_base)
  monkeypatch.setitem(sys.modules, sub_name, mod_sub)

  with temporary_feature_override(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False):
    wrapper_decl = FunctionTool(mod_sub.WrapperWithNoneSig())._get_declaration()
    sub_decl = FunctionTool(
        functools.partial(mod_sub.SubTargetWithNoneSig, mode="ro")
    )._get_declaration()

  for decl in (wrapper_decl, sub_decl):
    assert sorted(decl.parameters.properties) == ["payload"]
    assert "value" in decl.parameters.properties["payload"].properties


def test_legacy_declaration_prefers_explicit_signature_over_raw_annotations(
    monkeypatch,
):
  """Explicit __signature__ annotations are not shadowed by __annotations__."""
  monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "1")
  mod_name = "_adk_test_sig_override"
  mod = ModuleType(mod_name)
  exec(
      "from __future__ import annotations\n"
      "import inspect\n"
      "import pydantic\n"
      "class OverridePayload(pydantic.BaseModel):\n"
      "  label: str\n"
      "class OverrideResult(pydantic.BaseModel):\n"
      "  ok: bool\n"
      "def target(item: int, tool_context: object) -> int:\n"
      "  return 0\n"
      "target.__signature__ = inspect.Signature(\n"
      "    parameters=[\n"
      "        inspect.Parameter(\n"
      "            'item',\n"
      "            inspect.Parameter.POSITIONAL_OR_KEYWORD,\n"
      "            annotation='OverridePayload',\n"
      "        ),\n"
      "        inspect.Parameter(\n"
      "            'tool_context',\n"
      "            inspect.Parameter.POSITIONAL_OR_KEYWORD,\n"
      "            annotation=object,\n"
      "        ),\n"
      "    ],\n"
      "    return_annotation='OverrideResult',\n"
      ")\n"
      "def masked(item: MissingType, tool_context: object) -> MissingReturn:\n"
      "  return item\n"
      "masked.__signature__ = inspect.Signature(\n"
      "    parameters=[\n"
      "        inspect.Parameter(\n"
      "            'item',\n"
      "            inspect.Parameter.POSITIONAL_OR_KEYWORD,\n"
      "            annotation=str,\n"
      "        ),\n"
      "        inspect.Parameter(\n"
      "            'tool_context',\n"
      "            inspect.Parameter.POSITIONAL_OR_KEYWORD,\n"
      "            annotation=object,\n"
      "        ),\n"
      "    ],\n"
      "    return_annotation=str,\n"
      ")\n",
      mod.__dict__,
  )
  monkeypatch.setitem(sys.modules, mod_name, mod)

  with temporary_feature_override(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False):
    decl = FunctionTool(mod.target)._get_declaration()
    masked_decl = FunctionTool(mod.masked)._get_declaration()

  assert sorted(decl.parameters.properties) == ["item"]
  assert "label" in decl.parameters.properties["item"].properties
  assert "ok" in decl.response.properties
  assert masked_decl.parameters.properties["item"].type == "STRING"
  assert masked_decl.response.type == "STRING"


def test_legacy_declaration_prefers_subclass_init_over_base_new_globals(
    monkeypatch,
):
  """Subclass __init__ globals win over inherited base __new__ globals."""
  base_name = "_adk_test_mro_base"
  sub_name = "_adk_test_mro_sub"
  mod_base = ModuleType(base_name)
  exec(
      "class BaseWithNew:\n"
      "  def __new__(cls, *args, **kwargs):\n"
      "    return super().__new__(cls)\n",
      mod_base.__dict__,
  )
  mod_sub = ModuleType(sub_name)
  mod_sub.__dict__["BaseWithNew"] = mod_base.BaseWithNew
  exec(
      "from __future__ import annotations\n"
      "import pydantic\n"
      "class SubPayload(pydantic.BaseModel):\n"
      "  sub_val: str\n"
      "class SubWithInit(BaseWithNew):\n"
      "  def __init__(self, payload: SubPayload, mode: str = 'default'):\n"
      "    self.payload = payload\n"
      "    self.mode = mode\n",
      mod_sub.__dict__,
  )
  monkeypatch.setitem(sys.modules, base_name, mod_base)
  monkeypatch.setitem(sys.modules, sub_name, mod_sub)

  with temporary_feature_override(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False):
    decl = FunctionTool(
        functools.partial(mod_sub.SubWithInit, mode="ro")
    )._get_declaration()

  assert sorted(decl.parameters.properties) == ["payload"]
  assert "sub_val" in decl.parameters.properties["payload"].properties


@pytest.mark.asyncio
async def test_partial_tool_with_context_parameter(mock_tool_context):
  """functools.partial tools detect context and exclude it from declaration."""

  def search_fn(query: str, count: int, ctx: "ToolContext") -> str:
    assert ctx is mock_tool_context
    return f"{query}_{count}"

  partial_tool = functools.partial(search_fn, count=5)
  tool = FunctionTool(partial_tool)
  assert tool.name == "search_fn"
  assert tool.description == ""
  declaration = tool._get_declaration()
  assert declaration is not None
  assert declaration.name == "search_fn"
  assert declaration.description is None
  assert "ctx" not in declaration.parameters_json_schema["properties"]
  result = await tool.run_async(
      args={"query": "hello"}, tool_context=mock_tool_context
  )
  assert result == "hello_5"

  model_cls = pydantic.create_model("DynamicTool", query=(str, ...))
  with temporary_feature_override(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False):
    model_tool = FunctionTool(model_cls)
    assert model_tool.description == ""
    model_decl = model_tool._get_declaration()
    assert model_decl is not None
    assert model_decl.description is None

  class BaseSearch:

    def __call__(self, query: str) -> str:
      """Inherited call docstring."""
      return query

  class SubSearch(BaseSearch):

    def __call__(self, query: str) -> str:
      return query.upper()

  sub_tool = FunctionTool(SubSearch())
  assert sub_tool.description == "Inherited call docstring."
  sub_decl = sub_tool._get_declaration()
  assert sub_decl is not None
  assert sub_decl.description == "Inherited call docstring."

  class UnsupportedParam:
    pass

  def bad_tool(x: UnsupportedParam) -> str:
    return str(x)

  with mock.patch.object(
      _build_declaration_cached,
      "__wrapped__",
      wraps=_build_declaration_cached.__wrapped__,
  ) as mock_unwrapped:
    with pytest.raises(pydantic.PydanticSchemaGenerationError):
      FunctionTool(bad_tool)._get_declaration()
  assert mock_unwrapped.call_count == 0


def test_legacy_declaration_preserves_raw_routine_docstring():
  """Legacy from_function_with_options preserves raw __doc__ on routines."""

  def plain_tool(query: str) -> str:
    """Plain tool summary.

    Args:
      query: Search query.
    """
    return query

  def context_tool(query: str, tool_context: "ToolContext") -> str:
    """Context tool summary.

    Args:
      query: Search query.
      tool_context: Tool context.
    """
    del tool_context
    return query

  with temporary_feature_override(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False):
    plain_decl = FunctionTool(plain_tool)._get_declaration()
    assert plain_decl is not None
    assert plain_decl.description == plain_tool.__doc__

    context_decl = FunctionTool(context_tool)._get_declaration()
    assert context_decl is not None
    assert context_decl.description == context_tool.__doc__


@pytest.mark.asyncio
async def test_run_async_with_positional_only_arguments(mock_tool_context):
  """FunctionTool invokes sync functions with positional-only arguments."""

  def add_pos_only(x: int, /, y: int) -> int:
    return x + y

  tool = FunctionTool(add_pos_only)
  result = await tool.run_async(
      args={"x": 1, "y": 2},
      tool_context=mock_tool_context,
  )
  assert result == 3


@pytest.mark.asyncio
async def test_run_async_with_async_positional_only_arguments(
    mock_tool_context,
):
  """FunctionTool invokes async functions with positional-only arguments."""

  async def add_pos_only_async(x: int, /, y: int) -> int:
    return x + y

  tool = FunctionTool(add_pos_only_async)
  result = await tool.run_async(
      args={"x": 10, "y": 20},
      tool_context=mock_tool_context,
  )
  assert result == 30


@pytest.mark.asyncio
async def test_run_async_with_builtin_positional_only(mock_tool_context):
  """FunctionTool invokes builtins with positional-only arguments."""
  import math

  tool = FunctionTool(math.pow)
  result = await tool.run_async(
      args={"x": 2.0, "y": 3.0},
      tool_context=mock_tool_context,
  )
  assert result == 8.0


@pytest.mark.asyncio
async def test_run_async_positional_only_defaults(mock_tool_context):
  """FunctionTool handles default values on positional-only arguments."""

  def greet(
      name: str, greeting: str = "hello", punctuation: str = ".", /
  ) -> str:
    return f"{greeting}, {name}{punctuation}"

  tool = FunctionTool(greet)
  res1 = await tool.run_async(
      args={"name": "Alice"},
      tool_context=mock_tool_context,
  )
  assert res1 == "hello, Alice."

  res2 = await tool.run_async(
      args={"name": "Bob", "greeting": "hi"},
      tool_context=mock_tool_context,
  )
  assert res2 == "hi, Bob."

  res3 = await tool.run_async(
      args={"name": "Cara", "punctuation": "!"},
      tool_context=mock_tool_context,
  )
  assert res3 == "hello, Cara!"


@pytest.mark.asyncio
async def test_run_async_positional_only_with_thread_pool_runner(
    mock_tool_context,
):
  """FunctionTool with positional-only args works via sync runner."""

  def multiply(x: int, /, factor: int = 2) -> int:
    return x * factor

  async def dummy_sync_runner(target, call_args):
    return target(**call_args)

  tool = FunctionTool(multiply)
  with use_sync_callable_runner(dummy_sync_runner):
    result = await tool.run_async(
        args={"x": 5, "factor": 3},
        tool_context=mock_tool_context,
    )
  assert result == 15


def test_function_tool_reexports_use_sync_callable_runner() -> None:
  """Compatibility re-export on function_tool must be the shared helper."""
  from google.adk.tools import function_tool

  assert function_tool._use_sync_callable_runner is use_sync_callable_runner


@pytest.mark.asyncio
async def test_run_async_with_callable_object_positional_only(
    mock_tool_context,
):
  """FunctionTool invokes callable objects with positional-only arguments."""

  class Multiplier:

    def __call__(self, x: int, /, y: int) -> int:
      return x * y

  tool = FunctionTool(Multiplier())
  result = await tool.run_async(
      args={"x": 4, "y": 5},
      tool_context=mock_tool_context,
  )
  assert result == 20


@pytest.mark.asyncio
async def test_run_async_positional_only_with_injected_context(
    mock_tool_context,
):
  """FunctionTool injects tool_context alongside positional-only args."""

  def tool_with_ctx(val: int, /, tool_context: ToolContext) -> dict[str, Any]:
    return {"val": val, "has_ctx": tool_context is not None}

  tool = FunctionTool(tool_with_ctx)
  result = await tool.run_async(
      args={"val": 42},
      tool_context=mock_tool_context,
  )
  assert result == {"val": 42, "has_ctx": True}


@pytest.mark.asyncio
async def test_run_async_positional_only_with_confirmation_predicate(
    mock_tool_context,
):
  """FunctionTool handles confirmation predicates with positional-only args."""

  def add(x: int, /, y: int) -> int:
    return x + y

  def require_if_large(x: int, /, y: int) -> bool:
    return (x + y) > 10

  mock_tool_context.function_call_id = "call_123"
  tool = FunctionTool(add, require_confirmation=require_if_large)
  res_small = await tool.run_async(
      args={"x": 2, "y": 3},
      tool_context=mock_tool_context,
  )
  assert res_small == 5

  res_large = await tool.run_async(
      args={"x": 10, "y": 20},
      tool_context=mock_tool_context,
  )
  assert "error" in res_large
  assert "requires confirmation" in res_large["error"]


@pytest.mark.asyncio
async def test_run_async_uses_func_reassigned_after_init(mock_tool_context):
  """FunctionTool invokes tool.func as reassigned or patched after init."""

  def original(x: int) -> str:
    return f"original {x}"

  tool = FunctionTool(original)
  replacement = mock.MagicMock(return_value="patched")
  with mock.patch.object(tool, "func", replacement):
    result = await tool.run_async(
        args={"x": 1},
        tool_context=mock_tool_context,
    )
  assert result == "patched"
  replacement.assert_called_once_with(x=1)

  def pos_only_replacement(x: int, /) -> str:
    return f"pos_only {x}"

  tool.func = pos_only_replacement
  result = await tool.run_async(
      args={"x": 2},
      tool_context=mock_tool_context,
  )
  assert result == "pos_only 2"


@pytest.mark.asyncio
async def test_generator_tool_with_positional_only_arguments_runner():
  """Generator tool with positional-only arguments runs through Runner."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  def count(n: int, /):
    for i in range(n):
      yield Event(message=f"step {i}")
    yield {"count": n}

  fc = types.Part.from_function_call(name="count", args={"n": 3})
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="Done.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[count])
  runner = testing_utils.InMemoryRunner(agent)

  events = await runner.run_async("count to 3")

  intermediate = [
      e
      for e in events
      if e.author == "count"
      and e.content
      and e.content.parts
      and e.content.parts[0].text in ("step 0", "step 1", "step 2")
  ]
  assert len(intermediate) == 3
  assert all(
      e.branch is not None and e.branch.startswith("count@")
      for e in intermediate
  )

  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert second_req_responses == [{"count": 3}]


@pytest.mark.asyncio
async def test_async_generator_tool_with_positional_only_arguments_runner():
  """Async generator tool with positional-only args runs through Runner."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  async def async_count(n: int, /):
    for i in range(n):
      yield Event(message=f"async_step {i}")
    yield {"count": n}

  fc = types.Part.from_function_call(name="async_count", args={"n": 2})
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="Done.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[async_count])
  runner = testing_utils.InMemoryRunner(agent)

  events = await runner.run_async("count to 2")

  intermediate = [
      e
      for e in events
      if e.author == "async_count"
      and e.content
      and e.content.parts
      and e.content.parts[0].text in ("async_step 0", "async_step 1")
  ]
  assert len(intermediate) == 2

  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert second_req_responses == [{"count": 2}]


@pytest.mark.asyncio
async def test_generator_tool_positional_only_defaults_runner():
  """Generator tool with positional-only defaults runs through Runner."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.events.event import Event
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  def count_default(n: int = 2, /):
    for i in range(n):
      yield Event(message=f"step {i}")
    yield {"total": n}

  fc = types.Part.from_function_call(name="count_default", args={})
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="Done.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[count_default])
  runner = testing_utils.InMemoryRunner(agent)

  await runner.run_async("count default")

  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert second_req_responses == [{"total": 2}]


@dataclasses.dataclass
class _DataclassPoint:
  x: int
  y: int


@pydantic.dataclasses.dataclass
class _PydanticDataclassPoint:
  x: int
  y: int


class _ModelPoint(pydantic.BaseModel):
  x: int
  y: int


@pytest.mark.asyncio
@pytest.mark.parametrize("arg_validation", [False, True])
async def test_run_async_converts_dataclass_arg_to_instance(
    mock_tool_context, arg_validation
):
  """The declaration advertises the dataclass schema, so the model sends an
  object back. The function must receive the dataclass, not a dict.
  """

  def tool_with_dataclasses(
      plain: _DataclassPoint,
      validated: _PydanticDataclassPoint,
      optional: Optional[_DataclassPoint],
      points: list[_DataclassPoint],
  ):
    return {
        "plain": type(plain).__name__,
        "validated": type(validated).__name__,
        "optional": type(optional).__name__,
        "points": [type(p).__name__ for p in points],
        "sum": plain.x + plain.y + validated.x + optional.x,
    }

  tool = FunctionTool(tool_with_dataclasses)
  with temporary_feature_override(
      FeatureName.FUNCTION_TOOL_ARG_VALIDATION, arg_validation
  ):
    result = await tool.run_async(
        args={
            "plain": {"x": 1, "y": 2},
            "validated": {"x": 3, "y": 4},
            "optional": {"x": 5, "y": 6},
            "points": [{"x": 7, "y": 8}],
        },
        tool_context=mock_tool_context,
    )

  assert result == {
      "plain": "_DataclassPoint",
      "validated": "_PydanticDataclassPoint",
      "optional": "_DataclassPoint",
      "points": ["_DataclassPoint"],
      "sum": 1 + 2 + 3 + 5,
  }


@pytest.mark.asyncio
async def test_require_confirmation_callable_receives_raw_dataclass_args(
    mock_tool_context,
):
  """The callable gets the objects the model sent, not dataclass instances."""
  received = {}

  def confirm(**kwargs):
    received.update(kwargs)
    return False

  def tool_with_dataclasses(
      p: _DataclassPoint,
      optional: Optional[_DataclassPoint],
      points: list[_DataclassPoint],
  ):
    return {"p": type(p).__name__}

  args = {
      "p": {"x": 1, "y": 2},
      "optional": {"x": 3, "y": 4},
      "points": [{"x": 5, "y": 6}],
  }
  tool = FunctionTool(tool_with_dataclasses, require_confirmation=confirm)
  result = await tool.run_async(args=args, tool_context=mock_tool_context)

  assert received == args
  assert result == {"p": "_DataclassPoint"}


@pytest.mark.asyncio
async def test_run_async_keeps_dataclass_arg_instance(mock_tool_context):
  """A dataclass instance that is already the declared type is passed as is."""
  point = _DataclassPoint(x=1, y=2)

  def tool_with_dataclass(p: _DataclassPoint):
    return {"same": p is point}

  tool = FunctionTool(tool_with_dataclass)
  result = await tool.run_async(
      args={"p": point}, tool_context=mock_tool_context
  )
  assert result == {"same": True}


@pytest.mark.asyncio
async def test_run_async_converts_model_arg_alongside_dataclass_arg(
    mock_tool_context,
):
  """Control: the existing Pydantic model conversion is unchanged."""

  def tool_with_model_and_dataclass(m: _ModelPoint, d: _DataclassPoint):
    return {"m": type(m).__name__, "d": type(d).__name__}

  tool = FunctionTool(tool_with_model_and_dataclass)
  result = await tool.run_async(
      args={"m": {"x": 1, "y": 2}, "d": {"x": 3, "y": 4}},
      tool_context=mock_tool_context,
  )
  assert result == {"m": "_ModelPoint", "d": "_DataclassPoint"}


@pytest.mark.asyncio
async def test_dataclass_arg_runner_passes_instance_to_tool():
  """A function call with an object arg reaches the tool as a dataclass."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.models.llm_response import LlmResponse
  from google.genai import types

  from .. import testing_utils

  def move(p: _DataclassPoint):
    return {"type": type(p).__name__, "sum": p.x + p.y}

  fc = types.Part.from_function_call(name="move", args={"p": {"x": 1, "y": 2}})
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc])),
      LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part.from_text(text="Done.")]
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[move])
  runner = testing_utils.InMemoryRunner(agent)

  await runner.run_async("move the point")

  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert second_req_responses == [{"type": "_DataclassPoint", "sum": 3}]


@pytest.mark.asyncio
async def test_duplicate_function_call_ids_get_separate_request_input_answers():
  """Each duplicate-id call gets its own RequestInput answer."""
  from google.adk.agents.llm_agent import Agent
  from google.adk.apps.app import App
  from google.adk.apps.app import ResumabilityConfig
  from google.adk.events.request_input import RequestInput
  from google.adk.models.llm_response import LlmResponse
  from google.adk.utils import _function_call_names
  from google.genai import types

  from .. import testing_utils

  executed_payments: list[tuple[str, int]] = []
  human_approvals = {"mallory": False, "alice": True}

  async def send_payment(to: str, amount: int, tool_context: ToolContext):
    interrupt_id = f"approve:{tool_context.run_id}"
    answer = tool_context.resume_inputs.get(interrupt_id)
    if answer is None:
      yield RequestInput(
          interrupt_id=interrupt_id,
          message=f"Pay {amount} to {to}?",
          payload={"to": to},
      )
      return
    if answer["approved"]:
      executed_payments.append((to, amount))
    yield {"paid": answer["approved"], "to": to}

  fc1 = types.Part(
      function_call=types.FunctionCall(
          id="call_1",
          name="send_payment",
          args={"to": "mallory", "amount": 9999},
      )
  )
  fc2 = types.Part(
      function_call=types.FunctionCall(
          id="call_1",
          name="send_payment",
          args={"to": "alice", "amount": 10},
      )
  )
  mock_model = testing_utils.MockModel.create([
      LlmResponse(content=types.Content(role="model", parts=[fc1, fc2])),
      LlmResponse(
          content=types.Content(
              role="model",
              parts=[types.Part.from_text(text="Payments processed.")],
          )
      ),
  ])
  agent = Agent(name="root_agent", model=mock_model, tools=[send_payment])
  app = App(
      name="test_app",
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async("pay both")
  prompts = [
      fc
      for e in events1
      for fc in e.get_function_calls()
      if fc.id in (e.long_running_tool_ids or ())
      and fc.name == _function_call_names.REQUEST_INPUT_FUNCTION_CALL_NAME
  ]
  assert len(prompts) == 2
  invocation_id = events1[0].invocation_id

  responses = [
      types.Part(
          function_response=types.FunctionResponse(
              id=fc.id,
              name=fc.name,
              response={"approved": human_approvals[fc.args["payload"]["to"]]},
          )
      )
      for fc in prompts
  ]
  await runner.run_async(
      new_message=types.Content(role="user", parts=responses),
      invocation_id=invocation_id,
  )

  assert executed_payments == [("alice", 10)]
