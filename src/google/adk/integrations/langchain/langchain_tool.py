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

from collections.abc import Callable
import inspect
from typing import Any

from google.genai import types
from langchain_core.tools import BaseTool as LangchainBaseTool
from langchain_core.tools import Tool
from langchain_core.tools.structured import StructuredTool
from typing_extensions import override

from ...tools import _automatic_function_calling_util
from ...tools.function_tool import FunctionTool
from ...tools.tool_configs import BaseToolConfig
from ...tools.tool_configs import ToolArgsConfig
from ...tools.tool_context import ToolContext


def _schema_field_is_required(field: Any) -> bool:
  """True when a Pydantic v2 or v1 schema field has no default."""
  is_required = getattr(field, 'is_required', None)
  if callable(is_required):
    return bool(is_required())
  return bool(getattr(field, 'required', False))


class LangchainTool(FunctionTool):
  """Adapter class that wraps a Langchain tool for use with ADK.

  This adapter converts Langchain tools into a format compatible with Google's
  generative AI function calling interface. It preserves the tool's name,
  description, and functionality while adapting its schema.

  The original tool's name and description can be overridden if needed.

  Args:
      tool: A Langchain tool to wrap (BaseTool or a tool with a .run method)
      name: Optional override for the tool's name
      description: Optional override for the tool's description

  Examples::

      from langchain.tools import DuckDuckGoSearchTool
      from google.adk.integrations.langchain import LangchainTool

      search_tool = DuckDuckGoSearchTool()
      wrapped_tool = LangchainTool(search_tool)
  """

  _langchain_tool: LangchainBaseTool | object
  """The wrapped langchain tool."""

  _return_direct: bool
  """Whether the wrapped tool's result should be returned without summarization."""

  def __init__(
      self,
      tool: LangchainBaseTool | object,
      name: str | None = None,
      description: str | None = None,
  ):
    if not hasattr(tool, 'run') and not hasattr(tool, '_run'):
      raise ValueError(
          "Tool must be a Langchain tool, have a 'run' or '_run' method."
      )

    # Determine which function to use
    func: Callable[..., Any] | None = None
    # StructuredTool is func-first. A Tool subclass that overrides _run keeps
    # the override, matching LangChain's own Tool.run().
    if isinstance(tool, StructuredTool) or (
        isinstance(tool, Tool) and type(tool)._run is Tool._run
    ):
      func = tool.func
      # For async tools, func might be None but coroutine exists
      if func is None and hasattr(tool, 'coroutine') and tool.coroutine:
        func = tool.coroutine
      # StructuredTool._run and Tool._run take a config argument the model
      # cannot supply.
      if func is None and type(tool)._run in (StructuredTool._run, Tool._run):
        raise ValueError(
            'This is not supported. A StructuredTool or Tool must have a'
            ' func, a coroutine, or a subclass that overrides _run. The tool'
            f' is: {type(tool)}'
        )
    if func is None:
      if hasattr(tool, '_run') or hasattr(tool, 'run'):
        func = (
            getattr(tool, '_run')
            if hasattr(tool, '_run')
            else getattr(tool, 'run')
        )
      else:
        raise ValueError(
            'This is not supported. Tool must be a Langchain tool, have a'
            " 'run' or '_run' method. The tool is: ",
            type(tool),
        )

    super().__init__(func)
    # run_manager is a special parameter for langchain tool
    self._ignore_params.append('run_manager')
    self._langchain_tool = tool
    self._return_direct = getattr(tool, 'return_direct', False)

    # Set name: priority is 1) explicitly provided name, 2) tool's name, 3) default
    if name:
      self.name = name
    elif hasattr(tool, 'name') and tool.name:
      self.name = tool.name
    # else: keep default from FunctionTool

    # Set description: similar priority
    if description:
      self.description = description
    elif hasattr(tool, 'description') and tool.description:
      self.description = tool.description
    # else: keep default from FunctionTool

  @override
  def _get_mandatory_args(self) -> list[str]:
    """Required names from the LangChain schema, when the tool has one.

    FunctionTool reads the wrapped callable. A schema default is optional to
    the model even when that callable has no Python default, so the mandatory
    check has to follow the schema or it rejects a call LangChain would fill in.
    """
    if isinstance(self._langchain_tool, LangchainBaseTool):
      schema = getattr(self._langchain_tool, 'args_schema', None)
      fields = getattr(schema, 'model_fields', None) or getattr(
          schema, '__fields__', None
      )
      if fields:
        return [
            name
            for name, field in fields.items()
            if _schema_field_is_required(field)
            and name not in self._ignore_params
        ]
    return super()._get_mandatory_args()

  @override
  async def _invoke_callable(
      self, target: Callable[..., Any], args_to_call: dict[str, Any]
  ) -> Any:
    """Run a BaseTool through ainvoke so LangChain's contract applies.

    Calling func or _run skips response_format, handle_tool_error, and schema
    defaults. run_async still does validation, the mandatory-argument check,
    and confirmation before this runs. An async func stored with coroutine
    left unset comes back as a coroutine and is awaited here.
    """
    if target is self.func and isinstance(
        self._langchain_tool, LangchainBaseTool
    ):
      invoke_args = {
          key: value
          for key, value in args_to_call.items()
          if key not in self._ignore_params
      }
      invoke_tool = self._langchain_tool
      if (
          isinstance(invoke_tool, StructuredTool)
          and invoke_tool.func is not None
          and type(invoke_tool)._run is not StructuredTool._run
      ):
        # ADK runs func when a StructuredTool subclass also overrides _run.
        # Use a copy so the caller's tool and its LangChain settings are kept.
        fields = getattr(StructuredTool, 'model_fields', None)
        if fields is None:
          fields = getattr(StructuredTool, '__fields__')
        values = {name: getattr(invoke_tool, name) for name in fields}
        invoke_tool = StructuredTool(**values)
      result = await invoke_tool.ainvoke(invoke_args)
      if inspect.iscoroutine(result):
        result = await result
      return result
    return await super()._invoke_callable(target, args_to_call)

  @override
  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    result = await super().run_async(args=args, tool_context=tool_context)
    # An error result means the tool never ran (e.g. missing mandatory args);
    # it has to stay summarizable so the model sees it and can retry.
    if self._return_direct and not (
        isinstance(result, dict) and result.get('error')
    ):
      tool_context.actions.skip_summarization = True
    return result

  @override
  def _get_declaration(self) -> types.FunctionDeclaration:
    """Build the function declaration for the tool.

    Returns:
        A FunctionDeclaration object that describes the tool's interface.

    Raises:
        ValueError: If the tool schema cannot be correctly parsed.
    """
    try:
      # There are two types of tools:
      # 1. BaseTool: the tool is defined in langchain_core.tools.
      # 2. Other tools: the tool doesn't inherit any class but follow some
      #    conventions, like having a "run" method.
      # Handle BaseTool type (preferred Langchain approach)
      if isinstance(self._langchain_tool, LangchainBaseTool):
        tool_wrapper = Tool(
            name=self.name,
            func=self.func,
            description=self.description,
        )

        # Add schema if available
        if (
            hasattr(self._langchain_tool, 'args_schema')
            and self._langchain_tool.args_schema
        ):
          tool_wrapper.args_schema = self._langchain_tool.args_schema

          return _automatic_function_calling_util.build_function_declaration_for_langchain(
              False,
              self.name,
              self.description,
              self.func,
              tool_wrapper.args,
          )

      # Need to provide a way to override the function names and descriptions
      # as the original function names are mostly ".run" and the descriptions
      # may not meet users' needs
      function_decl = super()._get_declaration()
      if function_decl is None:
        raise ValueError('The tool declaration could not be built.')
      function_decl.name = self.name
      function_decl.description = self.description
      return function_decl

    except Exception as e:
      raise ValueError(
          f'Failed to build function declaration for Langchain tool: {e}'
      ) from e

  @override
  @classmethod
  def from_config(
      cls: type[LangchainTool], config: ToolArgsConfig, config_abs_path: str
  ) -> LangchainTool:
    from ...agents import config_agent_utils

    langchain_tool_config = LangchainToolConfig.model_validate(
        config.model_dump()
    )
    tool = config_agent_utils.resolve_fully_qualified_name(
        langchain_tool_config.tool
    )
    name = langchain_tool_config.name
    description = langchain_tool_config.description
    return cls(tool, name=name, description=description)


class LangchainToolConfig(BaseToolConfig):
  tool: str
  """The fully qualified path of the Langchain tool instance."""

  name: str = ''
  """The name of the tool."""

  description: str = ''
  """The description of the tool."""
