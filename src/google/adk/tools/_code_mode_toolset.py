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

"""Code mode: lets the model call many tools by writing one Python program."""

from __future__ import annotations

import asyncio
import builtins
import io
import json
import logging
import math
import re
import textwrap
import traceback
from typing import Any
from typing import Callable
from typing import Optional
from typing import Union

from google.genai import types
from typing_extensions import override

from ..agents.readonly_context import ReadonlyContext
from .base_tool import BaseTool
from .base_toolset import BaseToolset
from .function_tool import FunctionTool
from .tool_context import ToolContext

logger = logging.getLogger('google_adk.' + __name__)

_DEFAULT_TIMEOUT_SECONDS = 60.0

_JSON_TO_PY = {
    'string': 'str',
    'integer': 'int',
    'number': 'float',
    'boolean': 'bool',
    'array': 'list',
    'object': 'dict',
}

# The only builtins the generated program can see. There is no `__import__`, so
# `import` statements fail; `json`, `math`, `re` and `asyncio` are provided.
_ALLOWED_BUILTINS = (
    'abs all any bool dict enumerate filter float int isinstance len list map '
    'max min range repr reversed round set sorted str sum tuple zip '
    'Exception ValueError TypeError KeyError IndexError RuntimeError '
    'StopIteration True False None'
).split()


class ToolRequiresConfirmationError(RuntimeError):
  """Raised in the program when it calls a tool that needs confirmation."""


def _py_type(schema: Any) -> str:
  """Returns a Python type name for a (genai or JSON) schema."""
  if schema is None:
    return 'Any'
  raw = (
      schema.get('type')
      if isinstance(schema, dict)
      else getattr(schema, 'type', None)
  )
  raw = getattr(raw, 'value', raw)
  return _JSON_TO_PY.get(str(raw).lower(), 'Any') if raw else 'Any'


def _properties(
    decl: types.FunctionDeclaration,
) -> tuple[dict[str, Any], set[str]]:
  schema = decl.parameters_json_schema or decl.parameters
  if schema is None:
    return {}, set()
  if isinstance(schema, dict):
    return schema.get('properties') or {}, set(schema.get('required') or [])
  return schema.properties or {}, set(schema.required or [])


def _signature(tool: BaseTool) -> str:
  """Renders the Python stub the model sees for one tool."""
  decl = tool._get_declaration()  # pylint: disable=protected-access
  params, required = _properties(decl) if decl else ({}, set())
  ordered = sorted(params, key=lambda name: name not in required)
  args = ', '.join(
      f'{name}: {_py_type(params[name])}'
      + ('' if name in required else ' = None')
      for name in ordered
  )
  doc = (tool.description or '').strip().splitlines()
  summary = f'  """{doc[0]}"""' if doc else '  ...'
  return f'async def {tool.name}({args}):\n{summary}'


class _ExecuteCodeTool(BaseTool):
  """The single tool the model sees in code mode."""

  def __init__(
      self,
      *,
      name: str,
      tools: dict[str, BaseTool],
      timeout_seconds: float,
  ) -> None:
    stubs = '\n\n'.join(_signature(tool) for tool in tools.values())
    super().__init__(
        name=name,
        description=(
            'Runs a Python program that calls the functions below. Prefer this'
            ' to separate calls when a task needs several tools, loops over'
            ' results or filtering. The program is the body of an async'
            ' function: use `await` for every call, `print()` what you want'
            ' to read back, or `return` a JSON-serializable value. `import` is'
            ' not available; `json`, `math`, `re` and `asyncio` are'
            ' already imported. State does not persist between runs.\n\n'
            + stubs
        ),
    )
    self._tools = tools
    self._timeout_seconds = timeout_seconds

  @override
  def _get_declaration(self) -> Optional[types.FunctionDeclaration]:
    return types.FunctionDeclaration(
        name=self.name,
        description=self.description,
        parameters_json_schema={
            'type': 'object',
            'properties': {
                'code': {
                    'type': 'string',
                    'description': 'The Python program to run.',
                }
            },
            'required': ['code'],
        },
    )

  def _bind(
      self, tool: BaseTool, tool_context: ToolContext
  ) -> Callable[..., Any]:
    async def call(**kwargs: Any) -> Any:
      args = {k: v for k, v in kwargs.items() if v is not None}
      if await tool.check_require_confirmation(args, tool_context):
        raise ToolRequiresConfirmationError(
            f'{tool.name} requires confirmation and cannot be called from'
            ' code mode.'
        )
      return await tool.run_async(args=args, tool_context=tool_context)

    call.__name__ = tool.name
    return call

  @override
  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    code = args.get('code')
    if not isinstance(code, str) or not code.strip():
      return {'error': 'Missing `code`.'}

    stdout = io.StringIO()

    def _print(*values: Any, sep: str = ' ', end: str = '\n', **_: Any) -> None:
      stdout.write(sep.join(str(v) for v in values) + end)

    safe_builtins = {n: getattr(builtins, n) for n in _ALLOWED_BUILTINS}
    safe_builtins['print'] = _print
    namespace: dict[str, Any] = {
        '__builtins__': safe_builtins,
        'json': json,
        'math': math,
        're': re,
        'asyncio': asyncio,
    }
    for name, tool in self._tools.items():
      namespace[name] = self._bind(tool, tool_context)

    source = 'async def __code_mode_main__():\n' + textwrap.indent(code, '  ')
    try:
      exec(compile(source, '<code_mode>', 'exec'), namespace)  # pylint: disable=exec-used
      result = await asyncio.wait_for(
          namespace['__code_mode_main__'](), timeout=self._timeout_seconds
      )
    except asyncio.TimeoutError:
      return {
          'error': f'Timed out after {self._timeout_seconds} seconds.',
          'stdout': stdout.getvalue(),
      }
    except Exception:  # pylint: disable=broad-except
      # Show the model its own frames only.
      tb = traceback.format_exc().splitlines()
      tail = [
          line
          for line in tb
          if '<code_mode>' in line or not line.startswith('  File')
      ]
      return {'error': '\n'.join(tail[-8:]), 'stdout': stdout.getvalue()}

    response: dict[str, Any] = {'stdout': stdout.getvalue()}
    if result is not None:
      response['result'] = result
    return response


class CodeModeToolset(BaseToolset):
  """Exposes many tools to the model as one `execute_code` tool.

  Instead of one function call per tool, the model writes a short Python
  program that calls the wrapped tools as async functions, loops over results
  and prints only what it needs. This saves tokens (one tool declaration,
  intermediate results stay out of the context) and round trips.

  Example:
    ```python
    agent = Agent(
        name='assistant',
        model='gemini-flash-latest',
        tools=[CodeModeToolset(tools=[get_weather, McpToolset(...)])],
    )
    ```

  Warning:
    The program is generated by the model and runs in the agent's own process,
    with a restricted set of builtins and no `import`. That is not a security
    boundary: do not use code mode where the model, or content it reads, is
    not trusted. Wrapped tools keep their own permissions; a tool that requires
    confirmation cannot be called from code mode. Plugin and agent tool
    callbacks run for `execute_code`, not for each wrapped tool.
  """

  def __init__(
      self,
      tools: list[Union[BaseTool, BaseToolset, Callable[..., Any]]],
      *,
      tool_name: str = 'execute_code',
      timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
      tool_name_prefix: Optional[str] = None,
  ) -> None:
    """Initializes the toolset.

    Args:
      tools: The tools to expose as Python functions: tools, toolsets, or plain
        Python functions.
      tool_name: Name of the tool the model sees.
      timeout_seconds: Maximum run time of one program.
      tool_name_prefix: Optional prefix for the `execute_code` tool name.
    """
    super().__init__(tool_name_prefix=tool_name_prefix)
    self._tools = list(tools)
    self._tool_name = tool_name
    self._timeout_seconds = timeout_seconds

  @override
  async def get_tools(
      self, readonly_context: Optional[ReadonlyContext] = None
  ) -> list[BaseTool]:
    resolved: dict[str, BaseTool] = {}
    for item in self._tools:
      if isinstance(item, BaseToolset):
        found = await item.get_tools_with_prefix(readonly_context)
      elif isinstance(item, BaseTool):
        found = [item]
      else:
        found = [FunctionTool(item)]
      for tool in found:
        if not tool.name.isidentifier():
          logger.warning(
              'Skipping %r in code mode: its name is not a Python identifier.',
              tool.name,
          )
          continue
        resolved[tool.name] = tool
    return [
        _ExecuteCodeTool(
            name=self._tool_name,
            tools=resolved,
            timeout_seconds=self._timeout_seconds,
        )
    ]

  @override
  async def close(self) -> None:
    for item in self._tools:
      if isinstance(item, BaseToolset):
        await item.close()
