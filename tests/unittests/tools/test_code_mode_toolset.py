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

"""Tests for CodeModeToolset."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

from google.adk.agents.llm_agent import LlmAgent
from google.adk.tools import CodeModeToolset
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .. import testing_utils


def get_weather(city: str) -> dict:
  """Returns the weather of a city."""
  return {'city': city, 'temp': {'madrid': 20, 'oslo': 3}[city]}


def add(a: int, b: int = 1) -> int:
  """Adds two numbers."""
  return a + b


async def _execute(toolset: CodeModeToolset, code: str) -> dict[str, Any]:
  (tool,) = await toolset.get_tools()
  return await tool.run_async(args={'code': code}, tool_context=MagicMock())


async def test_exposes_a_single_tool_with_one_stub_per_wrapped_tool():
  toolset = CodeModeToolset(tools=[get_weather, add])

  tools = await toolset.get_tools()

  assert [t.name for t in tools] == ['execute_code']
  description = tools[0].description
  assert 'async def get_weather(city: str):' in description
  assert 'async def add(a: int, b: int = None):' in description
  assert 'Returns the weather of a city.' in description
  decl = tools[0]._get_declaration()
  assert decl.name == 'execute_code'


async def test_program_can_loop_over_tools_and_return_a_value():
  toolset = CodeModeToolset(tools=[get_weather, add])

  result = await _execute(
      toolset,
      """
temps = []
for city in ['madrid', 'oslo']:
  temps.append((await get_weather(city=city))['temp'])
print('temps', temps)
return await add(a=sum(temps), b=100)
""",
  )

  assert result == {'stdout': 'temps [20, 3]\n', 'result': 123}


async def test_optional_arguments_use_the_tool_default():
  toolset = CodeModeToolset(tools=[add])

  result = await _execute(toolset, 'return await add(a=1)')

  assert result['result'] == 2


async def test_imports_are_not_available():
  toolset = CodeModeToolset(tools=[add])

  result = await _execute(toolset, 'import os\nreturn os.getcwd()')

  assert 'error' in result
  assert 'result' not in result


async def test_error_is_returned_to_the_model_with_prior_output():
  toolset = CodeModeToolset(tools=[get_weather])

  result = await _execute(
      toolset, "print('before')\nawait get_weather(city='atlantis')"
  )

  assert 'KeyError' in result['error']
  assert result['stdout'] == 'before\n'


async def test_program_that_runs_too_long_times_out():
  async def forever() -> str:
    """Never returns."""
    await asyncio.sleep(60)
    return 'x'

  toolset = CodeModeToolset(tools=[forever], timeout_seconds=0.05)

  result = await _execute(toolset, 'return await forever()')

  assert 'Timed out' in result['error']


async def test_tool_requiring_confirmation_cannot_be_called():
  class Guarded(BaseTool):

    def __init__(self):
      super().__init__(name='delete_all', description='Deletes everything.')
      self.ran = False

    async def check_require_confirmation(self, args, tool_context) -> bool:
      return True

    async def run_async(self, *, args, tool_context):
      self.ran = True

  guarded = Guarded()
  toolset = CodeModeToolset(tools=[guarded])

  result = await _execute(toolset, 'return await delete_all()')

  assert 'requires confirmation' in result['error']
  assert not guarded.ran


async def test_wrapped_toolsets_are_expanded_and_closed():
  class Inner(BaseToolset):
    closed = False

    async def get_tools(self, readonly_context=None):
      from google.adk.tools.function_tool import FunctionTool

      return [FunctionTool(add)]

    async def close(self):
      Inner.closed = True

  toolset = CodeModeToolset(tools=[Inner()])

  result = await _execute(toolset, 'return await add(a=2, b=3)')
  await toolset.close()

  assert result['result'] == 5
  assert Inner.closed


async def test_agent_runs_a_program_in_one_model_turn():
  program = (
      "a = await get_weather(city='madrid')\n"
      "b = await get_weather(city='oslo')\n"
      "return a['temp'] - b['temp']"
  )
  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='execute_code', args={'code': program}
          ),
          'The difference is 17 degrees.',
      ]
  )
  model.requests = []
  agent = LlmAgent(
      name='agent',
      model=model,
      tools=[CodeModeToolset(tools=[get_weather, add])],
  )
  runner = testing_utils.InMemoryRunner(agent)

  events = runner.run('How much warmer is Madrid than Oslo?')

  declared = [
      d.name
      for t in model.requests[0].config.tools
      for d in t.function_declarations
  ]
  assert declared == ['execute_code']
  responses = [
      p.function_response.response
      for e in events
      if e.content
      for p in e.content.parts or []
      if p.function_response
  ]
  assert responses == [{'stdout': '', 'result': 17}]
