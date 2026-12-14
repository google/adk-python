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

"""Tests for the local Gemini < 3.0 built-in search + function calling check."""

from __future__ import annotations

from unittest import mock

from google.adk.agents.llm_agent import Agent
from google.adk.flows.llm_flows.tools._agent_tools import process_agent_tools
from google.adk.live import LiveRequestQueue
from google.adk.models.llm_request import LlmRequest
from google.adk.tools.enterprise_search_tool import EnterpriseWebSearchTool
from google.adk.tools.google_search_tool import GoogleSearchTool
from google.adk.tools.vertex_ai_search_tool import VertexAiSearchTool
import pytest

from .... import testing_utils

_DATA_STORE_ID = (
    'projects/p/locations/global/collections/default_collection/dataStores/ds'
)


def run_sandbox_command(command: str) -> str:
  """Runs a command in a sandbox.

  Args:
    command: The command to run.
  """
  return command


async def _process(agent: Agent, model: str, *, live: bool = False):
  ctx = await testing_utils.create_invocation_context(
      agent=agent, user_content='hi'
  )
  if live:
    ctx.live_request_queue = LiveRequestQueue()
  llm_request = LlmRequest(model=model)
  await process_agent_tools(ctx, llm_request)
  return llm_request


@pytest.mark.asyncio
@pytest.mark.parametrize('model', ['gemini-2.5-flash', 'gemini-2.5-pro'])
async def test_vertex_ai_search_with_function_tool_raises_on_gemini_2(model):
  agent = Agent(
      name='root_agent',
      model=model,
      tools=[
          VertexAiSearchTool(data_store_id=_DATA_STORE_ID),
          run_sandbox_command,
      ],
  )

  with pytest.raises(ValueError) as exc_info:
    await _process(agent, model)

  message = str(exc_info.value)
  assert "Agent 'root_agent'" in message
  assert 'VertexAiSearchTool' in message
  assert 'run_sandbox_command' in message
  assert 'Gemini 3+' in message
  assert 'bypass_multi_tools_limit=True on VertexAiSearchTool' in message


@pytest.mark.asyncio
async def test_google_search_with_function_tool_raises_on_gemini_2():
  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[GoogleSearchTool(), run_sandbox_command],
  )

  with pytest.raises(
      ValueError,
      match='bypass_multi_tools_limit=True on GoogleSearchTool',
  ):
    await _process(agent, 'gemini-2.5-flash')


@pytest.mark.asyncio
async def test_enterprise_web_search_error_does_not_suggest_bypass():
  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[EnterpriseWebSearchTool(), run_sandbox_command],
  )

  with pytest.raises(ValueError, match='EnterpriseWebSearchTool') as exc_info:
    await _process(agent, 'gemini-2.5-flash')

  assert 'bypass_multi_tools_limit' not in str(exc_info.value)


@pytest.mark.asyncio
async def test_bypass_multi_tools_limit_does_not_raise():
  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[
          VertexAiSearchTool(
              data_store_id=_DATA_STORE_ID, bypass_multi_tools_limit=True
          ),
          run_sandbox_command,
      ],
  )
  pytest.importorskip('google.cloud.discoveryengine_v1beta')
  with (
      mock.patch(
          'google.auth.default', return_value=(mock.MagicMock(), 'project')
      ),
      mock.patch('google.cloud.discoveryengine_v1beta.SearchServiceClient'),
  ):
    llm_request = await _process(agent, 'gemini-2.5-flash')

  assert not any(t.retrieval for t in llm_request.config.tools)
  assert 'run_sandbox_command' in llm_request.tools_dict


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model', ['gemini-3-flash-preview', 'gemini-3.5-flash']
)
async def test_gemini_3_allows_builtin_search_with_function_tool(model):
  agent = Agent(
      name='root_agent',
      model=model,
      tools=[
          VertexAiSearchTool(data_store_id=_DATA_STORE_ID),
          run_sandbox_command,
      ],
  )

  llm_request = await _process(agent, model)

  assert any(t.retrieval for t in llm_request.config.tools)
  assert 'run_sandbox_command' in llm_request.tools_dict


@pytest.mark.asyncio
async def test_builtin_search_alone_does_not_raise():
  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[VertexAiSearchTool(data_store_id=_DATA_STORE_ID)],
  )

  llm_request = await _process(agent, 'gemini-2.5-flash')

  assert any(t.retrieval for t in llm_request.config.tools)


@pytest.mark.asyncio
async def test_live_mode_is_not_checked():
  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[GoogleSearchTool(), run_sandbox_command],
  )

  await _process(agent, 'gemini-2.5-flash', live=True)


@pytest.mark.asyncio
async def test_google_search_model_override_to_gemini_3_does_not_raise():
  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[
          GoogleSearchTool(model='gemini-3-flash-preview'),
          run_sandbox_command,
      ],
  )

  llm_request = await _process(agent, 'gemini-2.5-flash')

  assert llm_request.model == 'gemini-3-flash-preview'
  assert any(t.google_search for t in llm_request.config.tools)
  assert 'run_sandbox_command' in llm_request.tools_dict


@pytest.mark.asyncio
async def test_multiple_builtin_search_tools_without_functions_does_not_raise():
  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[
          GoogleSearchTool(),
          VertexAiSearchTool(data_store_id=_DATA_STORE_ID),
      ],
  )

  llm_request = await _process(agent, 'gemini-2.5-flash')

  assert any(t.google_search for t in llm_request.config.tools)
  assert any(t.retrieval for t in llm_request.config.tools)


@pytest.mark.asyncio
async def test_many_function_tools_are_truncated_in_error_message():
  def make_tool(idx: int):
    def fn(x: str) -> str:
      return x

    fn.__name__ = f'tool_{idx}'
    return fn

  agent = Agent(
      name='root_agent',
      model='gemini-2.5-flash',
      tools=[
          VertexAiSearchTool(data_store_id=_DATA_STORE_ID),
          *(make_tool(i) for i in range(7)),
      ],
  )

  with pytest.raises(ValueError) as exc_info:
    await _process(agent, 'gemini-2.5-flash')

  message = str(exc_info.value)
  assert 'tool_0, tool_1, tool_2, tool_3, tool_4, ... (+2 more)' in message
  assert 'tool_5' not in message
