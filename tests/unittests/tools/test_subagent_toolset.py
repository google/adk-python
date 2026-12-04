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

import asyncio
from typing import AsyncGenerator

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.run_config import RunConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools import SubagentToolset
from google.adk.tools.subagent_toolset import _DEPTH_STATE_KEY
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest


class _FakeWorkerModel(BaseLlm):
  """Minimal fake LLM for testing SubagentToolset workers."""

  model: str = 'fake-worker-model'
  delay_s: float = 0.0
  fail_on_substring: str | None = None
  active_calls: int = 0
  max_seen_active: int = 0

  @classmethod
  def supported_models(cls) -> list[str]:
    return ['fake-.*']

  async def generate_content_async(
      self,
      llm_request: LlmRequest,
      stream: bool = False,
  ) -> AsyncGenerator[LlmResponse, None]:
    self.active_calls += 1
    if self.active_calls > self.max_seen_active:
      self.max_seen_active = self.active_calls
    try:
      if self.delay_s:
        await asyncio.sleep(self.delay_s)
      prompt_text = ''
      if llm_request.contents:
        last = llm_request.contents[-1]
        if last.parts and last.parts[0].text:
          prompt_text = last.parts[0].text
      if self.fail_on_substring and self.fail_on_substring in prompt_text:
        raise RuntimeError(f'boom: {prompt_text}')
      sys_text = llm_request.config.system_instruction or ''
      yield LlmResponse(
          content=types.Content(
              role='model',
              parts=[
                  types.Part.from_text(
                      text=f'done:{prompt_text}|inst:{sys_text}'
                  )
              ],
          )
      )
    finally:
      self.active_calls -= 1


class _FakeCoordinatorModel(BaseLlm):
  """Minimal fake LLM that invokes run_subagents once then summarizes."""

  model: str = 'fake-coordinator-model'
  call_count: int = 0

  @classmethod
  def supported_models(cls) -> list[str]:
    return ['fake-.*']

  async def generate_content_async(
      self,
      llm_request: LlmRequest,
      stream: bool = False,
  ) -> AsyncGenerator[LlmResponse, None]:
    self.call_count += 1
    if self.call_count == 1:
      yield LlmResponse(
          content=types.Content(
              role='model',
              parts=[
                  types.Part.from_function_call(
                      name='run_subagents',
                      args={
                          'tasks': [
                              {
                                  'name': 'slice-1',
                                  'instruction': 'Be concise.',
                                  'prompt': 'task A',
                              },
                              {
                                  'name': 'slice-2',
                                  'instruction': 'Be thorough.',
                                  'prompt': 'task B',
                              },
                          ]
                      },
                  )
              ],
          )
      )
      return

    tool_resp_text = ''
    for content in llm_request.contents or []:
      for part in content.parts or []:
        if part.function_response and part.function_response.name == 'run_subagents':
          tool_resp_text = str(part.function_response.response)
    yield LlmResponse(
        content=types.Content(
            role='model',
            parts=[
                types.Part.from_text(text=f'final:{tool_resp_text}')
            ],
        )
    )


async def _make_tool_context(
    *,
    state: dict | None = None,
    agent_model: BaseLlm | str = 'fake-worker-model',
) -> ToolContext:
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app',
      user_id='user_1',
      state=state or {},
  )
  agent = LlmAgent(name='coordinator', model=agent_model)
  inv_ctx = InvocationContext(
      invocation_id='inv_1',
      agent=agent,
      session=session,
      session_service=session_service,
      run_config=RunConfig(),
  )
  return ToolContext(inv_ctx)


def test_constructor_validation() -> None:
  with pytest.raises(ValueError, match='max_workers'):
    SubagentToolset(max_workers=0)
  with pytest.raises(ValueError, match='max_tasks_per_call'):
    SubagentToolset(max_tasks_per_call=0)
  with pytest.raises(ValueError, match='max_depth'):
    SubagentToolset(max_depth=0)
  with pytest.raises(ValueError, match='max_llm_calls_per_worker'):
    SubagentToolset(max_llm_calls_per_worker=0)
  with pytest.raises(ValueError, match='worker_timeout_s'):
    SubagentToolset(worker_timeout_s=0)


@pytest.mark.asyncio
async def test_get_tools_respects_max_depth() -> None:
  toolset = SubagentToolset(default_model=_FakeWorkerModel(), max_depth=1)
  ctx_depth_0 = await _make_tool_context()
  tools_0 = await toolset.get_tools(ReadonlyContext(ctx_depth_0._invocation_context))
  assert [t.name for t in tools_0] == ['run_subagents']

  ctx_depth_1 = await _make_tool_context()
  ctx_depth_1._invocation_context.session.state[_DEPTH_STATE_KEY] = 1
  tools_1 = await toolset.get_tools(ReadonlyContext(ctx_depth_1._invocation_context))
  assert tools_1 == []


@pytest.mark.asyncio
async def test_bounded_parallel_execution_and_order_preservation() -> None:
  worker_model = _FakeWorkerModel(delay_s=0.03)
  toolset = SubagentToolset(
      default_model=worker_model,
      max_workers=2,
      max_tasks_per_call=6,
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  result = await tool.run_async(
      args={
          'tasks': [
              {'name': f'item-{i}', 'instruction': f'inst {i}', 'prompt': f'p{i}'}
              for i in range(5)
          ]
      },
      tool_context=ctx,
  )

  assert result['completed_count'] == 5
  assert result['error_count'] == 0
  assert [r['name'] for r in result['results']] == [f'item-{i}' for i in range(5)]
  assert all(r['status'] == 'completed' for r in result['results'])
  assert result['results'][2]['output'].startswith('done:p2|inst:inst 2')
  assert worker_model.max_seen_active <= 2


@pytest.mark.asyncio
async def test_timeout_and_error_isolation() -> None:
  worker_model = _FakeWorkerModel(delay_s=0.05, fail_on_substring='fail-me')
  toolset = SubagentToolset(
      default_model=worker_model,
      max_workers=3,
      worker_timeout_s=0.2,
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  result = await tool.run_async(
      args={
          'tasks': [
              {'name': 'ok_1', 'instruction': 'i1', 'prompt': 'hello'},
              {'name': 'bad_1', 'instruction': 'i2', 'prompt': 'fail-me'},
          ]
      },
      tool_context=ctx,
  )

  assert result['completed_count'] == 1
  assert result['error_count'] == 1
  assert result['results'][0]['status'] == 'completed'
  assert result['results'][1]['status'] == 'error'
  assert 'boom' in result['results'][1]['error']


@pytest.mark.asyncio
async def test_worker_timeout_status() -> None:
  worker_model = _FakeWorkerModel(delay_s=0.2)
  toolset = SubagentToolset(
      default_model=worker_model,
      worker_timeout_s=0.02,
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  result = await tool.run_async(
      args={
          'tasks': [
              {'name': 'slow', 'instruction': 'i', 'prompt': 'slow-task'},
          ]
      },
      tool_context=ctx,
  )

  assert result['completed_count'] == 0
  assert result['error_count'] == 1
  assert result['results'][0]['status'] == 'timeout'


@pytest.mark.asyncio
async def test_tool_profiles_and_recursion_stripping() -> None:
  def sample_tool(x: str) -> str:
    return f'echo:{x}'

  nested_toolset = SubagentToolset(default_model=_FakeWorkerModel())
  toolset = SubagentToolset(
      default_model=_FakeWorkerModel(),
      tools=[sample_tool, nested_toolset],
      tool_profiles={'research': [sample_tool]},
  )

  resolved_default = toolset._resolve_worker_tools(None, next_depth=1)
  assert resolved_default == [sample_tool]

  resolved_profile = toolset._resolve_worker_tools('research', next_depth=1)
  assert resolved_profile == [sample_tool]

  with pytest.raises(ValueError, match='Unknown tool profile'):
    toolset._resolve_worker_tools('missing', next_depth=1)


@pytest.mark.asyncio
async def test_validation_guards() -> None:
  toolset = SubagentToolset(
      default_model=_FakeWorkerModel(),
      max_tasks_per_call=2,
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  empty_res = await tool.run_async(args={'tasks': []}, tool_context=ctx)
  assert empty_res['error_count'] == 1
  assert 'At least one task' in empty_res['error']

  too_many_res = await tool.run_async(
      args={
          'tasks': [
              {'name': f't{i}', 'instruction': 'i', 'prompt': 'p'}
              for i in range(3)
          ]
      },
      tool_context=ctx,
  )
  assert too_many_res['error_count'] == 1
  assert 'Too many tasks' in too_many_res['error']


@pytest.mark.asyncio
async def test_end_to_end_runner_fanout() -> None:
  worker_model = _FakeWorkerModel()
  coordinator_model = _FakeCoordinatorModel()
  coordinator = LlmAgent(
      name='coordinator',
      model=coordinator_model,
      instruction='Delegate slices with run_subagents.',
      tools=[SubagentToolset(default_model=worker_model, max_workers=2)],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='fanout_app',
      user_id='user_1',
  )
  runner = Runner(
      app_name='fanout_app',
      agent=coordinator,
      session_service=session_service,
  )

  final_text = ''
  async for event in runner.run_async(
      user_id='user_1',
      session_id=session.id,
      new_message=types.Content(
          role='user',
          parts=[types.Part.from_text(text='Do both tasks')],
      ),
  ):
    if event.content and event.content.parts and event.content.parts[0].text:
      final_text = event.content.parts[0].text

  await runner.close()
  assert final_text.startswith('final:')
  assert 'done:task A|inst:Be concise.' in final_text
  assert 'done:task B|inst:Be thorough.' in final_text
