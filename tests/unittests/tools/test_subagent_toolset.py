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

"""Tests for SubagentToolset."""

from __future__ import annotations

import asyncio
from typing import Any
from typing import AsyncGenerator

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.run_config import RunConfig
from google.adk.features import FeatureName
from google.adk.features import is_feature_enabled
from google.adk.features import override_feature_enabled
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools import SubagentToolset
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest
from typing_extensions import override


class _FakeWorkerModel(BaseLlm):
  """Minimal fake LLM for testing SubagentToolset workers."""

  model: str = 'fake-worker-model'
  delay_s: float = 0.0
  fail_on_substring: str | None = None
  active_calls: int = 0
  max_seen_active: int = 0
  seen_tool_names: list[list[str]] = []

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
    self.seen_tool_names.append(sorted(llm_request.tools_dict.keys()))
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


class _TrackingToolset(BaseToolset):
  """Toolset that counts get_tools and close calls."""

  def __init__(self) -> None:
    super().__init__()
    self.close_count = 0
    self.closed = False

  @override
  async def get_tools(
      self,
      readonly_context: ReadonlyContext | None = None,
  ) -> list[BaseTool]:
    if self.closed:
      raise RuntimeError('Toolset was closed prematurely.')
    return []

  @override
  async def close(self) -> None:
    self.closed = True
    self.close_count += 1


class _TrackingPlugin(BasePlugin):
  """Plugin that counts close calls."""

  def __init__(self) -> None:
    super().__init__(name='tracking_plugin')
    self.close_count = 0

  @override
  async def close(self) -> None:
    self.close_count += 1


async def _make_tool_context(
    *,
    state: dict[str, Any] | None = None,
    agent: BaseAgent | None = None,
    agent_model: BaseLlm | str = 'fake-worker-model',
) -> ToolContext:
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app',
      user_id='user_1',
      state=state or {},
  )
  resolved_agent = agent or LlmAgent(name='coordinator', model=agent_model)
  inv_ctx = InvocationContext(
      invocation_id='inv_1',
      agent=resolved_agent,
      session=session,
      session_service=session_service,
      run_config=RunConfig(),
  )
  return ToolContext(inv_ctx)


@pytest.mark.parametrize(
    ('kwargs', 'match'),
    [
        ({'max_workers': 0}, 'max_workers'),
        ({'max_tasks_per_call': 0}, 'max_tasks_per_call'),
        ({'max_depth': 0}, 'max_depth'),
        ({'max_llm_calls_per_worker': 0}, 'max_llm_calls_per_worker'),
        ({'worker_timeout_s': 0}, 'worker_timeout_s'),
        ({'worker_timeout_s': -1.0}, 'worker_timeout_s'),
    ],
)
def test_constructor_rejects_invalid_limits(
    kwargs: dict[str, Any], match: str
) -> None:
  """Invalid numeric bounds raise ValueError at construction."""
  with pytest.raises(ValueError, match=match):
    SubagentToolset(**kwargs)


@pytest.mark.parametrize('use_json_schema', [True, False])
async def test_tool_declaration_exposes_tasks_schema(
    use_json_schema: bool,
) -> None:
  """FunctionDeclaration includes the tasks schema under both schema modes."""
  toolset = SubagentToolset(
      default_model=_FakeWorkerModel(),
      tool_name_prefix='team',
  )
  previous = is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL)
  override_feature_enabled(
      FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, use_json_schema
  )
  try:
    tools = await toolset.get_tools_with_prefix()
    decl = tools[0]._get_declaration()
  finally:
    override_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, previous)

  assert decl is not None
  assert decl.name == 'team_run_subagents'
  if use_json_schema:
    assert decl.parameters_json_schema is not None
    assert 'tasks' in decl.parameters_json_schema['properties']
  else:
    assert decl.parameters is not None
    assert decl.parameters.properties is not None
    assert 'tasks' in decl.parameters.properties


async def test_tool_filter_controls_exposed_tool() -> None:
  """tool_filter list and predicate hide or allow run_subagents."""
  excluded = SubagentToolset(
      default_model=_FakeWorkerModel(),
      tool_filter=['other_tool'],
  )
  assert await excluded.get_tools() == []

  included = SubagentToolset(
      default_model=_FakeWorkerModel(),
      tool_filter=['run_subagents'],
  )
  assert [t.name for t in await included.get_tools()] == ['run_subagents']

  predicate_excluded = SubagentToolset(
      default_model=_FakeWorkerModel(),
      tool_filter=lambda tool, ctx=None: False,
  )
  assert await predicate_excluded.get_tools() == []


async def test_bounded_parallel_execution_and_order_preservation() -> None:
  """Workers run with bounded concurrency and return results in input order."""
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
              {
                  'name': f'item-{i}',
                  'instruction': f'inst {i}',
                  'prompt': f'p{i}',
              }
              for i in range(5)
          ]
      },
      tool_context=ctx,
  )

  expected_names = [f'item-{i}' for i in range(5)]
  assert result['completed_count'] == 5
  assert result['error_count'] == 0
  assert [r['name'] for r in result['results']] == expected_names
  assert all(r['status'] == 'completed' for r in result['results'])
  assert result['results'][2]['output'].startswith('done:p2|inst:inst 2')
  assert worker_model.max_seen_active <= 2


async def test_error_isolation_across_workers() -> None:
  """One failing worker does not abort healthy sibling workers."""
  worker_model = _FakeWorkerModel(delay_s=0.02, fail_on_substring='fail-me')
  toolset = SubagentToolset(
      default_model=worker_model,
      max_workers=3,
      worker_timeout_s=0.5,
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


async def test_worker_timeout_status() -> None:
  """A worker exceeding worker_timeout_s reports timeout status."""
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


async def test_tool_profiles_and_recursion_guard_via_run_async() -> None:
  """Workers receive profile tools, strip nested fan-out at max_depth, and
  reject unknown profiles."""

  def default_tool(x: str) -> str:
    return f'default:{x}'

  def research_tool(x: str) -> str:
    return f'research:{x}'

  worker_model = _FakeWorkerModel()
  nested_toolset = SubagentToolset(default_model=worker_model)
  toolset = SubagentToolset(
      default_model=worker_model,
      tools=[default_tool, nested_toolset],
      tool_profiles={'research': [research_tool, nested_toolset]},
      max_depth=1,
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  result = await tool.run_async(
      args={
          'tasks': [
              {'name': 'def_worker', 'instruction': 'i', 'prompt': 'p1'},
              {
                  'name': 'res_worker',
                  'instruction': 'i',
                  'prompt': 'p2',
                  'profile': 'research',
              },
              {
                  'name': 'bad_profile',
                  'instruction': 'i',
                  'prompt': 'p3',
                  'profile': 'missing',
              },
          ]
      },
      tool_context=ctx,
  )

  assert result['completed_count'] == 2
  assert result['error_count'] == 1
  assert 'Unknown tool profile' in result['results'][2]['error']
  assert sorted(worker_model.seen_tool_names) == [
      ['default_tool'],
      ['research_tool'],
  ]


async def test_max_depth_two_allows_one_nested_level() -> None:
  """max_depth=2 exposes run_subagents to depth-1 workers but hides it at
  depth 2."""

  class _DepthAwareModel(BaseLlm):
    model: str = 'fake-depth-model'
    calls: int = 0
    depth2_tools: list[str] = []

    @classmethod
    def supported_models(cls) -> list[str]:
      return ['fake-.*']

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
      self.calls += 1
      if 'run_subagents' in llm_request.tools_dict and self.calls == 1:
        yield LlmResponse(
            content=types.Content(
                role='model',
                parts=[
                    types.Part.from_function_call(
                        name='run_subagents',
                        args={
                            'tasks': [{
                                'name': 'leaf',
                                'instruction': 'leaf inst',
                                'prompt': 'leaf prompt',
                            }]
                        },
                    )
                ],
            )
        )
        return
      if 'run_subagents' not in llm_request.tools_dict:
        self.depth2_tools = sorted(llm_request.tools_dict.keys())
      yield LlmResponse(
          content=types.Content(
              role='model',
              parts=[types.Part.from_text(text=f'ok-{self.calls}')],
          )
      )

  model = _DepthAwareModel()
  inner = SubagentToolset(default_model=model, max_depth=2)
  outer = SubagentToolset(default_model=model, tools=[inner], max_depth=2)
  tool = (await outer.get_tools())[0]
  ctx = await _make_tool_context()

  result = await tool.run_async(
      args={
          'tasks': [
              {'name': 'mid', 'instruction': 'mid inst', 'prompt': 'mid'},
          ]
      },
      tool_context=ctx,
  )

  assert result['completed_count'] == 1
  assert result['error_count'] == 0
  assert 'run_subagents' not in model.depth2_tools


async def test_shared_toolsets_and_plugins_survive_parallel_workers() -> None:
  """Parallel workers do not close shared toolsets or explicit plugins until
  SubagentToolset.close() is called."""
  shared_toolset = _TrackingToolset()
  shared_plugin = _TrackingPlugin()
  worker_model = _FakeWorkerModel(delay_s=0.02)
  toolset = SubagentToolset(
      default_model=worker_model,
      tools=[shared_toolset],
      tool_profiles={'alt': [shared_toolset]},
      plugins=[shared_plugin],
      max_workers=2,
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  first = await tool.run_async(
      args={
          'tasks': [
              {'name': 'w1', 'instruction': 'i', 'prompt': 'p1'},
              {'name': 'w2', 'instruction': 'i', 'prompt': 'p2'},
          ]
      },
      tool_context=ctx,
  )
  second = await tool.run_async(
      args={
          'tasks': [{
              'name': 'w3',
              'instruction': 'i',
              'prompt': 'p3',
              'profile': 'alt',
          }]
      },
      tool_context=ctx,
  )

  assert first['completed_count'] == 2
  assert second['completed_count'] == 1
  assert shared_toolset.close_count == 0
  assert shared_plugin.close_count == 0

  await toolset.close()
  assert shared_toolset.close_count == 1
  assert shared_plugin.close_count == 1


async def test_reserved_and_special_task_names_succeed() -> None:
  """Task names like 'user', leading digits, or blank strings are sanitized."""
  toolset = SubagentToolset(default_model=_FakeWorkerModel())
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  result = await tool.run_async(
      args={
          'tasks': [
              {'name': 'user', 'instruction': 'i', 'prompt': 'p1'},
              {'name': '123-slice', 'instruction': 'i', 'prompt': 'p2'},
              {'name': '   ', 'instruction': 'i', 'prompt': 'p3'},
              {'name': 'a' * 80, 'instruction': 'i', 'prompt': 'p4'},
          ]
      },
      tool_context=ctx,
  )

  assert result['completed_count'] == 4
  assert result['error_count'] == 0


async def test_default_model_falls_back_to_parent_agent() -> None:
  """default_model=None uses the parent agent's model and errors if missing."""
  parent_model = _FakeWorkerModel()
  toolset = SubagentToolset()
  tool = (await toolset.get_tools())[0]

  ctx_with_model = await _make_tool_context(agent_model=parent_model)
  ok_res = await tool.run_async(
      args={'tasks': [{'name': 'w1', 'instruction': 'i', 'prompt': 'hi'}]},
      tool_context=ctx_with_model,
  )
  assert ok_res['completed_count'] == 1

  class _NoModelAgent(BaseAgent):

    async def _run_async_impl(self, ctx):
      if False:
        yield

  ctx_no_model = await _make_tool_context(agent=_NoModelAgent(name='parent'))
  err_res = await tool.run_async(
      args={'tasks': [{'name': 'w1', 'instruction': 'i', 'prompt': 'hi'}]},
      tool_context=ctx_no_model,
  )
  assert err_res['error_count'] == 1
  assert 'default_model' in err_res['results'][0]['error']


async def test_unresolved_long_running_tool_returns_error() -> None:
  """A worker that pauses on a long-running tool reports an error status."""

  def ask_human(question: str) -> None:
    return None

  class _CallingModel(BaseLlm):
    model: str = 'fake-lrt-model'

    @classmethod
    def supported_models(cls) -> list[str]:
      return ['fake-.*']

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
      yield LlmResponse(
          content=types.Content(
              role='model',
              parts=[
                  types.Part.from_function_call(
                      name='ask_human',
                      args={'question': 'approve?'},
                  )
              ],
          )
      )

  toolset = SubagentToolset(
      default_model=_CallingModel(),
      tools=[LongRunningFunctionTool(func=ask_human)],
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  result = await tool.run_async(
      args={'tasks': [{'name': 'paused', 'instruction': 'i', 'prompt': 'go'}]},
      tool_context=ctx,
  )

  assert result['completed_count'] == 0
  assert result['error_count'] == 1
  assert result['results'][0]['status'] == 'error'
  assert 'long-running' in result['results'][0]['error']


async def test_validation_guards() -> None:
  """Malformed, empty, and oversized task lists return structured errors."""
  toolset = SubagentToolset(
      default_model=_FakeWorkerModel(),
      max_tasks_per_call=2,
  )
  tool = (await toolset.get_tools())[0]
  ctx = await _make_tool_context()

  invalid_res = await tool.run_async(args={'tasks': 'bad'}, tool_context=ctx)
  assert invalid_res['error_count'] == 1
  assert 'Invalid arguments' in invalid_res['error']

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


async def test_end_to_end_runner_fanout() -> None:
  """A coordinator LlmAgent invokes run_subagents and summarizes outputs."""

  class _FakeCoordinatorModel(BaseLlm):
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
          fr = part.function_response
          if fr and fr.name == 'run_subagents':
            tool_resp_text = str(fr.response)
      yield LlmResponse(
          content=types.Content(
              role='model',
              parts=[types.Part.from_text(text=f'final:{tool_resp_text}')],
          )
      )

  worker_model = _FakeWorkerModel()
  coordinator = LlmAgent(
      name='coordinator',
      model=_FakeCoordinatorModel(),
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
