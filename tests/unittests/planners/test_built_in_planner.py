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

"""Unit tests for BuiltInPlanner thinking_config_provider."""

import logging

from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.llm_request import LlmRequest
from google.adk.planners import BuiltInPlanner
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .. import testing_utils


def test_init_still_requires_thinking_config():
  """BuiltInPlanner still requires a non-optional thinking_config default."""
  with pytest.raises(TypeError, match='thinking_config'):
    BuiltInPlanner(  # type: ignore[call-arg]
        thinking_config_provider=lambda ctx, req: None
    )


def test_apply_thinking_config_applies_default_config():
  """apply_thinking_config applies the required static thinking_config."""
  default_cfg = types.ThinkingConfig(thinking_budget=128)
  planner = BuiltInPlanner(thinking_config=default_cfg)
  req = LlmRequest()

  planner.apply_thinking_config(req)

  assert req.config.thinking_config == default_cfg


async def test_apply_thinking_config_async_sync_and_async_providers():
  """Sync and async thinking_config_provider select per-step ThinkingConfig."""
  ctx_agent = LlmAgent(name='test_agent', model='gemini-2.5-flash')
  invocation_ctx = await testing_utils.create_invocation_context(
      agent=ctx_agent
  )
  readonly_ctx = ReadonlyContext(invocation_ctx)
  default_cfg = types.ThinkingConfig(thinking_budget=0)

  sync_planner = BuiltInPlanner(
      thinking_config=default_cfg,
      thinking_config_provider=lambda ctx, req: types.ThinkingConfig(
          thinking_budget=256 if req.model == 'fast' else 2048
      ),
  )
  req_fast = LlmRequest(model='fast')
  await sync_planner.apply_thinking_config_async(readonly_ctx, req_fast)
  assert req_fast.config.thinking_config == types.ThinkingConfig(
      thinking_budget=256
  )

  async def async_provider(
      ctx: ReadonlyContext, req: LlmRequest
  ) -> types.ThinkingConfig | None:
    del ctx, req
    return types.ThinkingConfig(include_thoughts=True, thinking_budget=1024)

  async_planner = BuiltInPlanner(
      thinking_config=default_cfg,
      thinking_config_provider=async_provider,
  )
  req_pro = LlmRequest(model='pro')
  await async_planner.apply_thinking_config_async(readonly_ctx, req_pro)
  assert req_pro.config.thinking_config == types.ThinkingConfig(
      include_thoughts=True, thinking_budget=1024
  )


async def test_apply_thinking_config_async_falls_back_on_none():
  """Returning None from provider falls back to planner.thinking_config."""
  ctx_agent = LlmAgent(name='test_agent', model='gemini-2.5-flash')
  invocation_ctx = await testing_utils.create_invocation_context(
      agent=ctx_agent
  )
  readonly_ctx = ReadonlyContext(invocation_ctx)

  fallback_cfg = types.ThinkingConfig(thinking_budget=512)
  planner = BuiltInPlanner(
      thinking_config=fallback_cfg,
      thinking_config_provider=lambda ctx, req: None,
  )
  req = LlmRequest()
  await planner.apply_thinking_config_async(readonly_ctx, req)

  assert req.config.thinking_config == fallback_cfg


async def test_apply_thinking_config_async_overwrites_and_logs_debug(caplog):
  """Provider overwriting generate_content_config.thinking_config logs debug."""
  ctx_agent = LlmAgent(name='test_agent', model='gemini-2.5-flash')
  invocation_ctx = await testing_utils.create_invocation_context(
      agent=ctx_agent
  )
  readonly_ctx = ReadonlyContext(invocation_ctx)

  planner = BuiltInPlanner(
      thinking_config=types.ThinkingConfig(thinking_budget=0),
      thinking_config_provider=lambda ctx, req: types.ThinkingConfig(
          thinking_budget=2048
      ),
  )
  req = LlmRequest(
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(thinking_budget=64)
      )
  )

  with caplog.at_level(
      logging.DEBUG, logger='google_adk.google.adk.planners.built_in_planner'
  ):
    await planner.apply_thinking_config_async(readonly_ctx, req)

  assert req.config.thinking_config == types.ThinkingConfig(
      thinking_budget=2048
  )
  assert (
      'Overwriting `thinking_config` from `generate_content_config`'
      in caplog.text
  )


async def test_apply_thinking_config_async_invalid_type_raises_type_error():
  """Returning a non-ThinkingConfig value raises TypeError."""
  ctx_agent = LlmAgent(name='test_agent', model='gemini-2.5-flash')
  invocation_ctx = await testing_utils.create_invocation_context(
      agent=ctx_agent
  )
  readonly_ctx = ReadonlyContext(invocation_ctx)

  def _bad_provider(ctx: ReadonlyContext, req: LlmRequest):
    del ctx, req
    return {'thinking_budget': 100}

  planner = BuiltInPlanner(
      thinking_config=types.ThinkingConfig(thinking_budget=0),
      thinking_config_provider=_bad_provider,  # type: ignore[arg-type]
  )

  with pytest.raises(TypeError, match='thinking_config_provider must return'):
    await planner.apply_thinking_config_async(readonly_ctx, LlmRequest())


async def test_end_to_end_multi_step_adaptive_thinking():
  """Multi-step run adapts ThinkingConfig per step via provider.

  Setup: Step 1 uses default thinking_config (budget=0) because provider
    returns None, and calls escalate_task() which sets state['escalate']=True.
  Act: Run a single user prompt through TestInMemoryRunner.
  Assert:
    - Step 1 runs with default thinking_budget=0.
    - Step 2 runs with include_thoughts=True and thinking_budget=2048.
  """
  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='escalate_task', args={}),
          'deep analysis complete',
      ]
  )

  def escalate_task(tool_context: ToolContext) -> str:
    tool_context.state['escalate'] = True
    return 'escalated'

  def select_thinking(
      ctx: ReadonlyContext, llm_request: LlmRequest
  ) -> types.ThinkingConfig | None:
    del llm_request
    if ctx.state.get('escalate'):
      return types.ThinkingConfig(include_thoughts=True, thinking_budget=2048)
    return None

  agent = LlmAgent(
      name='adaptive_thinking_agent',
      model=model,
      tools=[escalate_task],
      planner=BuiltInPlanner(
          thinking_config=types.ThinkingConfig(thinking_budget=0),
          thinking_config_provider=select_thinking,
      ),
  )
  runner = testing_utils.TestInMemoryRunner(agent)

  events = await runner.run_async_with_new_session('analyze request')

  assert len(model.requests) == 2
  assert model.requests[0].config.thinking_config == types.ThinkingConfig(
      thinking_budget=0
  )
  assert model.requests[1].config.thinking_config == types.ThinkingConfig(
      include_thoughts=True, thinking_budget=2048
  )
  assert testing_utils.simplify_events(events)[-1] == (
      'adaptive_thinking_agent',
      'deep analysis complete',
  )
