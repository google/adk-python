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


"""Crash recovery of individual LlmAgent tool calls."""

from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import ResumabilityConfig
from google.adk.auth import auth_preprocessor
from google.adk.events.event import Event
from google.adk.flows.llm_flows.core._function_call_postprocessor import postprocess_handle_function_calls_async
from google.adk.flows.llm_flows.core._resume import decide_step_resume
from google.adk.flows.llm_flows.tools import _confirmation
from google.adk.models.llm_request import LlmRequest
from google.adk.tools.function_tool import FunctionTool
from google.genai import types
import pytest

from .... import testing_utils


async def _setup(*tools):
  agent = LlmAgent(name='worker', tools=list(tools))
  ctx = await testing_utils.create_invocation_context(agent)
  ctx.resumability_config = ResumabilityConfig(is_resumable=True)
  request = LlmRequest()
  request.tools_dict = {tool.name: tool for tool in tools}
  event = Event(
      invocation_id=ctx.invocation_id,
      author=agent.name,
      content=types.ModelContent(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id=f'call_{i}', name=tool.name, args={}
                  )
              )
              for i, tool in enumerate(tools)
          ]
      ),
  )
  ctx.session.events.append(event)
  return ctx, request, event


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', [None, True, False])
async def test_resume_after_effect_before_response(policy):
  attempts = []

  async def append_line():
    attempts.append(1)
    return 'written'

  tool = (
      FunctionTool(append_line)
      if policy is None
      else FunctionTool(append_line, replay_on_resume=policy)
  )
  ctx, request, event = await _setup(tool)
  # A crash loses the response but leaves all events preceding it.
  for result in [
      ev
      async for ev in postprocess_handle_function_calls_async(
          ctx, event, request
      )
  ]:
    if not result.get_function_responses():
      assert not result.is_final_response()
      ctx.session.events.append(
          Event.model_validate_json(result.model_dump_json())
      )
  assert attempts == [1]
  assert len(ctx.session.events) == (2 if policy is False else 1)

  # Updating the tool must not turn a previous opt-out into permission.
  request.tools_dict[tool.name] = FunctionTool(append_line)
  replay = decide_step_resume(ctx, request.tools_dict).replay_event()
  (response,) = [
      ev
      async for ev in postprocess_handle_function_calls_async(
          ctx, replay, request
      )
  ]
  (result,) = response.get_function_responses()
  assert (result.id, result.name) == ('call_0', 'append_line')
  if policy is False:
    assert attempts == [1]
    assert result.response['outcome'] == 'unknown'
    assert result.response['error'] == 'Tool execution was interrupted'
  else:
    assert attempts == [1, 1]
    assert result.response == {'result': 'written'}


@pytest.mark.asyncio
async def test_mixed_parallel_batch_replays_only_safe_call():
  attempts = []

  async def charge():
    attempts.append('charge')
    return 'paid'

  async def lookup():
    attempts.append('lookup')
    return 'ok'

  ctx, request, event = await _setup(
      FunctionTool(charge, replay_on_resume=False), FunctionTool(lookup)
  )
  # A crash before the intent checkpoint still permits the first dispatch.
  replay = decide_step_resume(ctx, request.tools_dict).replay_event()
  intent, _ = [
      ev
      async for ev in postprocess_handle_function_calls_async(
          ctx, replay, request
      )
  ]
  ctx.session.events.append(intent)
  replay = decide_step_resume(ctx, request.tools_dict).replay_event()
  (response,) = [
      ev
      async for ev in postprocess_handle_function_calls_async(
          ctx, replay, request
      )
  ]
  assert attempts.count('charge') == 1
  assert attempts.count('lookup') == 2
  first, second = response.get_function_responses()
  assert first.id == 'call_0' and first.response['outcome'] == 'unknown'
  assert second.id == 'call_1' and second.response == {'result': 'ok'}


@pytest.mark.asyncio
async def test_first_approval_runs_tool_but_recovering_that_approval_does_not():
  attempts = []

  async def submit():
    attempts.append(1)
    return 'accepted'

  ctx, request, event = await _setup(
      FunctionTool(submit, require_confirmation=True, replay_on_resume=False)
  )
  async for ev in postprocess_handle_function_calls_async(ctx, event, request):
    ctx.session.events.append(ev)
  assert not attempts
  (approval,) = [
      fc
      for ev in ctx.session.events
      for fc in ev.get_function_calls()
      if fc.name == 'adk_request_confirmation'
  ]
  testing_utils.append_user_content(
      ctx,
      [
          types.Part(
              function_response=types.FunctionResponse(
                  name=approval.name,
                  id=approval.id,
                  response={'confirmed': True},
              )
          )
      ],
  )

  process = _confirmation.request_processor.run_async
  intent, _ = [ev async for ev in process(ctx, request)]
  ctx.session.events.append(intent)
  assert attempts == [1]
  (recovered,) = [ev async for ev in process(ctx, request)]
  assert attempts == [1]
  (result,) = recovered.get_function_responses()
  assert result.id == 'call_0'
  assert result.response['outcome'] == 'unknown'


@pytest.mark.asyncio
async def test_credential_response_starts_a_separate_attempt(monkeypatch):
  attempts = []

  async def submit():
    attempts.append(1)
    return 'accepted'

  ctx, request, _ = await _setup(FunctionTool(submit, replay_on_resume=False))
  testing_utils.append_user_content(
      ctx,
      [
          types.Part(
              function_response=types.FunctionResponse(
                  name='adk_request_credential', id='credential', response={}
              )
          )
      ],
  )

  async def authorized(*args):
    return {'call_0'}

  monkeypatch.setattr(
      auth_preprocessor, '_store_auth_and_collect_resume_targets', authorized
  )
  process = auth_preprocessor.request_processor.run_async
  intent, _ = [ev async for ev in process(ctx, request)]
  ctx.session.events.append(intent)
  assert attempts == [1]
  (recovered,) = [ev async for ev in process(ctx, request)]
  assert attempts == [1]
  (result,) = recovered.get_function_responses()
  assert result.id == 'call_0'
  assert result.response['outcome'] == 'unknown'


@pytest.mark.asyncio
async def test_completed_sibling_is_not_answered_again():
  attempts = []

  async def charge():
    attempts.append(1)
    return 'paid'

  tool = FunctionTool(charge, replay_on_resume=False)
  ctx, request, event = await _setup(tool, tool)
  intent, response = [
      ev
      async for ev in postprocess_handle_function_calls_async(
          ctx, event, request
      )
  ]
  # Only the first of two calls to the same tool has a durable response.
  response.content.parts = response.content.parts[:1]
  ctx.session.events.extend([intent, response])
  replay = decide_step_resume(ctx, request.tools_dict).replay_event()
  (recovered,) = [
      ev
      async for ev in postprocess_handle_function_calls_async(
          ctx, replay, request
      )
  ]
  assert attempts == [1, 1]
  (result,) = recovered.get_function_responses()
  assert result.id == 'call_1'
  assert result.response['outcome'] == 'unknown'


@pytest.mark.asyncio
@pytest.mark.parametrize('resumable', [False, True])
async def test_no_intent_for_non_resumable_or_long_running_calls(resumable):
  async def start():
    return 'started'

  tool = FunctionTool(start, replay_on_resume=False)
  if resumable:
    tool.is_long_running = True
  ctx, request, event = await _setup(tool)
  ctx.resumability_config = ResumabilityConfig(is_resumable=resumable)
  (response,) = [
      ev
      async for ev in postprocess_handle_function_calls_async(
          ctx, event, request
      )
  ]
  (result,) = response.get_function_responses()
  assert result.response == {'result': 'started'}
