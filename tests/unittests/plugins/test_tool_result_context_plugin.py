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

"""Tests for ToolResultContextPlugin.

Verifies that oversized tool results are moved into artifacts and replaced by
stubs in what the model sees, while small results, excluded tools and other
results that must stay inline are left untouched.
"""

from __future__ import annotations

import json
from typing import Any
from unittest import mock

from google.adk.agents.llm_agent import Agent
from google.adk.apps.app import App
from google.adk.events.event import Event
from google.adk.plugins import OffloadPolicy
from google.adk.plugins import ToolResultContextConfig
from google.adk.plugins import ToolResultContextPlugin
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .. import testing_utils

# --- Fixtures (minimal, one purpose each) ---


def _rows(count: int) -> dict[str, Any]:
  """Returns a tool result of roughly `count` * 3 tokens."""
  return {'rows': [f'row-{i:05d}' for i in range(count)]}


def _plugin(**policy_kwargs: Any) -> ToolResultContextPlugin:
  return ToolResultContextPlugin(
      config=ToolResultContextConfig(
          offload=OffloadPolicy(**{
              'max_result_tokens': 100,
              'preview_tokens': 20,
              **policy_kwargs,
          })
      )
  )


def _function_response_event(
    *responses: types.FunctionResponse, author: str = 'agent'
) -> Event:
  return Event(
      invocation_id='test_id',
      author=author,
      content=types.Content(
          role='user',
          parts=[types.Part(function_response=r) for r in responses],
      ),
  )


def _sent_function_responses(
    request_contents: list[types.Content],
) -> list[types.FunctionResponse]:
  """Returns the function responses in a model request, in order."""
  return [
      part.function_response
      for content in request_contents
      for part in content.parts or []
      if part.function_response
  ]


def _make_runner(
    *,
    tools: list[Any],
    responses: list[Any],
    plugin: ToolResultContextPlugin,
    after_tool_callback: Any = None,
) -> tuple[testing_utils.InMemoryRunner, testing_utils.MockModel]:
  model = testing_utils.MockModel.create(responses=responses)
  agent = Agent(
      name='agent',
      model=model,
      tools=tools,
      after_tool_callback=after_tool_callback,
  )
  app = App(name='test_app', root_agent=agent, plugins=[plugin])
  return testing_utils.InMemoryRunner(app=app), model


# --- End-to-end through the runner ---


async def test_oversized_result_reaches_model_as_stub():
  """The next model call sees a stub instead of an oversized tool result."""

  def fetch_rows() -> dict[str, Any]:
    return _rows(200)

  runner, model = _make_runner(
      tools=[fetch_rows],
      responses=[
          types.Part.from_function_call(name='fetch_rows', args={}),
          'done',
      ],
      plugin=_plugin(),
  )

  await runner.run_async('go')

  [sent] = _sent_function_responses(model.requests[1].contents)
  assert sent.name == 'fetch_rows'
  assert sent.response['status'] == 'offloaded'
  assert sent.response['result_id'].startswith('tool_result_fetch_rows_')
  assert 'rows' not in sent.response


async def test_offloaded_result_is_saved_in_full():
  """The artifact named by the stub holds the complete serialized result."""

  def fetch_rows() -> dict[str, Any]:
    return _rows(200)

  runner, model = _make_runner(
      tools=[fetch_rows],
      responses=[
          types.Part.from_function_call(name='fetch_rows', args={}),
          'done',
      ],
      plugin=_plugin(),
  )

  await runner.run_async('go')

  [sent] = _sent_function_responses(model.requests[1].contents)
  artifact = await runner.runner.artifact_service.load_artifact(
      app_name=runner.app_name,
      user_id='test_user',
      session_id=runner.session_id,
      filename=sent.response['result_id'],
  )
  assert json.loads(artifact.text) == _rows(200)


async def test_session_stores_stub_and_records_artifact():
  """The persisted event holds the stub and lists the saved artifact."""

  def fetch_rows() -> dict[str, Any]:
    return _rows(200)

  runner, _ = _make_runner(
      tools=[fetch_rows],
      responses=[
          types.Part.from_function_call(name='fetch_rows', args={}),
          'done',
      ],
      plugin=_plugin(),
  )

  await runner.run_async('go')

  [event] = [e for e in runner.session.events if e.get_function_responses()]
  [stored] = event.get_function_responses()
  assert stored.response['status'] == 'offloaded'
  assert event.actions.artifact_delta == {stored.response['result_id']: 0}


async def test_small_result_reaches_model_unchanged():
  """A result within the limit is sent to the model as the tool returned it."""

  def fetch_rows() -> dict[str, Any]:
    return _rows(3)

  runner, model = _make_runner(
      tools=[fetch_rows],
      responses=[
          types.Part.from_function_call(name='fetch_rows', args={}),
          'done',
      ],
      plugin=_plugin(),
  )

  await runner.run_async('go')

  [sent] = _sent_function_responses(model.requests[1].contents)
  assert sent.response == _rows(3)


async def test_after_tool_callback_sees_complete_result():
  """Agent after_tool_callbacks still receive the result before offloading."""
  seen: list[dict[str, Any]] = []

  def fetch_rows() -> dict[str, Any]:
    return _rows(200)

  def remember(
      tool: Any, args: dict[str, Any], tool_context: ToolContext, tool_response
  ) -> None:
    del tool, args, tool_context
    seen.append(tool_response)

  runner, _ = _make_runner(
      tools=[fetch_rows],
      responses=[
          types.Part.from_function_call(name='fetch_rows', args={}),
          'done',
      ],
      plugin=_plugin(),
      after_tool_callback=remember,
  )

  await runner.run_async('go')

  assert seen == [_rows(200)]


async def test_parallel_calls_are_saved_to_separate_artifacts():
  """Two oversized results from one model turn never overwrite each other."""

  def fetch_rows(count: int) -> dict[str, Any]:
    return _rows(count)

  runner, model = _make_runner(
      tools=[fetch_rows],
      responses=[
          [
              types.Part.from_function_call(
                  name='fetch_rows', args={'count': 200}
              ),
              types.Part.from_function_call(
                  name='fetch_rows', args={'count': 300}
              ),
          ],
          'done',
      ],
      plugin=_plugin(),
  )

  await runner.run_async('go')

  sent = _sent_function_responses(model.requests[1].contents)
  result_ids = [r.response['result_id'] for r in sent]
  assert len(set(result_ids)) == 2
  saved = [
      json.loads(
          (
              await runner.runner.artifact_service.load_artifact(
                  app_name=runner.app_name,
                  user_id='test_user',
                  session_id=runner.session_id,
                  filename=result_id,
              )
          ).text
      )
      for result_id in result_ids
  ]
  assert sorted(len(s['rows']) for s in saved) == [200, 300]


# --- Policy rules, through on_event_callback ---


@pytest.fixture
async def invocation_context():
  return await testing_utils.create_invocation_context(
      agent=Agent(name='agent', model=testing_utils.MockModel.create([]))
  )


async def test_stub_reports_estimated_original_size(invocation_context):
  """The stub carries the result's size at four characters per token."""
  result = _rows(200)
  event = _function_response_event(
      types.FunctionResponse(id='call-1', name='fetch_rows', response=result)
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  expected_tokens = -(-len(json.dumps(result)) // 4)
  assert stub.response['original_tokens'] == expected_tokens


async def test_preview_keeps_beginning_and_end(invocation_context):
  """The preview shows the head and the tail of the serialized result."""
  result = _rows(200)
  serialized = json.dumps(result)
  event = _function_response_event(
      types.FunctionResponse(id='call-1', name='fetch_rows', response=result)
  )

  new_event = await _plugin(preview_tokens=20).on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  preview = stub.response['preview']
  assert len(preview) == 20 * 4
  head, tail = preview.split('\n...\n')
  assert serialized.startswith(head)
  assert serialized.endswith(tail)


async def test_zero_preview_tokens_leaves_no_preview(invocation_context):
  """With preview_tokens=0 the stub holds no part of the result."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(200)
      )
  )

  new_event = await _plugin(preview_tokens=0).on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  assert stub.response['preview'] == ''


async def test_per_tool_limit_overrides_default(invocation_context):
  """A tool with its own higher limit keeps a result the default would cut."""
  event = _function_response_event(
      types.FunctionResponse(id='call-1', name='run_sql', response=_rows(200))
  )

  new_event = await _plugin(
      per_tool_max_result_tokens={'run_sql': 10_000}
  ).on_event_callback(invocation_context=invocation_context, event=event)

  assert new_event is None


async def test_excluded_tool_is_never_offloaded(invocation_context):
  """Results of a tool listed in exclude_tools stay inline at any size."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(200)
      )
  )

  new_event = await _plugin(exclude_tools=['fetch_rows']).on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


@pytest.mark.parametrize(
    'name', ['adk_request_credential', 'adk_request_confirmation']
)
async def test_client_function_responses_stay_inline(invocation_context, name):
  """Responses ADK reads back itself, such as confirmations, are kept."""
  event = _function_response_event(
      types.FunctionResponse(id='call-1', name=name, response=_rows(200))
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


async def test_error_result_stays_inline_by_default(invocation_context):
  """A result reporting an error keeps its full message for the model."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1',
          name='fetch_rows',
          response={'error': 'x' * 2_000},
      )
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


async def test_error_result_is_offloaded_when_enabled(invocation_context):
  """With offload_errors=True an oversized error result is offloaded too."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1',
          name='fetch_rows',
          response={'error': 'x' * 2_000},
      )
  )

  new_event = await _plugin(offload_errors=True).on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  assert stub.response['status'] == 'offloaded'


async def test_streamed_response_with_more_chunks_stays_inline(
    invocation_context,
):
  """A response that more chunks will follow is not a finished result."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1',
          name='fetch_rows',
          response=_rows(200),
          will_continue=True,
      )
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


async def test_result_posted_back_by_user_stays_inline(invocation_context):
  """A long-running tool result the caller sent is kept as sent."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(200)
      ),
      author='user',
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


async def test_partial_event_is_left_alone(invocation_context):
  """Streamed partial events are never rewritten."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(200)
      )
  )
  event.partial = True

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


async def test_only_oversized_parts_of_an_event_are_replaced(
    invocation_context,
):
  """In an event answering several calls, small results stay as they were."""
  small = types.FunctionResponse(
      id='call-1', name='fetch_rows', response=_rows(3)
  )
  large = types.FunctionResponse(
      id='call-2', name='fetch_rows', response=_rows(200)
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context,
      event=_function_response_event(small, large),
  )

  kept, stub = new_event.get_function_responses()
  assert kept == small
  assert stub.id == 'call-2'
  assert stub.response['status'] == 'offloaded'


async def test_stub_keeps_call_id_and_name(invocation_context):
  """The stub still answers the same function call."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-7', name='fetch_rows', response=_rows(200)
      )
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  assert (stub.id, stub.name) == ('call-7', 'fetch_rows')


async def test_offloading_does_not_change_the_original_event(
    invocation_context,
):
  """The event passed in is left unmodified; a copy is returned."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(200)
      )
  )

  await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [original] = event.get_function_responses()
  assert original.response == _rows(200)
  assert event.actions.artifact_delta == {}


async def test_call_without_id_uses_event_id_for_artifact(invocation_context):
  """A response with no call id is saved under the event's id."""
  event = _function_response_event(
      types.FunctionResponse(name='fetch_rows', response=_rows(200))
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  assert stub.response['result_id'] == f'tool_result_fetch_rows_{event.id}.json'


async def test_unsafe_characters_are_removed_from_artifact_name(
    invocation_context,
):
  """Characters outside letters, digits, '_', '.' and '-' become '_'."""
  event = _function_response_event(
      types.FunctionResponse(
          id='call/1:x', name='mcp:search', response=_rows(200)
      )
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  assert stub.response['result_id'] == 'tool_result_mcp_search_call_1_x.json'


async def test_without_artifact_service_result_is_truncated(
    invocation_context,
):
  """With nowhere to save the result, only its preview is kept."""
  invocation_context.artifact_service = None
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(200)
      )
  )

  new_event = await _plugin(preview_tokens=20).on_event_callback(
      invocation_context=invocation_context, event=event
  )

  [stub] = new_event.get_function_responses()
  assert stub.response['status'] == 'truncated'
  assert 'result_id' not in stub.response
  assert len(stub.response['preview']) == 20 * 4
  assert new_event.actions.artifact_delta == {}


async def test_failed_save_keeps_result_inline(invocation_context):
  """When the artifact service fails, the full result is kept, not lost."""
  invocation_context.artifact_service = mock.AsyncMock()
  invocation_context.artifact_service.save_artifact.side_effect = OSError(
      'storage unavailable'
  )
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(200)
      )
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


async def test_disabled_offload_leaves_events_alone(invocation_context):
  """With offload=None the plugin changes nothing."""
  plugin = ToolResultContextPlugin(config=ToolResultContextConfig(offload=None))
  event = _function_response_event(
      types.FunctionResponse(
          id='call-1', name='fetch_rows', response=_rows(10_000)
      )
  )

  new_event = await plugin.on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None


async def test_default_config_offloads_above_four_thousand_tokens(
    invocation_context,
):
  """Without a config, results above 4,000 estimated tokens are offloaded."""
  plugin = ToolResultContextPlugin()
  just_under = types.FunctionResponse(
      id='call-1', name='echo', response={'text': 'x' * (4_000 * 4 - 20)}
  )
  over = types.FunctionResponse(
      id='call-2', name='echo', response={'text': 'x' * (4_000 * 4 + 4)}
  )

  new_event = await plugin.on_event_callback(
      invocation_context=invocation_context,
      event=_function_response_event(just_under, over),
  )

  kept, stub = new_event.get_function_responses()
  assert kept == just_under
  assert stub.response['status'] == 'offloaded'


async def test_event_without_function_responses_is_left_alone(
    invocation_context,
):
  """Plain model text is never touched."""
  event = Event(
      invocation_id='test_id',
      author='agent',
      content=types.Content(
          role='model', parts=[types.Part.from_text(text='x' * 10_000)]
      ),
  )

  new_event = await _plugin().on_event_callback(
      invocation_context=invocation_context, event=event
  )

  assert new_event is None
