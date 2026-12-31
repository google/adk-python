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

import json
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.events._internal_metadata import public_event
from google.adk.events._internal_metadata import without_internal_metadata
from google.adk.events.event import Event
from google.adk.flows.llm_flows.context._contents import _get_contents
from google.adk.models.lite_llm import _content_to_message_param
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.lite_llm import LiteLLMClient
from google.adk.models.llm_request import LlmRequest
from google.adk.telemetry.context import TelemetryConfig
from google.adk.telemetry.tracing import trace_call_llm
from google.genai import types
from litellm.types.utils import Choices
from litellm.types.utils import ModelResponse
from opentelemetry.sdk.trace import TracerProvider
import pytest


async def _response(
    details, *, reported='vendor/name', provider=None, hide_thoughts=False
):
  message = {
      'role': 'assistant',
      'content': None,
      'provider_specific_fields': {'reasoning_details': details},
      'tool_calls': [
          {
              'type': 'function',
              'id': name,
              'function': {'name': name, 'arguments': '{}'},
          }
          for name in ('first', 'second')
      ],
  }
  if isinstance(details, list) and len(details) > 1:
    message['reasoning_content'] = 'thinking'
  response = ModelResponse(
      model=reported,
      choices=[Choices(message=message, finish_reason='tool_calls')],
  )
  llm = LiteLlm(model='openrouter/vendor/name', custom_llm_provider=provider)
  request = LlmRequest(contents=[types.UserContent('Run tools')])
  if hide_thoughts:
    request.config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(include_thoughts=False)
    )
  with patch.object(
      LiteLLMClient, 'acompletion', new=AsyncMock(return_value=response)
  ):
    (result,) = [item async for item in llm.generate_content_async(request)]
  return result


def _reload(result):
  event = Event(
      author='agent',
      content=result.content,
      custom_metadata=result.custom_metadata,
  )
  replies = Event(
      author='agent',
      content=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id=name, name=name, response={'result': 1}
                  )
              )
              for name in ('first', 'second')
          ],
      ),
  )
  history = _get_contents(
      None,
      [Event.model_validate_json(event.model_dump_json()), replies],
      'agent',
      preserve_function_call_ids=True,
  )
  assert history[0].role == 'model'
  return history[0]


@pytest.mark.asyncio
@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('reload_history', [False, True])
async def test_tool_turn_replays_details_only_to_same_route(
    signed, reload_history
):
  details = [{'type': 'reasoning.encrypted', 'data': 'opaque', 'index': 0}]
  if signed:
    details.append(
        {'type': 'reasoning.text', 'text': 'thinking', 'signature': 'signed'}
    )
  result = await _response(details)
  content = _reload(result) if reload_history else result.content
  assert 'opaque' not in content.model_dump_json()
  assert not any(part.thought_signature for part in content.parts)
  for model, provider in [
      ('openrouter/vendor/name', None),
      ('litellm_proxy/openrouter/vendor/name', None),
      ('vendor/name', 'openrouter'),
      ('openrouter/vendor/name', 'litellm_proxy'),
  ]:
    msg = await _content_to_message_param(
        content, model=model, custom_llm_provider=provider
    )
    assert msg['reasoning_details'] == details
    assert not msg.get('reasoning_content')
    assert [call['id'] for call in msg['tool_calls']] == ['first', 'second']
  for model, provider in [
      ('openrouter/vendor/other', None),
      ('openrouter/vendor/name', 'openai'),
      ('vendor/name', None),
      ('anthropic/claude-3-opus', None),
      ('', 'openrouter'),
  ]:
    msg = await _content_to_message_param(
        content, model=model, custom_llm_provider=provider
    )
    assert 'reasoning_details' not in msg
    assert 'opaque' not in str(msg)
    assert not msg.get('thinking_blocks')


@pytest.mark.asyncio
async def test_hidden_reasoning_survives_storage_but_not_public_metadata():
  details = [
      {'type': 'reasoning.encrypted', 'data': 'opaque'},
      {'type': 'reasoning.text', 'text': 'thinking', 'signature': 'signed'},
  ]
  result = await _response(details, hide_thoughts=True)
  event = Event(
      author='agent',
      content=result.content,
      custom_metadata={'tag': 'public', **(result.custom_metadata or {})},
  )
  assert not any(part.thought for part in event.content.parts)
  assert public_event(event).custom_metadata == {'tag': 'public'}
  assert without_internal_metadata(event.custom_metadata) == {'tag': 'public'}
  msg = await _content_to_message_param(
      _reload(result), model='openrouter/vendor/name'
  )
  assert msg['reasoning_details'] == details


@pytest.mark.asyncio
@pytest.mark.parametrize('details', [None, [], ['bad'], {'data': 'bad'}])
async def test_invalid_details_are_ignored(details):
  result = await _response(details)
  msg = await _content_to_message_param(
      result.content, model='openrouter/vendor/name'
  )
  assert 'reasoning_details' not in msg


@pytest.mark.asyncio
async def test_requires_source_route_and_model():
  details = [{'type': 'reasoning.encrypted', 'data': 'opaque'}]
  other = await _response(details, provider='openai')
  msg = await _content_to_message_param(
      other.content, model='openrouter/vendor/name'
  )
  assert 'reasoning_details' not in msg
  result = await _response(details, reported=None)
  same = await _content_to_message_param(
      result.content, model='openrouter/vendor/name'
  )
  assert same['reasoning_details'] == details
  different = await _content_to_message_param(
      result.content, model='openrouter/vendor/other'
  )
  assert 'reasoning_details' not in different


@pytest.mark.asyncio
async def test_legacy_trace_omits_hidden_details_but_keeps_public_metadata(
    monkeypatch,
):
  monkeypatch.setenv('ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN', '1')
  details = [
      {'type': 'reasoning.encrypted', 'data': 'opaque'},
      {'type': 'reasoning.text', 'text': 'thinking', 'signature': 'signed'},
  ]
  result = await _response(details, hide_thoughts=True)
  result.custom_metadata = {'tag': 'public', **(result.custom_metadata or {})}
  context = MagicMock(invocation_id='invocation')
  context.session.id = 'session'
  context.agent.name = 'agent'
  context.run_config.telemetry_config = TelemetryConfig()
  tracer = TracerProvider().get_tracer('test')
  with tracer.start_as_current_span('call_llm') as span:
    trace_call_llm(
        context,
        'event',
        LlmRequest(model='openrouter/vendor/name'),
        result,
        span,
    )
    payload = span.attributes['gcp.vertex.agent.llm_response']
    assert json.loads(payload)['custom_metadata'] == {'tag': 'public'}
    assert 'opaque' not in payload and 'thinking' not in payload
  msg = await _content_to_message_param(
      _reload(result), model='openrouter/vendor/name'
  )
  assert msg['reasoning_details'] == details


@pytest.mark.asyncio
async def test_alias_replays_by_request_name_or_reported_model():
  details = [{'type': 'reasoning.encrypted', 'data': 'opaque'}]
  result = await _response(details, reported='vendor/resolved')
  content = _reload(result)
  for model in ('openrouter/vendor/name', 'openrouter/vendor/resolved'):
    msg = await _content_to_message_param(content, model=model)
    assert msg['reasoning_details'] == details
  msg = await _content_to_message_param(
      content, model='openrouter/vendor/other'
  )
  assert 'reasoning_details' not in msg
