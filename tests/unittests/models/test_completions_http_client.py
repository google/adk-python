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

import asyncio
import atexit
import gc
import json
import logging
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock
import weakref

from google.adk.models.apigee_llm import ApigeeLlm
from google.adk.models.apigee_llm import ChatCompletionsResponseHandler
from google.adk.models.apigee_llm import CompletionsHTTPClient
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
import httpx
from pydantic import BaseModel
import pytest


@pytest.fixture
def client():
  return CompletionsHTTPClient(base_url='https://localhost')


@pytest.fixture(name='llm_request')
def fixture_llm_request():
  return LlmRequest(
      model='apigee/open_llama',
      contents=[
          types.Content(role='user', parts=[types.Part.from_text(text='Hello')])
      ],
  )


@pytest.mark.asyncio
async def test_construct_payload_basic_payload(client, llm_request):
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': 'Hi'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    mock_post.assert_called_once()
    call_args = mock_post.call_args
    url = call_args[0][0]
    kwargs = call_args[1]

    assert url == 'https://localhost/chat/completions'
    payload = kwargs['json']
    assert payload['model'] == 'open_llama'
    assert payload['stream'] is False
    assert len(payload['messages']) == 1
    assert payload['messages'][0]['role'] == 'user'
    assert payload['messages'][0]['content'] == 'Hello'


@pytest.mark.asyncio
async def test_construct_payload_with_config(client, llm_request):
  llm_request.config = types.GenerateContentConfig(
      temperature=0.7,
      top_p=0.9,
      max_output_tokens=100,
      stop_sequences=['STOP'],
      frequency_penalty=0.5,
      presence_penalty=0.5,
      seed=42,
      candidate_count=2,
      response_mime_type='application/json',
  )

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': 'Hi'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    mock_post.assert_called_once()
    payload = mock_post.call_args[1]['json']

    assert payload['temperature'] == 0.7
    assert payload['top_p'] == 0.9
    assert payload['max_tokens'] == 100
    assert payload['stop'] == ['STOP']
    assert payload['frequency_penalty'] == 0.5
    assert payload['presence_penalty'] == 0.5
    assert payload['seed'] == 42
    assert payload['n'] == 2
    assert payload['response_format'] == {'type': 'json_object'}


@pytest.mark.parametrize(
    ('model', 'expected_token_key'),
    [
        ('apigee/openai/gpt-5-mini', 'max_completion_tokens'),
        ('apigee/openai/o3', 'max_completion_tokens'),
        ('apigee/openai/o4-mini', 'max_completion_tokens'),
        ('apigee/openai/gpt-4o', 'max_tokens'),
        ('apigee/openai/gpt-5-chat-latest', 'max_tokens'),
        ('apigee/openai/qwen3', 'max_tokens'),
    ],
)
@pytest.mark.parametrize('max_output_tokens', [None, 0, 1024])
async def test_token_limit_uses_supported_parameter(
    client: CompletionsHTTPClient,
    llm_request: LlmRequest,
    model: str,
    expected_token_key: str,
    max_output_tokens: int | None,
) -> None:
  """Requests use the token-limit parameter accepted by the model."""
  llm_request.model = model
  llm_request.config = types.GenerateContentConfig(
      max_output_tokens=max_output_tokens
  )
  response = mock.Mock(spec=httpx.Response)
  response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': 'Hi'}}]
  }

  with mock.patch.object(
      httpx.AsyncClient,
      'post',
      new_callable=mock.AsyncMock,
      return_value=response,
  ) as post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

  post.assert_called_once()
  payload = post.call_args.kwargs['json']
  token_limits = {
      key: payload[key]
      for key in ('max_tokens', 'max_completion_tokens')
      if key in payload
  }
  expected = (
      {}
      if max_output_tokens is None
      else {expected_token_key: max_output_tokens}
  )
  assert token_limits == expected


@pytest.mark.parametrize(
    ('model', 'expected_sampling'),
    [
        ('apigee/openai/gpt-5-mini', {'top_p': 1.0}),
        ('apigee/openai/o3', {'top_p': 1.0}),
        ('apigee/openai/gpt-4o', {'temperature': 0.5, 'top_p': 1.0}),
        (
            'apigee/openai/gpt-5-chat-latest',
            {'temperature': 0.5, 'top_p': 1.0},
        ),
    ],
)
async def test_reasoning_model_drops_non_default_sampling_params(
    client: CompletionsHTTPClient,
    llm_request: LlmRequest,
    model: str,
    expected_sampling: dict[str, float],
) -> None:
  """Reasoning models get only the default temperature/top_p."""
  llm_request.model = model
  llm_request.config = types.GenerateContentConfig(temperature=0.5, top_p=1.0)
  response = mock.Mock(spec=httpx.Response)
  response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': 'Hi'}}]
  }

  with mock.patch.object(
      httpx.AsyncClient,
      'post',
      new_callable=mock.AsyncMock,
      return_value=response,
  ) as post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

  post.assert_called_once()
  payload = post.call_args.kwargs['json']
  sampling = {
      key: payload[key] for key in ('temperature', 'top_p') if key in payload
  }
  assert sampling == expected_sampling


@pytest.mark.asyncio
async def test_construct_payload_with_tools(client, llm_request):
  tool = types.Tool(
      function_declarations=[
          types.FunctionDeclaration(
              name='get_weather',
              description='Get weather',
              parameters=types.Schema(
                  type=types.Type.OBJECT,
                  properties={'location': types.Schema(type=types.Type.STRING)},
              ),
          )
      ]
  )
  llm_request.config = types.GenerateContentConfig(tools=[tool])

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': 'Hi'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    mock_post.assert_called_once()
    payload = mock_post.call_args[1]['json']
    assert 'tools' in payload
    assert payload['tools'][0]['function']['name'] == 'get_weather'


@pytest.mark.asyncio
async def test_construct_payload_tool_schema_parameters_as_json_schema(
    client, llm_request
):
  tool = types.Tool(
      function_declarations=[
          types.FunctionDeclaration(
              name='tag_items',
              parameters=types.Schema(
                  type=types.Type.OBJECT,
                  properties={
                      'tags': types.Schema(
                          type=types.Type.ARRAY,
                          items=types.Schema(type=types.Type.STRING),
                          min_items=1,
                      ),
                      'mode': types.Schema(
                          any_of=[
                              types.Schema(type=types.Type.STRING),
                              types.Schema(type=types.Type.INTEGER),
                          ]
                      ),
                  },
                  required=['tags'],
              ),
          )
      ]
  )
  llm_request.config = types.GenerateContentConfig(tools=[tool])

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': 'Hi'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

  payload = mock_post.call_args[1]['json']
  assert payload['tools'][0]['function']['parameters'] == {
      'type': 'object',
      'properties': {
          'tags': {
              'type': 'array',
              'items': {'type': 'string'},
              'minItems': 1,
          },
          'mode': {'anyOf': [{'type': 'string'}, {'type': 'integer'}]},
      },
      'required': ['tags'],
  }


@pytest.mark.asyncio
async def test_construct_payload_system_instruction(client, llm_request):
  llm_request.config = types.GenerateContentConfig(
      system_instruction='You are a helpful assistant.'
  )
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': 'Hi'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    payload = mock_post.call_args[1]['json']
    assert payload['messages'][0]['role'] == 'system'
    assert payload['messages'][0]['content'] == 'You are a helpful assistant.'
    # Ensure user message follows system
    assert payload['messages'][1]['role'] == 'user'


@pytest.mark.asyncio
async def test_construct_payload_multimodal_content(client):
  # Mock inline_data for image
  image_data = b'fake_image_bytes'
  llm_request = LlmRequest(
      model='apigee/open_llama',
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part.from_text(text='What is this?'),
                  types.Part.from_bytes(
                      data=image_data, mime_type='image/jpeg'
                  ),
              ],
          )
      ],
  )

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [
          {'message': {'role': 'assistant', 'content': 'It is an image'}}
      ]
  }

  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    mock_post.assert_called_once()
    payload = mock_post.call_args[1]['json']
    assert len(payload['messages']) == 1
    message = payload['messages'][0]
    assert message['role'] == 'user'
    assert isinstance(message['content'], list)
    assert len(message['content']) == 2
    assert message['content'][0] == {'type': 'text', 'text': 'What is this?'}
    assert message['content'][1]['type'] == 'image_url'
    # Base64 encoding of b'fake_image_bytes' is 'ZmFrZV9pbWFnZV9ieXRlcw=='
    assert message['content'][1]['image_url']['url'] == (
        'data:image/jpeg;base64,ZmFrZV9pbWFnZV9ieXRlcw=='
    )


@pytest.mark.asyncio
async def test_construct_payload_image_file_uri(client):
  llm_request = LlmRequest(
      model='apigee/open_llama',
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part.from_uri(
                      file_uri='https://localhost/image.jpg',
                      mime_type='image/jpeg',
                  )
              ],
          )
      ],
  )

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [
          {'message': {'role': 'assistant', 'content': 'It is an image'}}
      ]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    mock_post.assert_called_once()
    payload = mock_post.call_args[1]['json']
    assert len(payload['messages']) == 1
    message = payload['messages'][0]
    assert message['role'] == 'user'
    assert isinstance(message['content'], list)
    assert message['content'][0] == {
        'type': 'image_url',
        'image_url': {'url': 'https://localhost/image.jpg'},
    }


@pytest.mark.asyncio
async def test_generate_content_async_function_call_response(
    client, llm_request
):
  # Mock response with tool call
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{
          'message': {
              'role': 'assistant',
              'content': None,
              'tool_calls': [{
                  'id': 'call_123',
                  'type': 'function',
                  'function': {
                      'name': 'get_weather',
                      'arguments': '{"location": "London"}',
                  },
              }],
          }
      }]
  }
  mock_response.status_code = 200

  with mock.patch.object(httpx.AsyncClient, 'post', return_value=mock_response):
    responses = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    assert len(responses) == 1
    part = responses[0].content.parts[0]
    assert part.function_call
    assert part.function_call.name == 'get_weather'
    assert part.function_call.args == {'location': 'London'}
    assert part.function_call.id == 'call_123'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('response_json_schema', 'response_mime_type', 'expected_response_format'),
    [
        # Case 1: Only response_json_schema is provided
        (
            {'type': 'object', 'properties': {'name': {'type': 'string'}}},
            None,
            {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'response',
                    'schema': {
                        'type': 'object',
                        'properties': {'name': {'type': 'string'}},
                    },
                },
            },
        ),
        # Case 2: Both provided, schema takes precedence
        (
            {'type': 'object', 'properties': {'name': {'type': 'string'}}},
            'application/json',
            {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'response',
                    'schema': {
                        'type': 'object',
                        'properties': {'name': {'type': 'string'}},
                    },
                },
            },
        ),
        # Case 3: Only response_mime_type is provided
        (
            None,
            'application/json',
            {'type': 'json_object'},
        ),
        (
            {
                'name': 'weather',
                'description': 'Forecast',
                'strict': True,
                'schema': {'type': 'object', 'properties': {}},
            },
            None,
            {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'weather',
                    'description': 'Forecast',
                    'strict': True,
                    'schema': {'type': 'object', 'properties': {}},
                },
            },
        ),
        (
            {'title': 'Daily weather!', 'type': 'object', 'properties': {}},
            None,
            {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'Daily_weather_',
                    'schema': {
                        'title': 'Daily weather!',
                        'type': 'object',
                        'properties': {},
                    },
                },
            },
        ),
        (
            {},
            'application/json',
            {
                'type': 'json_schema',
                'json_schema': {'name': 'response', 'schema': {}},
            },
        ),
        (
            {'title': 'a' * 70, 'type': 'object'},
            None,
            {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'a' * 64,
                    'schema': {'title': 'a' * 70, 'type': 'object'},
                },
            },
        ),
    ],
)
async def test_construct_payload_response_format(
    client,
    llm_request,
    response_json_schema,
    response_mime_type,
    expected_response_format,
):
  llm_request.config = types.GenerateContentConfig(
      response_json_schema=response_json_schema,
      response_mime_type=response_mime_type,
  )
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': '{}'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    mock_post.assert_called_once()
    payload = mock_post.call_args[1]['json']

    assert payload['response_format'] == expected_response_format


@pytest.mark.asyncio
async def test_output_schema_model_is_sent_to_chat_completions(
    client, llm_request
):
  class Weather(BaseModel):
    city: str

  llm_request.set_output_schema(Weather)
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': '{}'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

  assert mock_post.call_args[1]['json']['response_format'] == {
      'type': 'json_schema',
      'json_schema': {'name': 'Weather', 'schema': Weather.model_json_schema()},
  }


@pytest.mark.asyncio
async def test_response_json_schema_takes_precedence_over_output_schema(
    client, llm_request
):
  llm_request.config = types.GenerateContentConfig(
      response_schema={'type': 'object', 'title': 'Ignored'},
      response_json_schema={},
      response_mime_type='application/json',
  )
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': '{}'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

  assert mock_post.call_args[1]['json']['response_format'] == {
      'type': 'json_schema',
      'json_schema': {'name': 'response', 'schema': {}},
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('schema', 'expected_schema'),
    [
        (
            types.Schema(
                type=types.Type.OBJECT,
                properties={'city': types.Schema(type=types.Type.STRING)},
            ),
            {'type': 'object', 'properties': {'city': {'type': 'string'}}},
        ),
        (
            {
                'type': 'OBJECT',
                'properties': {'city': {'type': 'STRING'}},
                'default': {'type': 'EXAMPLE'},
            },
            {
                'type': 'object',
                'properties': {'city': {'type': 'string'}},
                'default': {'type': 'EXAMPLE'},
            },
        ),
        (list[str], {'items': {'type': 'string'}, 'type': 'array'}),
    ],
)
async def test_output_schema_formats_supported_types(
    client, llm_request, schema, expected_schema
):
  llm_request.set_output_schema(schema)
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{'message': {'role': 'assistant', 'content': '{}'}}]
  }
  mock_response.status_code = 200

  with mock.patch.object(
      httpx.AsyncClient, 'post', return_value=mock_response
  ) as mock_post:
    _ = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

  assert mock_post.call_args[1]['json']['response_format'] == {
      'type': 'json_schema',
      'json_schema': {'name': 'response', 'schema': expected_schema},
  }
  if isinstance(schema, dict):
    assert schema['type'] == 'OBJECT'
    assert schema['properties']['city']['type'] == 'STRING'


@pytest.mark.asyncio
async def test_generate_content_async_invalid_tool_call_type_raises_error(
    client, llm_request
):
  # Mock response with invalid tool call type
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{
          'message': {
              'role': 'assistant',
              'content': None,
              'tool_calls': [{
                  'id': 'call_123',
                  # Invalid type
                  'type': 'custom',
                  'custom': {
                      'name': 'read_string',
                      'input': 'Hi! The this is a custom tool call!',
                  },
              }],
          }
      }]
  }
  mock_response.status_code = 200

  with mock.patch.object(httpx.AsyncClient, 'post', return_value=mock_response):
    with pytest.raises(ValueError, match='Unsupported tool_call type: custom'):
      _ = [
          r
          async for r in client.generate_content_async(
              llm_request, stream=False
          )
      ]


@pytest.mark.asyncio
async def test_generate_content_async_function_call_response(
    client, llm_request
):
  # Mock response with deprecated function call
  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.json.return_value = {
      'choices': [{
          'message': {
              'role': 'assistant',
              'content': None,
              'function_call': {
                  'name': 'get_weather',
                  'arguments': '{"location": "London"}',
              },
          }
      }]
  }
  mock_response.status_code = 200

  with mock.patch.object(httpx.AsyncClient, 'post', return_value=mock_response):
    responses = [
        r
        async for r in client.generate_content_async(llm_request, stream=False)
    ]

    assert len(responses) == 1
    part = responses[0].content.parts[0]
    assert part.function_call
    assert part.function_call.name == 'get_weather'
    assert part.function_call.args == {'location': 'London'}
    assert part.function_call.id is None


@pytest.mark.asyncio
async def test_generate_content_async_streaming_function_call():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  llm_request = LlmRequest(
      model='apigee/test',
      contents=[
          types.Content(role='user', parts=[types.Part.from_text(text='hi')])
      ],
  )

  # Mock chunks simulating split arguments
  chunk_data_0 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [{
                  'index': 0,
                  'id': 'call_123',
                  'type': 'function',
                  'function': {'name': 'get_weather', 'arguments': ''},
              }]
          },
          'finish_reason': None,
      }],
  }
  chunk_data_1 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [{
                  'index': 0,
                  'function': {'arguments': '{"location": "London", '},
              }]
          },
          'finish_reason': None,
      }],
  }
  chunk_data_2 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [{
                  'index': 0,
                  'function': {'arguments': ' "country": "UK"}'},
              }]
          },
          'finish_reason': None,
      }],
  }
  chunk_data_3 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}],
      'usage': {
          'prompt_tokens': 10,
          'completion_tokens': 20,
          'total_tokens': 30,
      },
  }

  chunks = [
      f'{json.dumps(chunk_data_0)}\n',
      f'{json.dumps(chunk_data_1)}\n',
      f'{json.dumps(chunk_data_2)}\n',
      f'{json.dumps(chunk_data_3)}\n',
  ]

  async def mock_aiter_lines():
    for chunk in chunks:
      yield chunk

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.aiter_lines.return_value = mock_aiter_lines()
  mock_response.status_code = 200

  mock_stream_ctx = mock.AsyncMock()
  mock_stream_ctx.__aenter__.return_value = mock_response

  with mock.patch.object(
      httpx.AsyncClient, 'stream', return_value=mock_stream_ctx
  ):
    responses = [
        r
        async for r in local_client.generate_content_async(
            llm_request, stream=True
        )
    ]
    # Check that we get 5 responses (one per chunk + extra final accumulated)
    assert len(responses) == 5

    # Check 1st response: partial tool call, empty args
    assert responses[0].partial is True
    assert responses[0].content.parts[0].function_call.name == 'get_weather'
    assert responses[0].content.parts[0].function_call.id == 'call_123'

    # Check 2nd response: partial args for first update
    assert responses[1].partial is True
    assert responses[1].content.parts[0].function_call.id == 'call_123'
    assert responses[1].content.parts[0].function_call.name == 'get_weather'
    assert responses[1].content.parts[0].function_call.args is None
    assert (
        responses[1].content.parts[0].function_call.partial_args[0].json_path
        == '$.location'
    )
    assert (
        responses[1].content.parts[0].function_call.partial_args[0].string_value
        == 'London'
    )

    # Check 3rd response: partial args for second update
    assert responses[2].partial is True
    assert responses[2].content.parts[0].function_call.id == 'call_123'
    assert responses[2].content.parts[0].function_call.name == 'get_weather'
    assert responses[2].content.parts[0].function_call.args is None
    assert (
        responses[2].content.parts[0].function_call.partial_args[0].json_path
        == '$.country'
    )
    assert (
        responses[2].content.parts[0].function_call.partial_args[0].string_value
        == 'UK'
    )

    # Check 4th response: last delta (empty)
    assert responses[3].partial is True
    assert responses[3].content.parts == []

    # Check 5th response: final accumulated
    assert responses[4].finish_reason == types.FinishReason.STOP
    # Full accumulated args
    assert responses[4].content.parts[0].function_call.args == {
        'location': 'London',
        'country': 'UK',
    }

    # Check metadata and usage
    assert responses[4].model_version == 'gpt-3.5-turbo'
    assert responses[4].custom_metadata['id'] == 'chatcmpl-123'
    assert responses[4].custom_metadata['created'], 1234567890
    assert responses[4].custom_metadata['object'], 'chat.completion.chunk'
    assert responses[4].custom_metadata['service_tier'], 'default'
    assert responses[4].usage_metadata is not None
    assert responses[4].usage_metadata.prompt_token_count == 10
    assert responses[4].usage_metadata.candidates_token_count == 20
    assert responses[4].usage_metadata.total_token_count == 30


@pytest.mark.asyncio
async def test_generate_content_async_streaming_function_call_complete_json_deltas():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  llm_request = LlmRequest(
      model='apigee/test',
      contents=[
          types.Content(role='user', parts=[types.Part.from_text(text='hi')])
      ],
  )

  # Mock chunks simulating complete JSON objects in arguments
  chunk_data_0 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [{
                  'index': 0,
                  'id': 'call_123',
                  'type': 'function',
                  'function': {'name': 'get_weather', 'arguments': ''},
              }]
          },
          'finish_reason': None,
      }],
  }
  chunk_data_1 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [{
                  'index': 0,
                  'function': {'arguments': '{"location": "London"}'},
              }]
          },
          'finish_reason': None,
      }],
  }
  chunk_data_2 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [{
                  'index': 0,
                  'function': {'arguments': '{"country": "UK"}'},
              }]
          },
          'finish_reason': None,
      }],
  }
  chunk_data_3 = {
      'id': 'chatcmpl-123',
      'object': 'chat.completion.chunk',
      'created': 1234567890,
      'model': 'gpt-3.5-turbo',
      'service_tier': 'default',
      'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}],
      'usage': {
          'prompt_tokens': 10,
          'completion_tokens': 20,
          'total_tokens': 30,
      },
  }

  chunks = [
      f'{json.dumps(chunk_data_0)}\n',
      f'{json.dumps(chunk_data_1)}\n',
      f'{json.dumps(chunk_data_2)}\n',
      f'{json.dumps(chunk_data_3)}\n',
  ]

  async def mock_aiter_lines():
    for chunk in chunks:
      yield chunk

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.aiter_lines.return_value = mock_aiter_lines()
  mock_response.status_code = 200

  mock_stream_ctx = mock.AsyncMock()
  mock_stream_ctx.__aenter__.return_value = mock_response

  with mock.patch.object(
      httpx.AsyncClient, 'stream', return_value=mock_stream_ctx
  ):
    responses = [
        r
        async for r in local_client.generate_content_async(
            llm_request, stream=True
        )
    ]
    # Check that we get 5 responses (one per chunk + extra final accumulated)
    assert len(responses) == 5

    # Check 1st response: partial tool call, empty args
    assert responses[0].partial is True
    assert responses[0].content.parts[0].function_call.name == 'get_weather'
    assert responses[0].content.parts[0].function_call.id == 'call_123'

    # Check 2nd response: partial args for first update
    assert responses[1].partial is True
    assert responses[1].content.parts[0].function_call.id == 'call_123'
    assert responses[1].content.parts[0].function_call.name == 'get_weather'
    assert responses[1].content.parts[0].function_call.args is None
    assert (
        responses[1].content.parts[0].function_call.partial_args[0].json_path
        == '$.location'
    )
    assert (
        responses[1].content.parts[0].function_call.partial_args[0].string_value
        == 'London'
    )

    # Check 3rd response: partial args for second update
    assert responses[2].partial is True
    assert responses[2].content.parts[0].function_call.id == 'call_123'
    assert responses[2].content.parts[0].function_call.name == 'get_weather'
    assert responses[2].content.parts[0].function_call.args is None
    assert (
        responses[2].content.parts[0].function_call.partial_args[0].json_path
        == '$.country'
    )
    assert (
        responses[2].content.parts[0].function_call.partial_args[0].string_value
        == 'UK'
    )

    # Check 4th response: last delta (empty)
    assert responses[3].partial is True
    assert responses[3].content.parts == []

    # Check 5th response: final accumulated, merged args
    assert responses[4].finish_reason == types.FinishReason.STOP
    assert responses[4].content.parts[0].function_call.args == {
        'location': 'London',
        'country': 'UK',
    }


@pytest.mark.asyncio
async def test_generate_content_async_streaming_multiple_function_calls():
  # Mock streaming response with multiple tool calls
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  llm_request = LlmRequest(
      model='apigee/test',
      contents=[
          types.Content(role='user', parts=[types.Part.from_text(text='hi')])
      ],
  )
  chunk_data_1 = {
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [
                  {
                      'index': 0,
                      'id': 'call_1',
                      'type': 'function',
                      'function': {'name': 'func_1', 'arguments': ''},
                  },
                  {
                      'index': 1,
                      'id': 'call_2',
                      'type': 'function',
                      'function': {'name': 'func_2', 'arguments': ''},
                  },
              ]
          },
          'finish_reason': None,
      }]
  }
  # the tool_call type is optional in chunk responses.
  chunk_data_2 = {
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [
                  {'index': 0, 'function': {'arguments': '{"arg": 1}'}},
                  {'index': 1, 'function': {'arguments': '{"arg": 2}'}},
              ]
          },
          'finish_reason': None,
      }]
  }
  chunk_data_3 = {
      'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]
  }

  chunks = [
      f'{json.dumps(chunk_data_1)}\n',
      f'{json.dumps(chunk_data_2)}\n',
      f'{json.dumps(chunk_data_3)}\n',
  ]

  async def mock_aiter_lines():
    for chunk in chunks:
      yield chunk

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.aiter_lines.return_value = mock_aiter_lines()
  mock_response.status_code = 200

  mock_stream_ctx = mock.AsyncMock()
  mock_stream_ctx.__aenter__.return_value = mock_response

  with mock.patch.object(
      httpx.AsyncClient, 'stream', return_value=mock_stream_ctx
  ):
    responses = [
        r
        async for r in local_client.generate_content_async(
            llm_request, stream=True
        )
    ]

    assert len(responses) == 4

    # Check 1st response: 2 partial tool calls, empty args
    assert responses[0].partial is True
    assert responses[0].content.parts[0].function_call.id == 'call_1'
    assert responses[0].content.parts[0].function_call.name == 'func_1'
    assert responses[0].content.parts[1].function_call.id == 'call_2'
    assert responses[0].content.parts[1].function_call.name == 'func_2'

    # Check 2nd response: 2 partial tool calls, with partial args.
    # verify id and name are carried over.
    assert responses[1].partial is True
    assert responses[1].content.parts[0].function_call.id == 'call_1'
    assert responses[1].content.parts[0].function_call.name == 'func_1'
    assert (
        responses[1].content.parts[0].function_call.partial_args[0].json_path
        == '$.arg'
    )
    assert (
        responses[1].content.parts[0].function_call.partial_args[0].number_value
        == 1
    )
    assert responses[1].content.parts[1].function_call.id == 'call_2'
    assert responses[1].content.parts[1].function_call.name == 'func_2'
    assert (
        responses[1].content.parts[1].function_call.partial_args[0].json_path
        == '$.arg'
    )
    assert (
        responses[1].content.parts[1].function_call.partial_args[0].number_value
        == 2
    )

    parts = responses[-1].content.parts
    assert len(parts) == 2

    assert parts[0].function_call.name == 'func_1'
    assert parts[0].function_call.args == {'arg': 1}
    assert parts[0].function_call.id == 'call_1'

    assert parts[1].function_call.name == 'func_2'
    assert parts[1].function_call.args == {'arg': 2}
    assert parts[1].function_call.id == 'call_2'


@pytest.mark.asyncio
async def test_generate_content_async_streaming_incomplete_stream_no_finish_reason():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  llm_request = LlmRequest(
      model='apigee/test',
      contents=[
          types.Content(role='user', parts=[types.Part.from_text(text='hi')])
      ],
  )
  chunk_data = {
      'choices': [{
          'index': 0,
          'delta': {
              'tool_calls': [{
                  'index': 0,
                  'id': 'call_1',
                  'type': 'function',
                  'function': {'name': 'func_1', 'arguments': '{"arg": 1}'},
              }]
          },
          'finish_reason': None,
      }]
  }

  chunks = [f'{json.dumps(chunk_data)}\n']

  async def mock_aiter_lines():
    for chunk in chunks:
      yield chunk

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.aiter_lines.return_value = mock_aiter_lines()
  mock_response.status_code = 200

  mock_stream_ctx = mock.AsyncMock()
  mock_stream_ctx.__aenter__.return_value = mock_response

  with mock.patch.object(
      httpx.AsyncClient, 'stream', return_value=mock_stream_ctx
  ):
    responses = [
        r
        async for r in local_client.generate_content_async(
            llm_request, stream=True
        )
    ]

    assert len(responses) == 1
    assert responses[0].partial is True
    assert responses[0].finish_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('chunks', 'expected_response_count'),
    [
        (
            [
                '\n',
                '   \n',
                (
                    'data: {"choices": [{"index": 0, "delta": {"content":'
                    ' "Hello"}, "finish_reason": null}]}\n'
                ),
            ],
            1,
        ),
        (
            [
                (
                    'data: {"choices": [{"index": 0, "delta": {"content":'
                    ' "Hello"}, "finish_reason": null}]}\n'
                ),
                '[DONE]\n',
                (
                    'data: {"choices": [{"index": 0, "delta": {"content":'
                    ' "World"}, "finish_reason": "stop"}]}\n'
                ),
            ],
            1,  # Should stop after [DONE]
        ),
        (
            [
                (
                    'data: {"choices": [{"index": 0, "delta": {"content":'
                    ' "Hello"}, "finish_reason": null}]}\n'
                ),
                '   [DONE]   \n',
                (
                    'data: {"choices": [{"index": 0, "delta": {"content":'
                    ' "World"}, "finish_reason": "stop"}]}\n'
                ),
            ],
            1,  # Should stop after [DONE]
        ),
        (
            [
                (
                    'data: {"choices": [{"index": 0, "delta": {"content":'
                    ' "Hello"}, "finish_reason": null}]}\n'
                ),
                'data: [DONE]\n',
                (
                    'data: {"choices": [{"index": 0, "delta": {"content":'
                    ' "World"}, "finish_reason": "stop"}]}\n'
                ),
            ],
            1,  # Should stop after [DONE]
        ),
    ],
)
async def test_generate_content_async_streaming_parse_lines(
    chunks, expected_response_count
):
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  llm_request = LlmRequest(
      model='apigee/test',
      contents=[
          types.Content(role='user', parts=[types.Part.from_text(text='hi')])
      ],
  )

  async def mock_aiter_lines():
    for chunk in chunks:
      yield chunk

  mock_response = AsyncMock(spec=httpx.Response)
  mock_response.aiter_lines.return_value = mock_aiter_lines()
  mock_response.status_code = 200

  mock_stream_ctx = mock.AsyncMock()
  mock_stream_ctx.__aenter__.return_value = mock_response

  with mock.patch.object(
      httpx.AsyncClient, 'stream', return_value=mock_stream_ctx
  ):
    responses = [
        r
        async for r in local_client.generate_content_async(
            llm_request, stream=True
        )
    ]
    assert len(responses) == expected_response_count
    assert responses[0].content.parts[0].text == 'Hello'


def test_process_chunk_with_refusal_streaming():
  handler = ChatCompletionsResponseHandler()

  chunk1 = {
      'choices': [{
          'delta': {
              'role': 'assistant',
              'content': 'Hello',
          },
          'index': 0,
      }]
  }
  responses1 = list(handler.process_chunk(chunk1))
  assert len(responses1) == 1
  assert responses1[0].content.parts[0].text == 'Hello'

  chunk2 = {
      'choices': [{
          'delta': {
              'refusal': 'I refuse',
          },
          'index': 0,
      }]
  }
  responses2 = list(handler.process_chunk(chunk2))
  assert len(responses2) == 1
  assert responses2[0].content.parts[0].text == '\n[[REFUSAL]]: I refuse'

  chunk3 = {
      'choices': [{
          'delta': {
              'refusal': ' to answer',
          },
          'index': 0,
      }]
  }
  responses3 = list(handler.process_chunk(chunk3))
  assert len(responses3) == 1
  assert responses3[0].content.parts[0].text == ' to answer'

  chunk4 = {
      'choices': [{
          'delta': {},
          'finish_reason': 'stop',
          'index': 0,
      }]
  }
  responses4 = list(handler.process_chunk(chunk4))
  assert len(responses4) == 2
  final_response = responses4[1]
  assert final_response.finish_reason == types.FinishReason.STOP
  assert (
      final_response.content.parts[0].text
      == 'Hello\n[[REFUSAL]]: I refuse to answer'
  )


def test_client_creation_registers_atexit_cleanup():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  with mock.patch(
      'google.adk.models.apigee_llm.atexit.register'
  ) as mock_register:
    _ = local_client._client
    mock_register.assert_called_once_with(local_client._atexit_callback)


def _unregister_calls_for(mock_unregister, callback):
  # Other clients can be garbage collected while the global function is patched.
  return [
      call
      for call in mock_unregister.call_args_list
      if call.args and call.args[0] is callback
  ]


def test_close_unregisters_atexit_cleanup():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  _ = local_client._client
  callback = local_client._atexit_callback
  with mock.patch(
      'google.adk.models.apigee_llm.atexit.unregister', wraps=atexit.unregister
  ) as mock_unregister:
    local_client.close()
    assert _unregister_calls_for(mock_unregister, callback) == [
        mock.call(callback)
    ]


@pytest.mark.asyncio
async def test_aclose_unregisters_atexit_cleanup():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  _ = local_client._client
  callback = local_client._atexit_callback
  with mock.patch(
      'google.adk.models.apigee_llm.atexit.unregister', wraps=atexit.unregister
  ) as mock_unregister:
    await local_client.aclose()
    assert _unregister_calls_for(mock_unregister, callback) == [
        mock.call(callback)
    ]
  assert local_client._client.is_closed


@pytest.mark.asyncio
async def test_aclose_preserves_live_peer_during_other_client_collection():
  """Closing one client preserves another client's pool and exit handler."""
  live_peer = CompletionsHTTPClient(base_url='https://localhost')
  live_httpx_client = live_peer._client
  live_callback = live_peer._atexit_callback

  old_client = CompletionsHTTPClient(base_url='https://localhost')
  _ = old_client._client
  old_callback = old_client._atexit_callback
  old_client._cycle = old_client
  old_ref = weakref.ref(old_client)

  local_client = CompletionsHTTPClient(base_url='https://localhost')
  _ = local_client._client
  callback = local_client._atexit_callback
  with mock.patch(
      'google.adk.models.apigee_llm.atexit.unregister', wraps=atexit.unregister
  ) as mock_unregister:
    del old_client
    gc.collect()
    await local_client.aclose()

    assert old_ref() is None
    assert _unregister_calls_for(mock_unregister, old_callback) == [
        mock.call(old_callback)
    ]
    assert _unregister_calls_for(mock_unregister, callback) == [
        mock.call(callback)
    ]
    assert _unregister_calls_for(mock_unregister, live_callback) == []
    assert not live_httpx_client.is_closed

  await live_peer.aclose()
  # Let the background aclose() task scheduled by old_client.__del__() during
  # gc.collect() run before the test's event loop closes.
  await asyncio.sleep(0)


def test_close_without_client_does_not_touch_atexit():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  with mock.patch(
      'google.adk.models.apigee_llm.atexit.unregister',
      wraps=atexit.unregister,
  ) as mock_unregister:
    local_client.close()
    assert (
        _unregister_calls_for(
            mock_unregister, getattr(local_client, '_atexit_callback', None)
        )
        == []
    )


def test_atexit_registration_does_not_pin_client():
  # The atexit handler is registered against a weakref.proxy, so the registry
  # must not keep the underlying httpx client alive after it is closed and its
  # owner is dropped. Regression test for the leaked AsyncClient / connection
  # pool that grew unbounded in long-running deployments.
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  httpx_client = local_client._client
  client_ref = weakref.ref(httpx_client)

  local_client.close()
  del httpx_client
  del local_client
  gc.collect()

  assert client_ref() is None


def test_cleanup_client_tolerates_dead_weakref_proxy():
  local_client = CompletionsHTTPClient(base_url='https://localhost')
  httpx_client = local_client._client
  proxy = weakref.proxy(httpx_client)
  del httpx_client
  del local_client
  gc.collect()

  # The proxy now points at a collected object; cleanup must not raise.
  CompletionsHTTPClient._cleanup_client(proxy)


@pytest.mark.asyncio
async def test_cleanup_client_retains_pending_task():
  from google.adk.models import apigee_llm

  local_client = CompletionsHTTPClient(base_url='https://localhost')
  httpx_client = local_client._client

  CompletionsHTTPClient._cleanup_client(httpx_client)

  # While the aclose() task is pending it must be held in the module-level set
  # so it is not garbage collected before it completes.
  client_tasks = [
      t
      for t in apigee_llm._CLEANUP_TASKS
      if getattr(t.get_coro(), 'cr_frame', None) is not None
      and t.get_coro().cr_frame.f_locals.get('self') is httpx_client
  ]
  assert len(client_tasks) == 1
  task = client_tasks[0]
  await task
  assert task not in apigee_llm._CLEANUP_TASKS
  assert httpx_client.is_closed


def _tool_argument_chunk(
    arguments: str | None, index: int = 0, name: str = 'weather'
) -> dict[str, Any]:
  function = {'name': name}
  if arguments is not None:
    function['arguments'] = arguments
  return {
      'choices': [{
          'delta': {
              'role': 'assistant',
              'tool_calls': [{
                  'index': index,
                  'id': f'call_{index}',
                  'type': 'function',
                  'function': function,
              }],
          }
      }]
  }


@pytest.mark.parametrize(
    'arguments',
    [
        ['{"city": "Par'],
        [''],
        [None],
        ['   '],
        ['{"city": "Paris"}', '{"country":'],
        ['{"country":', '{"city": "Paris"}'],
        ['[1, 2]'],
        ['null'],
    ],
)
def test_length_with_incomplete_tool_arguments_reports_error(
    arguments: list[str | None],
) -> None:
  """Token exhaustion never exposes a final call with incomplete arguments."""
  handler = ChatCompletionsResponseHandler()
  responses: list[LlmResponse] = []
  for fragment in arguments:
    responses.extend(handler.process_chunk(_tool_argument_chunk(fragment)))
  responses.extend(
      handler.process_chunk({
          'choices': [{'delta': {}, 'finish_reason': 'length'}],
          'usage': {
              'prompt_tokens': 3,
              'completion_tokens': 4,
              'total_tokens': 7,
          },
      })
  )

  assert len(responses) == len(arguments) + 2
  assert all(r.partial is True for r in responses[:-1])
  for response in responses[: len(arguments)]:
    (call,) = response.get_function_calls()
    assert call.args is None
    assert call.will_continue is True
  assert responses[-2].content is not None
  assert responses[-2].content.parts == []
  final = responses[-1]
  assert not final.partial
  assert final.content is None
  assert final.finish_reason == types.FinishReason.MAX_TOKENS
  assert final.error_code == types.FinishReason.MAX_TOKENS
  assert final.usage_metadata is not None
  assert final.usage_metadata.total_token_count == 7
  assert final.error_message is not None
  assert 'truncated' in final.error_message
  assert 'max_output_tokens' in final.error_message


@pytest.mark.parametrize('incomplete_index', [0, 2])
def test_length_drops_entire_interleaved_tool_call_batch(
    incomplete_index: int,
) -> None:
  """A good call must not escape when another indexed call is incomplete."""
  handler = ChatCompletionsResponseHandler()
  responses: list[LlmResponse] = []
  for index in (0, 2):
    responses.extend(
        handler.process_chunk(_tool_argument_chunk('{"city":', index))
    )
  for index in (2, 0):
    arguments = '"Par' if index == incomplete_index else '"Paris"}'
    responses.extend(
        handler.process_chunk(_tool_argument_chunk(arguments, index))
    )
  responses.extend(
      handler.process_chunk(
          {'choices': [{'delta': {}, 'finish_reason': 'length'}]}
      )
  )

  assert [r.get_function_calls()[0].id for r in responses[:4]] == [
      'call_0',
      'call_2',
      'call_2',
      'call_0',
  ]
  assert all(r.partial is True for r in responses[:-1])
  assert responses[-1].content is None
  assert responses[-1].error_code == types.FinishReason.MAX_TOKENS
  assert responses[-1].finish_reason == types.FinishReason.MAX_TOKENS


@pytest.mark.parametrize('finish_reason', ['length', 'tool_calls', 'stop'])
@pytest.mark.parametrize(
    ('arguments', 'expected_args'),
    [
        (['{}'], {}),
        (['{"city":', '"Paris"}'], {'city': 'Paris'}),
        (
            ['{"city":"Paris"}', '{"country":"FR"}'],
            {'city': 'Paris', 'country': 'FR'},
        ),
    ],
)
def test_completed_streaming_tool_arguments_are_preserved(
    finish_reason: str, arguments: list[str], expected_args: dict[str, str]
) -> None:
  """Complete arguments, including complete JSON deltas, stay executable."""
  handler = ChatCompletionsResponseHandler()
  responses: list[LlmResponse] = []
  for fragment in arguments:
    responses.extend(handler.process_chunk(_tool_argument_chunk(fragment)))
  responses.extend(
      handler.process_chunk(
          {'choices': [{'delta': {}, 'finish_reason': finish_reason}]}
      )
  )

  assert len(responses) == len(arguments) + 2
  assert all(r.partial is True for r in responses[:-1])
  final = responses[-1]
  assert not final.partial
  assert final.error_code is None
  assert final.error_message is None
  assert final.finish_reason == (
      types.FinishReason.MAX_TOKENS
      if finish_reason == 'length'
      else types.FinishReason.STOP
  )
  assert final.content is not None
  assert final.content.parts is not None
  assert len(final.content.parts) == 1
  (call,) = final.get_function_calls()
  assert call.args == expected_args
  assert call.id == 'call_0'
  assert call.name == 'weather'
  assert not call.will_continue


@pytest.mark.parametrize('finish_reason', ['tool_calls', 'stop', 'unknown'])
@pytest.mark.parametrize(
    'fragments',
    [
        ['{"city":"Paris"}', '{"country":'],
        ['{"country":', '{"city":"Paris"}'],
        ['[', '{"city":"Paris"}'],
        ['{"city":"Paris"}', '[1, 2]'],
        ['[1, 2]', '{"city":"Paris"}'],
        ['{"city":"Paris"}', 'null'],
        ['{"city":"Paris"}', '"extra"'],
    ],
)
def test_non_length_partial_delta_merge_is_reported_malformed(
    finish_reason: str, fragments: list[str]
) -> None:
  """Per-delta fallback rejects the call when any delta fails to merge."""
  handler = ChatCompletionsResponseHandler()
  for fragment in fragments:
    list(handler.process_chunk(_tool_argument_chunk(fragment)))
  responses = list(
      handler.process_chunk(
          {'choices': [{'delta': {}, 'finish_reason': finish_reason}]}
      )
  )

  assert responses[0].partial is True
  final = responses[-1]
  assert not final.partial
  assert final.content is None
  assert not final.get_function_calls()
  assert final.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert final.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert final.error_message is not None
  assert 'weather' in final.error_message


@pytest.mark.parametrize('bad_index', [0, 1])
@pytest.mark.parametrize(
    'bad_fragments',
    [
        ['{"city":"Paris"}', '{"country":'],
        ['{"city":"Paris"}', '[1, 2]'],
    ],
)
def test_partial_delta_merge_drops_only_malformed_call(
    bad_index: int, bad_fragments: list[str]
) -> None:
  """A bad delta drops only its own call and keeps text and valid siblings."""
  handler = ChatCompletionsResponseHandler()
  list(
      handler.process_chunk({'choices': [{'delta': {'content': 'Checking.'}}]})
  )
  calls: list[tuple[str, list[str]]] = [
      ('good_tool', ['{"city":"Lyon"}', '{"country":"FR"}']),
      ('good_tool', ['{"city":"Lyon"}', '{"country":"FR"}']),
  ]
  calls[bad_index] = ('bad_tool', bad_fragments)
  for index, (name, fragments) in enumerate(calls):
    for fragment in fragments:
      list(handler.process_chunk(_tool_argument_chunk(fragment, index, name)))
  *_, final = handler.process_chunk(
      {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]}
  )

  assert final.content is not None
  assert final.content.parts is not None
  assert final.content.parts[0].text == 'Checking.'
  assert [(call.name, call.args) for call in final.get_function_calls()] == [
      ('good_tool', {'city': 'Lyon', 'country': 'FR'})
  ]
  assert final.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert final.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert final.error_message is not None
  assert 'bad_tool' in final.error_message
  assert 'good_tool' not in final.error_message


@pytest.mark.parametrize(
    'fragments',
    [
        ['{"city":"Paris"}', '{"country":'],
        ['{"city":"Paris"}', '[1, 2]'],
    ],
)
def test_get_content_parts_rejects_partial_delta_merge(
    fragments: list[str],
) -> None:
  """Accumulated content parts raise when any merged argument delta is bad."""
  handler = ChatCompletionsResponseHandler()
  for fragment in fragments:
    list(handler.process_chunk(_tool_argument_chunk(fragment)))

  with pytest.raises(ValueError, match='Invalid JSON in tool call arguments'):
    handler._get_content_parts()


@pytest.mark.parametrize(
    ('finish_reason', 'expected'),
    [
        ('length', types.FinishReason.MAX_TOKENS),
        ('stop', types.FinishReason.STOP),
    ],
)
def test_text_only_streaming_finish_behavior_is_unchanged(
    finish_reason: str, expected: types.FinishReason
) -> None:
  """Text without tool calls keeps the existing partial and final responses."""
  handler = ChatCompletionsResponseHandler()
  chunks: list[dict[str, Any]] = [
      {'choices': [{'delta': {'content': 'Hello'}}]},
      {'choices': [{'delta': {}, 'finish_reason': finish_reason}]},
  ]
  responses = [r for chunk in chunks for r in handler.process_chunk(chunk)]
  assert len(responses) == 3
  assert responses[0].partial is True
  assert responses[1].partial is True
  assert not responses[-1].partial
  assert responses[-1].content is not None
  assert responses[-1].content.parts == [types.Part.from_text(text='Hello')]
  assert responses[-1].finish_reason == expected
  assert responses[-1].error_code is None
  assert responses[-1].error_message is None


@pytest.mark.parametrize(
    'argument_deltas',
    [
        ['{"city": "Par'],
        [''],
        ['{"city": "Paris"}', '{"country":'],
    ],
)
@pytest.mark.parametrize('same_chunk', [False, True])
async def test_apigee_streaming_truncation_with_mocked_sse(
    same_chunk: bool, argument_deltas: list[str]
) -> None:
  """The adapter keeps text and metadata but emits no truncated final call."""
  chunks = [_tool_argument_chunk(fragment) for fragment in argument_deltas]
  chunks[0]['choices'][0]['delta']['content'] = 'Checking weather.'
  if same_chunk:
    chunks[-1]['choices'][0]['finish_reason'] = 'length'
  else:
    chunks.append({'choices': [{'delta': {}, 'finish_reason': 'length'}]})
  chunks[-1].update(
      model='gpt-4o',
      id='completion_1',
      usage={'prompt_tokens': 3, 'completion_tokens': 4, 'total_tokens': 7},
  )
  chunks[-1]['choices'][0]['logprobs'] = {
      'content': [{'token': 'Checking', 'logprob': -0.1, 'top_logprobs': []}]
  }
  requests: list[httpx.Request] = []

  def respond(request: httpx.Request) -> httpx.Response:
    requests.append(request)
    body = ''.join(f'data: {json.dumps(c)}\n\n' for c in chunks)
    return httpx.Response(
        200,
        headers={'Content-Type': 'text/event-stream'},
        content=body + 'data: [DONE]\n\n',
    )

  llm = ApigeeLlm(
      model='apigee/openai/gpt-4o', proxy_url='https://apigee.test/v1'
  )
  async with httpx.AsyncClient(
      transport=httpx.MockTransport(respond)
  ) as client:
    with mock.patch(
        'google.adk.models.apigee_llm.httpx.AsyncClient', return_value=client
    ):
      responses = [
          r
          async for r in llm.generate_content_async(
              LlmRequest(
                  model=llm.model,
                  contents=[
                      types.Content(
                          role='user',
                          parts=[types.Part.from_text(text='Weather?')],
                      )
                  ],
              ),
              stream=True,
          )
      ]
      await llm._completions_http_client.aclose()

  assert len(requests) == 1
  assert requests[0].method == 'POST'
  assert str(requests[0].url) == 'https://apigee.test/v1/chat/completions'
  assert json.loads(requests[0].content)['stream'] is True
  assert len(responses) == len(chunks) + 2
  assert all(r.partial is True for r in responses[:-2])
  text, error = responses[-2:]
  assert not text.partial and not error.partial
  assert text.content is not None
  assert text.content.parts == [types.Part.from_text(text='Checking weather.')]
  assert text.error_message == 'Maximum tokens reached'
  assert error.content is None
  assert error.error_message is not None
  assert 'truncated' in error.error_message
  assert text.usage_metadata is not None
  assert text.usage_metadata.total_token_count == 7
  assert error.usage_metadata is None
  assert (
      sum(
          response.usage_metadata.total_token_count or 0
          for response in responses
          if not response.partial and response.usage_metadata
      )
      == 7
  )
  for response in (text, error):
    assert response.finish_reason == types.FinishReason.MAX_TOKENS
    assert response.error_code == types.FinishReason.MAX_TOKENS
    assert response.model_version == 'gpt-4o'
    assert response.custom_metadata is not None
    assert response.custom_metadata['id'] == 'completion_1'
    assert response.logprobs_result is not None
    assert response.logprobs_result.chosen_candidates is not None
    assert response.logprobs_result.chosen_candidates[0].token == 'Checking'
    assert not response.get_function_calls()


def _non_streaming_tool_response(
    arguments: list[str | None],
    finish_reason: str = 'length',
    text: str | None = None,
) -> dict[str, Any]:
  calls = []
  for index, args in enumerate(arguments):
    call = _tool_argument_chunk(args, index)['choices'][0]['delta'][
        'tool_calls'
    ][0]
    calls.append(call)
  return {
      'id': 'completion_1',
      'model': 'gpt-4o',
      'choices': [{
          'finish_reason': finish_reason,
          'message': {
              'role': 'assistant',
              'content': text,
              'tool_calls': calls,
          },
          'logprobs': {
              'content': [
                  {'token': 'Checking', 'logprob': -0.1, 'top_logprobs': []}
              ]
          },
      }],
      'usage': {
          'prompt_tokens': 3,
          'completion_tokens': 4,
          'total_tokens': 7,
          'completion_tokens_details': {'reasoning_tokens': 2},
      },
  }


@pytest.mark.parametrize(
    'arguments', ['{"city": "Pa', '', None, '   ', '[1, 2]', 'null']
)
def test_non_streaming_length_incomplete_arguments_report_error(
    arguments: str | None,
) -> None:
  """Token-limited complete responses do not expose incomplete calls."""
  response = ChatCompletionsResponseHandler().process_response(
      _non_streaming_tool_response([arguments])
  )

  assert not response.partial
  assert response.content is None
  assert response.finish_reason == types.FinishReason.MAX_TOKENS
  assert response.error_code == types.FinishReason.MAX_TOKENS
  assert response.error_message is not None
  assert 'truncated' in response.error_message
  assert not response.get_function_calls()


@pytest.mark.parametrize('legacy', [False, True])
def test_non_streaming_length_preserves_text_and_metadata(legacy: bool) -> None:
  """Dropping modern or legacy calls preserves text, usage, and metadata."""
  payload = _non_streaming_tool_response(['{"city": "Pa'], text='Checking.')
  message = payload['choices'][0]['message']
  if legacy:
    message['function_call'] = message.pop('tool_calls')[0]['function']
  response = ChatCompletionsResponseHandler().process_response(payload)

  assert response.content is not None
  assert response.content.parts == [types.Part.from_text(text='Checking.')]
  assert response.content.role == 'model'
  assert not response.get_function_calls()
  assert response.error_code == types.FinishReason.MAX_TOKENS
  assert response.model_version == 'gpt-4o'
  assert response.custom_metadata is not None
  assert response.custom_metadata['id'] == 'completion_1'
  assert response.logprobs_result is not None
  assert response.logprobs_result.chosen_candidates is not None
  assert response.logprobs_result.chosen_candidates[0].token == 'Checking'
  assert response.usage_metadata is not None
  assert response.usage_metadata.prompt_token_count == 3
  assert response.usage_metadata.candidates_token_count == 4
  assert response.usage_metadata.total_token_count == 7
  assert response.usage_metadata.thoughts_token_count == 2
  # The provider payload must remain intact for callers that inspect it.
  assert message.get('tool_calls') or message.get('function_call')


@pytest.mark.parametrize('bad_index', [0, 1])
def test_non_streaming_length_drops_entire_batch(bad_index: int) -> None:
  """A valid call never escapes alongside an incomplete one."""
  arguments: list[str | None] = ['{"city":"Paris"}', '{"city":"Paris"}']
  arguments[bad_index] = '{"city":"Pa'
  response = ChatCompletionsResponseHandler().process_response(
      _non_streaming_tool_response(arguments)
  )

  assert response.error_code == types.FinishReason.MAX_TOKENS
  assert not response.get_function_calls()


@pytest.mark.parametrize('arguments', ['{}', '{"city":"Paris"}'])
@pytest.mark.parametrize('finish_reason', ['length', 'tool_calls', 'stop'])
def test_non_streaming_complete_arguments_preserved(
    arguments: str, finish_reason: str
) -> None:
  """Complete arguments stay executable, even when the token limit is hit."""
  response = ChatCompletionsResponseHandler().process_response(
      _non_streaming_tool_response([arguments], finish_reason)
  )

  assert response.error_code is None
  assert response.finish_reason == (
      types.FinishReason.MAX_TOKENS
      if finish_reason == 'length'
      else types.FinishReason.STOP
  )
  assert response.get_function_calls()[0].args == json.loads(arguments)
  assert response.get_function_calls()[0].name == 'weather'
  assert response.get_function_calls()[0].id == 'call_0'


def _last_response(
    arguments: list[str | None],
    finish_reason: str,
    *,
    streaming: bool,
    text: str | None = None,
) -> LlmResponse:
  """Returns the final response for one message that makes these tool calls."""
  if not streaming:
    return ChatCompletionsResponseHandler().process_response(
        _non_streaming_tool_response(arguments, finish_reason, text)
    )
  handler = ChatCompletionsResponseHandler()
  if text:
    list(handler.process_chunk({'choices': [{'delta': {'content': text}}]}))
  for index, fragment in enumerate(arguments):
    list(handler.process_chunk(_tool_argument_chunk(fragment, index)))
  *_, last = handler.process_chunk(
      {'choices': [{'delta': {}, 'finish_reason': finish_reason}]}
  )
  return last


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('finish_reason', ['tool_calls', 'stop', 'unknown'])
@pytest.mark.parametrize(
    'arguments', ['[1, 2]', '"x"', '5', 'null', '{"city":"Pa', ' ']
)
def test_malformed_tool_arguments_are_reported(
    arguments: str, finish_reason: str, streaming: bool
) -> None:
  """Arguments that are not a JSON object never reach a tool."""
  response = _last_response([arguments], finish_reason, streaming=streaming)

  assert not response.partial
  assert response.content is None
  assert response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert response.error_message is not None
  assert 'weather' in response.error_message


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('bad_index', [0, 1])
@pytest.mark.parametrize('bad_arguments', ['[1, 2]', '{"city":"Pa'])
def test_malformed_tool_arguments_drop_only_that_call(
    bad_arguments: str, bad_index: int, streaming: bool
) -> None:
  """A call beside a malformed one still runs, and text stays."""
  arguments: list[str | None] = ['{"city":"Paris"}', '{"city":"Paris"}']
  arguments[bad_index] = bad_arguments

  response = _last_response(
      arguments, 'tool_calls', streaming=streaming, text='Checking.'
  )

  assert response.content is not None
  assert response.content.parts[0].text == 'Checking.'
  assert [call.args for call in response.get_function_calls()] == [
      {'city': 'Paris'}
  ]
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL


@pytest.mark.parametrize('streaming', [False, True])
def test_unparseable_and_non_object_calls_are_both_dropped(
    streaming: bool,
) -> None:
  """Every malformed call in a batch is left out, whatever made it bad."""
  response = _last_response(
      ['{"city":"Pa', '[1, 2]'], 'tool_calls', streaming=streaming
  )

  assert not response.get_function_calls()
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL


@pytest.mark.parametrize('streaming', [False, True])
def test_malformed_tool_arguments_keep_a_content_filter_finish_reason(
    streaming: bool,
) -> None:
  """A finish reason that already explains the failure stays the error."""
  response = _last_response(['[1, 2]'], 'content_filter', streaming=streaming)

  assert response.finish_reason == types.FinishReason.SAFETY
  assert response.error_code == types.FinishReason.SAFETY
  assert not response.get_function_calls()


def test_streamed_array_around_an_object_is_not_salvaged_into_arguments() -> (
    None
):
  """An array that wraps an object does not become that object."""
  handler = ChatCompletionsResponseHandler()
  for fragment in ['[', '{"city":"Paris"}', ']']:
    list(handler.process_chunk(_tool_argument_chunk(fragment)))

  *_, last = handler.process_chunk(
      {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]}
  )

  assert not last.get_function_calls()
  assert last.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL


@pytest.mark.parametrize('streaming', [False, True])
def test_malformed_call_with_a_non_string_name_is_reported_unnamed(
    streaming: bool,
) -> None:
  """A provider name that is not a string does not break the report."""
  if streaming:
    handler = ChatCompletionsResponseHandler()
    chunk = _tool_argument_chunk('[1, 2]')
    chunk['choices'][0]['delta']['tool_calls'][0]['function']['name'] = 5
    list(handler.process_chunk(chunk))
    *_, response = handler.process_chunk(
        {'choices': [{'delta': {}, 'finish_reason': 'stop'}]}
    )
  else:
    payload = _non_streaming_tool_response(['[1, 2]'], 'stop')
    payload['choices'][0]['message']['tool_calls'][0]['function']['name'] = 5
    response = ChatCompletionsResponseHandler().process_response(payload)

  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert '<unnamed>' in response.error_message


def test_non_object_legacy_function_call_arguments_are_reported() -> None:
  """The legacy single function_call field is checked like tool_calls."""
  payload = _non_streaming_tool_response(['[1, 2]'], 'stop')
  message = payload['choices'][0]['message']
  message['function_call'] = message.pop('tool_calls')[0]['function']

  response = ChatCompletionsResponseHandler().process_response(payload)

  assert not response.get_function_calls()
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL


def test_legacy_function_call_is_kept_beside_a_non_object_tool_call() -> None:
  """A valid legacy function_call survives another call being dropped."""
  payload = _non_streaming_tool_response(['[1, 2]'], 'stop')
  payload['choices'][0]['message']['function_call'] = {
      'name': 'time',
      'arguments': '{"zone":"UTC"}',
  }

  response = ChatCompletionsResponseHandler().process_response(payload)

  assert [(call.name, call.args) for call in response.get_function_calls()] == [
      ('time', {'zone': 'UTC'})
  ]


def test_non_object_arguments_do_not_hide_an_unsupported_call_type() -> None:
  """An unsupported call type raises whatever its arguments are."""
  payload = _non_streaming_tool_response(['[1, 2]'], 'stop')
  payload['choices'][0]['message']['tool_calls'][0]['type'] = 'custom'

  with pytest.raises(ValueError, match='Unsupported tool_call type'):
    ChatCompletionsResponseHandler().process_response(payload)


@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('arguments', [None, ''])
def test_tool_call_without_arguments_is_not_reported_as_malformed(
    arguments: str | None, streaming: bool
) -> None:
  """A call that takes no arguments still reaches the tool."""
  response = _last_response([arguments], 'tool_calls', streaming=streaming)

  assert response.error_code is None
  assert [call.name for call in response.get_function_calls()] == ['weather']


def test_non_streaming_length_unsupported_call_type_still_raises() -> None:
  """A token limit does not suppress unsupported-type ValueErrors."""
  payload = _non_streaming_tool_response(['{"city":"Pa'])
  payload['choices'][0]['message']['tool_calls'][0]['type'] = 'custom'
  with pytest.raises(ValueError, match='Unsupported tool_call type'):
    ChatCompletionsResponseHandler().process_response(payload)


def test_non_streaming_length_invalid_signature_still_raises() -> None:
  """Non-JSON ValueErrors remain visible even with a length finish reason."""
  payload = _non_streaming_tool_response(['{}'])
  payload['choices'][0]['message']['tool_calls'][0]['extra_content'] = {
      'google': {'thought_signature': 'a'}
  }
  with pytest.raises(ValueError, match='Invalid base64'):
    ChatCompletionsResponseHandler().process_response(payload)


@pytest.mark.asyncio
async def test_apigee_non_streaming_truncation_with_mocked_transport() -> None:
  """The public non-streaming adapter emits one complete token-limit error."""
  payload = _non_streaming_tool_response(['{"city":"Pa'], text='Checking.')
  requests: list[httpx.Request] = []

  def respond(request: httpx.Request) -> httpx.Response:
    requests.append(request)
    return httpx.Response(200, json=payload)

  llm = ApigeeLlm(
      model='apigee/openai/gpt-4o', proxy_url='https://apigee.test/v1'
  )
  async with httpx.AsyncClient(
      transport=httpx.MockTransport(respond)
  ) as client:
    with mock.patch(
        'google.adk.models.apigee_llm.httpx.AsyncClient', return_value=client
    ):
      responses = [
          response
          async for response in llm.generate_content_async(
              LlmRequest(
                  model=llm.model,
                  contents=[
                      types.Content(
                          role='user',
                          parts=[types.Part.from_text(text='Weather?')],
                      )
                  ],
              ),
              stream=False,
          )
      ]
      await llm._completions_http_client.aclose()

  assert len(responses) == 1
  response = responses[0]
  assert json.loads(requests[0].content)['stream'] is False
  assert response.finish_reason == types.FinishReason.MAX_TOKENS
  assert response.error_code == types.FinishReason.MAX_TOKENS
  assert response.content is not None
  assert response.content.parts == [types.Part.from_text(text='Checking.')]
  assert not response.get_function_calls()
  assert response.usage_metadata is not None
  assert response.usage_metadata.total_token_count == 7
  assert response.model_version == 'gpt-4o'


def _three_tool_declarations() -> list[types.Tool]:
  return [
      types.Tool(
          function_declarations=[
              types.FunctionDeclaration(name='lookup_order'),
              types.FunctionDeclaration(name='check_status'),
              types.FunctionDeclaration(name='issue_refund'),
          ]
      )
  ]


async def _send_apigee_chat_request(
    config: types.GenerateContentConfig, *, stream: bool = False
) -> dict[str, Any]:
  """Sends one ApigeeLlm chat completions request and returns its JSON body."""
  captured_payloads: list[dict[str, Any]] = []

  def respond(request: httpx.Request) -> httpx.Response:
    captured_payloads.append(json.loads(request.content))
    if stream:
      sse = (
          'data: {"choices": [{"delta": {"role": "assistant",'
          ' "content": "ok"}, "finish_reason": "stop"}]}\n\n'
          'data: [DONE]\n\n'
      )
      return httpx.Response(
          200,
          content=sse.encode('utf-8'),
          headers={'content-type': 'text/event-stream'},
      )
    return httpx.Response(
        200,
        json={
            'choices': [{
                'message': {'role': 'assistant', 'content': 'ok'},
                'finish_reason': 'stop',
            }]
        },
    )

  llm = ApigeeLlm(
      model='apigee/openai/gpt-4o',
      proxy_url='https://apigee.test/v1',
      api_type='chat_completions',
  )
  llm_request = LlmRequest(
      model=llm.model,
      contents=[
          types.Content(
              role='user', parts=[types.Part.from_text(text='Check order.')]
          )
      ],
      config=config,
  )
  async with httpx.AsyncClient(
      transport=httpx.MockTransport(respond)
  ) as http_client:
    with mock.patch(
        'google.adk.models.apigee_llm.httpx.AsyncClient',
        return_value=http_client,
    ):
      try:
        _ = [
            resp
            async for resp in llm.generate_content_async(
                llm_request, stream=stream
            )
        ]
      finally:
        await llm._completions_http_client.aclose()

  assert len(captured_payloads) == 1
  return captured_payloads[0]


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(
    ('function_calling_config', 'expected_tool_choice'),
    [
        (None, None),
        (types.FunctionCallingConfig(), None),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.MODE_UNSPECIFIED
            ),
            None,
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.NONE
            ),
            'none',
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO
            ),
            'auto',
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO,
                allowed_function_names=[],
            ),
            'auto',
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO,
                allowed_function_names=['lookup_order'],
            ),
            {
                'type': 'allowed_tools',
                'allowed_tools': {
                    'mode': 'auto',
                    'tools': [{
                        'type': 'function',
                        'function': {'name': 'lookup_order'},
                    }],
                },
            },
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.VALIDATED
            ),
            'auto',
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.VALIDATED,
                allowed_function_names=[],
            ),
            'auto',
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.VALIDATED,
                allowed_function_names=['lookup_order'],
            ),
            {
                'type': 'allowed_tools',
                'allowed_tools': {
                    'mode': 'auto',
                    'tools': [{
                        'type': 'function',
                        'function': {'name': 'lookup_order'},
                    }],
                },
            },
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.VALIDATED,
                allowed_function_names=['lookup_order', 'check_status'],
            ),
            {
                'type': 'allowed_tools',
                'allowed_tools': {
                    'mode': 'auto',
                    'tools': [
                        {
                            'type': 'function',
                            'function': {'name': 'lookup_order'},
                        },
                        {
                            'type': 'function',
                            'function': {'name': 'check_status'},
                        },
                    ],
                },
            },
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY
            ),
            'required',
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY,
                allowed_function_names=[],
            ),
            'required',
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY,
                allowed_function_names=['lookup_order'],
            ),
            {'type': 'function', 'function': {'name': 'lookup_order'}},
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY,
                allowed_function_names=['lookup_order', 'lookup_order'],
            ),
            {'type': 'function', 'function': {'name': 'lookup_order'}},
        ),
        (
            types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY,
                allowed_function_names=[
                    'lookup_order',
                    'check_status',
                    'lookup_order',
                ],
            ),
            {
                'type': 'allowed_tools',
                'allowed_tools': {
                    'mode': 'required',
                    'tools': [
                        {
                            'type': 'function',
                            'function': {'name': 'lookup_order'},
                        },
                        {
                            'type': 'function',
                            'function': {'name': 'check_status'},
                        },
                    ],
                },
            },
        ),
    ],
)
async def test_apigee_tool_choice_maps_function_calling_config(
    function_calling_config: types.FunctionCallingConfig | None,
    expected_tool_choice: str | dict[str, Any] | None,
    stream: bool,
) -> None:
  """FunctionCallingConfig maps to Chat Completions tool_choice without dropping tools."""
  tool_config = (
      types.ToolConfig(function_calling_config=function_calling_config)
      if function_calling_config is not None
      else None
  )
  payload = await _send_apigee_chat_request(
      types.GenerateContentConfig(
          tools=_three_tool_declarations(),
          tool_config=tool_config,
      ),
      stream=stream,
  )

  assert [t['function']['name'] for t in payload['tools']] == [
      'lookup_order',
      'check_status',
      'issue_refund',
  ]
  if expected_tool_choice is None:
    assert 'tool_choice' not in payload
  else:
    assert payload['tool_choice'] == expected_tool_choice


@pytest.mark.parametrize(
    'mode',
    [
        types.FunctionCallingConfigMode.ANY,
        types.FunctionCallingConfigMode.AUTO,
        types.FunctionCallingConfigMode.VALIDATED,
    ],
)
@pytest.mark.parametrize(
    'allowed_function_names',
    [
        ['missing_tool'],
        ['lookup_order', 'missing_tool'],
    ],
)
async def test_apigee_tool_choice_rejects_undeclared_allowed_function_names(
    mode: types.FunctionCallingConfigMode,
    allowed_function_names: list[str],
) -> None:
  """Undeclared names in allowed_function_names raise ValueError before sending."""
  config = types.GenerateContentConfig(
      tools=_three_tool_declarations(),
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=mode,
              allowed_function_names=allowed_function_names,
          )
      ),
  )

  with pytest.raises(ValueError, match="undeclared.*'missing_tool'"):
    await _send_apigee_chat_request(config)


@pytest.mark.parametrize(
    ('mode', 'expected_tool_choice'),
    [
        (types.FunctionCallingConfigMode.NONE, 'none'),
        (types.FunctionCallingConfigMode.MODE_UNSPECIFIED, None),
        (None, None),
    ],
)
async def test_apigee_tool_choice_warns_when_allowed_function_names_ignored(
    mode: types.FunctionCallingConfigMode | None,
    expected_tool_choice: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
  """allowed_function_names logs a warning when paired with NONE or unspecified mode."""
  config = types.GenerateContentConfig(
      tools=_three_tool_declarations(),
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=mode,
              allowed_function_names=['lookup_order'],
          )
      ),
  )

  with caplog.at_level(logging.WARNING):
    payload = await _send_apigee_chat_request(config)

  if expected_tool_choice is None:
    assert 'tool_choice' not in payload
  else:
    assert payload['tool_choice'] == expected_tool_choice
  assert any(
      'allowed_function_names' in record.message for record in caplog.records
  )


@pytest.mark.parametrize(
    'mode',
    [
        types.FunctionCallingConfigMode.ANY,
        types.FunctionCallingConfigMode.AUTO,
        types.FunctionCallingConfigMode.VALIDATED,
    ],
)
async def test_apigee_tool_choice_rejects_allowed_names_without_declared_tools(
    mode: types.FunctionCallingConfigMode,
) -> None:
  """allowed_function_names raises ValueError when no function tools exist."""
  config = types.GenerateContentConfig(
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=mode,
              allowed_function_names=['lookup_order'],
          )
      )
  )

  with pytest.raises(ValueError, match="undeclared.*'lookup_order'"):
    await _send_apigee_chat_request(config)


async def test_apigee_tool_choice_warns_for_any_without_declared_tools(
    caplog: pytest.LogCaptureFixture,
) -> None:
  """ANY with no declared tools warns and omits tool_choice."""
  config = types.GenerateContentConfig(
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=types.FunctionCallingConfigMode.ANY,
          )
      )
  )

  with caplog.at_level(logging.WARNING):
    payload = await _send_apigee_chat_request(config)

  assert 'tools' not in payload
  assert 'tool_choice' not in payload
  assert any(
      'FunctionCallingConfigMode.ANY' in record.message
      for record in caplog.records
  )


@pytest.mark.parametrize(
    'mode',
    [
        types.FunctionCallingConfigMode.NONE,
        types.FunctionCallingConfigMode.AUTO,
        types.FunctionCallingConfigMode.VALIDATED,
    ],
)
async def test_apigee_tool_choice_omitted_without_declared_tools(
    mode: types.FunctionCallingConfigMode,
) -> None:
  """Requests without declared tools omit tool_choice for non-ANY modes."""
  config = types.GenerateContentConfig(
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(mode=mode)
      )
  )

  payload = await _send_apigee_chat_request(config)

  assert 'tools' not in payload
  assert 'tool_choice' not in payload
