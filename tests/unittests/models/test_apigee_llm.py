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
import json
import os
import time
from typing import Any
from typing import AsyncGenerator
from typing import cast
from unittest import mock
from unittest.mock import AsyncMock

from google.adk import runners
from google.adk import version
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.features._feature_registry import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.flows.llm_flows.context import _fencing
from google.adk.models.apigee_llm import ApigeeLlm
from google.adk.models.apigee_llm import ChatCompletionsResponseHandler
from google.adk.models.apigee_llm import CompletionsHTTPClient
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.auth.credentials import Credentials
from google.genai import types
from google.genai.types import Content
from google.genai.types import Part
import httpx
from jsonschema import Draft202012Validator
import pytest

BASE_MODEL_ID = 'gemini-2.5-flash'
APIGEE_GEMINI_MODEL_ID = 'apigee/gemini/v1/' + BASE_MODEL_ID
APIGEE_VERTEX_MODEL_ID = 'apigee/vertex_ai/v1beta/gemini-pro'
VERTEX_BASE_MODEL_ID = 'gemini-pro'
PROXY_URL = 'https://test.apigee.net'


def _response_parts(response: LlmResponse) -> list[types.Part]:
  assert response.content is not None
  raw_parts = response.content.parts
  assert isinstance(raw_parts, list)
  parts = [part for part in raw_parts if isinstance(part, types.Part)]
  assert len(parts) == len(raw_parts)
  return parts


@pytest.fixture
def llm_request() -> LlmRequest:
  """Provides a sample LlmRequest for testing."""
  return LlmRequest(
      model=APIGEE_GEMINI_MODEL_ID,
      contents=[
          types.Content(
              role='user', parts=[types.Part.from_text(text='Test prompt')]
          )
      ],
  )


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_generate_content_async_non_streaming(
    mock_client_constructor: mock.MagicMock, llm_request: LlmRequest
) -> None:
  """Tests the generate_content_async method for non-streaming responses."""
  apigee_llm_instance = ApigeeLlm(
      model=APIGEE_GEMINI_MODEL_ID,
      proxy_url=PROXY_URL,
  )
  mock_client_instance = mock.Mock()
  mock_response = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=Content(
                  parts=[Part.from_text(text='Test response')],
                  role='model',
              )
          )
      ]
  )
  mock_client_instance.aio.models.generate_content = AsyncMock(
      return_value=mock_response
  )
  mock_client_constructor.return_value = mock_client_instance

  response_generator = apigee_llm_instance.generate_content_async(llm_request)
  responses = [resp async for resp in response_generator]

  assert len(responses) == 1
  llm_response = responses[0]
  assert _response_parts(llm_response)[0].text == 'Test response'
  assert llm_response.content is not None
  assert llm_response.content.role == 'model'

  mock_client_constructor.assert_called_once()
  _, kwargs = mock_client_constructor.call_args
  assert not kwargs['enterprise']
  http_options = kwargs['http_options']
  assert http_options.base_url == PROXY_URL
  assert http_options.api_version == 'v1'
  assert 'user-agent' in http_options.headers
  assert 'x-goog-api-client' in http_options.headers

  mock_client_instance.aio.models.generate_content.assert_called_once_with(
      model=BASE_MODEL_ID,
      contents=llm_request.contents,
      config=llm_request.config,
  )


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_generate_content_async_streaming(
    mock_client_constructor: mock.MagicMock, llm_request: LlmRequest
) -> None:
  """Tests the generate_content_async method for streaming responses."""
  apigee_llm_instance = ApigeeLlm(
      model=APIGEE_GEMINI_MODEL_ID,
      proxy_url=PROXY_URL,
  )
  mock_client_instance = mock.Mock()
  mock_responses = [
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      parts=[Part.from_text(text='Hello')],
                  )
              )
          ]
      ),
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      parts=[Part.from_text(text=',')],
                  )
              )
          ]
      ),
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      parts=[Part.from_text(text=' world!')],
                  )
              )
          ]
      ),
  ]

  async def mock_stream_generator() -> (
      AsyncGenerator[types.GenerateContentResponse, None]
  ):
    for r in mock_responses:
      yield r

  mock_client_instance.aio.models.generate_content_stream = AsyncMock(
      return_value=mock_stream_generator()
  )
  mock_client_constructor.return_value = mock_client_instance

  response_generator = apigee_llm_instance.generate_content_async(
      llm_request, stream=True
  )
  responses = [resp async for resp in response_generator]

  assert responses
  full_text_parts = []
  for r in responses:
    for p in _response_parts(r):
      if p.text:
        full_text_parts.append(p.text)
  full_text = ''.join(full_text_parts)
  assert 'Hello, world!' in full_text

  mock_client_instance.aio.models.generate_content_stream.assert_called_once_with(
      model=BASE_MODEL_ID,
      contents=llm_request.contents,
      config=llm_request.config,
  )


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_generate_content_async_with_custom_headers(
    mock_client_constructor: mock.MagicMock, llm_request: LlmRequest
) -> None:
  """Tests that custom headers are passed in the request."""
  custom_headers = {
      'X-Custom-Header': 'custom-value',
  }
  apigee_llm = ApigeeLlm(
      model=APIGEE_GEMINI_MODEL_ID,
      proxy_url=PROXY_URL,
      custom_headers=custom_headers,
  )
  mock_client_instance = mock.Mock()
  mock_response = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=Content(
                  parts=[Part.from_text(text='Test response')],
                  role='model',
              )
          )
      ]
  )
  mock_client_instance.aio.models.generate_content = AsyncMock(
      return_value=mock_response
  )
  mock_client_constructor.return_value = mock_client_instance

  response_generator = apigee_llm.generate_content_async(llm_request)
  _ = [resp async for resp in response_generator]  # Consume generator

  mock_client_constructor.assert_called_once()
  _, kwargs = mock_client_constructor.call_args
  http_options = kwargs['http_options']
  assert http_options.headers['X-Custom-Header'] == 'custom-value'
  assert 'user-agent' in http_options.headers


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_proxy_requests_get_no_runtime_tag(
    mock_client_constructor: mock.MagicMock,
    llm_request: LlmRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Requests through the Apigee proxy carry no hosting runtime tag."""
  monkeypatch.setenv('GOOGLE_CLOUD_AGENT_ENGINE_ID', 'engine-id')
  mock_client_instance = mock.Mock()
  mock_client_instance.aio.models.generate_content = AsyncMock(
      return_value=types.GenerateContentResponse()
  )
  mock_client_constructor.return_value = mock_client_instance
  apigee_llm = ApigeeLlm(model=APIGEE_GEMINI_MODEL_ID, proxy_url=PROXY_URL)

  _ = [resp async for resp in apigee_llm.generate_content_async(llm_request)]

  _, client_kwargs = mock_client_constructor.call_args
  _, request_kwargs = mock_client_instance.aio.models.generate_content.call_args
  completions_client = apigee_llm._completions_http_client  # pylint: disable=protected-access
  untagged = f'google-adk/{version.__version__}'
  for headers in (
      client_kwargs['http_options'].headers,
      request_kwargs['config'].http_options.headers,
      completions_client._headers,  # pylint: disable=protected-access
  ):
    assert headers['user-agent'].split()[0] == untagged
    assert headers['x-goog-api-client'].split()[0] == untagged


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_vertex_model_path_parsing(
    mock_client_constructor: mock.MagicMock,
) -> None:
  """Tests that Vertex AI model paths are parsed correctly."""
  apigee_llm = ApigeeLlm(model=APIGEE_VERTEX_MODEL_ID, proxy_url=PROXY_URL)
  llm_request = LlmRequest(
      model=APIGEE_VERTEX_MODEL_ID,
      contents=[
          types.Content(
              role='user', parts=[types.Part.from_text(text='Test prompt')]
          )
      ],
  )
  mock_client_instance = mock.Mock()
  mock_client_instance.aio.models.generate_content = AsyncMock(
      return_value=types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      parts=[Part.from_text(text='Test response')],
                      role='model',
                  )
              )
          ]
      )
  )
  mock_client_constructor.return_value = mock_client_instance

  _ = [resp async for resp in apigee_llm.generate_content_async(llm_request)]

  mock_client_constructor.assert_called_once()
  _, kwargs = mock_client_constructor.call_args
  assert kwargs['enterprise']
  assert kwargs['http_options'].api_version == 'v1beta'

  mock_client_instance.aio.models.generate_content.assert_called_once()
  call_kwargs = (
      mock_client_instance.aio.models.generate_content.call_args.kwargs
  )
  assert call_kwargs['model'] == VERTEX_BASE_MODEL_ID


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_proxy_url_from_env_variable(
    mock_client_constructor: mock.MagicMock,
) -> None:
  """Tests that proxy_url is read from environment variable."""
  with mock.patch.dict(
      os.environ, {'APIGEE_PROXY_URL': 'https://env.proxy.url'}
  ):
    apigee_llm = ApigeeLlm(model=APIGEE_GEMINI_MODEL_ID)
    llm_request = LlmRequest(
        model=APIGEE_GEMINI_MODEL_ID,
        contents=[
            types.Content(
                role='user', parts=[types.Part.from_text(text='Test prompt')]
            )
        ],
    )
    mock_client_instance = mock.Mock()
    mock_client_instance.aio.models.generate_content = AsyncMock(
        return_value=types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        parts=[Part.from_text(text='Test response')],
                        role='model',
                    )
                )
            ]
        )
    )
    mock_client_constructor.return_value = mock_client_instance

    _ = [resp async for resp in apigee_llm.generate_content_async(llm_request)]

    mock_client_constructor.assert_called_once()
    _, kwargs = mock_client_constructor.call_args
    assert kwargs['http_options'].base_url == 'https://env.proxy.url'


def test_clients_require_an_apigee_proxy_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.delenv('APIGEE_PROXY_URL', raising=False)

  genai_llm = ApigeeLlm(model=APIGEE_GEMINI_MODEL_ID)
  with pytest.raises(ValueError, match='Apigee proxy URL is not set'):
    _ = genai_llm.api_client

  completions_llm = ApigeeLlm(model='apigee/openai/gpt-4o')
  with pytest.raises(ValueError, match='Apigee proxy URL is not set'):
    _ = completions_llm._completions_http_client


@pytest.mark.parametrize(
    ('model_string', 'env_vars'),
    [
        (
            'apigee/vertex_ai/gemini-2.5-flash',
            {'GOOGLE_CLOUD_LOCATION': 'test-location'},
        ),
        (
            'apigee/vertex_ai/gemini-2.5-flash',
            {'GOOGLE_CLOUD_PROJECT': 'test-project'},
        ),
        (
            'apigee/gemini-2.5-flash',
            {
                'GOOGLE_GENAI_USE_ENTERPRISE': 'true',
                'GOOGLE_CLOUD_LOCATION': 'test-location',
            },
        ),
        (
            'apigee/gemini-2.5-flash',
            {
                'GOOGLE_GENAI_USE_ENTERPRISE': 'true',
                'GOOGLE_CLOUD_PROJECT': 'test-project',
            },
        ),
    ],
)
def test_vertex_model_missing_project_or_location_raises_error(
    model_string: str, env_vars: dict[str, str]
) -> None:
  """Tests that ValueError is raised for Vertex models if project or location is missing."""
  with mock.patch.dict(os.environ, env_vars, clear=True):
    with pytest.raises(ValueError, match='environment variable must be set'):
      ApigeeLlm(model=model_string, proxy_url=PROXY_URL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        'model_string',
        'use_vertexai_env',
        'expected_is_vertexai',
        'expected_api_version',
        'expected_model_id',
    ),
    [
        ('apigee/gemini-2.5-flash', None, False, 'v1beta', 'gemini-2.5-flash'),
        ('apigee/gemini-2.5-flash', 'true', True, None, 'gemini-2.5-flash'),
        ('apigee/gemini-2.5-flash', '1', True, None, 'gemini-2.5-flash'),
        (
            'apigee/gemini-2.5-flash',
            'false',
            False,
            'v1beta',
            'gemini-2.5-flash',
        ),
        ('apigee/gemini-2.5-flash', '0', False, 'v1beta', 'gemini-2.5-flash'),
        (
            'apigee/v1/gemini-2.5-flash',
            None,
            False,
            'v1',
            'gemini-2.5-flash',
        ),
        (
            'apigee/v1/gemini-2.5-flash',
            'true',
            True,
            'v1',
            'gemini-2.5-flash',
        ),
        (
            'apigee/vertex_ai/gemini-2.5-flash',
            None,
            True,
            None,
            'gemini-2.5-flash',
        ),
        (
            'apigee/vertex_ai/gemini-2.5-flash',
            'false',
            True,
            None,
            'gemini-2.5-flash',
        ),
        (
            'apigee/gemini/v1/gemini-2.5-flash',
            'true',
            False,
            'v1',
            'gemini-2.5-flash',
        ),
        (
            'apigee/vertex_ai/v1beta/gemini-2.5-flash',
            'false',
            True,
            'v1beta',
            'gemini-2.5-flash',
        ),
    ],
)
@mock.patch('google.genai.Client')
async def test_model_string_parsing_and_client_initialization(
    mock_client_constructor: mock.MagicMock,
    model_string: str,
    use_vertexai_env: str | None,
    expected_is_vertexai: bool,
    expected_api_version: str | None,
    expected_model_id: str,
) -> None:
  """Tests model string parsing and genai.Client initialization."""
  env_vars: dict[str, str] = {}
  if use_vertexai_env is not None:
    env_vars['GOOGLE_GENAI_USE_ENTERPRISE'] = use_vertexai_env

  if expected_is_vertexai:
    env_vars['GOOGLE_CLOUD_PROJECT'] = 'test-project'
    env_vars['GOOGLE_CLOUD_LOCATION'] = 'test-location'

  # The ApigeeLlm is initialized in the 'with' block to make sure that the mock
  # of the environment variable is active.
  with mock.patch.dict(os.environ, env_vars, clear=True):
    apigee_llm = ApigeeLlm(model=model_string, proxy_url=PROXY_URL)
    request = LlmRequest(model=model_string, contents=[])

    mock_client_instance = mock.Mock()
    mock_client_instance.aio.models.generate_content = AsyncMock(
        return_value=types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(parts=[Part.from_text(text='')])
                )
            ]
        )
    )
    mock_client_constructor.return_value = mock_client_instance

    _ = [resp async for resp in apigee_llm.generate_content_async(request)]

    mock_client_constructor.assert_called_once()
    _, kwargs = mock_client_constructor.call_args
    assert kwargs['enterprise'] == expected_is_vertexai
    if expected_is_vertexai:
      assert kwargs['project'] == 'test-project'
      assert kwargs['location'] == 'test-location'
    http_options = kwargs['http_options']
    assert http_options.api_version == expected_api_version

    (
        mock_client_instance.aio.models.generate_content.assert_called_once_with(
            model=expected_model_id,
            contents=request.contents,
            config=request.config,
        )
    )


@pytest.mark.parametrize(
    ('api_version_env', 'expected_api_version'),
    [('v1', None), ('beta', 'v1beta')],
)
def test_gemini_api_default_yields_to_api_version_env_var(
    api_version_env: str, expected_api_version: str | None
) -> None:
  """Only an unset or beta GOOGLE_GENAI_API_VERSION gets ADK's v1beta."""
  with (
      mock.patch.dict(
          os.environ, {'GOOGLE_GENAI_API_VERSION': api_version_env}, clear=True
      ),
      mock.patch('google.genai.Client', autospec=True) as mock_client,
  ):
    _ = ApigeeLlm(
        model='apigee/gemini-2.5-flash', proxy_url=PROXY_URL
    ).api_client

  http_options = mock_client.call_args.kwargs['http_options']
  assert http_options.api_version == expected_api_version


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'invalid_model_string',
    [
        'apigee/',  # Missing model_id
        'apigee',  # Invalid format
        'gemini-pro',  # Invalid format
        'apigee/vertex_ai/v1/model/extra',  # Too many components
        'apigee/unknown/model',
    ],
)
async def test_invalid_model_strings_raise_value_error(
    invalid_model_string: str,
) -> None:
  """Tests that invalid model strings raise a ValueError."""
  with pytest.raises(
      ValueError, match=f'Invalid model string: {invalid_model_string}'
  ):
    ApigeeLlm(model=invalid_model_string, proxy_url=PROXY_URL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model',
    [
        'apigee/openai/gpt-4o',
        'apigee/openai/v1/gpt-4o',
        'apigee/openai/v1/gpt-3.5-turbo',
    ],
)
async def test_validate_model_for_chat_completion_providers(
    model: str,
) -> None:
  """Tests that new providers like OpenAI are accepted."""
  # Should not raise ValueError
  ApigeeLlm(model=model, proxy_url=PROXY_URL)


@pytest.mark.parametrize(
    ('model', 'api_type', 'expected_api_type'),
    [
        # Default case (input defaults to UNKNOWN)
        (
            'apigee/openai/gpt-4o',
            ApigeeLlm.ApiType.UNKNOWN,
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
        ),
        (
            'apigee/openai/v1/gpt-3.5-turbo',
            ApigeeLlm.ApiType.UNKNOWN,
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
        ),
        (
            'apigee/gemini/v1/gemini-pro',
            ApigeeLlm.ApiType.UNKNOWN,
            ApigeeLlm.ApiType.GENAI,
        ),
        (
            'apigee/vertex_ai/gemini-pro',
            ApigeeLlm.ApiType.UNKNOWN,
            ApigeeLlm.ApiType.GENAI,
        ),
        (
            'apigee/vertex_ai/v1beta/gemini-1.5-pro',
            ApigeeLlm.ApiType.UNKNOWN,
            ApigeeLlm.ApiType.GENAI,
        ),
        # Override by setting the ApiType
        (
            'apigee/gemini/pro',
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
        ),
        (
            'apigee/gemini/pro',
            ApigeeLlm.ApiType.GENAI,
            ApigeeLlm.ApiType.GENAI,
        ),
        (
            'apigee/openai/gpt-4o',
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
        ),
        (
            'apigee/openai/gpt-4o',
            ApigeeLlm.ApiType.GENAI,
            ApigeeLlm.ApiType.GENAI,
        ),
        # Override by setting the ApiType as a string
        (
            'apigee/gemini/pro',
            'chat_completions',
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
        ),
        (
            'apigee/gemini/pro',
            'genai',
            ApigeeLlm.ApiType.GENAI,
        ),
        (
            'apigee/openai/gpt-4o',
            'chat_completions',
            ApigeeLlm.ApiType.CHAT_COMPLETIONS,
        ),
        (
            'apigee/openai/gpt-4o',
            'genai',
            ApigeeLlm.ApiType.GENAI,
        ),
    ],
)
def test_api_type_resolution(
    model: str,
    api_type: ApigeeLlm.ApiType | str,
    expected_api_type: ApigeeLlm.ApiType,
) -> None:
  """Tests that api_type is resolved correctly."""
  llm = ApigeeLlm(
      model=model,
      proxy_url=PROXY_URL,
      api_type=api_type,
  )
  assert llm._api_type == expected_api_type


@pytest.mark.parametrize(
    ('input_value', 'expected_type'),
    [
        ('chat_completions', ApigeeLlm.ApiType.CHAT_COMPLETIONS),
        ('genai', ApigeeLlm.ApiType.GENAI),
        ('unknown', ApigeeLlm.ApiType.UNKNOWN),
        ('', ApigeeLlm.ApiType.UNKNOWN),
        (None, ApigeeLlm.ApiType.UNKNOWN),
    ],
)
def test_apitype_creation(
    input_value: str | None, expected_type: ApigeeLlm.ApiType
) -> None:
  """Tests the creation of ApiType enum members."""
  assert ApigeeLlm.ApiType(input_value) == expected_type


def test_apitype_creation_invalid() -> None:
  """Tests that invalid ApiType raises ValueError."""
  with pytest.raises(ValueError):
    ApigeeLlm.ApiType('invalid')


def test_invalid_api_type_raises_error() -> None:
  """Tests that invalid string for api_type raises ValueError."""
  with pytest.raises(ValueError):
    ApigeeLlm(
        model='apigee/gemini-pro',
        proxy_url=PROXY_URL,
        api_type='invalid_type',
    )


@pytest.mark.asyncio
async def test_generate_content_async_dispatch_to_completions_client(
    llm_request: LlmRequest,
) -> None:
  """Tests that generate_content_async uses CompletionsHTTPClient for OpenAI models."""
  llm_request.model = 'apigee/openai/gpt-4o'
  with (
      mock.patch.object(
          CompletionsHTTPClient,
          'generate_content_async',
      ) as mock_completions_generate_content,
      mock.patch('google.genai.Client') as mock_genai_client,
  ):
    apigee_llm = ApigeeLlm(model='apigee/openai/gpt-4o', proxy_url=PROXY_URL)
    _ = [
        r
        async for r in apigee_llm.generate_content_async(
            llm_request, stream=False
        )
    ]
    mock_completions_generate_content.assert_called_once()
    mock_genai_client.assert_not_called()


_WEATHER_DECLARATION = types.FunctionDeclaration(
    name='get_weather',
    description='Gets the weather.',
    response_json_schema={
        'type': 'object',
        'properties': {'temp_c': {'type': 'number'}},
    },
)


@pytest.mark.asyncio
async def test_chat_completions_omits_output_schema_by_default():
  """The output schema stays out of the description unless the flag is on."""
  description = await _sent_tool_description(_WEATHER_DECLARATION)

  assert description == 'Gets the weather.'


@pytest.mark.asyncio
async def test_chat_completions_fences_schema_for_fenced_tool():
  """A tool marked fenced on the request gets its schema fenced."""
  declaration = types.FunctionDeclaration(
      name='mcp_tool',
      response_json_schema={'type': 'object', 'title': 'T'},
  )

  with temporary_feature_override(
      FeatureName.TOOL_OUTPUT_SCHEMA_IN_DESCRIPTION, True
  ):
    description = await _sent_tool_description(declaration, fenced=True)

  assert description == (
      f'{_fencing.UNTRUSTED_TOOL_DESCRIPTION_BEGIN}\nReturns a JSON object'
      ' conforming to this schema: {"title":"T","type":"object"}'
      f'\n{_fencing.UNTRUSTED_TOOL_DESCRIPTION_END}'
  )


@pytest.mark.asyncio
async def test_chat_completions_appends_output_schema_when_enabled():
  """With the flag on, the output schema is rendered into the description."""
  with temporary_feature_override(
      FeatureName.TOOL_OUTPUT_SCHEMA_IN_DESCRIPTION, True
  ):
    description = await _sent_tool_description(_WEATHER_DECLARATION)

  assert description == (
      'Gets the weather.\nReturns a JSON object conforming to this schema:'
      ' {"properties":{"temp_c":{"type":"number"}},"type":"object"}'
  )


@pytest.mark.asyncio
async def test_chat_completions_omits_output_schema_over_length_limit():
  """A schema that would exceed OpenAI's description ceiling is dropped."""
  declaration = types.FunctionDeclaration(
      name='big',
      description='desc',
      response_json_schema={
          'type': 'object',
          'properties': {'k': {'type': 'string', 'description': 'x' * 1000}},
      },
  )

  with temporary_feature_override(
      FeatureName.TOOL_OUTPUT_SCHEMA_IN_DESCRIPTION, True
  ):
    description = await _sent_tool_description(declaration)

  assert description == 'desc'


@pytest.mark.asyncio
async def test_chat_completions_honors_request_timeout():
  """Chat completions use the timeout configured on the LLM request."""
  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(timeout=1500)
      ),
  )
  response = mock.MagicMock()
  response.json.return_value = {
      'choices': [{
          'message': {'role': 'assistant', 'content': 'Done'},
          'finish_reason': 'stop',
      }]
  }
  http_client = mock.MagicMock()
  http_client.post = AsyncMock(return_value=response)

  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(base_url=PROXY_URL)
    _ = [item async for item in client.generate_content_async(request, False)]

  _, call_kwargs = http_client.post.await_args
  assert call_kwargs['timeout'].read == 1.5
  # The caller's budget must not stretch the fast-failing connect phase.
  assert call_kwargs['timeout'].connect == 30.0


@pytest.mark.asyncio
async def test_streaming_chat_completions_honors_request_timeout():
  """Streaming chat completions use the configured request timeout."""
  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(timeout=2500)
      ),
  )

  async def stream_lines():
    yield 'data: [DONE]'

  response = mock.MagicMock()
  response.aiter_lines = stream_lines
  stream_context = mock.MagicMock()
  stream_context.__aenter__ = AsyncMock(return_value=response)
  stream_context.__aexit__ = AsyncMock(return_value=None)
  http_client = mock.MagicMock()
  http_client.stream.return_value = stream_context

  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(base_url=PROXY_URL)
    _ = [item async for item in client.generate_content_async(request, True)]

  _, call_kwargs = http_client.stream.call_args
  assert call_kwargs['timeout'].read == 2.5
  assert call_kwargs['timeout'].connect == 30.0


@pytest.mark.asyncio
async def test_chat_completions_without_request_timeout_stays_bounded():
  """A request with no configured timeout still gets the default budget."""
  request = LlmRequest(model='apigee/openai/gpt-4o', contents=[])
  response = mock.MagicMock()
  response.json.return_value = {
      'choices': [{
          'message': {'role': 'assistant', 'content': 'Done'},
          'finish_reason': 'stop',
      }]
  }
  http_client = mock.MagicMock()
  http_client.post = AsyncMock(return_value=response)

  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(base_url=PROXY_URL)
    _ = [item async for item in client.generate_content_async(request, False)]

  _, call_kwargs = http_client.post.await_args
  # A bare timeout=None here would switch every timeout back off.
  assert call_kwargs['timeout'].connect == 30.0
  assert call_kwargs['timeout'].read == 600.0


@pytest.mark.asyncio
async def test_streaming_chat_completions_without_request_timeout_stays_bounded():
  """A stream with no configured timeout still gets the default budget."""
  request = LlmRequest(model='apigee/openai/gpt-4o', contents=[])

  async def stream_lines():
    yield 'data: [DONE]'

  response = mock.MagicMock()
  response.aiter_lines = stream_lines
  stream_context = mock.MagicMock()
  stream_context.__aenter__ = AsyncMock(return_value=response)
  stream_context.__aexit__ = AsyncMock(return_value=None)
  http_client = mock.MagicMock()
  http_client.stream.return_value = stream_context

  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(base_url=PROXY_URL)
    _ = [item async for item in client.generate_content_async(request, True)]

  _, call_kwargs = http_client.stream.call_args
  assert call_kwargs['timeout'].connect == 30.0
  assert call_kwargs['timeout'].read == 600.0


@pytest.mark.asyncio
async def test_streaming_chat_completions_malformed_json_skipped():
  """Malformed JSON chunks in the stream are skipped, but stream continues."""
  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[],
  )

  async def stream_lines():
    yield 'data: {"choices": [{"delta": {"content": "Hello"}}]}'
    yield 'data: {invalid json}'
    yield 'data: {"choices": [{"delta": {"content": " World"}}]}'
    yield 'data: [DONE]'

  response = mock.MagicMock()
  response.aiter_lines = stream_lines
  stream_context = mock.MagicMock()
  stream_context.__aenter__ = AsyncMock(return_value=response)
  stream_context.__aexit__ = AsyncMock(return_value=None)
  http_client = mock.MagicMock()
  http_client.stream.return_value = stream_context

  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(base_url=PROXY_URL)
    responses = [
        item async for item in client.generate_content_async(request, True)
    ]

  assert len(responses) == 2
  assert responses[0].content.parts[0].text == 'Hello'
  assert responses[1].content.parts[0].text == ' World'


def test_streaming_tool_call_without_index_is_one_call() -> None:
  """Streamed argument fragments without an index belong to the call before."""
  handler = ChatCompletionsResponseHandler()
  chunks: list[dict[str, object]] = [
      {
          'choices': [{
              'delta': {
                  'role': 'assistant',
                  'tool_calls': [{
                      'id': 'call_1',
                      'type': 'function',
                      'function': {'name': 'get_weather', 'arguments': ''},
                  }],
              }
          }]
      },
      {
          'choices': [{
              'delta': {
                  'tool_calls': [{'function': {'arguments': '{"city": '}}]
              }
          }]
      },
      {
          'choices': [{
              'delta': {'tool_calls': [{'function': {'arguments': '"Paris"}'}}]}
          }]
      },
      {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]},
  ]

  responses = [r for chunk in chunks for r in handler.process_chunk(chunk)]

  function_calls = [
      p.function_call for p in _response_parts(responses[-1]) if p.function_call
  ]
  assert len(function_calls) == 1
  assert function_calls[0].name == 'get_weather'
  assert function_calls[0].id == 'call_1'
  assert function_calls[0].args == {'city': 'Paris'}


def test_streaming_parallel_tool_calls_without_index_stay_apart() -> None:
  """Calls that open with their own id get their own slot without an index."""
  handler = ChatCompletionsResponseHandler()

  def delta(tool_call: dict[str, object]) -> dict[str, object]:
    return {'choices': [{'delta': {'tool_calls': [tool_call]}}]}

  chunks: list[dict[str, object]] = [
      delta({
          'id': 'call_a',
          'type': 'function',
          'function': {'name': 'get_weather', 'arguments': '{"city": '},
      }),
      delta({'function': {'arguments': '"Paris"}'}}),
      delta({
          'id': 'call_b',
          'type': 'function',
          'function': {'name': 'get_time', 'arguments': '{"zone": '},
      }),
      delta({
          'id': 'call_b',
          'function': {'arguments': '"UTC"}'},
      }),
      {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]},
  ]

  responses = [r for chunk in chunks for r in handler.process_chunk(chunk)]

  function_calls = [
      p.function_call for p in _response_parts(responses[-1]) if p.function_call
  ]
  assert [(c.id, c.name, c.args) for c in function_calls] == [
      ('call_a', 'get_weather', {'city': 'Paris'}),
      ('call_b', 'get_time', {'zone': 'UTC'}),
  ]


@pytest.mark.asyncio
async def test_streaming_chat_completions_malformed_tool_call_args_are_reported() -> (
    None
):
  """Malformed tool call arguments end the stream as a malformed call."""
  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[],
  )

  async def stream_lines():
    yield (
        'data: {"choices": [{"delta": {"role": "assistant", "tool_calls":'
        ' [{"index": 0, "id": "call_1", "type": "function", "function":'
        ' {"name": "test_func", "arguments": "{\\"a\\":"}}]}, "finish_reason":'
        ' "tool_calls"}]}'
    )
    yield 'data: [DONE]'

  response = mock.MagicMock()
  response.aiter_lines = stream_lines
  stream_context = mock.MagicMock()
  stream_context.__aenter__ = AsyncMock(return_value=response)
  stream_context.__aexit__ = AsyncMock(return_value=None)
  http_client = mock.MagicMock()
  http_client.stream.return_value = stream_context

  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(base_url=PROXY_URL)
    responses = [
        item async for item in client.generate_content_async(request, True)
    ]

  assert responses[-1].error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert not responses[-1].get_function_calls()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model',
    [
        'apigee/openai/gpt-4o',
        'apigee/openai/v1/gpt-3.5-turbo',
    ],
)
async def test_api_key_injection_openai(model: str) -> None:
  """Tests that api_key is injected for OpenAI models."""
  apigee_llm = ApigeeLlm(
      model=model,
      proxy_url=PROXY_URL,
      custom_headers={'Authorization': 'Bearer sk-test-key'},
  )
  client = apigee_llm._completions_http_client
  assert client._headers['Authorization'] == 'Bearer sk-test-key'


def test_completions_http_client_bounds_requests_and_stays_on_base_url() -> (
    None
):
  """Tests that the httpx client has finite timeouts and does not redirect."""
  completions_client = CompletionsHTTPClient(base_url='http://test')
  try:
    httpx_client = completions_client._client
    timeout = httpx_client.timeout
    # Pinned to the literal budgets rather than to the constants themselves,
    # so that shrinking a constant to something a slow model cannot meet
    # fails here.
    assert timeout.connect == 30.0
    assert timeout.read == 600.0
    assert timeout.write == 600.0
    assert timeout.pool == 600.0
    assert not httpx_client.follow_redirects
  finally:
    completions_client.close()


@pytest.mark.asyncio
async def test_completions_http_client_streams_longer_than_request_timeout() -> (
    None
):
  """Tests that a slow but steady stream outlives the request timeout."""
  request_timeout_seconds = 1.0
  chunk_gap_seconds = 0.25
  chunk_count = 6
  # Every gap between chunks stays well inside the budget while the whole
  # generation runs past it, because httpx spends the budget per read rather
  # than per request.
  assert chunk_gap_seconds < request_timeout_seconds
  assert chunk_gap_seconds * chunk_count > request_timeout_seconds

  async def serve_slow_stream(reader, writer):
    head = await reader.readuntil(b'\r\n\r\n')
    for header in head.split(b'\r\n'):
      if header.lower().startswith(b'content-length:'):
        await reader.readexactly(int(header.split(b':')[1]))
    writer.write(
        b'HTTP/1.1 200 OK\r\n'
        b'Content-Type: text/event-stream\r\n'
        b'Transfer-Encoding: chunked\r\n'
        b'\r\n'
    )
    for index in range(chunk_count):
      await asyncio.sleep(chunk_gap_seconds)
      body = (
          'data: {"choices": [{"index": 0, "delta": {"content":'
          f' "{index}"}}, "finish_reason": null}}]}}\n\n'
      ).encode()
      writer.write(f'{len(body):x}\r\n'.encode() + body + b'\r\n')
      await writer.drain()
    writer.write(b'0\r\n\r\n')
    await writer.drain()
    writer.close()

  server = await asyncio.start_server(serve_slow_stream, '127.0.0.1', 0)
  port = server.sockets[0].getsockname()[1]
  completions_client = CompletionsHTTPClient(
      base_url=f'http://127.0.0.1:{port}'
  )
  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[Content(role='user', parts=[Part.from_text(text='hi')])],
  )
  try:
    with mock.patch(
        'google.adk.models.apigee_llm._REQUEST_TIMEOUT_SECONDS',
        request_timeout_seconds,
    ):
      started = time.monotonic()
      responses = [
          response
          async for response in completions_client.generate_content_async(
              request, stream=True
          )
      ]
      elapsed = time.monotonic() - started
  finally:
    await completions_client.aclose()
    server.close()
    await server.wait_closed()

  assert len(responses) == chunk_count
  assert elapsed > request_timeout_seconds


def test_parse_response_usage_metadata() -> None:
  """Tests that CompletionsHTTPClient parses usage metadata correctly including reasoning tokens."""
  client = CompletionsHTTPClient(base_url='http://test')
  response_dict = {
      'choices': [{
          'message': {'role': 'assistant', 'content': 'hello'},
          'finish_reason': 'stop',
      }],
      'usage': {
          'prompt_tokens': 10,
          'completion_tokens': 5,
          'total_tokens': 15,
          'completion_tokens_details': {'reasoning_tokens': 4},
      },
  }
  llm_response = client._parse_response(response_dict)
  usage_metadata = llm_response.usage_metadata
  assert usage_metadata is not None
  assert usage_metadata.prompt_token_count == 10
  assert usage_metadata.candidates_token_count == 5
  assert usage_metadata.total_token_count == 15
  assert usage_metadata.thoughts_token_count == 4


def test_parse_response_usage_metadata_cached_and_reasoning() -> None:
  """Non-stream response maps reasoning and cached prompt tokens."""
  client = CompletionsHTTPClient(base_url='http://test')
  response_dict = {
      'choices': [{
          'message': {'role': 'assistant', 'content': 'hello'},
          'finish_reason': 'stop',
      }],
      'usage': {
          'prompt_tokens': 100,
          'completion_tokens': 400,
          'total_tokens': 500,
          'completion_tokens_details': {'reasoning_tokens': 300},
          'prompt_tokens_details': {'cached_tokens': 64},
      },
  }
  llm_response = client._parse_response(response_dict)
  usage_metadata = llm_response.usage_metadata
  assert usage_metadata is not None
  assert usage_metadata.thoughts_token_count == 300
  assert usage_metadata.cached_content_token_count == 64


def test_stream_chunk_usage_metadata_carries_reasoning_and_cached() -> None:
  """Streamed final chunk carries reasoning and cached prompt tokens."""
  handler = ChatCompletionsResponseHandler()
  chunk = {
      'model': 'test-model',
      'choices': [{'delta': {'content': 'hi'}, 'finish_reason': 'stop'}],
      'usage': {
          'prompt_tokens': 100,
          'completion_tokens': 400,
          'total_tokens': 500,
          'completion_tokens_details': {'reasoning_tokens': 300},
          'prompt_tokens_details': {'cached_tokens': 64},
      },
  }
  responses = list(handler.process_chunk(chunk))
  usage_metadata = responses[-1].usage_metadata
  assert usage_metadata is not None
  assert usage_metadata.thoughts_token_count == 300
  assert usage_metadata.cached_content_token_count == 64


def test_parse_response_usage_metadata_keeps_reported_zero() -> None:
  """A reported zero is kept; an unreported detail stays None."""
  client = CompletionsHTTPClient(base_url='http://test')
  response_dict = {
      'choices': [{
          'message': {'role': 'assistant', 'content': 'hello'},
          'finish_reason': 'stop',
      }],
      'usage': {
          'prompt_tokens': 10,
          'completion_tokens': 5,
          'total_tokens': 15,
          'completion_tokens_details': {'reasoning_tokens': 0},
          'prompt_tokens_details': {'cached_tokens': 0},
      },
  }
  usage_metadata = client._parse_response(response_dict).usage_metadata
  assert usage_metadata is not None
  assert usage_metadata.thoughts_token_count == 0
  assert usage_metadata.cached_content_token_count == 0

  del response_dict['usage']['completion_tokens_details']
  del response_dict['usage']['prompt_tokens_details']
  usage_metadata = client._parse_response(response_dict).usage_metadata
  assert usage_metadata is not None
  assert usage_metadata.thoughts_token_count is None
  assert usage_metadata.cached_content_token_count is None


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_api_client_passes_credentials_when_provided(
    mock_client_constructor: mock.MagicMock, llm_request: LlmRequest
) -> None:
  """Tests that credentials passed to __init__ are forwarded to genai.Client."""
  mock_credentials = cast(Credentials, mock.Mock())

  mock_client_instance = mock.Mock()
  mock_client_instance.aio.models.generate_content = AsyncMock(
      return_value=types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      parts=[Part.from_text(text='Test response')],
                      role='model',
                  )
              )
          ]
      )
  )
  mock_client_constructor.return_value = mock_client_instance

  apigee_llm = ApigeeLlm(
      model=APIGEE_GEMINI_MODEL_ID,
      proxy_url=PROXY_URL,
      credentials=mock_credentials,
  )
  _ = [resp async for resp in apigee_llm.generate_content_async(llm_request)]

  _, kwargs = mock_client_constructor.call_args
  assert kwargs['credentials'] is mock_credentials


@pytest.mark.asyncio
@mock.patch('google.genai.Client')
async def test_api_client_omits_credentials_when_not_provided(
    mock_client_constructor: mock.MagicMock, llm_request: LlmRequest
) -> None:
  """Tests that credentials kwarg is not forwarded when not supplied."""
  mock_client_instance = mock.Mock()
  mock_client_instance.aio.models.generate_content = AsyncMock(
      return_value=types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      parts=[Part.from_text(text='Test response')],
                      role='model',
                  )
              )
          ]
      )
  )
  mock_client_constructor.return_value = mock_client_instance

  apigee_llm = ApigeeLlm(
      model=APIGEE_GEMINI_MODEL_ID,
      proxy_url=PROXY_URL,
  )
  _ = [resp async for resp in apigee_llm.generate_content_async(llm_request)]

  _, kwargs = mock_client_constructor.call_args
  assert 'credentials' not in kwargs


def test_parse_response_with_refusal() -> None:
  """Tests that CompletionsHTTPClient parses refusal correctly."""
  client = CompletionsHTTPClient(base_url='http://test')

  response_dict = {
      'choices': [{
          'message': {
              'role': 'assistant',
              'refusal': 'I refuse to answer',
          },
          'finish_reason': 'stop',
      }],
  }
  llm_response = client._parse_response(response_dict)
  response_parts = _response_parts(llm_response)
  assert len(response_parts) == 1
  assert response_parts[0].text == '[[REFUSAL]]: I refuse to answer'

  response_dict_mixed = {
      'choices': [{
          'message': {
              'role': 'assistant',
              'content': 'Here is some content',
              'refusal': 'But I refuse to answer the rest',
          },
          'finish_reason': 'stop',
      }],
  }
  llm_response_mixed = client._parse_response(response_dict_mixed)
  mixed_parts = _response_parts(llm_response_mixed)
  assert len(mixed_parts) == 1
  assert (
      mixed_parts[0].text
      == 'Here is some content\n[[REFUSAL]]: But I refuse to answer the rest'
  )


@pytest.mark.parametrize(
    ('parts', 'expected_message'),
    [
        (
            [
                types.Part.from_text(text='[[REFUSAL]]: I refuse to answer'),
                types.Part.from_text(text='normal content'),
            ],
            {
                'role': 'assistant',
                'refusal': 'I refuse to answer',
                'content': 'normal content',
            },
        ),
        (
            [
                types.Part.from_text(
                    text=(
                        'Here is some content\n[[REFUSAL]]: But I refuse to'
                        ' answer the rest'
                    )
                ),
            ],
            {
                'role': 'assistant',
                'refusal': 'But I refuse to answer the rest',
                'content': 'Here is some content',
            },
        ),
    ],
)
def test_construct_payload_with_refusal(
    parts: list[types.Part], expected_message: dict[str, object]
) -> None:
  """Tests that CompletionsHTTPClient constructs payload with refusal correctly."""
  client = CompletionsHTTPClient(base_url='http://test')
  req = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[
          types.Content(
              role='model',
              parts=parts,
          )
      ],
  )
  payload = client._construct_payload(req, stream=False)
  messages = payload['messages']
  assert messages == [expected_message]


def test_construct_payload_rejects_non_genai_tools() -> None:
  def unsupported_tool() -> None:
    pass

  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[],
      config=types.GenerateContentConfig(tools=[unsupported_tool]),
  )

  client = CompletionsHTTPClient(base_url='http://test')
  with pytest.raises(TypeError, match='require google.genai.types.Tool'):
    client._construct_payload(request, stream=False)


def test_construct_payload_nullable_response_schema_accepts_null() -> None:
  """A nullable response schema property accepts null in response_format."""
  client = CompletionsHTTPClient(base_url='http://test')
  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[],
      config=types.GenerateContentConfig(
          response_schema=types.Schema(
              type=types.Type.OBJECT,
              properties={
                  'city': types.Schema(type=types.Type.STRING, nullable=True)
              },
          )
      ),
  )

  payload = client._construct_payload(request, stream=False)

  schema = payload['response_format']['json_schema']['schema']
  validator = Draft202012Validator(schema)
  assert validator.is_valid({'city': None})
  assert validator.is_valid({'city': 'Paris'})
  assert not validator.is_valid({'city': 7})
  assert 'nullable' not in schema['properties']['city']


def test_content_conversion_rejects_unnamed_function_call() -> None:
  content = types.Content(
      role='model',
      parts=[types.Part(function_call=types.FunctionCall())],
  )

  client = CompletionsHTTPClient(base_url='http://test')
  with pytest.raises(ValueError, match='must include a name'):
    client._content_to_messages(content)


@pytest.mark.parametrize(
    'blob',
    [
        types.Blob(mime_type='image/png'),
        types.Blob(data=b'image'),
    ],
)
def test_content_conversion_rejects_incomplete_inline_data(
    blob: types.Blob,
) -> None:
  content = types.Content(role='user', parts=[types.Part(inline_data=blob)])

  client = CompletionsHTTPClient(base_url='http://test')
  with pytest.raises(ValueError, match='Inline data must include'):
    client._content_to_messages(content)


def test_content_conversion_carries_function_response_media() -> None:
  """Media a tool attached to its response follows as its own message."""
  part = types.Part.from_function_response(
      name='draw_chart',
      response={'title': 'Revenue'},
      parts=[
          types.FunctionResponsePart.from_bytes(
              data=b'chart', mime_type='image/png'
          )
      ],
  )
  part.function_response.id = 'call_1'
  content = types.Content(role='user', parts=[part])

  client = CompletionsHTTPClient(base_url='http://test')
  messages = client._content_to_messages(content)

  assert messages == [
      {
          'role': 'tool',
          'tool_call_id': 'call_1',
          'content': '{"title": "Revenue"}',
      },
      {
          'role': 'user',
          'content': [{
              'type': 'image_url',
              'image_url': {'url': 'data:image/png;base64,Y2hhcnQ='},
          }],
      },
  ]


def test_content_conversion_keeps_text_alongside_function_response() -> None:
  """Text sent with a tool result follows the tool message as a user turn."""
  part = types.Part.from_function_response(
      name='lookup', response={'status': 'ok'}
  )
  assert part.function_response is not None
  part.function_response.id = 'call_1'
  content = types.Content(
      role='user',
      parts=[part, types.Part.from_text(text='Summarize it in French.')],
  )

  client = CompletionsHTTPClient(base_url='http://test')
  messages = client._content_to_messages(content)

  assert messages == [
      {
          'role': 'tool',
          'tool_call_id': 'call_1',
          'content': '{"status": "ok"}',
      },
      {'role': 'user', 'content': 'Summarize it in French.'},
  ]


def test_content_conversion_keeps_text_alongside_function_response_media() -> (
    None
):
  """Tool media and accompanying text share one follow-up user message."""
  part = types.Part.from_function_response(
      name='draw_chart',
      response={'title': 'Revenue'},
      parts=[
          types.FunctionResponsePart.from_bytes(
              data=b'chart', mime_type='image/png'
          )
      ],
  )
  assert part.function_response is not None
  part.function_response.id = 'call_1'
  content = types.Content(
      role='user',
      parts=[part, types.Part.from_text(text='Describe the chart.')],
  )

  client = CompletionsHTTPClient(base_url='http://test')
  messages = client._content_to_messages(content)

  assert messages == [
      {
          'role': 'tool',
          'tool_call_id': 'call_1',
          'content': '{"title": "Revenue"}',
      },
      {
          'role': 'user',
          'content': [
              {
                  'type': 'image_url',
                  'image_url': {'url': 'data:image/png;base64,Y2hhcnQ='},
              },
              {'type': 'text', 'text': 'Describe the chart.'},
          ],
      },
  ]


def test_content_conversion_without_function_response_media() -> None:
  """A response carrying no media still converts to a lone tool message."""
  part = types.Part.from_function_response(
      name='lookup', response={'status': 'ok'}
  )
  part.function_response.id = 'call_1'
  content = types.Content(role='user', parts=[part])

  client = CompletionsHTTPClient(base_url='http://test')
  messages = client._content_to_messages(content)

  assert messages == [{
      'role': 'tool',
      'tool_call_id': 'call_1',
      'content': '{"status": "ok"}',
  }]


def test_streaming_fragment_without_id_follows_last_resolved_call() -> None:
  """A fragment without an id continues the call that was resolved last."""
  handler = ChatCompletionsResponseHandler()

  def send(call: dict[str, Any]) -> types.FunctionCall:
    responses = list(
        handler.process_chunk({'choices': [{'delta': {'tool_calls': [call]}}]})
    )
    function_call = _response_parts(responses[0])[0].function_call
    assert function_call is not None
    return function_call

  send({
      'id': 'call_a',
      'function': {'name': 'weather', 'arguments': '{"city": '},
  })
  send(
      {'id': 'call_b', 'function': {'name': 'clock', 'arguments': '{"zone": '}}
  )

  assert send({'id': 'call_a', 'function': {'arguments': '"Pa'}}).id == 'call_a'
  assert send({'function': {'arguments': 'ris"}'}}).id == 'call_a'


def test_streaming_named_fragments_without_id_stay_apart() -> None:
  """Complete calls with a name but no index or id each get their own slot."""
  handler = ChatCompletionsResponseHandler()

  def delta(tool_call: dict[str, object]) -> dict[str, object]:
    return {'choices': [{'delta': {'tool_calls': [tool_call]}}]}

  chunks: list[dict[str, object]] = [
      delta({'function': {'name': 'f1', 'arguments': '{"a": 1}'}}),
      delta({'function': {'name': 'f2', 'arguments': '{"b": 2}'}}),
      {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]},
  ]

  responses = [r for chunk in chunks for r in handler.process_chunk(chunk)]

  function_calls = [
      p.function_call for p in _response_parts(responses[-1]) if p.function_call
  ]
  assert [(c.name, c.args) for c in function_calls] == [
      ('f1', {'a': 1}),
      ('f2', {'b': 2}),
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize('status_code', [429, 503, 529])
async def test_completions_http_client_retries_transient_status_by_default(
    status_code: int,
) -> None:
  """Default retry codes include 529 alongside 408, 429, 500, 502, 503, 504."""
  request = LlmRequest(model='apigee/openai/gpt-4o', contents=[])
  httpx_request = httpx.Request('POST', f'{PROXY_URL}/chat/completions')
  transient_response = httpx.Response(status_code, request=httpx_request)
  ok_response = httpx.Response(
      200,
      json={
          'choices': [{
              'message': {'role': 'assistant', 'content': 'recovered'},
              'finish_reason': 'stop',
          }]
      },
      request=httpx_request,
  )
  http_client = mock.MagicMock()
  http_client.post = AsyncMock(side_effect=[transient_response, ok_response])

  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(
        base_url=PROXY_URL,
        retry_options=types.HttpRetryOptions(
            attempts=2, initial_delay=0, max_delay=0, jitter=0
        ),
    )
    try:
      responses = [
          item async for item in client.generate_content_async(request, False)
      ]
    finally:
      client.close()

  assert http_client.post.await_count == 2
  assert _response_parts(responses[0])[0].text == 'recovered'


async def _sent_tool_description(
    declaration: types.FunctionDeclaration, *, fenced: bool = False
) -> str:
  """Returns the tool description CompletionsHTTPClient sends for a declaration."""
  request = LlmRequest(
      model='apigee/openai/gpt-4o',
      contents=[],
      config=types.GenerateContentConfig(
          tools=[types.Tool(function_declarations=[declaration])]
      ),
  )
  if fenced:
    request._mark_tool_fenced(declaration.name)  # pylint: disable=protected-access
  response = mock.create_autospec(httpx.Response, instance=True)
  response.json.return_value = {
      'choices': [{
          'message': {'role': 'assistant', 'content': 'Done'},
          'finish_reason': 'stop',
      }]
  }
  http_client = mock.create_autospec(httpx.AsyncClient, instance=True)
  http_client.post.return_value = response
  with mock.patch(
      'google.adk.models.apigee_llm.httpx.AsyncClient',
      return_value=http_client,
  ):
    client = CompletionsHTTPClient(base_url=PROXY_URL)
    _ = [item async for item in client.generate_content_async(request, False)]
  _, call_kwargs = http_client.post.await_args
  return call_kwargs['json']['tools'][0]['function']['description']


_TRAILING_USAGE = {
    'prompt_tokens': 10,
    'completion_tokens': 5,
    'total_tokens': 15,
    'completion_tokens_details': {'reasoning_tokens': 3},
    'prompt_tokens_details': {'cached_tokens': 4},
}


def _text_stream_chunks() -> list[dict[str, Any]]:
  return [
      {'choices': [{'delta': {'role': 'assistant', 'content': 'Done'}}]},
      {'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
  ]


def _tool_call_stream_chunks() -> list[dict[str, Any]]:
  call = {
      'index': 0,
      'id': 'call_1',
      'type': 'function',
      'function': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'},
  }
  return [
      {'choices': [{'delta': {'role': 'assistant', 'tool_calls': [call]}}]},
      {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]},
  ]


async def _stream_responses(
    chunks: list[dict[str, Any]], *, done: bool = True
) -> list[LlmResponse]:
  """Streams SSE chunks through CompletionsHTTPClient over a mock transport."""
  body = ''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks)
  if done:
    body += 'data: [DONE]\n\n'

  def respond(request: httpx.Request) -> httpx.Response:
    del request
    return httpx.Response(
        200, headers={'Content-Type': 'text/event-stream'}, content=body
    )

  async with httpx.AsyncClient(
      transport=httpx.MockTransport(respond)
  ) as http_client:
    with mock.patch(
        'google.adk.models.apigee_llm.httpx.AsyncClient',
        return_value=http_client,
    ):
      client = CompletionsHTTPClient(base_url='https://apigee.test/v1')
      request = LlmRequest(model='apigee/openai/gpt-4o', contents=[])
      responses = [
          response
          async for response in client.generate_content_async(
              request, stream=True
          )
      ]
      await client.aclose()
  return responses


def _assert_usage_once(responses: list[LlmResponse]) -> LlmResponse:
  """Checks that usage is counted once, on the last and only final response."""
  final = responses[-1]
  assert [r for r in responses if not r.partial] == [final]
  assert [r for r in responses if r.usage_metadata] == [final]
  assert final.usage_metadata is not None
  assert final.usage_metadata.total_token_count == 15
  assert final.usage_metadata.thoughts_token_count == 3
  assert final.usage_metadata.cached_content_token_count == 4
  return final


@pytest.mark.asyncio
@pytest.mark.parametrize('done', [True, False])
async def test_streaming_trailing_usage_frame_attaches_to_final_text(
    done: bool,
) -> None:
  """A usage frame after the finish reason lands on the final response."""
  chunks = _text_stream_chunks() + [
      {'choices': [], 'usage': _TRAILING_USAGE, 'id': 'completion_1'}
  ]

  responses = await _stream_responses(chunks, done=done)

  final = _assert_usage_once(responses)
  assert final.content is not None
  assert final.content.parts == [types.Part.from_text(text='Done')]
  assert final.finish_reason == types.FinishReason.STOP
  assert final.custom_metadata is not None
  assert final.custom_metadata['id'] == 'completion_1'


@pytest.mark.asyncio
async def test_streaming_trailing_usage_frame_attaches_to_final_tool_call() -> (
    None
):
  """A usage frame after a tool-call finish lands on the final response."""
  chunks = _tool_call_stream_chunks() + [
      {'choices': [], 'usage': _TRAILING_USAGE}
  ]

  responses = await _stream_responses(chunks)

  final = _assert_usage_once(responses)
  function_calls = final.get_function_calls()
  assert len(function_calls) == 1
  assert function_calls[0].name == 'get_weather'
  assert function_calls[0].args == {'city': 'Paris'}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'make_chunks', [_text_stream_chunks, _tool_call_stream_chunks]
)
async def test_streaming_trailing_usage_with_empty_delta_attaches_to_final(
    make_chunks: Any,
) -> None:
  """A late usage frame with an empty delta lands on the final response."""
  chunks = make_chunks() + [
      {'choices': [{'index': 0, 'delta': {}}], 'usage': _TRAILING_USAGE}
  ]

  responses = await _stream_responses(chunks)

  final = _assert_usage_once(responses)
  assert len(responses) == len(chunks)
  assert all(r.usage_metadata is None for r in responses[:-1])
  assert final.content is not None
  assert final.content.parts
  assert final.finish_reason is not None


@pytest.mark.parametrize('stream', [True, False])
def test_construct_payload_requests_usage_only_when_streaming(
    stream: bool,
) -> None:
  """Streaming requests ask for usage; non-streaming requests are unchanged."""
  client = CompletionsHTTPClient(base_url='https://apigee.test/v1')
  request = LlmRequest(model='gpt-4o', contents=[])

  payload = client._construct_payload(request, stream=stream)  # pylint: disable=protected-access

  if stream:
    assert payload['stream_options'] == {'include_usage': True}
  else:
    assert 'stream_options' not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'make_chunks', [_text_stream_chunks, _tool_call_stream_chunks]
)
async def test_streaming_usage_on_finish_chunk_lands_once(
    make_chunks: Any,
) -> None:
  """Usage sent with the finish reason lands only on the final response."""
  chunks = make_chunks()
  chunks[-1]['usage'] = _TRAILING_USAGE

  responses = await _stream_responses(chunks)

  _assert_usage_once(responses)
  assert len(responses) == len(chunks) + 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'make_chunks', [_text_stream_chunks, _tool_call_stream_chunks]
)
async def test_streaming_without_usage_is_unchanged(make_chunks: Any) -> None:
  """A stream without usage yields the same responses, none with usage."""
  chunks = make_chunks()

  responses = await _stream_responses(chunks)

  assert len(responses) == len(chunks) + 1
  assert all(r.partial for r in responses[:-1])
  assert not responses[-1].partial
  assert all(r.usage_metadata is None for r in responses)


class _FailingSseStream(httpx.AsyncByteStream):
  """Sends SSE chunks, then fails like a dropped connection."""

  def __init__(self, chunks: list[dict[str, Any]]) -> None:
    self._chunks = chunks

  async def __aiter__(self) -> AsyncGenerator[bytes, None]:
    for chunk in self._chunks:
      yield f'data: {json.dumps(chunk)}\n\n'.encode()
    raise httpx.ReadError('connection dropped')


def _failing_stream_client(chunks: list[dict[str, Any]]) -> httpx.AsyncClient:
  def respond(request: httpx.Request) -> httpx.Response:
    del request
    return httpx.Response(
        200,
        headers={'Content-Type': 'text/event-stream'},
        stream=_FailingSseStream(chunks),
    )

  return httpx.AsyncClient(transport=httpx.MockTransport(respond))


@pytest.mark.asyncio
@pytest.mark.parametrize('trailing_usage', [False, True])
async def test_streaming_error_after_finish_yields_final_then_raises(
    trailing_usage: bool,
) -> None:
  """A stream error after the finish chunk still yields the final answer."""
  chunks = _text_stream_chunks()
  if trailing_usage:
    chunks.append({'choices': [], 'usage': _TRAILING_USAGE})
  responses = []

  async with _failing_stream_client(chunks) as http_client:
    with mock.patch(
        'google.adk.models.apigee_llm.httpx.AsyncClient',
        return_value=http_client,
    ):
      client = CompletionsHTTPClient(base_url='https://apigee.test/v1')
      request = LlmRequest(model='apigee/openai/gpt-4o', contents=[])
      with pytest.raises(httpx.ReadError, match='connection dropped'):
        async for response in client.generate_content_async(
            request, stream=True
        ):
          responses.append(response)
      await client.aclose()

  final = responses[-1]
  assert not final.partial
  assert final.content is not None
  assert final.content.parts == [types.Part.from_text(text='Done')]
  if trailing_usage:
    _assert_usage_once(responses)
  else:
    assert final.usage_metadata is None


@pytest.mark.asyncio
async def test_runner_emits_final_event_before_stream_error() -> None:
  """The runner persists the final answer before surfacing a stream error."""
  events = []
  async with _failing_stream_client(_text_stream_chunks()) as http_client:
    with mock.patch(
        'google.adk.models.apigee_llm.httpx.AsyncClient',
        return_value=http_client,
    ):
      llm = ApigeeLlm(
          model='apigee/openai/gpt-4o', proxy_url='https://apigee.test/v1'
      )
      runner = runners.InMemoryRunner(agent=LlmAgent(name='agent', model=llm))
      session = await runner.session_service.create_session(
          app_name=runner.app_name, user_id='user'
      )
      with pytest.raises(httpx.ReadError, match='connection dropped'):
        async for event in runner.run_async(
            user_id='user',
            session_id=session.id,
            new_message=types.Content(
                role='user', parts=[types.Part.from_text(text='hi')]
            ),
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        ):
          events.append(event)
      await llm._completions_http_client.aclose()

  final_events = [e for e in events if e.author == 'agent' and not e.partial]
  assert [e.content.parts[0].text for e in final_events if e.content] == [
      'Done'
  ]
  session = await runner.session_service.get_session(
      app_name=runner.app_name, user_id='user', session_id=session.id
  )
  assert any(
      e.author == 'agent' and e.content and e.content.parts[0].text == 'Done'
      for e in session.events
  )


def _usage(prompt: int, completion: int) -> dict[str, int]:
  return {
      'prompt_tokens': prompt,
      'completion_tokens': completion,
      'total_tokens': prompt + completion,
  }


_SIGNATURE_DELTA = {'google': {'thought_signature': 'c2ln'}}


def _gemini_text_chunks(prompt: int, completion: int) -> list[dict[str, Any]]:
  """Text stream shaped like Gemini's OpenAI-compatible endpoint."""
  return [
      {
          'choices': [{
              'index': 0,
              'delta': {'role': 'assistant', 'content': 'It is '},
          }],
          'usage': _usage(prompt, 3),
      },
      {
          'choices': [
              {'index': 0, 'delta': {'role': 'assistant', 'content': 'sunny.'}}
          ],
          'usage': _usage(prompt, 5),
      },
      {
          'choices': [{
              'index': 0,
              'delta': {
                  'role': 'assistant',
                  'extra_content': _SIGNATURE_DELTA,
              },
              'finish_reason': 'stop',
          }],
          'usage': _usage(prompt, completion),
      },
  ]


def _gemini_tool_call_chunks() -> list[dict[str, Any]]:
  """Tool-call stream shaped like Gemini's OpenAI-compatible endpoint."""
  call = {
      'index': 0,
      'id': 'call_1',
      'type': 'function',
      'function': {'name': 'get_weather', 'arguments': '{"city": "Paris"}'},
  }
  return [
      {
          'choices': [{
              'index': 0,
              'delta': {'role': 'assistant', 'tool_calls': [call]},
          }],
          'usage': _usage(88, 16),
      },
      {
          'choices': [{
              'index': 0,
              'delta': {'role': 'assistant'},
              'finish_reason': 'stop',
          }],
          'usage': _usage(88, 16),
      },
  ]


def _with_usage_shape(
    chunks: list[dict[str, Any]], shape: str
) -> list[dict[str, Any]]:
  """Moves the provider's final usage to the given place in the stream."""
  total = chunks[-1]['usage']
  if shape == 'every_chunk':
    return chunks
  chunks = [{k: v for k, v in c.items() if k != 'usage'} for c in chunks]
  if shape == 'finish_chunk':
    chunks[-1]['usage'] = total
  elif shape == 'trailing_no_choices':
    chunks.append({'choices': [], 'usage': total})
  elif shape == 'trailing_empty_delta':
    chunks.append({'choices': [{'index': 0, 'delta': {}}], 'usage': total})
  else:
    raise ValueError(shape)
  return chunks


_USAGE_SHAPES = [
    'every_chunk',
    'finish_chunk',
    'trailing_no_choices',
    'trailing_empty_delta',
]


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', _USAGE_SHAPES)
@pytest.mark.parametrize(
    ('make_chunks', 'expected_total'),
    [
        (lambda: _gemini_text_chunks(23, 7), 30),
        (_gemini_tool_call_chunks, 104),
    ],
    ids=['text', 'tool_call'],
)
async def test_streaming_usage_sums_to_provider_total(
    shape: str, make_chunks: Any, expected_total: int
) -> None:
  """Summing usage over streamed responses counts the call exactly once."""
  responses = await _stream_responses(_with_usage_shape(make_chunks(), shape))

  with_usage = [r for r in responses if r.usage_metadata]
  finals = [r for r in responses if not r.partial]
  assert len(finals) == 1
  assert with_usage == finals
  assert sum(r.usage_metadata.total_token_count for r in with_usage) == (
      expected_total
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', _USAGE_SHAPES)
async def test_runner_persists_streamed_usage_once_per_call(
    shape: str,
) -> None:
  """Streamed and saved usage both equal the provider total for a tool turn."""
  bodies = [
      _with_usage_shape(_gemini_tool_call_chunks(), shape),
      _with_usage_shape(_gemini_text_chunks(134, 16), shape),
  ]

  def respond(request: httpx.Request) -> httpx.Response:
    del request
    chunks = bodies.pop(0)
    body = ''.join(f'data: {json.dumps(c)}\n\n' for c in chunks)
    return httpx.Response(
        200,
        headers={'Content-Type': 'text/event-stream'},
        content=body + 'data: [DONE]\n\n',
    )

  def get_weather(city: str) -> str:
    """Returns the weather for a city."""
    return f'Sunny in {city}.'

  events = []
  async with httpx.AsyncClient(
      transport=httpx.MockTransport(respond)
  ) as http_client:
    with mock.patch(
        'google.adk.models.apigee_llm.httpx.AsyncClient',
        return_value=http_client,
    ):
      llm = ApigeeLlm(
          model='apigee/openai/gpt-4o', proxy_url='https://apigee.test/v1'
      )
      runner = runners.InMemoryRunner(
          agent=LlmAgent(name='agent', model=llm, tools=[get_weather])
      )
      session = await runner.session_service.create_session(
          app_name=runner.app_name, user_id='user'
      )
      async for event in runner.run_async(
          user_id='user',
          session_id=session.id,
          new_message=types.Content(
              role='user', parts=[types.Part.from_text(text='weather?')]
          ),
          run_config=RunConfig(streaming_mode=StreamingMode.SSE),
      ):
        events.append(event)
      await llm._completions_http_client.aclose()

  assert not bodies
  streamed = [
      e.usage_metadata.total_token_count for e in events if e.usage_metadata
  ]
  assert streamed == [104, 150]
  session = await runner.session_service.get_session(
      app_name=runner.app_name, user_id='user', session_id=session.id
  )
  saved = [
      e.usage_metadata.total_token_count
      for e in session.events
      if e.usage_metadata
  ]
  assert saved == [104, 150]
  assert events[-1].content.parts[0].text == 'It is sunny.'
