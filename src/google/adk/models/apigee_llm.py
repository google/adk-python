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
import atexit
import base64
import collections.abc
import copy
import enum
from functools import cached_property
from functools import partial
import json
import logging
import os
import re
from typing import Any
from typing import AsyncGenerator
from typing import Generator
from typing import TYPE_CHECKING
import warnings
import weakref

from google.adk import version as adk_version
from google.genai import types
import httpx
import tenacity
from typing_extensions import override

from . import _malformed_function_calls
from ..features import FeatureName
from ..features import is_feature_enabled
from ..integrations.openai import _openai_common
from ..utils import _json_utils
from ..utils import _schema_utils
from ..utils import streaming_utils
from ..utils._event_loop_cache import PerLoopCachedProperty
from ..utils._genai_api_version import GEMINI_API_VERSION as _GEMINI_API_VERSION
from ..utils._google_client_headers import merge_tracking_headers
from ..utils._schema_utils import lowercase_schema_types
from ..utils._schema_utils import schema_to_json_schema
from ..utils.env_utils import is_enterprise_mode_enabled
from .google_llm import Gemini
from .llm_response import LlmResponse

if TYPE_CHECKING:
  from google.auth.credentials import Credentials
  from google.genai import Client

  from .llm_request import LlmRequest


logger = logging.getLogger('google_adk.' + __name__)

_APIGEE_PROXY_URL_ENV_VARIABLE_NAME = 'APIGEE_PROXY_URL'
_PROJECT_ENV_VARIABLE_NAME = 'GOOGLE_CLOUD_PROJECT'
_LOCATION_ENV_VARIABLE_NAME = 'GOOGLE_CLOUD_LOCATION'

_CUSTOM_METADATA_FIELDS = (
    'id',
    'created',
    'model',
    'service_tier',
    'object',
)

_REFUSAL_PREFIX = '[[REFUSAL]]: '

# Timeouts, in seconds, for the completions HTTP client. httpx applies no
# timeout at all unless one is given, so a stalled proxy would otherwise hold
# the connection and the streaming loop open indefinitely.
_CONNECT_TIMEOUT_SECONDS = 30.0
_REQUEST_TIMEOUT_SECONDS = 600.0


def _httpx_timeout(timeout_seconds: float | None = None) -> httpx.Timeout:
  """Returns the httpx timeout budget for a completions request.

  A bare float would spend the caller's whole budget on the connect phase too,
  so the connect budget is always kept short enough to fail fast on an
  unreachable proxy.

  Args:
    timeout_seconds: The total budget for the request, or None for the default.
  """
  return httpx.Timeout(
      _REQUEST_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds,
      connect=_CONNECT_TIMEOUT_SECONDS,
  )


class ApigeeLlm(Gemini):
  """A BaseLlm implementation for calling Apigee proxy.

  Attributes:
    model: The name of the Gemini model.
  """

  class ApiType(str, enum.Enum):
    """The supported API types for Apigee LLM."""

    UNKNOWN = 'unknown'
    CHAT_COMPLETIONS = 'chat_completions'
    GENAI = 'genai'

    @classmethod
    def _missing_(cls, value: object) -> Any:
      # Empty string or None should return UNKNOWN.
      if not value:
        return cls.UNKNOWN
      return super()._missing_(value)

  def __init__(
      self,
      *,
      model: str,
      proxy_url: str | None = None,
      custom_headers: dict[str, str] | None = None,
      retry_options: types.HttpRetryOptions | None = None,
      api_type: ApiType | str = ApiType.UNKNOWN,
      credentials: Credentials | None = None,
      client: Client | None = None,
  ) -> None:
    """Initializes the Apigee LLM backend.

    Args:
      model: The model string specifies the LLM provider (e.g., Vertex AI,
        Gemini), API version, and the model ID. Supported format:
        `apigee/[<provider>/][<version>/]<model_id>`

        Components
          `provider` (optional): `vertex_ai` or `gemini`. If omitted, behavior
            depends on the `GOOGLE_GENAI_USE_ENTERPRISE` environment variable. If
            that is not set to TRUE or 1, it defaults to `gemini`. `provider`
            takes precedence over `GOOGLE_GENAI_USE_ENTERPRISE`.
          `version` (optional): The API version (e.g., `v1`, `v1beta`). If
            omitted, the default version for the provider is used.
          `model_id` (required): The model identifier (e.g.,
            `gemini-2.5-flash`).

        Examples
          - `apigee/gemini-2.5-flash`
          - `apigee/v1/gemini-2.5-flash`
          - `apigee/vertex_ai/gemini-2.5-flash`
          - `apigee/gemini/v1/gemini-2.5-flash`
          - `apigee/vertex_ai/v1beta/gemini-2.5-flash`
      proxy_url: The URL of the Apigee proxy.
      custom_headers: A dictionary of headers to be sent with the request.
        If needed, you can add authorization headers here, for example:
        {'Authorization': f'Bearer {API_KEY}'}. ApigeeLlm already handles
        authorization headers in Vertex AI and Gemini API calls.
      retry_options: Allow google-genai to retry failed responses.
      api_type: The type of API to use. One of `ApiType` or string.
      credentials: Optional google-auth credentials passed through to the
        underlying `genai.Client`. Use this when the Apigee proxy requires
        additional OAuth scopes (e.g., `userinfo.email` for tokeninfo-based
        caller identification). When omitted, the default `genai.Client`
        authentication flow is used.
      client: An optional pre-configured google-genai Client.
    """  # fmt: skip

    super().__init__(model=model, retry_options=retry_options, client=client)
    # Validate the model string. Create a helper method to validate the model
    # string.
    if not _validate_model_string(model):
      raise ValueError(f'Invalid model string: {model}')
    if isinstance(api_type, str):
      api_type = ApigeeLlm.ApiType(api_type)
    if api_type and api_type != ApigeeLlm.ApiType.UNKNOWN:
      self._api_type = api_type
    elif model.startswith(('apigee/gemini/', 'apigee/vertex_ai/')):
      self._api_type = ApigeeLlm.ApiType.GENAI
    elif model.startswith('apigee/openai/'):
      self._api_type = ApigeeLlm.ApiType.CHAT_COMPLETIONS
    else:
      self._api_type = ApigeeLlm.ApiType.GENAI
    self._isvertexai = _identify_vertexai(model, self._api_type)
    self._project: str | None = None
    self._location: str | None = None

    # Set the project and location for Vertex AI.
    if self._isvertexai:
      project = os.environ.get(_PROJECT_ENV_VARIABLE_NAME)
      location = os.environ.get(_LOCATION_ENV_VARIABLE_NAME)

      if not project:
        raise ValueError(
            f'The {_PROJECT_ENV_VARIABLE_NAME} environment variable must be'
            ' set.'
        )

      if not location:
        raise ValueError(
            f'The {_LOCATION_ENV_VARIABLE_NAME} environment variable must be'
            ' set.'
        )
      self._project = project
      self._location = location

    self._api_version = _identify_api_version(model)
    self._proxy_url = proxy_url or os.environ.get(
        _APIGEE_PROXY_URL_ENV_VARIABLE_NAME
    )
    self._custom_headers = custom_headers or {}
    self._user_agent = f'google-adk/{adk_version.__version__}'
    self._credentials = credentials

    if client:
      if self._proxy_url or self._custom_headers:
        warnings.warn(
            'Both client and proxy_url/custom_headers were provided. The'
            ' injected client will be used as-is for GENAI calls, and'
            ' proxy_url/custom_headers will be ignored. Ensure the injected'
            ' client is pre-configured with the correct proxy and headers.',
            UserWarning,
        )
      if self._api_type == ApigeeLlm.ApiType.CHAT_COMPLETIONS:
        warnings.warn(
            'An injected client was provided but ApiType is CHAT_COMPLETIONS. '
            'The injected client will be ignored for CHAT_COMPLETIONS calls.',
            UserWarning,
        )

  @classmethod
  @override
  def supported_models(cls) -> list[str]:
    """Provides the list of supported models.

    Returns:
      A list of supported models.
    """

    return [
        r'apigee\/.*',
    ]

  @cached_property
  def _completions_http_client(self) -> CompletionsHTTPClient:
    """Provides the completions HTTP client."""
    return CompletionsHTTPClient(
        base_url=self._require_proxy_url(),
        headers=merge_tracking_headers(
            self._custom_headers,
            exclude_runtime_tag=self._exclude_runtime_tag(),
        ),
        retry_options=self.retry_options,
    )

  @override
  def _exclude_runtime_tag(self) -> bool:
    # The proxy URL is the customer's, not a Google API endpoint.
    return True

  def _require_proxy_url(self) -> str:
    if not self._proxy_url:
      raise ValueError(
          'Apigee proxy URL is not set. Pass proxy_url or set '
          f'{_APIGEE_PROXY_URL_ENV_VARIABLE_NAME}.'
      )
    return self._proxy_url

  @override
  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    if self._api_type == ApigeeLlm.ApiType.CHAT_COMPLETIONS:
      await self._preprocess_other_requests(llm_request)
      async for (
          response
      ) in self._completions_http_client.generate_content_async(
          llm_request, stream
      ):
        yield response
    else:
      async for response in super().generate_content_async(llm_request, stream):
        yield response

  async def _preprocess_other_requests(self, llm_request: LlmRequest) -> None:
    """Preprocesses the request for non-Gemini/Vertex AI models."""
    llm_request.model = _get_model_id(llm_request.model)
    if llm_request.config and llm_request.config.tools:
      # Check if computer use is configured
      for tool in llm_request.config.tools:
        if isinstance(tool, types.Tool) and tool.computer_use:
          llm_request.config.system_instruction = None
          await self._adapt_computer_use_tool(llm_request)
    self._maybe_append_user_content(llm_request)

  @PerLoopCachedProperty
  def api_client(self) -> Client:
    """Provides the api client.

    Returns:
      The api client.
    """
    if self.client:
      return self.client

    from google.genai import Client

    http_options = types.HttpOptions(
        api_version=self._api_version
        or (
            None
            if self._isvertexai or self._configured_api_version()
            else _GEMINI_API_VERSION
        ),
        base_url=self._require_proxy_url(),
        headers=merge_tracking_headers(
            self._custom_headers,
            exclude_runtime_tag=self._exclude_runtime_tag(),
        ),
        retry_options=self.retry_options,
    )

    # Built conditionally: passing project/location/credentials as explicit
    # Nones is not equivalent to omitting them.
    kwargs_for_client: dict[str, Any] = {}
    kwargs_for_client['enterprise'] = self._isvertexai
    if self._isvertexai:
      kwargs_for_client['project'] = self._project
      kwargs_for_client['location'] = self._location
    if self._credentials is not None:
      kwargs_for_client['credentials'] = self._credentials

    return Client(
        http_options=http_options,
        **kwargs_for_client,
    )

  @override
  async def _preprocess_request(self, llm_request: LlmRequest) -> None:
    llm_request.model = _get_model_id(llm_request.model)
    await super()._preprocess_request(llm_request)


def _identify_vertexai(model: str, api_type: ApigeeLlm.ApiType) -> bool:
  """Returns if a model is Vertex AI.

  1. The api_type is GENAI or UNKNOWN.
  2. The model provider is a Vertex AI model or the
    enterprise mode is enabled.

  Args:
    model: The model string.
    api_type: The type of API to use.
  """
  if api_type not in (ApigeeLlm.ApiType.GENAI, ApigeeLlm.ApiType.UNKNOWN):
    return False
  if model.startswith('apigee/gemini/'):
    return False
  if model.startswith('apigee/openai/'):
    return False
  return model.startswith('apigee/vertex_ai/') or is_enterprise_mode_enabled()


def _identify_api_version(model: str) -> str:
  """Returns the api version for the model spec."""
  model = model.removeprefix('apigee/')
  components = model.split('/')

  if len(components) == 3:
    # Format: <provider>/<version>/<model_id>
    return components[1]
  if len(components) == 2:
    # Format: <version>/<model_id> or <provider>/<model_id>
    # _validate_model_string ensures that if the first component is not a
    # provider, it can be a version.
    if components[0] not in ('vertex_ai', 'gemini') and components[
        0
    ].startswith('v'):
      return components[0]
  return ''


def _get_model_id(model: str | None) -> str:
  """Returns the model ID for the model spec."""
  if not model:
    raise ValueError('Model is not set.')
  model = model.removeprefix('apigee/')
  components = model.split('/')

  # Model_id is the last component in the model string.
  return components[-1]


def _parse_logprobs(
    logprobs_data: dict[str, Any] | None,
) -> types.LogprobsResult | None:
  """Parses OpenAI logprobs data into LogprobsResult."""
  if not logprobs_data or 'content' not in logprobs_data:
    return None

  chosen_candidates = []
  top_candidates = []

  for item in logprobs_data['content']:
    chosen_candidates.append(
        types.LogprobsResultCandidate(
            token=item.get('token'),
            log_probability=item.get('logprob'),
            # OpenAI text format usually doesn't expose ID easily here
            token_id=None,
        )
    )

    if 'top_logprobs' in item:
      current_top_candidates = []
      for top_item in item['top_logprobs']:
        current_top_candidates.append(
            types.LogprobsResultCandidate(
                token=top_item.get('token'),
                log_probability=top_item.get('logprob'),
                token_id=None,
            )
        )
      top_candidates.append(
          types.LogprobsResultTopCandidates(candidates=current_top_candidates)
      )

  return types.LogprobsResult(
      chosen_candidates=chosen_candidates, top_candidates=top_candidates
  )


def _parse_usage(
    usage: dict[str, Any],
) -> types.GenerateContentResponseUsageMetadata:
  """Parses OpenAI usage data into GenerateContentResponseUsageMetadata."""
  # A reported 0 is kept; None means the provider did not report the field.
  return types.GenerateContentResponseUsageMetadata(
      prompt_token_count=usage.get('prompt_tokens', 0),
      candidates_token_count=usage.get('completion_tokens', 0),
      total_token_count=usage.get('total_tokens', 0),
      thoughts_token_count=(usage.get('completion_tokens_details') or {}).get(
          'reasoning_tokens'
      ),
      cached_content_token_count=(usage.get('prompt_tokens_details') or {}).get(
          'cached_tokens'
      ),
  )


def _is_malformed_arguments(arguments: object) -> bool:
  """Whether tool call arguments are given but are not a JSON object."""
  if not isinstance(arguments, str) or not arguments:
    return False
  try:
    return not isinstance(_json_utils.safe_json_loads(arguments), dict)
  except ValueError:
    return True


def _without_malformed_tool_calls(
    message: dict[str, Any],
) -> tuple[dict[str, Any], list[object]]:
  """Splits off the tool calls whose arguments are not a JSON object.

  Args:
    message: A complete chat completions message, left unchanged.

  Returns:
    The message without those calls, and their names.
  """
  tool_calls = list(message.get('tool_calls', []))
  if message.get('function_call'):
    tool_calls.append(
        {'type': 'function', 'function': message['function_call']}
    )
  kept = []
  names: list[object] = []
  for tool_call in tool_calls:
    function = tool_call.get('function', {})
    # An unsupported call type stays on its existing error path.
    if tool_call.get('type') in (None, 'function') and _is_malformed_arguments(
        function.get('arguments')
    ):
      names.append(function.get('name'))
    else:
      kept.append(tool_call)
  if not names:
    return message, names
  return {**message, 'tool_calls': kept, 'function_call': None}, names


def _function_response_media_content_parts(
    function_response: types.FunctionResponse,
) -> list[dict[str, Any]]:
  """Converts media a tool attached to its response into content parts."""
  media_content_parts: list[dict[str, Any]] = []
  for response_part in function_response.parts or []:
    blob = response_part.inline_data
    if blob is None or blob.data is None or not blob.mime_type:
      continue
    data = base64.b64encode(blob.data).decode('utf-8')
    media_content_parts.append({
        'type': 'image_url',
        'image_url': {'url': f'data:{blob.mime_type};base64,{data}'},
    })
  return media_content_parts


def _validate_model_string(model: str) -> bool:
  """Validates the model string for Apigee LLM.

  The model string specifies the LLM provider (e.g., Vertex AI, Gemini), API
  version, and the model ID.

  Args:
    model: The model string. Supported format:
      `apigee/[<provider>/][<version>/]<model_id>`

  Returns:
    True if the model string is valid, False otherwise.
  """
  if not model.startswith('apigee/'):
    return False

  # Remove leading "apigee/" from the model string.
  model = model.removeprefix('apigee/')

  # The string has to be non-empty. i.e. the model_id cannot be empty.
  if not model:
    return False

  components = model.split('/')
  # If the model string has exactly 1 component, it means only the model_id is
  # present. This is a valid format.
  if len(components) == 1:
    return True

  # If the model string has more than 3 components, it is invalid.
  if len(components) > 3:
    return False

  # If the model string has 3 components, it means only the provider, version,
  # and model_id are present. This is a valid format.
  if len(components) == 3:
    # Format: <provider>/<version>/<model_id>
    if components[0] not in ('vertex_ai', 'gemini', 'openai'):
      return False
    if not components[1].startswith('v'):
      return False
    return True

  # If the model string has 2 components, it means either the provider or the
  # version (but not both), and model_id are present.
  if len(components) == 2:
    if components[0] in ['vertex_ai', 'gemini', 'openai']:
      return True
    if components[0].startswith('v'):
      return True
    return False

  return False


# Keeps a strong reference to fire-and-forget cleanup tasks so they are not
# garbage collected before they finish (see CompletionsHTTPClient._cleanup_client).
_CLEANUP_TASKS: set[asyncio.Task[None]] = set()


class CompletionsHTTPClient:
  """A generic HTTP client for completions, compatible with OpenAI API."""

  def __init__(
      self,
      base_url: str,
      headers: dict[str, str] | None = None,
      retry_options: types.HttpRetryOptions | None = None,
  ):
    self._base_url = base_url
    self._headers = headers or {}
    self.retry_options = retry_options

  def __del__(self) -> None:
    self.close()

  @cached_property
  def _client(self) -> httpx.AsyncClient:
    """Provides the httpx client."""
    client = httpx.AsyncClient(
        base_url=self._base_url,
        headers=self._headers,
        timeout=_httpx_timeout(),
        follow_redirects=False,
    )
    # Register with a weakref.proxy so the atexit registry does not keep the
    # client (and its connection pool) alive for the whole process. Keep the
    # bound callback per instance so close()/aclose() can unregister just this
    # client's handler without affecting other CompletionsHTTPClient instances.
    self._atexit_callback = partial(self._cleanup_client, weakref.proxy(client))
    atexit.register(self._atexit_callback)
    return client

  @staticmethod
  def _cleanup_client(client: httpx.AsyncClient) -> None:
    """Cleans up the httpx client."""
    try:
      if client.is_closed:
        return
    except ReferenceError:
      # The client was already garbage collected via its weakref.proxy.
      return
    try:
      loop = asyncio.get_running_loop()
      task = loop.create_task(client.aclose())
      # Retain a reference so the task is not garbage collected while pending.
      _CLEANUP_TASKS.add(task)
      task.add_done_callback(_CLEANUP_TASKS.discard)
    except RuntimeError:
      try:
        # This fails if asyncio.run is already called in main and is closing.
        asyncio.run(client.aclose())
      except RuntimeError:
        pass

  def close(self) -> None:
    if '_client' not in self.__dict__:
      return
    self._cleanup_client(self._client)
    atexit.unregister(self._atexit_callback)

  async def aclose(self) -> None:
    if '_client' not in self.__dict__:
      return
    atexit.unregister(self._atexit_callback)
    if self._client.is_closed:
      return
    await self._client.aclose()

  def _get_retry_kwargs(self) -> dict[str, Any]:
    """Returns the retry kwargs for tenacity."""
    if not self.retry_options:
      return {'stop': tenacity.stop_after_attempt(1), 'reraise': True}

    default_attempts = 5
    default_initial_delay = 1.0
    default_max_delay = 60.0
    default_exp_base = 2
    default_jitter = 1
    default_status_codes = (408, 429, 500, 502, 503, 504, 529)

    opts = self.retry_options
    stop = tenacity.stop_after_attempt(
        opts.attempts if opts.attempts is not None else default_attempts
    )

    retriable_codes = (
        opts.http_status_codes
        if opts.http_status_codes is not None
        else default_status_codes
    )

    retry_network = tenacity.retry_if_exception_type(httpx.NetworkError)

    def is_retriable(e: BaseException) -> bool:
      if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code in retriable_codes
      return False

    retry_status = tenacity.retry_if_exception(is_retriable)

    wait = tenacity.wait_exponential_jitter(
        initial=(
            opts.initial_delay
            if opts.initial_delay is not None
            else default_initial_delay
        ),
        max=(
            opts.max_delay if opts.max_delay is not None else default_max_delay
        ),
        exp_base=(
            opts.exp_base if opts.exp_base is not None else default_exp_base
        ),
        jitter=opts.jitter if opts.jitter is not None else default_jitter,
    )

    return {
        'stop': stop,
        'retry': tenacity.retry_any(retry_network, retry_status),
        'reraise': True,
        'wait': wait,
    }

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool
  ) -> AsyncGenerator[LlmResponse, None]:
    """Generates content using the OpenAI-compatible HTTP API."""
    payload = self._construct_payload(llm_request, stream)
    timeout = self._get_request_timeout_seconds(llm_request)
    headers = self._headers.copy()
    headers['Content-Type'] = 'application/json'

    url = self._base_url
    if not url:
      raise ValueError('Base URL is not set.')

    if not url.endswith('/chat/completions'):
      url = f"{url.rstrip('/')}/chat/completions"

    if stream:
      async for stream_res in self._handle_streaming(
          url, payload, headers, timeout=timeout
      ):
        yield stream_res
    else:
      response = await self._httpx_post_with_retry(
          url, payload, headers, timeout=timeout
      )
      data = response.json()
      yield self._parse_response(data)

  @staticmethod
  def _get_request_timeout_seconds(llm_request: LlmRequest) -> float | None:
    """Returns the request timeout converted from milliseconds to seconds."""
    if not llm_request.config or not llm_request.config.http_options:
      return None
    timeout_ms = llm_request.config.http_options.timeout
    return timeout_ms / 1000 if timeout_ms is not None else None

  async def _httpx_post_with_retry(
      self,
      url: str,
      payload: dict[str, Any],
      headers: dict[str, str],
      *,
      timeout: float | None,
  ) -> httpx.Response:
    """Sends a POST request and handles retries."""
    retry_kwargs = self._get_retry_kwargs()
    async for attempt in tenacity.AsyncRetrying(**retry_kwargs):
      with attempt:
        response = await self._client.post(
            url, json=payload, headers=headers, timeout=_httpx_timeout(timeout)
        )
        response.raise_for_status()
        return response
    raise RuntimeError('HTTP retry loop completed without making an attempt')

  async def _handle_streaming(
      self,
      url: str,
      payload: dict[str, Any],
      headers: dict[str, str],
      *,
      timeout: float | None,
  ) -> AsyncGenerator[LlmResponse, None]:
    """Handles streaming response from OpenAI-compatible API."""
    accumulator = ChatCompletionsResponseHandler()
    # Some providers send usage in a frame after the finish reason. Hold final
    # responses until the stream ends so that usage lands on one final
    # response, as in non-streaming mode.
    final_responses: list[LlmResponse] = []
    try:
      async with self._client.stream(
          'POST',
          url,
          json=payload,
          headers=headers,
          timeout=_httpx_timeout(timeout),
      ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
          if not line:
            continue
          line = line.strip()
          if line.startswith('data:'):
            line = line.removeprefix('data:')
          line = line.lstrip()
          if line == '[DONE]':
            break
          try:
            chunk = _json_utils.safe_json_loads(line, context='streaming chunk')
          except ValueError:
            logger.warning('Failed to parse JSON chunk: %s', line)
            continue
          for res in self._parse_streaming_line(chunk, accumulator):
            if not res.partial:
              final_responses.append(res)
              continue
            # Usage is cumulative, so report it only on the first final
            # response, as LiteLlm does. Summing streamed events then counts
            # each call once.
            usage_metadata = res.usage_metadata
            res.usage_metadata = None
            # A late usage chunk may carry choices: [] or an empty delta.
            is_metadata_only = not (res.content and res.content.parts)
            if final_responses and is_metadata_only:
              if usage_metadata:
                final_responses[0].usage_metadata = usage_metadata
              for final_response in final_responses:
                final_response.model_version = res.model_version
                final_response.custom_metadata = res.custom_metadata
              continue
            for final_response in final_responses:
              yield final_response
            final_responses.clear()
            yield res
    except Exception:
      # Yield held final responses before the error, as without holding.
      for final_response in final_responses:
        yield final_response
      raise
    for final_response in final_responses:
      yield final_response

  def _construct_payload(
      self, llm_request: LlmRequest, stream: bool
  ) -> dict[str, Any]:
    """Constructs the payload from the LlmRequest."""
    messages: list[dict[str, Any]] = []
    if llm_request.config and llm_request.config.system_instruction:
      system_content = self._serialize_system_instruction(
          llm_request.config.system_instruction
      )
      if system_content:
        messages.append({
            'role': 'system',
            'content': system_content,
        })

    for content in llm_request.contents:
      messages += self._content_to_messages(content)

    payload = {
        'model': _get_model_id(llm_request.model),
        'messages': messages,
        'stream': stream,
    }
    if stream:
      # OpenAI-compatible APIs send streaming usage only when asked, as LiteLlm
      # does.
      payload['stream_options'] = {'include_usage': True}

    if llm_request.config:
      self._map_config_parameters(llm_request.config, payload)
      self._map_tools(
          llm_request.config,
          payload,
          fenced_names=_schema_utils.fenced_tool_names(llm_request),
      )

    return payload

  def _map_config_parameters(
      self, config: types.GenerateContentConfig, payload: dict[str, Any]
  ) -> None:
    """Maps configuration parameters to the payload."""
    if config.temperature is not None:
      payload['temperature'] = config.temperature
    if config.top_p is not None:
      payload['top_p'] = config.top_p
    if config.max_output_tokens is not None:
      token_limit_key = (
          'max_completion_tokens'
          if _openai_common.is_reasoning_model(payload['model'])
          else 'max_tokens'
      )
      payload[token_limit_key] = config.max_output_tokens
    _openai_common.strip_unsupported_sampling_params(payload, payload['model'])
    if config.stop_sequences:
      payload['stop'] = config.stop_sequences
    if config.frequency_penalty is not None:
      payload['frequency_penalty'] = config.frequency_penalty
    if config.presence_penalty is not None:
      payload['presence_penalty'] = config.presence_penalty
    if config.seed is not None:
      payload['seed'] = config.seed
    if config.candidate_count is not None:
      payload['n'] = config.candidate_count
    if config.response_logprobs:
      payload['logprobs'] = True
      if config.logprobs is not None:
        payload['top_logprobs'] = config.logprobs

    response_schema = config.response_json_schema
    if response_schema is None:
      response_schema = config.response_schema
    if response_schema is not None:
      if (
          isinstance(response_schema, dict)
          and isinstance(response_schema.get('name'), str)
          and isinstance(response_schema.get('schema'), dict)
      ):
        json_schema = response_schema
      else:
        if isinstance(response_schema, types.Schema):
          schema_dict = response_schema.model_dump(
              by_alias=True, exclude_none=True, mode='json'
          )
        else:
          schema_dict = copy.deepcopy(schema_to_json_schema(response_schema))
        lowercase_schema_types(schema_dict)
        title = schema_dict.get('title')
        name = title if isinstance(title, str) and title else 'response'
        name = re.sub(r'[^a-zA-Z0-9_-]', '_', name)[:64]
        # No 'strict': strict mode rejects non-object roots and defaults.
        json_schema = {'name': name, 'schema': schema_dict}
      payload['response_format'] = {
          'type': 'json_schema',
          'json_schema': json_schema,
      }
    elif config.response_mime_type == 'application/json':
      payload['response_format'] = {'type': 'json_object'}

  def _map_tools(
      self,
      config: types.GenerateContentConfig,
      payload: dict[str, Any],
      *,
      fenced_names: frozenset[str] = frozenset(),
  ) -> None:
    """Maps tools and tool configuration to the payload."""
    tools: list[dict[str, Any]] = []
    declared_tool_names: set[str] = set()
    if config.tools:
      for tool in config.tools:
        if not isinstance(tool, types.Tool):
          raise TypeError(
              'OpenAI-compatible Apigee requests require '
              'google.genai.types.Tool values.'
          )
        if tool.function_declarations:
          for func in tool.function_declarations:
            tools.append(
                self._function_declaration_to_tool(
                    func, fenced=func.name in fenced_names
                )
            )
            if func.name:
              declared_tool_names.add(func.name)
    if tools:
      payload['tools'] = tools
    if config.tool_config and config.tool_config.function_calling_config:
      tool_choice = self._build_tool_choice(
          config.tool_config.function_calling_config,
          declared_tool_names,
          has_tools=bool(tools),
      )
      if tool_choice is not None:
        payload['tool_choice'] = tool_choice

  @staticmethod
  def _build_tool_choice(
      function_calling_config: types.FunctionCallingConfig,
      declared_tool_names: set[str],
      *,
      has_tools: bool = True,
  ) -> str | dict[str, Any] | None:
    """Maps FunctionCallingConfig to an OpenAI Chat Completions tool_choice."""
    mode = function_calling_config.mode
    allowed_names = list(
        dict.fromkeys(function_calling_config.allowed_function_names or ())
    )

    if mode == types.FunctionCallingConfigMode.NONE:
      if allowed_names:
        logger.warning(
            'Ignoring allowed_function_names when'
            ' FunctionCallingConfigMode is NONE.'
        )
      return 'none' if has_tools else None

    if mode not in (
        types.FunctionCallingConfigMode.ANY,
        types.FunctionCallingConfigMode.AUTO,
        types.FunctionCallingConfigMode.VALIDATED,
    ):
      if allowed_names:
        logger.warning(
            'Ignoring allowed_function_names when'
            ' FunctionCallingConfigMode is %s.',
            mode,
        )
      return None

    if allowed_names:
      unknown = [
          name for name in allowed_names if name not in declared_tool_names
      ]
      if unknown:
        unknown_list = ', '.join(repr(name) for name in unknown)
        raise ValueError(
            'allowed_function_names contains undeclared function(s):'
            f' {unknown_list}'
        )

    if not has_tools:
      if mode == types.FunctionCallingConfigMode.ANY:
        logger.warning(
            'Ignoring FunctionCallingConfigMode.ANY when no function'
            ' declarations are provided.'
        )
      return None

    if mode == types.FunctionCallingConfigMode.ANY:
      if not allowed_names:
        return 'required'
      if len(allowed_names) == 1:
        return {
            'type': 'function',
            'function': {'name': allowed_names[0]},
        }
      return {
          'type': 'allowed_tools',
          'allowed_tools': {
              'mode': 'required',
              'tools': [
                  {'type': 'function', 'function': {'name': name}}
                  for name in allowed_names
              ],
          },
      }

    # mode is AUTO or VALIDATED.
    if not allowed_names:
      return 'auto'
    return {
        'type': 'allowed_tools',
        'allowed_tools': {
            'mode': 'auto',
            'tools': [
                {'type': 'function', 'function': {'name': name}}
                for name in allowed_names
            ],
        },
    }

  def _content_to_messages(
      self, content: types.Content
  ) -> list[dict[str, Any]]:
    """Converts a Content object to /chat/completions messages."""
    role = content.role
    if role == 'model':
      role = 'assistant'

    tool_calls: list[dict[str, Any]] = []
    content_parts: list[dict[str, Any]] = []
    refusals: list[str] = []

    function_responses: list[dict[str, Any]] = []
    # A tool can attach media alongside the serializable part of its result.
    # A tool-role message carries text only, so the media has to follow the
    # tool results as its own message.
    response_media_parts: list[dict[str, Any]] = []

    for part in content.parts or []:
      self._process_content_part(
          content, part, tool_calls, content_parts, refusals
      )
      if part.function_response:
        function_responses.append({
            'role': 'tool',
            'tool_call_id': part.function_response.id,
            'content': json.dumps(part.function_response.response),
        })
        response_media_parts.extend(
            _function_response_media_content_parts(part.function_response)
        )
    if function_responses:
      # Any other parts in the same content (e.g. text the user sent with the
      # tool result) cannot go in a tool-role message either, so they follow
      # the tool results together with the media.
      follow_up_parts = response_media_parts + content_parts
      if len(follow_up_parts) == 1 and follow_up_parts[0]['type'] == 'text':
        function_responses.append(
            {'role': 'user', 'content': follow_up_parts[0]['text']}
        )
      elif follow_up_parts:
        function_responses.append({'role': 'user', 'content': follow_up_parts})
      return function_responses

    message: dict[str, Any] = {'role': role}
    if refusals:
      message['refusal'] = '\n'.join(refusals)
    if tool_calls:
      message['tool_calls'] = tool_calls
      if not content_parts:
        message['content'] = None

    if content_parts:
      if len(content_parts) == 1 and content_parts[0]['type'] == 'text':
        message['content'] = content_parts[0]['text']
      else:
        message['content'] = content_parts
    return [message]

  def _process_content_part(
      self,
      content: types.Content,
      part: types.Part,
      tool_calls: list[dict[str, Any]],
      content_parts: list[dict[str, Any]],
      refusals: list[str],
  ) -> None:
    """Processes a single Part and updates tool_calls or content_parts."""
    if content.role != 'user' and (
        part.inline_data
        or (
            part.file_data
            and part.file_data.mime_type
            and part.file_data.mime_type.startswith('image')
        )
    ):
      logger.warning('Image data is not supported for assistant turns.')
      return

    if part.function_call:
      function_name = part.function_call.name
      if not function_name:
        raise ValueError('Function calls must include a name.')
      tool_call = {
          'id': part.function_call.id or f'call_{function_name}',
          'type': 'function',
          'function': {
              'name': function_name,
              'arguments': (
                  json.dumps(part.function_call.args)
                  if part.function_call.args
                  else '{}'
              ),
          },
      }
      if part.thought_signature:
        sig: str | bytes = part.thought_signature
        if isinstance(sig, bytes):
          sig = base64.b64encode(sig).decode('utf-8')
        tool_call['extra_content'] = {
            'google': {
                'thought_signature': sig,
            },
        }
      tool_calls.append(tool_call)
    elif part.function_response:
      # Handled in the loop to return immediately
      pass
    elif part.text:
      if part.text.startswith(_REFUSAL_PREFIX):
        refusals.append(part.text.removeprefix(_REFUSAL_PREFIX))
      else:
        before, sep, after = part.text.partition('\n' + _REFUSAL_PREFIX)
        if sep:
          refusals.append(after)
        if before:
          content_parts.append({'type': 'text', 'text': before})
    elif part.inline_data:
      mime_type = part.inline_data.mime_type
      if not mime_type:
        raise ValueError('Inline data must include a MIME type.')
      inline_data = part.inline_data.data
      if inline_data is None:
        raise ValueError('Inline data must include data.')
      data = base64.b64encode(inline_data).decode('utf-8')
      url = f'data:{mime_type};base64,{data}'
      content_parts.append({'type': 'image_url', 'image_url': {'url': url}})
    elif part.file_data:
      if part.file_data.file_uri:
        content_parts.append({
            'type': 'image_url',
            'image_url': {'url': part.file_data.file_uri},
        })
    elif part.executable_code:
      logger.warning(
          'Executable code is not supported in the standard Chat Completions'
          ' API.'
      )
    elif part.code_execution_result:
      logger.warning(
          'Code execution result is not supported in the standard Chat'
          ' Completions API.'
      )

  def _function_declaration_to_tool(
      self, func: types.FunctionDeclaration, *, fenced: bool = False
  ) -> dict[str, Any]:
    """Converts a FunctionDeclaration to an OpenAI tool dictionary."""
    parameters = {}
    if func.parameters_json_schema:
      parameters = func.parameters_json_schema
    elif func.parameters:
      parameters = func.parameters.model_dump(exclude_none=True)

    description = func.description
    if is_feature_enabled(FeatureName.TOOL_OUTPUT_SCHEMA_IN_DESCRIPTION):
      description = _schema_utils.append_response_schema_to_description(
          description or '',
          func,
          max_length=_openai_common.MAX_TOOL_DESCRIPTION_LENGTH,
          fenced=fenced,
      )
    return {
        'type': 'function',
        'function': {
            'name': func.name,
            'description': description,
            'parameters': parameters,
        },
    }

  def _serialize_system_instruction(
      self, system_instruction: types.ContentUnion | None
  ) -> str | None:
    """Serializes system instruction to a string from ContentUnion type."""
    if not system_instruction:
      return None
    if isinstance(system_instruction, str):
      return system_instruction
    if isinstance(system_instruction, types.Part):
      return system_instruction.text
    if isinstance(system_instruction, types.Content):
      return ''.join(
          part.text for part in system_instruction.parts or [] if part.text
      )
    if isinstance(system_instruction, dict):
      part = types.Part(**system_instruction)
      return part.text
    if isinstance(system_instruction, collections.abc.Iterable):
      parts = []
      for item in system_instruction:
        if isinstance(item, str):
          parts.append(types.Part(text=item))
        elif isinstance(item, types.Part):
          parts.append(item)
        elif isinstance(item, dict):
          parts.append(types.Part(**item))
      return ''.join(part.text for part in parts if part.text)
    return None

  def _parse_response(self, response: dict[str, Any]) -> LlmResponse:
    """Parses an OpenAI response dictionary into an LlmResponse."""
    handler = ChatCompletionsResponseHandler()
    return handler.process_response(response)

  def _parse_streaming_line(
      self,
      chunk: dict[str, Any],
      accumulator: ChatCompletionsResponseHandler,
  ) -> Generator[LlmResponse]:
    """Parses a single line from the streaming response.

    Args:
      chunk: The parsed JSON chunk.
      accumulator: An accumulator to manage partial chat completion choices
        across multiple chunks.

    Yields:
      An LlmResponse object parsed from the streaming line.
    """
    for response in accumulator.process_chunk(chunk):
      yield response


class ChatCompletionsResponseHandler:
  """Accumulates responses from the /chat/completions endpoint.

  Useful for both streaming and non-streaming responses.
  """

  def __init__(self) -> None:
    self.content_parts = ''
    self.tool_call_parts: dict[int, types.Part] = {}
    self._tool_call_deltas: dict[int, list[str]] = {}
    self._last_tool_call_index: int | None = None
    self._tool_call_trackers: dict[int, streaming_utils._JsonPathTracker] = {}
    self.role = ''
    self.streaming_complete = False
    self.model = ''
    self.usage: dict[str, Any] = {}
    self.logprobs: dict[str, Any] = {}
    self.custom_metadata: dict[str, Any] = {}
    self._refusal_started = False

  def process_response(self, response: dict[str, Any]) -> LlmResponse:
    """Processes a complete non-streaming response."""
    choices = response.get('choices', [])
    if not choices:
      raise ValueError('No choices found in response.')
    if len(choices) > 1:
      logging.error(
          'Multiple choices found in response but only the first one will be'
          ' used.'
      )
    choice = choices[0]
    message = choice.get('message', {})
    incomplete_tool_args = False
    malformed_calls: list[object] = []
    if choice.get('finish_reason') == 'length':
      tool_calls = list(message.get('tool_calls', []))
      if message.get('function_call'):
        tool_calls.append({'function': message['function_call']})
      # Leave unsupported call types on their existing error path. Only
      # unparseable or non-object arguments qualify for the token-limit
      # response.
      if all(c.get('type') in (None, 'function') for c in tool_calls):
        for tool_call in tool_calls:
          arguments = tool_call.get('function', {}).get('arguments', '')
          if not arguments or (
              isinstance(arguments, str) and not arguments.strip()
          ):
            incomplete_tool_args = True
            continue
          try:
            parsed_args = _json_utils.safe_json_loads(arguments)
          except ValueError:
            incomplete_tool_args = True
            continue
          if not isinstance(parsed_args, dict):
            incomplete_tool_args = True
        if incomplete_tool_args:
          # Validate before _upsert_tool_call parses eagerly; retain text but
          # discard the whole batch without mutating the provider response.
          message = {**message, 'tool_calls': [], 'function_call': None}
    else:
      # Truncation above can corrupt the whole batch; other bad arguments
      # spoil only their own call.
      message, malformed_calls = _without_malformed_tool_calls(message)
    _, role = self._add_chat_completion_message(message)
    parts = self._get_content_parts()

    usage = response.get('usage', {})
    usage_metadata = _parse_usage(usage)
    logprobs_result = _parse_logprobs(choice.get('logprobs'))

    custom_metadata = {}
    for k in _CUSTOM_METADATA_FIELDS:
      v = response.get(k)
      if v is not None:
        custom_metadata[k] = v

    llm_response = LlmResponse(
        content=(
            None
            if incomplete_tool_args and not parts
            else types.Content(role=role, parts=parts)
        ),
        error_code=(
            types.FinishReason.MAX_TOKENS if incomplete_tool_args else None
        ),
        error_message=(
            'Tool call arguments were truncated and could not be parsed as'
            ' valid JSON. Increase `max_output_tokens` and retry.'
            if incomplete_tool_args
            else None
        ),
        usage_metadata=usage_metadata,
        finish_reason=self._map_finish_reason(choice.get('finish_reason')),
        logprobs_result=logprobs_result,
        model_version=response.get('model'),
        custom_metadata=custom_metadata,
    )
    return _malformed_function_calls.report_malformed_function_calls(
        llm_response, malformed_calls
    )

  def process_chunk(
      self, chunk: dict[str, Any]
  ) -> Generator[LlmResponse, None, None]:
    """Processes a chunk and yields responses."""
    if 'model' in chunk:
      self.model = chunk['model']
    if 'usage' in chunk and chunk['usage']:
      self.usage.update(chunk['usage'])

    for k in _CUSTOM_METADATA_FIELDS:
      v = chunk.get(k)
      if v is not None:
        self.custom_metadata[k] = v

    usage_metadata = None
    if self.usage:
      usage_metadata = _parse_usage(self.usage)

    choices = chunk.get('choices')
    if not choices:
      # If no choices, but we have usage or other metadata updates, yield them.
      if usage_metadata or self.custom_metadata:
        yield LlmResponse(
            partial=True,
            model_version=self.model,
            usage_metadata=usage_metadata,
            custom_metadata=self.custom_metadata,
        )
      return

    if len(choices) > 1:
      logging.error(
          'Multiple choices found in streaming response but only the first one'
          ' will be used.'
      )
    choice = choices[0]

    # Accumulate logprobs if present
    if 'logprobs' in choice and choice['logprobs']:
      self._accumulate_logprobs(choice['logprobs'])

    logprobs_result = None
    if self.logprobs:
      logprobs_result = _parse_logprobs(self.logprobs)

    delta = choice.get('delta', {})
    partial_parts, role = self._add_chat_completion_chunk_delta(delta)

    yield LlmResponse(
        partial=True,
        content=types.Content(role=role, parts=partial_parts),
        model_version=self.model,
        usage_metadata=usage_metadata,
        custom_metadata=self.custom_metadata,
        logprobs_result=logprobs_result,
    )

    finish_reason = choice.get('finish_reason')
    if finish_reason:
      if finish_reason == 'length' and self._has_incomplete_tool_call_args():
        error_response = LlmResponse(
            error_code=types.FinishReason.MAX_TOKENS,
            error_message=(
                'Tool call arguments were truncated while streaming and'
                ' could not be parsed as valid JSON. Increase'
                ' `max_output_tokens` and retry.'
            ),
            finish_reason=types.FinishReason.MAX_TOKENS,
            custom_metadata=self.custom_metadata,
            model_version=self.model,
            usage_metadata=usage_metadata,
            logprobs_result=logprobs_result,
        )
        # Match LiteLlm: retain text separately, but discard the entire call
        # batch so no complete call can execute alongside an incomplete one.
        if self.content_parts:
          yield error_response.model_copy(
              update={
                  'content': types.Content(
                      role=role,
                      parts=[types.Part.from_text(text=self.content_parts)],
                  ),
                  'error_message': 'Maximum tokens reached',
              }
          )
          # Usage belongs to one final response, not both persisted events.
          error_response.usage_metadata = None
        yield error_response
        return
      malformed_calls = self._pop_malformed_tool_calls()
      final_response = LlmResponse(
          content=types.Content(
              role=role,
              parts=self._get_content_parts(),
          ),
          finish_reason=self._map_finish_reason(finish_reason),
          custom_metadata=self.custom_metadata,
          model_version=self.model,
          usage_metadata=usage_metadata,
          logprobs_result=logprobs_result,
      )
      yield _malformed_function_calls.report_malformed_function_calls(
          final_response, malformed_calls
      )
      # Exit because the 'finish_reason' chunk is the final chunk.
      return

  def _has_incomplete_tool_call_args(self) -> bool:
    """Checks all calls before the length path can expose a final call batch."""
    for index in self.tool_call_parts:
      deltas = self._tool_call_deltas.get(index, [])
      arguments = ''.join(deltas)
      if not arguments.strip():
        return True
      try:
        parsed_args = _json_utils.safe_json_loads(arguments)
      except ValueError:
        # Some backends send complete JSON objects per delta. Preserve the
        # existing merge fallback, but never let it discard a bad fragment.
        merged_args, all_deltas_merged = self._merge_tool_call_deltas(index)
        if not all_deltas_merged or not merged_args:
          return True
        continue
      if not isinstance(parsed_args, dict):
        return True
    return False

  def _pop_malformed_tool_calls(self) -> list[object]:
    """Removes the calls whose streamed arguments are not a JSON object."""
    names: list[object] = []
    for index, part in list(self.tool_call_parts.items()):
      if part.function_call and self._has_malformed_arguments(index):
        names.append(part.function_call.name)
        del self.tool_call_parts[index]
    return names

  def _has_malformed_arguments(self, index: int) -> bool:
    """Whether streamed arguments fail to parse or merge into a JSON object."""
    arguments = ''.join(self._tool_call_deltas.get(index, []))
    if not arguments:
      return False
    try:
      return not isinstance(_json_utils.safe_json_loads(arguments), dict)
    except ValueError:
      merged_args, all_deltas_merged = self._merge_tool_call_deltas(index)
      return not all_deltas_merged or not merged_args

  def _merge_tool_call_deltas(self, index: int) -> tuple[dict[str, Any], bool]:
    """Merges per-delta JSON objects; the flag is False if any delta is bad."""
    merged_args: dict[str, Any] = {}
    all_deltas_merged = True
    for delta in self._tool_call_deltas.get(index, []):
      if not delta.strip():
        continue
      try:
        parsed_delta = _json_utils.safe_json_loads(
            delta, context=f'tool call arguments: {delta}'
        )
      except ValueError:
        logger.warning('Failed to parse individual delta as JSON: %s', delta)
        all_deltas_merged = False
        continue
      if isinstance(parsed_delta, dict):
        merged_args.update(parsed_delta)
      else:
        logger.warning('Parsed delta is not a dict: %s', parsed_delta)
        all_deltas_merged = False
    return merged_args, all_deltas_merged

  def _map_finish_reason(self, reason: str | None) -> types.FinishReason:
    if reason == 'stop':
      return types.FinishReason.STOP
    if reason == 'length':
      return types.FinishReason.MAX_TOKENS
    if reason == 'tool_calls':
      return types.FinishReason.STOP
    if reason == 'content_filter':
      return types.FinishReason.SAFETY
    return types.FinishReason.FINISH_REASON_UNSPECIFIED

  def _accumulate_logprobs(self, logprobs_chunk: dict[str, Any]) -> None:
    """Accumulates logprobs from a chunk."""
    if not self.logprobs:
      self.logprobs = {'content': [], 'refusal': []}

    if 'content' in logprobs_chunk and logprobs_chunk['content']:
      if 'content' not in self.logprobs:
        self.logprobs['content'] = []
      self.logprobs['content'].extend(logprobs_chunk['content'])

    if 'refusal' in logprobs_chunk and logprobs_chunk['refusal']:
      if 'refusal' not in self.logprobs:
        self.logprobs['refusal'] = []
      self.logprobs['refusal'].extend(logprobs_chunk['refusal'])

  def _accumulate_content(self, choice: dict[str, Any]) -> str:
    """Processes a message or delta chunk to accumulate content and refusals.

    This method extracts 'content' and 'refusal' from the chunk, updates the
    accumulated state (self.content_parts), and returns the text content for
    this chunk (handling prefixes and newlines if it's a refusal).

    Args:
      choice: A dictionary representing a message choice or a streaming delta.

    Returns:
      The text content to be appended or yielded for this chunk.
    """
    content = choice.get('content', '')
    refusal = choice.get('refusal', '')

    if content and self._refusal_started:
      logging.warning(
          'Received content after refusal has started. Dropping content.'
      )
      content = ''

    chunk_text = ''
    if content:
      chunk_text += content

    if refusal and not self._refusal_started:
      self._refusal_started = True
      if self.content_parts or chunk_text:
        chunk_text += '\n'
      chunk_text += _REFUSAL_PREFIX

    if refusal:
      chunk_text += refusal

    if chunk_text:
      self.content_parts += chunk_text

    return chunk_text

  def _add_chat_completion_chunk_delta(
      self, delta: dict[str, Any]
  ) -> tuple[list[types.Part], str]:
    """Adds a chunk delta from a streaming chat completions response.

    This method processes a single delta chunk from a streaming chat completions
    response, accumulating partial content and tool calls.

    Args:
      delta: A dictionary representing a single delta from the streaming chat
        completions API.

    Returns:
      A tuple containing:
        - A list of `types.Part` objects representing the content and tool calls
          in this chunk.
        - The role associated with the message.
    """
    parts = []
    for tool_call in delta.get('tool_calls', []):
      chunk_part = self._upsert_tool_call(tool_call, is_streaming=True)
      parts.append(chunk_part)
    merged_content = self._accumulate_content(delta)
    if merged_content:
      parts.append(types.Part.from_text(text=merged_content))

    self._get_or_create_role(delta.get('role', 'model'))
    return parts, self.role

  def _add_chat_completion_message(
      self, message: dict[str, Any]
  ) -> tuple[list[types.Part], str]:
    """Adds a complete chat completion message to the accumulator.

    This method processes a single message from a non-streaming chat completions
    response, extracting and accumulating content and tool calls.

    Args:
      message: A dictionary representing a single message from the chat
        completions API.

    Returns:
      A tuple containing:
        - A list of `types.Part` objects representing the content and tool calls
          in this message.
        - The role associated with the message.
    """
    for tool_call in message.get('tool_calls', []):
      self._upsert_tool_call(tool_call)
    function_call = message.get('function_call')
    if function_call:
      # function_call is a single tool call and does not have an id.
      self._upsert_tool_call({
          'type': 'function',
          'function': function_call,
      })
    self._accumulate_content(message)

    self._get_or_create_role(message.get('role', 'model'))
    return self._get_content_parts(), self.role

  def _get_content_parts(self) -> list[types.Part]:
    """Returns the content parts from the accumulated response."""
    parts = []
    if self.content_parts:
      parts.append(types.Part.from_text(text=self.content_parts))
    sorted_indices = sorted(self.tool_call_parts.keys())
    for index in sorted_indices:
      part = self.tool_call_parts[index]
      if part.function_call and not part.function_call.args:
        accumulated_args = ''.join(self._tool_call_deltas.get(index, []))
        if accumulated_args:
          try:
            part.function_call.args = _json_utils.safe_json_loads(
                accumulated_args,
                context=f'tool call arguments: {accumulated_args}',
            )
          except ValueError:
            # Fallback: try parsing individual deltas and merging them
            merged_args, all_deltas_merged = self._merge_tool_call_deltas(index)
            if not all_deltas_merged or not merged_args:
              raise
            part.function_call.args = merged_args
      parts.append(part)
    return parts

  def _infer_tool_call_index(
      self, tool_call: dict[str, Any], is_streaming: bool
  ) -> int:
    """Picks the slot of a tool call that arrives without an index.

    A complete call (non-streaming, or a streamed call that opens with a new
    id or a function name) gets a new slot. A streamed fragment that carries
    neither continues the call resolved last.
    """
    next_index = len(self.tool_call_parts)
    if not is_streaming:
      return next_index
    tool_call_id = tool_call.get('id')
    if tool_call_id:
      for index, part in self.tool_call_parts.items():
        if part.function_call and part.function_call.id == tool_call_id:
          return index
      return next_index
    if tool_call.get('function', {}).get('name'):
      return next_index
    if self._last_tool_call_index is not None:
      return self._last_tool_call_index
    return max(self.tool_call_parts, default=0)

  def _upsert_tool_call(
      self, tool_call: dict[str, Any], is_streaming: bool = False
  ) -> types.Part:
    """Upserts a tool call into the accumulated tool call parts.

    This method handles partial tool call chunks in streaming responses by
    updating existing tool call parts or creating new ones.

    Args:
      tool_call: A dictionary representing a tool call or a delta of a tool call
        from the chat completions API.
      is_streaming: Whether this is a streaming response chunk.

    Returns:
      A `types.Part` object representing the updated or newly created tool call.
    """
    index = tool_call.get('index')
    if index is None:
      index = self._infer_tool_call_index(tool_call, is_streaming)
    self._last_tool_call_index = index

    if index not in self.tool_call_parts:
      self.tool_call_parts[index] = types.Part(
          function_call=types.FunctionCall()
      )
    part = self.tool_call_parts[index]
    chunk_part = types.Part(function_call=types.FunctionCall())
    function_call = part.function_call
    chunk_function_call = chunk_part.function_call
    if function_call is None or chunk_function_call is None:
      raise RuntimeError('Tool-call parts must contain a function call.')
    call_type = tool_call.get('type')
    # TODO: Add support for 'custom' type.
    if call_type is not None and call_type != 'function':
      raise ValueError(
          f'Unsupported tool_call type: {call_type} in call {tool_call}'
      )
    func = tool_call.get('function', {})
    args_delta = func.get('arguments', '')
    if is_streaming:
      chunk_function_call.will_continue = True
      if args_delta:
        self._tool_call_deltas.setdefault(index, []).append(args_delta)
        tracker = self._tool_call_trackers.setdefault(
            index, streaming_utils._JsonPathTracker()
        )
        partial_args = tracker.handle_chunk(args_delta)
        chunk_function_call.partial_args = partial_args or None
    else:
      if args_delta:
        args = _json_utils.safe_json_loads(
            args_delta, context=f'tool call arguments: {args_delta}'
        )
        chunk_function_call.args = args
        if not function_call.args:
          function_call.args = dict(args)
        else:
          function_call.args.update(args)

    func_name = func.get('name')
    if func_name:
      function_call.name = func_name
    tool_call_id = tool_call.get('id')
    if tool_call_id:
      function_call.id = tool_call_id

    chunk_function_call.id = function_call.id
    chunk_function_call.name = function_call.name

    # Add support for gemini's thought_signature.
    thought_signature = (
        tool_call.get('extra_content', {})
        .get('google', {})
        .get('thought_signature', '')
    )
    if thought_signature:
      if isinstance(thought_signature, str):
        thought_signature = base64.b64decode(thought_signature)
      part.thought_signature = thought_signature
      chunk_part.thought_signature = thought_signature
    return chunk_part

  def _get_or_create_role(self, role: str = '') -> str:
    if self.role:
      return self.role
    if role == 'assistant':
      role = 'model'
    self.role = role
    return self.role
