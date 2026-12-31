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

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import copy
from functools import cached_property
import logging
import os
from typing import Any
from typing import AsyncGenerator
from typing import AsyncIterator
from typing import cast
from typing import TYPE_CHECKING

from google.genai import types
from google.genai.errors import ClientError
from pydantic import ConfigDict
from pydantic import Field
from typing_extensions import override

from google import genai

from ..utils._event_loop_cache import PerLoopCachedProperty
from ..utils._gcp_metadata import _get_enterprise_setting
from ..utils._gcp_metadata import get_gcp_client_defaults
from ..utils._genai_api_version import default_gemini_api_version as _default_gemini_api_version
from ..utils._genai_api_version import explicit_gemini_api_version as _explicit_gemini_api_version
from ..utils._genai_api_version import GEMINI_API_VERSION as _GEMINI_API_VERSION
from ..utils._genai_api_version import normalize_base_url_and_api_version as _normalize_base_url_and_api_version
from ..utils._genai_api_version import with_default_api_version as _with_default_api_version
from ..utils._google_client_headers import get_tracking_headers
from ..utils._google_client_headers import merge_tracking_headers
from ..utils._google_client_headers import merge_tracking_http_options
from ..utils._model_name_utils import is_gemini_major_or_newer as _is_gemini_major_or_newer
from ..utils.context_utils import Aclosing
from ..utils.model_name_utils import extract_model_name as _extract_model_name
from ..utils.streaming_utils import StreamingResponseAggregator
from ..utils.variant_utils import GoogleLLMVariant
from ._capabilities import gemini_output_schema_and_tools
from ._capabilities import LlmCapabilities
from .base_llm import BaseLlm
from .base_llm_connection import BaseLlmConnection
from .cache_metadata import CacheMetadata
from .gemini_llm_connection import GeminiLlmConnection
from .llm_response import LlmResponse

if TYPE_CHECKING:
  from google.genai import Client

  from .gemini_context_cache_manager import GeminiContextCacheManager
  from .llm_request import LlmRequest

logger = logging.getLogger('google_adk.' + __name__)

_NEW_LINE = '\n'
_EXCLUDED_PART_FIELD = {'inline_data': {'data'}}
_API_VERSION_ENV_VARIABLE_NAME = 'GOOGLE_GENAI_API_VERSION'
_INTERNAL_GROUNDING_TOOL_FIELDS = frozenset({
    'retrieval',
    'google_search',
    'google_search_retrieval',
    'enterprise_web_search',
    'google_maps',
    'url_context',
    'file_search',
    'parallel_ai_search',
    'exa_ai_search',
})


_RESOURCE_EXHAUSTED_POSSIBLE_FIX_MESSAGE = """
On how to mitigate this issue, please refer to:

https://google.github.io/adk-docs/agents/models/google-gemini/#error-code-429-resource_exhausted
"""


class _ResourceExhaustedError(ClientError):
  """Represents a resources exhausted error received from the Model."""

  def __init__(
      self,
      client_error: ClientError,
  ):
    super().__init__(
        code=client_error.code,
        response_json=client_error.details,
        response=client_error.response,
    )

  def __str__(self) -> str:
    # We don't get override the actual message on ClientError, so we override
    # this method instead. This will ensure that when the exception is
    # stringified (for either publishing the exception on console or to logs)
    # we put in the required details for the developer.
    base_message = super().__str__()
    return f'{_RESOURCE_EXHAUSTED_POSSIBLE_FIX_MESSAGE}\n\n{base_message}'


class Gemini(BaseLlm):
  """Integration for Gemini models.

  Attributes:
    model: The name of the Gemini model.
    use_interactions_api: Whether to use the interactions API for model
      invocation.

  Customizing the underlying Client:
    To set ``google.genai.Client`` options ADK doesn't expose as fields
    directly (location, project, credentials, http_options, etc.), pass them
    in ``client_kwargs``::

        from google.adk.models import Gemini

        agent = Agent(
            model=Gemini(
                model="gemini-3-pro-preview",
                client_kwargs={"enterprise": True, "location": "global"},
            )
        )

    They are applied to every client this model builds, so the client stays
    one per event loop. Overriding the ``api_client`` property instead pins a
    single client to the model for its lifetime, which reaches into a closed
    loop as soon as a second loop uses the model.
  """

  # Pydantic exempts functools.cached_property by module name rather than by
  # type, so the descriptor behind the per-loop clients has to be named here to
  # be read as a descriptor rather than as an undeclared field.
  model_config = ConfigDict(ignored_types=(PerLoopCachedProperty,))

  model: str = 'gemini-2.5-flash'

  client: genai.Client | None = Field(default=None, exclude=True)
  """An optional pre-configured google-genai Client.

  When provided, this client will be used for all API calls instead of
  constructing a new one from environment variables or other attributes. For a
  Gemini Developer API client using the SDK default API version
  (``is_default_api_version is True``), ADK sends ``v1beta`` (or this model's
  configured ``api_version``) per request without mutating the client.
  """

  client_kwargs: dict[str, Any] | None = Field(
      default=None, exclude=True, repr=False
  )
  """Extra arguments to pass to the google.genai.Client constructor."""

  base_url: str | None = None
  """The base URL for the AI platform service endpoint."""

  api_version: str | None = None
  """The API version to use for the AI platform service endpoint.

  For the Vertex AI backend the google-genai SDK defaults to ``v1beta1``, which
  exposes the latest preview features. Production deployments that require a
  stable, SLA-eligible endpoint can set this to ``v1`` to use the GA Vertex AI
  API. When unset, the ``GOOGLE_GENAI_API_VERSION`` environment variable is
  consulted, and finally the Gemini API uses ``v1beta`` and Vertex AI the SDK's
  own default.

  An API version embedded in the ``base_url`` path (e.g. a trailing ``/v1``)
  takes precedence over this field. For a caller-supplied Gemini Developer API
  client using the SDK default API version, this field also overrides the
  per-request ``v1beta`` fallback across content generation, Live sessions,
  context caching, TTS, STT, and Interactions.

  Sample:
  ```python
  from google.adk.models import Gemini

  agent = Agent(model=Gemini(model="gemini-2.5-pro", api_version="v1"))
  ```
  """

  speech_config: types.SpeechConfig | None = None

  use_interactions_api: bool = False
  """Whether to use the interactions API for model invocation.

  When enabled, uses the interactions API (client.aio.interactions.create())
  instead of the traditional generate_content API. The interactions API
  provides stateful conversation capabilities, allowing you to chain
  interactions using previous_interaction_id instead of sending full history.
  The response format will be converted to match the existing LlmResponse
  structure for compatibility.

  Sample:
  ```python
  agent = Agent(
    model=Gemini(use_interactions_api=True)
  )
  ```
  """

  retry_options: types.HttpRetryOptions | None = None
  """Allow Gemini to retry failed responses.

  Sample:
  ```python
  from google.genai import types

  # ...

  agent = Agent(
    model=Gemini(
      retry_options=types.HttpRetryOptions(initial_delay=1, attempts=2),
    )
  )
  ```
  """

  @classmethod
  @override
  def supported_models(cls) -> list[str]:
    """Provides the list of supported models.

    Returns:
      A list of supported models.
    """

    return [
        r'gemini-.*',
        # Gemma 4+ works natively with Gemini (no workarounds needed).
        r'gemma-4.*',
        # model optimizer pattern
        r'model-optimizer-.*',
        # fine-tuned vertex endpoint pattern
        r'projects\/.+\/locations\/.+\/endpoints\/.+',
        # vertex gemini long name
        r'projects\/.+\/locations\/.+\/publishers\/google\/models\/gemini.+',
    ]

  @classmethod
  @override
  def _supports_dynamic_instruction_routing_for_model(
      cls, model: str
  ) -> bool | None:
    del model
    if (
        cls._supports_dynamic_instruction_routing
        is Gemini._supports_dynamic_instruction_routing
    ):
      default = cls.model_fields['use_interactions_api'].default
      return not default if isinstance(default, bool) else None
    return None

  @override
  def _supports_dynamic_instruction_routing(self) -> bool:
    return not self.use_interactions_api

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    """Sends a request to the Gemini model.

    Args:
      llm_request: LlmRequest, the request to send to the Gemini model.
      stream: bool = False, whether to do streaming call.

    Yields:
      LlmResponse: The model response.
    """
    await self._preprocess_request(llm_request)
    self._maybe_append_user_content(llm_request)
    model = llm_request.model
    if model is None:
      raise ValueError('Gemini requests require a model name.')

    default_api_version = _default_gemini_api_version(self.api_client)
    resolved_api_version = self._explicit_api_version() or default_api_version
    if (
        resolved_api_version
        and llm_request.config
        and (
            llm_request.config.http_options is None
            or llm_request.config.http_options.api_version is None
        )
    ):
      if llm_request.config.http_options is None:
        llm_request.config.http_options = types.HttpOptions()
      llm_request.config.http_options.api_version = resolved_api_version

    # Handle context caching if configured
    cache_metadata = None
    cache_manager = None
    uncached_contents = llm_request.contents
    uncached_config = llm_request.config
    if llm_request.cache_config and not self.use_interactions_api:
      from ..telemetry.tracing import tracer
      from .gemini_context_cache_manager import GeminiContextCacheManager

      with tracer.start_as_current_span('handle_context_caching') as span:
        cache_api_version = (
            llm_request.config.http_options.api_version
            if default_api_version is not None
            and llm_request.config
            and llm_request.config.http_options is not None
            else None
        )
        cache_manager = GeminiContextCacheManager(
            self.api_client, api_version=cache_api_version
        )
        if uncached_config:
          # Applying a cache strips fields from the config, so keep a copy.
          uncached_config = uncached_config.model_copy()
        cache_metadata = await cache_manager.handle_context_caching(llm_request)
        if cache_metadata:
          if cache_metadata.cache_name:
            span.set_attribute('cache_action', 'active_cache')
            span.set_attribute('cache_name', cache_metadata.cache_name)
          else:
            span.set_attribute('cache_action', 'fingerprint_only')

    logger.info(
        'Sending out request, model: %s, backend: %s, stream: %s',
        llm_request.model,
        self._api_backend,
        stream,
    )

    # Always add tracking headers to custom headers given it will override
    # the headers set in the api client constructor to avoid tracking headers
    # being dropped if user provides custom headers or overrides the api client.
    if llm_request.config:
      if not llm_request.config.http_options:
        llm_request.config.http_options = types.HttpOptions()
      llm_request.config.http_options.headers = merge_tracking_headers(
          llm_request.config.http_options.headers or {},
          exclude_runtime_tag=self._exclude_runtime_tag(),
      )

    has_yielded = False
    try:
      async with Aclosing(
          self._send_request_once(
              llm_request, model, stream, cache_manager, cache_metadata
          )
      ) as agen:
        async for llm_response in agen:
          has_yielded = True
          yield llm_response
      return
    except ClientError as ce:
      # Only a cache that ADK created can be left out: the request still holds
      # everything in it. A cache the user created may hold more.
      if (
          has_yielded
          or cache_metadata is None
          or cache_metadata.cache_name is None
          or cache_metadata.created_at is None
      ):
        raise
      from .gemini_context_cache_manager import is_missing_cache_error

      if not is_missing_cache_error(ce):
        raise
      logger.warning(
          'Context cache %s no longer exists; sending the request without it.',
          cache_metadata.cache_name,
      )

    # The session still names the lost cache, so every later request would fail
    # until its TTL passes. Answer without the cache, and report metadata that
    # no longer names it, which lets the next request create a new one.
    http_options = llm_request.config.http_options
    llm_request.contents = uncached_contents
    llm_request.config = uncached_config
    llm_request.config.http_options = http_options
    llm_request.config.cached_content = None
    async with Aclosing(
        self._send_request_once(
            llm_request,
            model,
            stream,
            cache_manager,
            CacheMetadata(
                fingerprint=cache_metadata.fingerprint,
                contents_count=cache_metadata.contents_count,
            ),
        )
    ) as agen:
      async for llm_response in agen:
        yield llm_response

  async def _send_request_once(
      self,
      llm_request: LlmRequest,
      model: str,
      stream: bool,
      cache_manager: GeminiContextCacheManager | None,
      cache_metadata: CacheMetadata | None,
  ) -> AsyncGenerator[LlmResponse, None]:
    """Sends a prepared request once and yields its responses."""
    try:
      # Use interactions API if enabled
      if self.use_interactions_api:
        async for llm_response in self._generate_content_via_interactions(
            llm_request, stream
        ):
          yield llm_response
        return

      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(_build_request_log(llm_request))

      from ..telemetry._genai_instrumentor import maybe_without_genai_instrumentation

      api_models = self.api_client.aio.models

      if stream:
        responses = await maybe_without_genai_instrumentation(
            api_models.generate_content_stream
        )(
            model=model,
            contents=cast(list[types.ContentUnion], llm_request.contents),
            config=llm_request.config,
        )

        # for sse, similar as bidi (see receive method in
        # gemini_llm_connection.py), we need to mark those text content as
        # partial and after all partial contents are sent, we send an
        # accumulated event which contains all the previous partial content. The
        # only difference is bidi rely on complete_turn flag to detect end while
        # sse depends on finish_reason.
        aggregator = StreamingResponseAggregator()
        multiple_candidates_logged = False
        last_usage_metadata = None
        # genai implements generate_content_stream as an async generator.
        response_stream = cast(
            AsyncGenerator[types.GenerateContentResponse, None], responses
        )
        async with Aclosing(response_stream) as agen:
          async for response in agen:
            if logger.isEnabledFor(logging.DEBUG):
              logger.debug(_build_response_log(response))
            if response.usage_metadata:
              last_usage_metadata = response.usage_metadata
            if (
                not multiple_candidates_logged
                and response.candidates
                and (
                    len(response.candidates) > 1
                    or any(c.index for c in response.candidates)
                )
            ):
              multiple_candidates_logged = True
              logger.error(
                  'Multiple candidates found in streaming response but only the'
                  ' first one will be used.'
              )
            if response.candidates:
              response.candidates = [
                  c for c in response.candidates if not c.index
              ]
              if not response.candidates:
                continue
            async with Aclosing(
                aggregator.process_response(response)
            ) as aggregator_gen:
              async for llm_response in aggregator_gen:
                yield llm_response
        if (close_result := aggregator.close()) is not None:
          if last_usage_metadata:
            close_result.usage_metadata = last_usage_metadata
          # Populate cache metadata in the final aggregated response for
          # streaming
          if cache_metadata and cache_manager is not None:
            cache_manager.populate_cache_metadata_in_response(
                close_result, cache_metadata
            )
          yield close_result

      else:
        response = await maybe_without_genai_instrumentation(
            api_models.generate_content
        )(
            model=model,
            contents=cast(list[types.ContentUnion], llm_request.contents),
            config=llm_request.config,
        )
        logger.info('Response received from the model.')
        if logger.isEnabledFor(logging.DEBUG):
          logger.debug(_build_response_log(response))

        if response.candidates and len(response.candidates) > 1:
          logger.error(
              'Multiple candidates found in response but only the first one'
              ' will be used.'
          )

        llm_response = LlmResponse.create(response)
        if cache_metadata and cache_manager is not None:
          cache_manager.populate_cache_metadata_in_response(
              llm_response, cache_metadata
          )
        yield llm_response
    except ClientError as ce:
      if ce.code == 429:
        # We expect running into a Resource Exhausted error to be a common
        # client error that developers would run into. We enhance the messaging
        # with possible fixes to this issue.
        raise _ResourceExhaustedError(ce) from ce

      raise ce

  async def _generate_content_via_interactions(
      self,
      llm_request: LlmRequest,
      stream: bool,
  ) -> AsyncGenerator[LlmResponse, None]:
    """Generate content using the interactions API.

    The interactions API provides stateful conversation capabilities. When
    previous_interaction_id is set in the request, the API chains interactions
    instead of requiring full conversation history.

    Note: Context caching is not used with the Interactions API since it
    maintains conversation state via previous_interaction_id.

    Args:
      llm_request: The LLM request to send.
      stream: Whether to stream the response.

    Yields:
      LlmResponse objects converted from interaction responses.
    """
    from .interactions_utils import generate_content_via_interactions

    async for llm_response in generate_content_via_interactions(
        api_client=self.api_client,
        llm_request=llm_request,
        stream=stream,
        service_tier=llm_request.service_tier,
        exclude_runtime_tag=self._exclude_runtime_tag(),
    ):
      yield llm_response

  @property
  @override
  def capabilities(self) -> LlmCapabilities:
    # Declared here rather than inherited from BaseLlm: the base implementation
    # is a deprecated fallback that warns and will be removed, whereas this is
    # Gemini's permanent self-report.
    return LlmCapabilities(
        output_schema_and_tools=gemini_output_schema_and_tools(self.model),
    )

  @PerLoopCachedProperty
  def api_client(self) -> Client:
    """Provides the api client.

    Returns:
      The api client.
    """
    if self.client:
      return self.client

    from google.genai import Client

    base_url, api_version = self._base_url_and_api_version
    if api_version is None:
      api_version = self._configured_api_version()
    kwargs_for_http_options: dict[str, Any] = {
        'headers': self._tracking_headers(),
        'retry_options': self.retry_options,
        'base_url': base_url,
    }
    if api_version:
      kwargs_for_http_options['api_version'] = api_version
    adk_http_options = types.HttpOptions(**kwargs_for_http_options)

    kwargs: dict[str, Any] = {'http_options': adk_http_options}
    if self.model.startswith('projects/'):
      kwargs['enterprise'] = True

    client_kwargs = getattr(self, 'client_kwargs', None)
    if not self.model.startswith('projects/'):
      kwargs.update(get_gcp_client_defaults(client_kwargs))
    if client_kwargs:
      kwargs.update(client_kwargs)
    if api_version is None and not _get_enterprise_setting(kwargs):
      adk_http_options.api_version = _GEMINI_API_VERSION
    kwargs['http_options'] = self._with_adk_http_options(
        kwargs['http_options'], adk_http_options
    )

    return Client(**kwargs)

  @cached_property
  def _api_backend(self) -> GoogleLLMVariant:
    return (
        GoogleLLMVariant.VERTEX_AI
        if self.api_client.vertexai
        else GoogleLLMVariant.GEMINI_API
    )

  def _exclude_runtime_tag(self) -> bool:
    """Returns whether tracking headers must leave out the hosting runtime tag.

    Subclasses whose requests go to a non-Google endpoint return True.
    """
    return False

  def _tracking_headers(self) -> dict[str, str]:
    return get_tracking_headers(exclude_runtime_tag=self._exclude_runtime_tag())

  def _configured_api_version(self) -> str | None:
    """Returns the explicitly configured API version, if any.

    Resolution order:
      1. The ``api_version`` field set on this instance.
      2. The ``GOOGLE_GENAI_API_VERSION`` environment variable. Its ``beta``
         value asks for each backend's beta version, which is what an unset
         version gets, so it counts as unset.

    Returns ``None`` when neither is set.
    """
    if self.api_version:
      return self.api_version
    env_api_version = os.environ.get(_API_VERSION_ENV_VARIABLE_NAME)
    if env_api_version == 'beta':
      return None
    return env_api_version or None

  @cached_property
  def _base_url_and_api_version(self) -> tuple[str | None, str | None]:
    return _normalize_base_url_and_api_version(self.base_url)

  def _explicit_api_version(self) -> str | None:
    return _explicit_gemini_api_version(self.base_url, self.api_version)

  @cached_property
  def _live_api_version(self) -> str:
    _, api_version = self._base_url_and_api_version
    if api_version:
      return api_version
    if self._api_backend == GoogleLLMVariant.VERTEX_AI:
      # use beta version for vertex api
      return 'v1beta1'
    else:
      # use v1alpha for using API KEY from Google AI Studio
      return 'v1alpha'

  @PerLoopCachedProperty
  def _live_api_client(self) -> Client:
    if self.client:
      return self.client

    from google.genai import Client

    base_url, _ = self._base_url_and_api_version

    adk_http_options = types.HttpOptions(
        headers=self._tracking_headers(),
        api_version=self._live_api_version,
        base_url=base_url,
    )
    kwargs: dict[str, Any] = {'http_options': adk_http_options}
    if self.model.startswith('projects/'):
      kwargs['enterprise'] = True

    client_kwargs = getattr(self, 'client_kwargs', None)
    if not self.model.startswith('projects/'):
      kwargs.update(get_gcp_client_defaults(client_kwargs))
    if client_kwargs:
      kwargs.update(client_kwargs)
    kwargs['http_options'] = self._with_adk_http_options(
        kwargs['http_options'], adk_http_options
    )

    return Client(**kwargs)

  def _with_adk_http_options(
      self,
      http_options: types.HttpOptionsOrDict | None,
      adk_http_options: types.HttpOptions,
  ) -> types.HttpOptions:
    """Returns a copy of http_options with ADK's options merged in.

    ``client_kwargs['http_options']`` replaces the http_options ADK builds as a
    whole, so ADK's tracking headers are merged back in afterwards, and ADK's
    ``api_version``, ``base_url`` and ``retry_options`` fill the fields the
    caller left unset. Fields the caller set win.

    Args:
      http_options: The http_options the client is about to be built with.
      adk_http_options: The http_options ADK built for the client.

    Returns:
      A copy of http_options with ADK's options merged in.
    """
    if http_options is None:
      http_options = types.HttpOptions()
    elif isinstance(http_options, dict):
      http_options = types.HttpOptions.model_validate(http_options)
    else:
      http_options = http_options.model_copy()
    for field in ('api_version', 'base_url', 'retry_options'):
      if getattr(http_options, field) is None:
        setattr(http_options, field, getattr(adk_http_options, field))
    http_options.headers = merge_tracking_headers(
        http_options.headers or {},
        exclude_runtime_tag=self._exclude_runtime_tag(),
    )
    return http_options

  @contextlib.asynccontextmanager
  async def connect(
      self, llm_request: LlmRequest
  ) -> AsyncIterator[BaseLlmConnection]:
    """Connects to the Gemini model and returns an llm connection.

    Args:
      llm_request: LlmRequest, the request to send to the Gemini model.

    Yields:
      BaseLlmConnection, the connection to the Gemini model.
    """
    if self.speech_config is not None:
      llm_request.live_connect_config.speech_config = self.speech_config

    # Assigned unconditionally. With no system instruction the previous
    # behavior still sent Content(role='system', parts=[Part()]); skipping the
    # assignment changes what goes on the wire for every live connect.
    llm_request.live_connect_config.system_instruction = types.Content(
        role='system',
        parts=[
            types.Part.from_text(
                text=cast(str, llm_request.config.system_instruction)
            )
        ],
    )

    logger.info(
        'Trying to connect to live model: %s with api backend: %s',
        llm_request.model,
        self._api_backend,
    )

    if (
        llm_request.live_connect_config.session_resumption
        and llm_request.live_connect_config.session_resumption.transparent
    ):
      logger.debug(
          'session resumption config: %s',
          llm_request.live_connect_config.session_resumption,
      )

      if self._api_backend == GoogleLLMVariant.GEMINI_API:
        raise ValueError(
            'Transparent session resumption is only supported for Vertex AI'
            ' backend. Please use Vertex AI backend.'
        )
    llm_request.live_connect_config.tools = llm_request.config.tools
    if llm_request.config.thinking_config is not None:
      llm_request.live_connect_config.thinking_config = (
          llm_request.config.thinking_config
      )
    # Safety settings are configured via LlmAgent.generate_content_config, which
    # only populates llm_request.config. Forward them so live runs honor the
    # same safety configuration as non-live runs. An explicitly provided
    # live_connect_config value takes precedence.
    if (
        llm_request.config.safety_settings is not None
        and llm_request.live_connect_config.safety_settings is None
    ):
      llm_request.live_connect_config.safety_settings = (
          llm_request.config.safety_settings
      )
    logger.debug(
        'Connecting to live with model: %s, contents: %d, response modalities:'
        ' %s',
        llm_request.model,
        len(llm_request.contents or []),
        llm_request.live_connect_config.response_modalities,
    )
    if logger.isEnabledFor(logging.DEBUG):
      # Excludes http_options for the same reason as _build_request_log.
      logger.debug(
          'Live connect config: %s',
          llm_request.live_connect_config.model_dump(
              exclude_none=True, exclude={'http_options': True}
          ),
      )
    model = llm_request.model
    if model is None:
      raise ValueError('Live Gemini requests require a model name.')
    live_connect_config = llm_request.live_connect_config
    live_api_client = self._live_api_client
    # ADK adds its tracking headers only to clients it builds, so a
    # caller-supplied client lacks them. Caller http_options headers replace
    # the client's headers of the same name, which would drop ADK's tags, so
    # those need them merged in too.
    if self.client is not None or live_connect_config.http_options is not None:
      request_api_version = _default_gemini_api_version(
          live_api_client,
          explicit_api_version=self._explicit_api_version(),
      )
      http_options = live_connect_config.http_options
      merged_http_options = merge_tracking_http_options(
          http_options.model_copy() if http_options else None,
          exclude_runtime_tag=self._exclude_runtime_tag(),
      )
      if isinstance(merged_http_options, types.HttpOptions):
        merged_http_options = _with_default_api_version(
            merged_http_options, request_api_version
        )
      live_connect_config = live_connect_config.model_copy(
          update={'http_options': merged_http_options}
      )
    async with live_api_client.aio.live.connect(
        model=model, config=live_connect_config
    ) as live_session:
      yield GeminiLlmConnection(
          live_session,
          api_backend=self._api_backend,
          model_version=model,
      )

  async def _adapt_computer_use_tool(self, llm_request: LlmRequest) -> None:
    """Adapt the google computer use predefined functions to the adk computer use toolset."""

    from ..tools.computer_use.computer_use_toolset import ComputerUseToolset

    async def convert_wait_to_wait_5_seconds(
        wait_func: Callable[..., Any],
    ) -> Callable[..., Any]:
      async def wait_5_seconds(tool_context: Any = None) -> Any:
        return await wait_func(5, tool_context=tool_context)

      return wait_5_seconds

    wait_tool = llm_request.tools_dict.get('wait')
    await ComputerUseToolset.adapt_computer_use_tool(
        'wait',
        convert_wait_to_wait_5_seconds,
        llm_request,
    )
    if wait_tool is not None and 'wait_5_seconds' in llm_request.tools_dict:
      llm_request.tools_dict['wait'] = wait_tool

  async def _preprocess_request(self, llm_request: LlmRequest) -> None:
    from ..tools import load_artifacts_tool  # pylint: disable=import-outside-toplevel

    if self._api_backend == GoogleLLMVariant.GEMINI_API:
      # Using API key from Google AI Studio to call model doesn't support labels.
      if llm_request.config:
        llm_request.config.labels = None
        if (
            not self.use_interactions_api
            and _mixes_server_side_and_function_tools(llm_request.config)
            and not _is_gemini_1_or_2_model(llm_request.model)
        ):
          _enable_server_side_tool_invocations(llm_request.config)

      if llm_request.contents:
        for content in llm_request.contents:
          if not content.parts:
            continue
          for part in content.parts:
            # Create copies to avoid mutating the original objects
            if part.inline_data:
              part.inline_data = copy.copy(part.inline_data)
              _remove_display_name_if_present(part.inline_data)
            if part.file_data:
              part.file_data = copy.copy(part.file_data)
              _remove_display_name_if_present(part.file_data)

    # Initialize config if needed
    if llm_request.config and llm_request.config.tools:
      if not self.use_interactions_api:
        _warn_if_any_mode_with_grounding_only_tools(llm_request.config)
      # Check if computer use is configured
      for tool in llm_request.config.tools:
        if isinstance(tool, types.Tool) and tool.computer_use:
          llm_request.config.system_instruction = None
          await self._adapt_computer_use_tool(llm_request)

    # Sanitize inputs by ensuring unsupported inline types (e.g. DOCX from UI)
    # are converted to plain text using load_artifacts_tool.as_safe_part_for_llm.
    if llm_request.contents:
      for content in llm_request.contents:
        if not content.parts:
          continue
        new_parts = []
        for part in content.parts:
          if part.inline_data:
            # GE inline_data does not preserve filenames, so we pass a dummy
            # 'inline-file' name as a placeholder for
            # as_safe_part_for_llm's required artifact_name argument.
            part = load_artifacts_tool.as_safe_part_for_llm(  # pylint: disable=protected-access
                part, 'inline-file'
            )
          new_parts.append(part)
        content.parts = new_parts


def _build_function_declaration_log(
    func_decl: types.FunctionDeclaration,
) -> str:
  param_str = '{}'
  if func_decl.parameters and func_decl.parameters.properties:
    param_str = str({
        k: v.model_dump(exclude_none=True)
        for k, v in func_decl.parameters.properties.items()
    })
  elif func_decl.parameters_json_schema:
    param_str = str(func_decl.parameters_json_schema)

  return_str = ''
  if func_decl.response:
    return_str = '-> ' + str(func_decl.response.model_dump(exclude_none=True))
  elif func_decl.response_json_schema:
    return_str = '-> ' + str(func_decl.response_json_schema)

  return f'{func_decl.name}: {param_str} {return_str}'


def _build_request_log(req: LlmRequest) -> str:
  # Find which tool contains function_declarations
  function_decls: list[types.FunctionDeclaration] = []
  function_decl_tool_index: int | None = None

  if req.config.tools:
    for idx, tool in enumerate(req.config.tools):
      if not isinstance(tool, types.Tool):
        continue
      if tool.function_declarations:
        function_decls = tool.function_declarations
        function_decl_tool_index = idx
        break

  function_logs = (
      [
          _build_function_declaration_log(func_decl)
          for func_decl in function_decls
      ]
      if function_decls
      else []
  )
  contents_logs = [
      content.model_dump_json(
          exclude_none=True,
          exclude={
              'parts': {
                  i: _EXCLUDED_PART_FIELD
                  for i in range(len(content.parts or []))
              }
          },
      )
      for content in req.contents
  ]

  # Build exclusion dict for config logging
  tools_exclusion = (
      {function_decl_tool_index: {'function_declarations'}}
      if function_decl_tool_index is not None
      else True
  )

  try:
    config_log = str(
        req.config.model_dump(
            exclude_none=True,
            exclude={
                'system_instruction': True,
                'tools': tools_exclusion if req.config.tools else True,
                # `http_options` is excluded whole, not field by field.
                # `headers` commonly holds an Authorization bearer token,
                # `extra_body` and the `*client_args` passthroughs can hold
                # auth material, and `base_url` carries the credential
                # itself when the caller points at a signed endpoint or an
                # authenticating proxy. Naming the sensitive fields instead
                # would also start logging every field the genai SDK adds
                # later. The live path excludes it the same way; the trace
                # spans built in telemetry/tracing.py still name the fields
                # one by one.
                'http_options': True,
            },
        )
    )
  except Exception:
    # Do not fall back to repr(req.config) here: an unredacted repr would
    # reintroduce the same credential leak this function exists to avoid.
    config_log = '<error building config log>'

  return f"""
LLM Request:
-----------------------------------------------------------
System Instruction:
{req.config.system_instruction}
-----------------------------------------------------------
Config:
{config_log}
-----------------------------------------------------------
Contents:
{_NEW_LINE.join(contents_logs)}
-----------------------------------------------------------
Functions:
{_NEW_LINE.join(function_logs)}
-----------------------------------------------------------
"""


def _build_response_log(resp: types.GenerateContentResponse) -> str:
  function_calls_text = []
  if function_calls := resp.function_calls:
    for func_call in function_calls:
      function_calls_text.append(
          f'name: {func_call.name}, args: {func_call.args}'
      )
  # Avoid accessing resp.text directly: the genai SDK raises a UserWarning
  # whenever .text is accessed on a response that contains non-text parts
  # (e.g. function_call). This floods logs on every tool invocation.
  # Instead, manually join only the text parts from candidates.
  text_parts = []
  # Mimic resp.text behavior exactly but without triggering linter warnings:
  # 1. Only use the first candidate.
  # 2. Exclude thought/reasoning parts.
  if (
      resp.candidates
      and resp.candidates[0].content
      and resp.candidates[0].content.parts
  ):
    for part in resp.candidates[0].content.parts:
      if isinstance(part.text, str):
        if getattr(part, 'thought', False):
          continue
        text_parts.append(part.text)
  text = ''.join(text_parts)
  return f"""
LLM Response:
-----------------------------------------------------------
Text:
{text}
-----------------------------------------------------------
Function calls:
{_NEW_LINE.join(function_calls_text)}
-----------------------------------------------------------
Raw response:
{resp.model_dump_json(exclude_none=True)}
-----------------------------------------------------------
"""


def _mixes_server_side_and_function_tools(
    config: types.GenerateContentConfig,
) -> bool:
  """Whether the config declares both a built-in tool and a function tool."""
  tools = [tool for tool in config.tools or [] if isinstance(tool, types.Tool)]
  return any(tool.function_declarations for tool in tools) and any(
      tool.google_search is not None
      or tool.google_maps is not None
      or tool.url_context is not None
      or tool.file_search is not None
      or tool.code_execution is not None
      for tool in tools
  )


def _enable_server_side_tool_invocations(
    config: types.GenerateContentConfig,
) -> None:
  """Sets tool_config.include_server_side_tool_invocations unless explicit."""
  tool_config = config.tool_config
  if isinstance(tool_config, Mapping):
    if (
        tool_config.get('include_server_side_tool_invocations') is not None
        or tool_config.get('includeServerSideToolInvocations') is not None
    ):
      return
    config.tool_config = {
        **tool_config,
        'include_server_side_tool_invocations': True,
    }
    return
  resolved = tool_config or types.ToolConfig()
  if resolved.include_server_side_tool_invocations is None:
    config.tool_config = resolved.model_copy(
        update={'include_server_side_tool_invocations': True}
    )


def _is_gemini_1_or_2_model(model: str | None) -> bool:
  """Whether the model name is a Gemini name that is not Gemini 3 or later."""
  if not model:
    return False
  model_name = _extract_model_name(model)
  return model_name.startswith('gemini-') and not _is_gemini_major_or_newer(
      model_name, 3
  )


def _remove_display_name_if_present(
    data_obj: types.Blob | types.FileData | None,
) -> None:
  """Sets display_name to None for the Gemini API (non-Vertex) backend.

  This backend does not support the display_name parameter for file uploads,
  so it must be removed to prevent request failures.
  """
  if data_obj and data_obj.display_name:
    data_obj.display_name = None


def _is_internal_grounding_only_tools(tools: Sequence[object]) -> bool:
  """Returns whether every configured tool is a built-in grounding tool."""
  has_grounding_tool = False
  for tool in tools:
    if not isinstance(tool, types.Tool):
      return False
    set_fields = {
        name
        for name in type(tool).model_fields
        if (value := getattr(tool, name, None)) is not None and value != []
    }
    if not set_fields:
      continue
    if not set_fields.issubset(_INTERNAL_GROUNDING_TOOL_FIELDS):
      return False
    has_grounding_tool = True
  return has_grounding_tool


def _get_function_calling_mode(
    config: types.GenerateContentConfig,
) -> object:
  """Extracts function_calling_config.mode from typed or dict tool_config."""
  tool_config = config.tool_config
  if isinstance(tool_config, Mapping):
    fc_config = tool_config.get(
        'function_calling_config', tool_config.get('functionCallingConfig')
    )
  else:
    fc_config = getattr(tool_config, 'function_calling_config', None)
  if isinstance(fc_config, Mapping):
    return fc_config.get('mode')
  return getattr(fc_config, 'mode', None)


def _warn_if_any_mode_with_grounding_only_tools(
    config: types.GenerateContentConfig,
) -> None:
  """Warns when ANY function-calling mode is paired only with grounding."""
  mode = _get_function_calling_mode(config)
  is_any_mode = mode == types.FunctionCallingConfigMode.ANY or (
      isinstance(mode, str)
      and mode.upper() == types.FunctionCallingConfigMode.ANY.value
  )
  if (
      not is_any_mode
      or not config.tools
      or not _is_internal_grounding_only_tools(config.tools)
  ):
    return
  logger.warning(
      'FunctionCallingConfigMode.ANY is configured, but the request only'
      ' contains built-in grounding tools and no function declarations. ANY'
      ' mode forces function calls and can cause built-in grounding loops'
      ' (e.g., TOO_MANY_TOOL_CALLS), empty responses, or missing grounding'
      ' metadata. Use FunctionCallingConfigMode.AUTO (the default) or omit'
      ' function_calling_config (and clear allowed_function_names if set),'
      ' and guide grounding behavior via agent instructions.'
  )
