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

"""Model Armor guardrail plugin.

Screens user input, model output, and tool output with Google Cloud Model Armor
in unary, SSE streaming (``run_async``), and live (``run_live``) modes, through
the ordinary ``before_model_callback``, ``after_model_callback``, and
``after_tool_callback`` seams.

- input reaches ``before_model_callback`` as request content.
- output reaches ``after_model_callback`` as content parts in unary and SSE
  modes, and as an output transcription in live mode. Partial SSE chunks lose
  their visible text and grounding metadata, so only the aggregated response is
  screened and shown.
- tool output reaches ``after_tool_callback`` as the tool result.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from google.api_core.client_options import ClientOptions
from google.api_core.gapic_v1.client_info import ClientInfo
from google.auth.credentials import Credentials
from google.genai import types

from ... import version
from ...agents.callback_context import CallbackContext
from ...models.llm_request import _is_transient_user_content
from ...models.llm_request import LlmRequest
from ...models.llm_response import LlmResponse
from ...plugins.base_plugin import BasePlugin
from ...tools.base_tool import BaseTool
from ...tools.tool_context import ToolContext
from ...utils import _mtls_utils
from ...utils._event_loop_cache import per_loop_value
from ._config import ModelArmorConfig

try:
  from google.cloud import modelarmor_v1 as modelarmor_v1
  from google.cloud.modelarmor_v1 import SanitizationResult
  from google.cloud.modelarmor_v1 import SanitizeModelResponseRequest
  from google.cloud.modelarmor_v1 import SanitizeModelResponseResponse
  from google.cloud.modelarmor_v1 import SanitizeUserPromptRequest
  from google.cloud.modelarmor_v1 import SanitizeUserPromptResponse
except ImportError as e:
  raise ImportError(
      'Model Armor support requires google-cloud-modelarmor. '
      "Install it with: pip install 'google-adk[gcp]'."
  ) from e

logger = logging.getLogger('google_adk.' + __name__)

USER_AGENT = f'adk-model-armor-plugin google-adk/{version.__version__}'

# Model Armor skips filters past 65,536 tokens (~1 token/char worst case).
_MAX_TOOL_OUTPUT_CHARS = 65_536
_TOOL_OUTPUT_CHUNK_OVERLAP_CHARS = 4_096


class ModelArmorPlugin(BasePlugin):
  """A plugin that screens input, output, and tool output with Model Armor."""

  def __init__(
      self,
      *,
      config: ModelArmorConfig,
      name: str = 'model_armor_plugin',
      client: modelarmor_v1.ModelArmorAsyncClient | None = None,
      credentials: Credentials | None = None,
  ):
    """Initializes the Model Armor plugin.

    Args:
      config: The Model Armor configuration.
      name: A unique identifier for this plugin instance.
      client: An optional pre-constructed async client (e.g. for testing). If
        ``None``, one is constructed for each event loop on first use.
      credentials: Optional credentials used when constructing the client. If
        ``None``, Application Default Credentials are used.
    """
    super().__init__(name)
    self._config = config

    self._supplied_client = client
    self._credentials = credentials

    self._location = _shared_template_location(
        config.prompt_template_name,
        config.response_template_name,
        config.tool_output_template_name,
    )

  async def before_model_callback(
      self, *, callback_context: CallbackContext, llm_request: LlmRequest
  ) -> LlmResponse | None:
    """Screens user input text against the configured prompt template."""
    if not self._config.prompt_template_name:
      return None

    content = _latest_user_text_content(llm_request)
    if content is None:
      return None
    text = _content_text(content)
    if not text:
      return None

    try:
      result = await self._sanitize_user_prompt(
          text, self._config.prompt_template_name
      )
    except Exception:  # pylint: disable=broad-except
      logger.exception('Model Armor input screening call failed.')
      return self._handle_screening_failure(self._config.input_blocked_message)

    deidentified_text = self._deidentified_text(result, direction='input')
    if deidentified_text is not None:
      _replace_text_parts(content, deidentified_text)
      return None

    return self._handle_sanitization_result(
        result,
        direction='input',
        blocked_message=self._config.input_blocked_message,
    )

  async def after_model_callback(
      self, *, callback_context: CallbackContext, llm_response: LlmResponse
  ) -> LlmResponse | None:
    """Screens model output text against the configured response template."""
    if not self._config.response_template_name:
      return None

    text = _extract_response_text(llm_response)
    if llm_response.partial and not (
        llm_response.output_transcription
        and llm_response.output_transcription.text
    ):
      if text or llm_response.grounding_metadata:
        return _without_text_and_grounding(llm_response)
      return None

    if not text:
      return None

    try:
      result = await self._sanitize_model_response(
          text, self._config.response_template_name
      )
    except Exception:  # pylint: disable=broad-except
      logger.exception('Model Armor output screening call failed.')
      return self._handle_screening_failure(self._config.output_blocked_message)

    deidentified_text = self._deidentified_text(result, direction='output')
    if deidentified_text is not None:
      return _deidentified_response(llm_response, deidentified_text)

    return self._handle_sanitization_result(
        result,
        direction='output',
        blocked_message=self._config.output_blocked_message,
    )

  @property
  def client(self) -> modelarmor_v1.ModelArmorAsyncClient:
    """Returns the async client for the running event loop.

    A ``grpc.aio`` channel binds to the event loop running when it is created,
    and each synchronous ``Runner.run`` call runs a new loop, so every loop
    gets its own client, constructed on first use.
    """
    if self._supplied_client:
      return self._supplied_client
    clients = self._clients_on_running_loop()
    if not clients:
      clients.append(
          modelarmor_v1.ModelArmorAsyncClient(
              credentials=self._credentials,
              client_info=ClientInfo(user_agent=USER_AGENT),
              client_options=ClientOptions(
                  api_endpoint=_regional_endpoint(self._location)
              ),
          )
      )
    return clients[0]

  def _clients_on_running_loop(
      self,
  ) -> list[modelarmor_v1.ModelArmorAsyncClient]:
    return per_loop_value(self, '_clients_per_loop', list)

  async def _sanitize_user_prompt(
      self, text: str, template_name: str
  ) -> SanitizationResult:
    """Screens user input text using the synchronous API."""
    request = SanitizeUserPromptRequest(
        name=template_name,
        user_prompt_data=modelarmor_v1.DataItem(text=text),
    )
    response: SanitizeUserPromptResponse = (
        await self.client.sanitize_user_prompt(request=request)
    )
    return response.sanitization_result

  async def _sanitize_model_response(
      self, text: str, template_name: str
  ) -> SanitizationResult:
    """Screens model output text using the synchronous API."""
    request = SanitizeModelResponseRequest(
        name=template_name,
        model_response_data=modelarmor_v1.DataItem(text=text),
    )
    response: SanitizeModelResponseResponse = (
        await self.client.sanitize_model_response(request=request)
    )
    return response.sanitization_result

  async def after_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: dict[str, Any],
  ) -> dict[str, Any] | None:
    """Screens tool output text against the configured tool output template."""
    if not self._config.tool_output_template_name:
      return None

    text = _extract_tool_result_text(result)
    if not text:
      return None

    step = _MAX_TOOL_OUTPUT_CHARS - _TOOL_OUTPUT_CHUNK_OVERLAP_CHARS
    for start in range(0, len(text), step):
      chunk = text[start : start + _MAX_TOOL_OUTPUT_CHARS]
      try:
        sanitization_result = await self._sanitize_user_prompt(
            chunk, self._config.tool_output_template_name
        )
      except Exception:  # pylint: disable=broad-except
        logger.exception('Model Armor tool output screening call failed.')
        if self._config.block_on_screening_failure:
          return {'error': self._config.tool_output_blocked_message}
      else:
        if self._should_block(sanitization_result, direction='tool output'):
          return {'error': self._config.tool_output_blocked_message}

      if start + _MAX_TOOL_OUTPUT_CHARS >= len(text):
        break

    return None

  async def close(self) -> None:
    """Leaves the per-loop clients open, since runners on a loop share them.

    Closing one runner must not tear down a transport that sibling runners on
    the same loop are still screening through. Each client is released with
    its event loop.
    """

  def _handle_sanitization_result(
      self,
      result: modelarmor_v1.SanitizationResult,
      *,
      direction: str,
      blocked_message: str,
  ) -> LlmResponse | None:
    """Handles a Model Armor sanitization result."""
    if self._should_block(result, direction=direction):
      return self._blocked_response(blocked_message)
    return None

  def _should_block(
      self,
      result: modelarmor_v1.SanitizationResult,
      *,
      direction: str,
  ) -> bool:
    """Returns whether a sanitization result should be blocked."""
    if result.filter_match_state == modelarmor_v1.FilterMatchState.MATCH_FOUND:
      logger.warning('Model Armor %s sanitization match found.', direction)
      return True

    if result.invocation_result != modelarmor_v1.InvocationResult.SUCCESS:
      logger.error(
          'Model Armor %s sanitization did not succeed: invocation_result=%r',
          direction,
          result.invocation_result,
      )
      return self._config.block_on_screening_failure

    return False

  def _deidentified_text(
      self, result: modelarmor_v1.SanitizationResult, *, direction: str
  ) -> str | None:
    """Returns the text to continue with, or None to fall back to blocking.

    Model Armor returns de-identified text whenever the SDP filter matched,
    even when another filter matched too, so every other filter is checked
    first: de-identified text is only used when SDP is the sole match.
    """
    if not self._config.deidentify_sensitive_data:
      return None
    if result.invocation_result != modelarmor_v1.InvocationResult.SUCCESS:
      return None
    if result.filter_match_state != modelarmor_v1.FilterMatchState.MATCH_FOUND:
      return None

    deidentify_result = None
    for filter_result in result.filter_results.values():
      # pylint: disable-next=protected-access
      kind = filter_result._pb.WhichOneof('filter_result')
      if kind is None:
        return None
      if kind != 'sdp_filter_result':
        # Fail closed: a filter that does not report NO_MATCH_FOUND, including
        # a filter type this code does not know, keeps the content blocked.
        match_state = getattr(getattr(filter_result, kind), 'match_state', None)
        if match_state != modelarmor_v1.FilterMatchState.NO_MATCH_FOUND:
          return None
        continue
      sdp_result = filter_result.sdp_filter_result
      if 'deidentify_result' in sdp_result:
        deidentify_result = sdp_result.deidentify_result

    if (
        deidentify_result is None
        or deidentify_result.match_state
        != modelarmor_v1.FilterMatchState.MATCH_FOUND
        or deidentify_result.execution_state
        != modelarmor_v1.FilterExecutionState.EXECUTION_SUCCESS
        or not deidentify_result.data.text
    ):
      return None

    logger.info(
        'Model Armor %s sanitization de-identified sensitive data.', direction
    )
    return str(deidentify_result.data.text)

  def _handle_screening_failure(
      self, blocked_message: str
  ) -> LlmResponse | None:
    """Handles a Model Armor screening failure or exception."""
    if self._config.block_on_screening_failure:
      return self._blocked_response(blocked_message)
    return None

  def _blocked_response(self, blocked_message: str) -> LlmResponse:
    """Builds the safe replacement response used when blocking."""
    return LlmResponse(
        content=types.Content(
            role='model',
            parts=[types.Part(text=blocked_message)],
        ),
        custom_metadata={'model_armor_blocked': True},
    )


def _latest_user_text_content(
    llm_request: LlmRequest,
) -> types.Content | None:
  """Returns the most recent user content that has screenable text."""
  if not llm_request.contents:
    return None
  for content in reversed(llm_request.contents):
    if content.role != 'user':
      continue
    if _is_transient_user_content(llm_request, content):
      continue
    if _content_text(content):
      return content
  return None


def _extract_response_text(llm_response: LlmResponse) -> str | None:
  """Extracts screenable model output text from an LlmResponse.

  Prefers the output transcription for live bidi streaming, falls back to
  content parts for unary responses.
  """
  transcription = llm_response.output_transcription
  if transcription and transcription.text:
    return transcription.text
  if not llm_response.content:
    return None
  return _content_text(llm_response.content)


def _content_text(content: types.Content | None) -> str | None:
  """Joins all visible text parts of a Content into a single string."""
  if not content or not content.parts:
    return None
  texts = [
      part.text for part in content.parts if part.text and not part.thought
  ]
  if not texts:
    return None
  return '\n'.join(texts)


def _without_text_and_grounding(llm_response: LlmResponse) -> LlmResponse:
  """Returns a copy of ``llm_response`` without visible text or grounding."""
  content = llm_response.content or types.Content()
  kept = [
      part
      for part in content.parts or []
      if not (part.text and not part.thought)
  ]
  new_content = content.model_copy(update={'parts': kept}) if kept else None
  return llm_response.model_copy(
      update={'content': new_content, 'grounding_metadata': None}
  )


def _replace_text_parts(content: types.Content, text: str) -> None:
  """Replaces the screened text parts of ``content`` with one text part.

  The screened text joins every non-thought text part, so the de-identified
  text replaces them as a single part at the position of the first one.
  Thought parts and non-text parts are kept as they are.
  """
  parts = []
  inserted = False
  for part in content.parts or []:
    if part.text and not part.thought:
      if not inserted:
        parts.append(types.Part(text=text))
        inserted = True
      continue
    parts.append(part)
  content.parts = parts


def _deidentified_response(llm_response: LlmResponse, text: str) -> LlmResponse:
  """Returns a copy of ``llm_response`` carrying the de-identified text."""
  response = llm_response.model_copy(deep=True)
  transcription = response.output_transcription
  if transcription and transcription.text:
    transcription.text = text
  elif response.content:
    _replace_text_parts(response.content, text)
  response.custom_metadata = {
      **(response.custom_metadata or {}),
      'model_armor_deidentified': True,
  }
  return response


_SKIP = object()


def _filter_screenable_value(value: object) -> object:
  """Filters bytes and non-text media parts out of a tool result value."""
  if isinstance(
      value, (bytes, bytearray, memoryview, types.Blob, types.FileData)
  ):
    return _SKIP
  if isinstance(value, types.Part):
    if value.text and not value.thought and value.text.strip():
      return value.text
    return _SKIP
  if isinstance(value, dict):
    cleaned = {
        k: filtered
        for k, v in value.items()
        if not isinstance(k, (bytes, bytearray, memoryview))
        and (filtered := _filter_screenable_value(v)) is not _SKIP
    }
    return cleaned if cleaned or not value else _SKIP
  if isinstance(value, (list, tuple)):
    cleaned_list = [
        filtered
        for item in value
        if (filtered := _filter_screenable_value(item)) is not _SKIP
    ]
    return cleaned_list if cleaned_list or not value else _SKIP
  return value


def _extract_tool_result_text(result: Any) -> str | None:
  """Extracts screenable text from a tool result."""
  if result is None:
    return None
  filtered = _filter_screenable_value(result)
  if filtered is _SKIP:
    return None
  if isinstance(filtered, str):
    return filtered if filtered.strip() else None
  try:
    serialized = json.dumps(filtered, default=str, ensure_ascii=False)
    return serialized if serialized not in ('{}', 'null', '[]', '""') else None
  except Exception:  # pylint: disable=broad-except
    text = str(filtered)
    return text if text.strip() else None


def _regional_endpoint(location: str) -> str:
  """Returns the regional Model Armor endpoint, the mTLS one if enabled."""
  return _mtls_utils.get_api_endpoint(
      location=location,
      default_template='modelarmor.{location}.rep.googleapis.com',
      mtls_template='modelarmor.{location}.rep.mtls.googleapis.com',
  )


def _shared_template_location(*template_names: str | None) -> str:
  """Returns the location shared by the given templates.

  One client targets one regional endpoint, so every template it screens
  against has to live in the same location.

  Args:
    *template_names: Full template resource names. ``None`` entries are
      skipped, so a screening direction that is not configured can be passed
      through directly.

  Returns:
    The location the given templates share.

  Raises:
    ValueError: If a template name is not a full resource name, or the
      templates are in different locations.
  """
  locations: set[str] = set()
  for template in template_names:
    if not template:
      continue
    parsed = modelarmor_v1.ModelArmorAsyncClient.parse_template_path(template)
    if not parsed:
      raise ValueError(
          'Template names must be full resource names, '
          'projects/{project}/locations/{location}/templates/{template}; '
          f'got {template!r}.'
      )
    locations.add(str(parsed['location']))
  if len(locations) > 1:
    raise ValueError(
        f'Templates must be in the same location; got {sorted(locations)}.'
    )
  return locations.pop()
