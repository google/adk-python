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

"""Utilities for the Interactions API integration.

This module provides both conversion utilities and the main entry point
for generating content via the Interactions API. It includes:

- Type conversion functions between ADK types and Interactions API types
- The `generate_content_via_interactions` async generator that handles the
  complete flow of sending requests and processing responses
- Request/response logging utilities for debugging
- Support for both streaming and non-streaming modes

The Interactions API provides stateful conversation capabilities, allowing
chained interactions using previous_interaction_id instead of sending full
conversation history.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import logging
from typing import Any
from typing import AsyncGenerator
from typing import cast
from typing import get_args
from typing import TYPE_CHECKING

from google.genai import types
from google.genai.interactions import ArgumentsDelta
from google.genai.interactions import AudioContentParam
from google.genai.interactions import AudioDelta
from google.genai.interactions import CodeExecutionCallDelta
from google.genai.interactions import CodeExecutionCallStep
from google.genai.interactions import CodeExecutionCallStepParam
from google.genai.interactions import CodeExecutionResultDelta
from google.genai.interactions import CodeExecutionResultStep
from google.genai.interactions import CodeExecutionResultStepParam
from google.genai.interactions import Content
from google.genai.interactions import ContentParam
from google.genai.interactions import DocumentContentParam
from google.genai.interactions import DocumentDelta
from google.genai.interactions import ErrorEvent
from google.genai.interactions import FunctionCallStep
from google.genai.interactions import FunctionCallStepParam
from google.genai.interactions import FunctionParam
from google.genai.interactions import FunctionResultDelta
from google.genai.interactions import FunctionResultStep
from google.genai.interactions import FunctionResultStepParam
from google.genai.interactions import FunctionResultSubcontentParam
from google.genai.interactions import GenerationConfigParam
from google.genai.interactions import GoogleSearchCallDelta
from google.genai.interactions import GoogleSearchResultDelta
from google.genai.interactions import GoogleSearchResultStep
from google.genai.interactions import ImageContentParam
from google.genai.interactions import ImageDelta
from google.genai.interactions import InteractionCompletedEvent
from google.genai.interactions import InteractionCreatedEvent
from google.genai.interactions import InteractionSSEEvent
from google.genai.interactions import InteractionStatusUpdate
from google.genai.interactions import MCPServerParam
from google.genai.interactions import ModelOutputStep
from google.genai.interactions import ModelOutputStepParam
from google.genai.interactions import Step
from google.genai.interactions import StepDelta
from google.genai.interactions import StepDeltaData
from google.genai.interactions import StepParam
from google.genai.interactions import StepStart
from google.genai.interactions import StepStop
from google.genai.interactions import TextAnnotationDelta
from google.genai.interactions import TextContent
from google.genai.interactions import TextContentParam
from google.genai.interactions import TextDelta
from google.genai.interactions import ThoughtSignatureDelta
from google.genai.interactions import ThoughtStep
from google.genai.interactions import ThoughtStepParam
from google.genai.interactions import ThoughtSummaryDelta
from google.genai.interactions import ToolParam
from google.genai.interactions import UnknownStepDeltaData
from google.genai.interactions import URLCitation
from google.genai.interactions import Usage
from google.genai.interactions import UserInputStep
from google.genai.interactions import UserInputStepParam
from google.genai.interactions import VideoContentParam
from google.genai.interactions import VideoDelta
from pydantic import BaseModel
from typing_extensions import deprecated

if TYPE_CHECKING:
  from collections.abc import Mapping

  from google.genai import Client
  # Type checkers resolve the public name to a same-named triggers alias.
  from google.genai._gaos.types.interactions import Interaction
  from google.genai.interactions import AudioContentMimeType
  from google.genai.interactions import CodeExecutionCallArgumentsParam
  from google.genai.interactions import DocumentContentMimeType
  from google.genai.interactions import FunctionResultStepResultUnionParam
  from google.genai.interactions import ImageContentMimeType
  from google.genai.interactions import InteractionSseEventInteraction
  from google.genai.interactions import ThinkingLevel
  from google.genai.interactions import VideoContentMimeType

  from ..tools._remote_mcp_server import RemoteMcpServer
else:
  from google.genai.interactions import Interaction

from ..utils._genai_api_version import default_gemini_api_version as _default_gemini_api_version
from ..utils._google_client_headers import merge_tracking_headers
from ._service_tier import ServiceTier
from .llm_request import LlmRequest
from .llm_response import LlmResponse

logger = logging.getLogger('google_adk.' + __name__)

_NEW_LINE = '\n'

# Statuses that mean the API accepted the work but has not produced a result
# yet. A deferred request sits in 'queued' until off-peak capacity frees up.
# Every other status the API reports -- 'completed', 'requires_action',
# 'failed', 'cancelled', 'incomplete', 'budget_exceeded' -- ends this call.
# 'requires_action' in particular is not pending: the model is done and is
# waiting on tool results that only the caller can supply.
_PENDING_INTERACTION_STATUSES = frozenset({'queued', 'in_progress'})

# Final statuses whose output, if any, must not be used as a model turn.
# 'incomplete' is not one: it is how the API reports hitting max_output_tokens,
# and its truncated output is kept.
_UNSUCCESSFUL_INTERACTION_STATUSES = frozenset(
    {'failed', 'cancelled', 'budget_exceeded'}
)

# Poll schedule for a pending interaction. Starts short so a brief queue wait
# is not padded much, then backs off so a long one costs few requests.
_POLL_INITIAL_DELAY_SECONDS = 5.0
_POLL_MAX_DELAY_SECONDS = 30.0

# Consecutive failed reads to absorb before giving up on a pending
# interaction. A failed poll is not like a failed create: the work is already
# accepted and running, and nothing on the client can resume it once the id is
# lost, so one blip would forfeit a job that keeps running and billing. The
# count resets on every successful read, so this tolerates repeated blips
# across a long wait while still surfacing an endpoint that is truly down.
_POLL_MAX_CONSECUTIVE_ERRORS = 5

# Sampling knobs the interactions API applies, but that only some google-genai
# releases declare on the request model (2.26 added temperature and top_p).
# That model discards keys it has no field for while serializing, so an
# undeclared one never reaches the API and sending it is indistinguishable from
# never setting it. The split is read from the installed release, because the
# supported google-genai range spans releases on both sides of it. 2.26 already
# marks both new fields deprecated on its GenerationConfig model, so a later
# release may remove them again; they then fall back to being dropped with the
# warning below.
_CLIENT_DEPENDENT_SAMPLING_PARAMS = (
    'temperature',
    'top_p',
    'top_k',
)
_DECLARED_GENERATION_CONFIG_KEYS = (
    GenerationConfigParam.__required_keys__
    | GenerationConfigParam.__optional_keys__
)
_DECLARED_SAMPLING_PARAMS = tuple(
    name
    for name in _CLIENT_DEPENDENT_SAMPLING_PARAMS
    if name in _DECLARED_GENERATION_CONFIG_KEYS
)
_UNDECLARED_SAMPLING_PARAMS = tuple(
    name
    for name in _CLIENT_DEPENDENT_SAMPLING_PARAMS
    if name not in _DECLARED_GENERATION_CONFIG_KEYS
)

# Sampling knobs the interactions API itself rejects as unknown parameters.
# No release of the client can carry these, so the caller has to stop setting
# them or stop using the interactions API.
_UNSUPPORTED_SAMPLING_PARAMS = (
    'presence_penalty',
    'frequency_penalty',
)

# Sampling knobs already reported as dropped, so each warning below is emitted
# once per process instead of once per model turn.
_WARNED_SAMPLING_PARAMS: set[str] = set()

# Media content types a function result can carry. google-genai 2.33 added
# audio, document and video to image; earlier releases reject them on send.
_FUNCTION_RESULT_MEDIA_TYPES = frozenset(
    content_type
    for content_type, content_param in (
        ('image', ImageContentParam),
        ('audio', AudioContentParam),
        ('video', VideoContentParam),
        ('document', DocumentContentParam),
    )
    if content_param in get_args(FunctionResultSubcontentParam.__value__)
)

# Tool result mime types already reported as dropped, so the warning below is
# emitted once per process instead of on every turn that reconverts history.
_WARNED_FUNCTION_RESULT_MIME_TYPES: set[str] = set()


def _extract_stream_interaction_id(
    event: InteractionSSEEvent,
) -> str | None:
  """Extract the interaction ID from an Interactions SSE event.

  Different SSE lifecycle events expose the interaction ID on different
  attributes. We normalize them here so streamed ADK responses consistently
  carry the chain identifier needed for follow-up tool calls. Older
  google-genai builds may also yield a legacy ``interaction`` event with a
  top-level ``id``.
  """
  if isinstance(event, InteractionStatusUpdate):
    return event.interaction_id

  if isinstance(event, (InteractionCreatedEvent, InteractionCompletedEvent)):
    return event.interaction.id

  if isinstance(event, Interaction):
    return event.id

  return None


def _extract_stream_environment_id(
    event: InteractionSSEEvent,
) -> str | None:
  """Extract the environment id from an Interactions SSE event, if present.

  The non-streaming ``Interaction`` declares an ``environment_id`` field. On
  streaming SSE events the id is read opportunistically from the carried
  interaction (created/completed events allow extra fields), so it is returned
  only when the API actually includes it and is ``None`` otherwise.
  """
  interaction = None
  if isinstance(event, (InteractionCreatedEvent, InteractionCompletedEvent)):
    interaction = event.interaction
  elif isinstance(event, Interaction):
    interaction = event

  if interaction is None:
    return None

  env_id = getattr(interaction, 'environment_id', None)
  return env_id if isinstance(env_id, str) else None


def _encode_base64_string(data: bytes) -> str:
  """Encode bytes to a base64 string."""
  return base64.b64encode(data).decode('utf-8')


def _wrap_content_param_in_step(
    content_param: ContentParam, role: str
) -> StepParam:
  """Wraps a ContentParam into a UserInputStepParam or ModelOutputStepParam."""
  if role == 'model':
    return ModelOutputStepParam(type='model_output', content=[content_param])
  return UserInputStepParam(type='user_input', content=[content_param])


def _code_execution_call_arguments(
    executable_code: types.ExecutableCode,
) -> CodeExecutionCallArgumentsParam:
  """Converts executable code to the call arguments the API accepts."""
  arguments: CodeExecutionCallArgumentsParam = {}
  if executable_code.code is not None:
    arguments['code'] = executable_code.code
  # The API accepts only lowercase language names.
  if executable_code.language == types.Language.PYTHON:
    arguments['language'] = 'python'
  return arguments


def _function_response_media_contents(
    function_response: types.FunctionResponse,
) -> list[FunctionResultSubcontentParam]:
  """Converts media a tool attached to its response into result contents."""
  contents: list[FunctionResultSubcontentParam] = []
  for response_part in function_response.parts or []:
    blob = response_part.inline_data
    file_data = response_part.file_data
    payload: dict[str, str]
    if blob is not None and blob.data is not None and blob.mime_type:
      mime_type = blob.mime_type
      payload = {'data': _encode_base64_string(blob.data)}
    elif file_data is not None and file_data.file_uri and file_data.mime_type:
      mime_type = file_data.mime_type
      payload = {'uri': file_data.file_uri}
    else:
      continue
    content_type = mime_type.split('/', 1)[0]
    if content_type not in ('image', 'audio', 'video'):
      content_type = 'document'
    if content_type not in _FUNCTION_RESULT_MEDIA_TYPES:
      if mime_type not in _WARNED_FUNCTION_RESULT_MIME_TYPES:
        _WARNED_FUNCTION_RESULT_MIME_TYPES.add(mime_type)
        logger.warning(
            'Dropping tool result media of type %s, which the installed'
            ' google-genai cannot send in a function result; google-genai'
            ' 2.33 and later can.',
            mime_type,
        )
      continue
    contents.append(
        # The content type is picked at runtime, so no one TypedDict fits.
        cast(
            'FunctionResultSubcontentParam',
            {'type': content_type, **payload, 'mime_type': mime_type},
        )
    )
  return contents


@deprecated(
    'convert_part_to_interaction_content is deprecated and will be removed in'
    ' future versions'
)
def convert_part_to_interaction_content(
    part: types.Part,
) -> dict[str, Any] | None:
  """Convert a types.Part to an interaction content dict.

  Args:
    part: The Part object to convert.

  Returns:
    A dictionary representing the interaction content, or None if
    the part type is not supported.
  """
  if part.text is not None:
    return {'type': 'text', 'text': part.text}
  elif part.function_call is not None:
    result: dict[str, Any] = {
        'type': 'function_call',
        'id': part.function_call.id or '',
        'name': part.function_call.name,
        'arguments': part.function_call.args or {},
    }
    if part.thought_signature is not None:
      result['thought_signature'] = base64.b64encode(
          part.thought_signature
      ).decode('utf-8')
    return result
  elif part.function_response is not None:
    # Pass the function response through to the interactions API.
    # Dict and list values are passed directly — the Interactions API handles
    # JSON serialization internally. Pre-serializing with json.dumps() would
    # cause double-escaping.
    response: object = part.function_response.response
    if not isinstance(response, (dict, str, list)):
      response = str(response)
    logger.debug(
        'Converting function_response: name=%s, call_id=%s',
        part.function_response.name,
        part.function_response.id,
    )
    return {
        'type': 'function_result',
        'name': part.function_response.name or '',
        'call_id': part.function_response.id or '',
        'result': response,
    }
  elif part.inline_data is not None:
    mime_type = part.inline_data.mime_type or ''
    if mime_type.startswith('image/'):
      return {
          'type': 'image',
          'data': part.inline_data.data,
          'mime_type': mime_type,
      }
    elif mime_type.startswith('audio/'):
      return {
          'type': 'audio',
          'data': part.inline_data.data,
          'mime_type': mime_type,
      }
    elif mime_type.startswith('video/'):
      return {
          'type': 'video',
          'data': part.inline_data.data,
          'mime_type': mime_type,
      }
    else:
      return {
          'type': 'document',
          'data': part.inline_data.data,
          'mime_type': mime_type,
      }
  elif part.file_data is not None:
    mime_type = part.file_data.mime_type or ''
    if mime_type.startswith('image/'):
      return {
          'type': 'image',
          'uri': part.file_data.file_uri,
          'mime_type': mime_type,
      }
    elif mime_type.startswith('audio/'):
      return {
          'type': 'audio',
          'uri': part.file_data.file_uri,
          'mime_type': mime_type,
      }
    elif mime_type.startswith('video/'):
      return {
          'type': 'video',
          'uri': part.file_data.file_uri,
          'mime_type': mime_type,
      }
    else:
      return {
          'type': 'document',
          'uri': part.file_data.file_uri,
          'mime_type': mime_type,
      }
  elif part.thought:
    # part.thought is a boolean indicating this is a thought part
    # ThoughtContentParam expects 'signature' (base64 encoded bytes)
    thought_result: dict[str, Any] = {'type': 'thought'}
    if part.thought_signature is not None:
      thought_result['signature'] = base64.b64encode(
          part.thought_signature
      ).decode('utf-8')
    return thought_result
  elif part.code_execution_result is not None:
    is_error = part.code_execution_result.outcome in (
        types.Outcome.OUTCOME_FAILED,
        types.Outcome.OUTCOME_DEADLINE_EXCEEDED,
    )
    return {
        'type': 'code_execution_result',
        'call_id': '',
        'result': part.code_execution_result.output or '',
        'is_error': is_error,
    }
  elif part.executable_code is not None:
    return {
        'type': 'code_execution_call',
        'id': '',
        'arguments': _code_execution_call_arguments(part.executable_code),
    }
  return None


def _convert_part_to_interaction_content(
    part: types.Part,
    role: str = 'user',
) -> StepParam | None:
  """Convert a types.Part to an interaction content dict.

  Args:
    part: The Part object to convert.
    role: The role to wrap the content in ('user' or 'model').

  Returns:
    A StepParam dict representing the interaction content, or None if
    the part type is not supported.
  """
  if part.text is not None:
    return _wrap_content_param_in_step(
        TextContentParam(type='text', text=part.text), role
    )
  elif part.function_call is not None:
    return FunctionCallStepParam(
        type='function_call',
        id=part.function_call.id or '',
        name=part.function_call.name or '',
        arguments=part.function_call.args or {},
    )
  elif part.function_response is not None:

    # genai.types.FunctionResponse specifies that an error response should be
    # inside an error key. A failed MCP CallToolResult reports it with
    # `isError` instead, spelled `is_error` in dumps made with MCP SDK 2.x
    # field names.
    func_resp: object = part.function_response.response
    is_error = isinstance(func_resp, dict) and bool(
        'error' in func_resp
        or func_resp.get('isError')
        or func_resp.get('is_error')
    )

    # Pass the function response through to the interactions API.
    # Dict and list values are passed directly — the Interactions API handles
    # JSON serialization internally. Pre-serializing with json.dumps() would
    # cause double-escaping.
    if not isinstance(func_resp, (dict, str, list)):
      func_resp = str(func_resp)
    media = _function_response_media_contents(part.function_response)
    if media:
      # Media needs the list form of result, which takes the JSON as text.
      text = (
          func_resp
          if isinstance(func_resp, str)
          else json.dumps(func_resp, ensure_ascii=False, default=str)
      )
      func_resp = [TextContentParam(type='text', text=text), *media]
    logger.debug(
        'Converting function_response: name=%s, call_id=%s',
        part.function_response.name,
        part.function_response.id,
    )
    return FunctionResultStepParam(
        type='function_result',
        name=part.function_response.name or '',
        call_id=part.function_response.id or '',
        # The SDK types a free-form JSON object as an empty TypedDict.
        result=cast('FunctionResultStepResultUnionParam', func_resp),
        is_error=is_error,
    )
  elif part.inline_data is not None:
    mime_type = part.inline_data.mime_type or ''
    # The interactions API requires inline data to be a base64 encoded string
    # when serialized to JSON, otherwise openapi_dumps will raise a TypeError.
    raw_data = part.inline_data.data
    data = (
        _encode_base64_string(raw_data)
        if isinstance(raw_data, bytes)
        else raw_data
    )

    # Mime types are open enums: the SDK accepts any string.
    if mime_type.startswith('image/'):
      image = ImageContentParam(type='image')
      if data is not None:
        image['data'] = data
      image['mime_type'] = cast('ImageContentMimeType', mime_type)
      return _wrap_content_param_in_step(image, role)
    elif mime_type.startswith('audio/'):
      audio = AudioContentParam(type='audio')
      if data is not None:
        audio['data'] = data
      audio['mime_type'] = cast('AudioContentMimeType', mime_type)
      return _wrap_content_param_in_step(audio, role)
    elif mime_type.startswith('video/'):
      video = VideoContentParam(type='video')
      if data is not None:
        video['data'] = data
      video['mime_type'] = cast('VideoContentMimeType', mime_type)
      return _wrap_content_param_in_step(video, role)
    else:
      document = DocumentContentParam(type='document')
      if data is not None:
        document['data'] = data
      document['mime_type'] = cast('DocumentContentMimeType', mime_type)
      return _wrap_content_param_in_step(document, role)
  elif part.file_data is not None:
    mime_type = part.file_data.mime_type or ''
    uri = part.file_data.file_uri
    if mime_type.startswith('image/'):
      image = ImageContentParam(type='image')
      if uri is not None:
        image['uri'] = uri
      image['mime_type'] = cast('ImageContentMimeType', mime_type)
      return _wrap_content_param_in_step(image, role)
    elif mime_type.startswith('audio/'):
      audio = AudioContentParam(type='audio')
      if uri is not None:
        audio['uri'] = uri
      audio['mime_type'] = cast('AudioContentMimeType', mime_type)
      return _wrap_content_param_in_step(audio, role)
    elif mime_type.startswith('video/'):
      video = VideoContentParam(type='video')
      if uri is not None:
        video['uri'] = uri
      video['mime_type'] = cast('VideoContentMimeType', mime_type)
      return _wrap_content_param_in_step(video, role)
    else:
      document = DocumentContentParam(type='document')
      if uri is not None:
        document['uri'] = uri
      document['mime_type'] = cast('DocumentContentMimeType', mime_type)
      return _wrap_content_param_in_step(document, role)
  elif part.thought:
    # part.thought is a boolean indicating this is a thought part
    # ThoughtContentParam expects 'signature' (base64 encoded bytes)
    thought_result = ThoughtStepParam(type='thought')
    if part.thought_signature is not None:
      thought_result['signature'] = _encode_base64_string(
          part.thought_signature
      )
    return thought_result
  elif part.code_execution_result is not None:
    is_error = part.code_execution_result.outcome in (
        types.Outcome.OUTCOME_FAILED,
        types.Outcome.OUTCOME_DEADLINE_EXCEEDED,
    )
    return CodeExecutionResultStepParam(
        type='code_execution_result',
        call_id='',
        result=part.code_execution_result.output or '',
        is_error=is_error,
    )
  elif part.executable_code is not None:
    return CodeExecutionCallStepParam(
        type='code_execution_call',
        id='',
        arguments=_code_execution_call_arguments(part.executable_code),
    )
  return None


def _convert_content_to_step(content: types.Content) -> list[StepParam]:
  """Convert a types.Content to a list of StepParam dicts for interactions API.

  Args:
    content: The Content object to convert.

  Returns:
    A list of StepParam dictionaries for the interactions API.
  """
  steps: list[StepParam] = []

  role = content.role or 'user'
  if content.parts:
    for part in content.parts:
      interaction_content = _convert_part_to_interaction_content(part, role)
      if interaction_content:
        steps.append(interaction_content)

  return steps


def _convert_contents_to_steps(
    contents: list[types.Content],
) -> list[StepParam]:
  """Convert a list of Content objects to interactions API input format.

  Args:
    contents: The list of Content objects to convert.

  Returns:
    A list of StepParam dictionaries for the interactions API.
  """
  return [
      step for content in contents for step in _convert_content_to_step(content)
  ]


def convert_tools_config_to_interactions_format(
    config: types.GenerateContentConfig,
) -> list[ToolParam]:
  """Convert tools from GenerateContentConfig to interactions API format.

  Args:
    config: The GenerateContentConfig containing tools to convert.

  Returns:
    A list of ToolParam dictionaries for the interactions API.
  """
  if not config.tools:
    return []

  interaction_tools: list[ToolParam] = []
  for tool in config.tools:
    if not isinstance(tool, types.Tool):
      continue

    # Handle function declarations
    if tool.function_declarations:
      for func_decl in tool.function_declarations:
        func_tool: FunctionParam = {'type': 'function'}
        if func_decl.name is not None:
          func_tool['name'] = func_decl.name
        if func_decl.description:
          func_tool['description'] = func_decl.description
        if func_decl.parameters:
          # Convert Schema to JSON schema format
          if func_decl.parameters.properties:
            props = {}
            for k, v in func_decl.parameters.properties.items():
              props[k] = v.model_dump(exclude_none=True)

            params_dict: dict[str, object] = {
                'type': 'object',
                'properties': props,
            }
            if func_decl.parameters.required:
              params_dict['required'] = list(func_decl.parameters.required)
            func_tool['parameters'] = params_dict
        elif func_decl.parameters_json_schema:
          func_tool['parameters'] = func_decl.parameters_json_schema
        interaction_tools.append(func_tool)

    # Handle google_search
    if tool.google_search:
      interaction_tools.append({'type': 'google_search'})

    # Handle code_execution
    if tool.code_execution:
      interaction_tools.append({'type': 'code_execution'})

    # Handle url_context
    if tool.url_context:
      interaction_tools.append({'type': 'url_context'})

    # Handle computer_use
    if tool.computer_use:
      interaction_tools.append({'type': 'computer_use'})

  return interaction_tools


def _build_mcp_server_param(
    server: RemoteMcpServer,
    resolved_headers: dict[str, str],
) -> MCPServerParam:
  """Map a RemoteMcpServer + resolved headers to an interactions MCPServerParam.

  Built directly (not via ``types.McpServer``) so ``allowed_tools`` can be
  carried and the "not supported in Vertex AI" restriction on
  ``types.Tool.mcp_servers`` is avoided. ``resolved_headers`` is the static
  headers already merged with any ``header_provider`` output by the caller.
  """
  param: MCPServerParam = {'type': 'mcp_server', 'url': server.url}
  if server.name is not None:
    param['name'] = server.name
  if resolved_headers:
    param['headers'] = resolved_headers
  if server.allowed_tools is not None:
    param['allowed_tools'] = [{'tools': list(server.allowed_tools)}]
  return param


def _function_result_to_response(
    result: BaseModel | dict[str, Any] | list[Any] | str,
) -> dict[str, Any]:
  """Convert a FunctionResultStep result into a FunctionResponse dict.

  The Interactions API types the result as a model, a list of content blocks,
  or a plain string, but types.FunctionResponse.response requires a dict. A
  dict is returned as-is; other non-dict shapes are wrapped under a 'result'
  key.
  """
  if isinstance(result, dict):
    return result
  if isinstance(result, BaseModel):
    return result.model_dump()
  if isinstance(result, list):
    items: list[Any] = []
    for item in result:
      if isinstance(item, BaseModel):
        items.append(item.model_dump())
      else:
        items.append(item)
    return {'result': items}
  return {'result': result}


def _convert_interaction_contents_to_parts(
    contents: list[Content],
) -> list[types.Part]:
  """Converts text and media content items to parts, skipping other types."""
  parts = []
  for content in contents:
    if content.type == 'text':
      parts.append(types.Part.from_text(text=content.text))
    elif content.type in ('image', 'audio', 'document', 'video'):
      if content.data:
        parts.append(
            types.Part(
                inline_data=types.Blob(
                    data=content.data,
                    mime_type=content.mime_type,
                )
            )
        )
      elif content.uri:
        parts.append(
            types.Part(
                file_data=types.FileData(
                    file_uri=content.uri,
                    mime_type=content.mime_type,
                )
            )
        )
  return parts


def _convert_interaction_step_to_parts(step: Step) -> list[types.Part]:
  """Convert an interaction output content to a list of types.Part.

  Args:
    output: The interaction output object to convert.

  Returns:
    A list of types.Part objects.
  """
  if isinstance(step, ModelOutputStep):
    return _convert_interaction_contents_to_parts(step.content or [])
  elif isinstance(step, FunctionCallStep):
    logger.debug(
        'Converting function_call output: name=%s, id=%s',
        step.name,
        step.id,
    )
    return [
        types.Part(
            function_call=types.FunctionCall(
                id=step.id,
                name=step.name,
                args=step.arguments or {},
            ),
        )
    ]
  elif isinstance(step, FunctionResultStep):
    return [
        types.Part(
            function_response=types.FunctionResponse(
                id=step.call_id or '',
                name=step.name,
                response=_function_result_to_response(step.result),
            )
        )
    ]
  elif isinstance(step, ThoughtStep):
    # Gemini 3 rejects the follow-up unless this signature is echoed back.
    # Keep it on a part of its own: a part that also carries text is
    # re-encoded as a text step, which drops the signature.
    if step.signature:
      return [
          types.Part(
              thought=True,
              thought_signature=base64.b64decode(step.signature),
          )
      ]
    return []
  elif isinstance(step, CodeExecutionResultStep):
    output = step.result
    media_parts: list[types.Part] = []
    if isinstance(output, list):
      media_parts = _convert_interaction_contents_to_parts(
          [content for content in output if content.type != 'text']
      )
      output = ''.join(
          content.text for content in output if content.type == 'text'
      )
    return [
        types.Part(
            code_execution_result=types.CodeExecutionResult(
                output=output or '',
                outcome=types.Outcome.OUTCOME_FAILED
                if step.is_error
                else types.Outcome.OUTCOME_OK,
            )
        ),
        *media_parts,
    ]
  elif isinstance(step, CodeExecutionCallStep):
    args = step.arguments
    return [
        types.Part(
            executable_code=types.ExecutableCode(
                code=args.code,
                language=types.Language.PYTHON
                if args.language and args.language.lower() == 'python'
                else types.Language.LANGUAGE_UNSPECIFIED,
            )
        )
    ]
  elif isinstance(step, GoogleSearchResultStep):
    # For google search results, we create a text part with the results
    if step.result:
      results_text = '\n'.join(str(r) for r in step.result if r)
      return [types.Part.from_text(text=results_text)]

  return []


def _build_usage_metadata(
    usage: Usage | None,
) -> types.GenerateContentResponseUsageMetadata | None:
  """Map Interactions API usage to genai usage metadata, if present."""
  if usage is None:
    return None
  # Prefer the total the API reports: it also covers thought and tool-use
  # tokens, which input + output alone undercounts. Fall back to the sum only
  # when the API omits the total.
  total_token_count = usage.total_tokens
  if total_token_count is None:
    total_token_count = (usage.total_input_tokens or 0) + (
        usage.total_output_tokens or 0
    )
  return types.GenerateContentResponseUsageMetadata(
      prompt_token_count=usage.total_input_tokens,
      candidates_token_count=usage.total_output_tokens,
      cached_content_token_count=usage.total_cached_tokens,
      thoughts_token_count=usage.total_thought_tokens,
      tool_use_prompt_token_count=usage.total_tool_use_tokens,
      total_token_count=total_token_count,
  )


_MAX_TOKENS_NO_OUTPUT_MESSAGE = (
    'Interaction reached max_output_tokens before producing any output'
)


def _finished_turn_reason(status: str) -> types.FinishReason | None:
  """Return the finish reason for a status whose output is a model turn."""
  if status in ('completed', 'requires_action'):
    return types.FinishReason.STOP
  if status == 'incomplete':
    return types.FinishReason.MAX_TOKENS
  return None


def _max_tokens_error(
    finish_reason: types.FinishReason | None, parts: list[types.Part]
) -> tuple[str | None, str | None]:
  """Return the error code and message for a turn truncated before output."""
  if finish_reason == types.FinishReason.MAX_TOKENS and not any(
      not p.thought for p in parts
  ):
    # Thinking used up the budget: report the truncation, not a silent turn.
    return finish_reason, _MAX_TOKENS_NO_OUTPUT_MESSAGE
  return None, None


def _unsuccessful_status_error(status: str) -> tuple[str, str]:
  """Return the default error code and message for an unsuccessful status."""
  if status == 'failed':
    return 'UNKNOWN_ERROR', 'Unknown error'
  return status.upper(), f'Interaction ended with status {status}'


def convert_interaction_to_llm_response(
    interaction: Interaction | InteractionSseEventInteraction,
) -> LlmResponse:
  """Convert an Interaction response to an LlmResponse.

  Args:
    interaction: The Interaction response object from the API.

  Returns:
    An LlmResponse object with the converted data.
  """
  from .llm_response import LlmResponse

  if interaction.status in _UNSUCCESSFUL_INTERACTION_STATUSES:
    # InteractionSseEventInteraction has no errors field.
    errors = (
        interaction.errors if isinstance(interaction, Interaction) else None
    ) or []
    default_code, default_message = _unsuccessful_status_error(
        interaction.status
    )
    return LlmResponse(
        error_code=next((e.code for e in errors if e.code), default_code),
        error_message='; '.join(e.message for e in errors if e.message)
        or default_message,
        usage_metadata=_build_usage_metadata(interaction.usage),
        interaction_id=interaction.id,
    )

  # Convert outputs to Content parts
  parts = []
  if interaction.steps:
    for step in interaction.steps:
      step_parts = _convert_interaction_step_to_parts(step)
      if step_parts:
        parts.extend(step_parts)

  content = None
  if parts:
    content = types.Content(role='model', parts=parts)

  usage_metadata = _build_usage_metadata(interaction.usage)

  # Determine finish reason based on status.
  # Interaction status can be: 'completed', 'requires_action', 'incomplete',
  # 'in_progress', or one of the unsuccessful statuses handled earlier in this
  # function. For 'in_progress', finish_reason stays None as the interaction is
  # ongoing. Both 'completed' and 'requires_action' indicate the model has
  # finished its current turn (requires_action means it's waiting for tool
  # results); 'incomplete' means it stopped at max_output_tokens.
  finish_reason = _finished_turn_reason(interaction.status)
  error_code, error_message = _max_tokens_error(finish_reason, parts)

  return LlmResponse(
      content=content,
      usage_metadata=usage_metadata,
      finish_reason=finish_reason,
      error_code=error_code,
      error_message=error_message,
      turn_complete=finish_reason is not None,
      interaction_id=interaction.id,
      model_version=interaction.model,  # type: ignore[union-attr]
  )


@dataclasses.dataclass
class _StreamState:
  """Accumulates streamed parts and grounding data across SSE events.

  ``parts`` collects ``types.Part``s in arrival order to assemble the final
  ``Content``. The grounding fields accumulate google_search / citation data
  that maps to ``grounding_metadata`` (a top-level ``LlmResponse`` field, not a
  part) so it can be reattached to the final, persisted event.
  """

  parts: list[types.Part] = dataclasses.field(default_factory=list)
  # Maps a function-call step's ``index`` to the part started at that step, so
  # interleaved calls route their argument deltas and stops to the matching
  # step instead of always landing on the most recently started call.
  fc_parts_by_index: dict[int, types.Part] = dataclasses.field(
      default_factory=dict
  )
  function_result_steps_by_index: dict[int, FunctionResultStep] = (
      dataclasses.field(default_factory=dict)
  )
  web_search_queries: list[str] = dataclasses.field(default_factory=list)
  grounding_chunks: list[types.GroundingChunk] = dataclasses.field(
      default_factory=list
  )
  grounding_supports: list[types.GroundingSupport] = dataclasses.field(
      default_factory=list
  )
  search_entry_point: types.SearchEntryPoint | None = None
  # Latest usage streamed in step delta metadata.
  total_usage: Usage | None = None
  has_parse_error: bool = False
  # Set once a status update reported an unsuccessful status, so the completed
  # event that follows it does not report the same error again.
  has_status_error: bool = False
  # Step ``index`` of each part created from a ``TextDelta`` or
  # ``ThoughtSummaryDelta``, keyed by ``id(part)``. The final response merges
  # the deltas of one step back into a single part; parts without an entry are
  # never merged. ``parts`` keeps every keyed part alive, so ids stay unique.
  text_part_step_index: dict[int, int] = dataclasses.field(default_factory=dict)


def _append_text_part(
    part: types.Part, state: _StreamState, index: int | None
) -> None:
  """Appends a streamed text or thought part and records its step index."""
  state.parts.append(part)
  if index is not None:
    state.text_part_step_index[id(part)] = index


def _merge_text_block(block: list[types.Part]) -> types.Part:
  """Joins consecutive text parts of one step into a single part."""
  if len(block) == 1:
    return block[0]
  merged = types.Part(
      text=''.join(part.text or '' for part in block), thought=block[0].thought
  )
  signature = next(
      (part.thought_signature for part in block if part.thought_signature),
      None,
  )
  if signature:
    merged.thought_signature = signature
  return merged


def _coalesce_text_parts(state: _StreamState) -> list[types.Part]:
  """Returns ``state.parts`` with each step's text deltas merged into one part.

  Streaming keeps one part per ``TextDelta`` / ``ThoughtSummaryDelta`` so every
  delta can be yielded as a partial response. The final response should carry
  one part per block instead, as the non-streaming conversion does. Adjacent
  parts are merged only when they come from the same step and are both thought
  or both regular text. Two parts that each carry a ``thought_signature`` are
  never merged, so no signature is dropped. Every other part, including a
  delta that arrived without a step index, is kept as-is.

  The streamed parts were already yielded in partial responses, so they are
  never mutated; a merged block is always a new part.

  Args:
    state: The stream state holding the parts collected so far.

  Returns:
    A new list of parts for the final response.
  """
  coalesced: list[types.Part] = []
  block: list[types.Part] = []
  block_key: tuple[int, bool] | None = None
  block_has_signature = False
  for part in state.parts:
    step_index = state.text_part_step_index.get(id(part))
    key = None if step_index is None else (step_index, bool(part.thought))
    if block and (
        key != block_key
        or (block_has_signature and part.thought_signature is not None)
    ):
      coalesced.append(_merge_text_block(block))
      block = []
      block_has_signature = False
    if key is None:
      coalesced.append(part)
      continue
    block.append(part)
    block_key = key
    block_has_signature = (
        block_has_signature or part.thought_signature is not None
    )
  if block:
    coalesced.append(_merge_text_block(block))
  return coalesced


def _partial_part_response(
    part: types.Part, interaction_id: str | None
) -> LlmResponse:
  """Build a partial streaming LlmResponse carrying a single content part."""
  return LlmResponse(
      content=types.Content(role='model', parts=[part]),
      partial=True,
      turn_complete=False,
      interaction_id=interaction_id,
  )


def _partial_grounding_response(
    grounding_metadata: types.GroundingMetadata, interaction_id: str | None
) -> LlmResponse:
  """Build a partial streaming LlmResponse carrying incremental grounding."""
  return LlmResponse(
      grounding_metadata=grounding_metadata,
      partial=True,
      turn_complete=False,
      interaction_id=interaction_id,
  )


def _handle_text(
    delta: TextDelta,
    state: _StreamState,
    interaction_id: str | None,
    index: int | None = None,
) -> LlmResponse | None:
  text = delta.text
  if not text:
    return None
  part = types.Part.from_text(text=text)
  _append_text_part(part, state, index)
  return _partial_part_response(part, interaction_id)


def _handle_media(
    delta: ImageDelta | AudioDelta | VideoDelta | DocumentDelta,
    state: _StreamState,
    interaction_id: str | None,
) -> LlmResponse | None:
  """Handle image/audio/video/document deltas (shared data/uri/mime_type)."""
  data = delta.data
  uri = delta.uri
  mime_type = delta.mime_type
  if not data and not uri:
    return None
  if data:
    part = types.Part(inline_data=types.Blob(data=data, mime_type=mime_type))
  else:
    part = types.Part(
        file_data=types.FileData(file_uri=uri, mime_type=mime_type)
    )
  state.parts.append(part)
  return _partial_part_response(part, interaction_id)


def _resolve_streaming_function_call_part(
    index: int | None, state: _StreamState
) -> types.Part | None:
  """Resolve the function-call part a streaming event applies to.

  Streaming events carry the ``index`` of the step they belong to. When that
  index maps to a known function-call part we use it directly, so argument
  deltas and step stops for interleaved calls route to the correct step instead
  of always landing on the most recently started call. Events without an index
  (or from builds that don't track one) fall back to the last started function
  call to preserve the previous behavior.
  """
  if index is not None:
    return state.fc_parts_by_index.get(index)
  if state.parts and state.parts[-1].function_call:
    return state.parts[-1]
  return None


def _handle_arguments_delta(
    delta: ArgumentsDelta,
    state: _StreamState,
    interaction_id: str | None,
    index: int | None = None,
) -> LlmResponse | None:
  target_part = _resolve_streaming_function_call_part(index, state)
  if target_part is None or not target_part.function_call:
    logger.warning(
        'Interactions streaming converter dropped an arguments delta: step'
        ' index %r has no function-call part; skipping.',
        index,
    )
    return None
  delta_args = delta.arguments
  if delta_args is None:
    return None
  if target_part.function_call.partial_args is None:
    logger.warning(
        'Interactions streaming converter dropped an arguments delta: step'
        ' index %r was already finalized; skipping.',
        index,
    )
    return None
  target_part.function_call.partial_args.append(
      types.PartialArg(string_value=delta_args)
  )
  chunk_part = types.Part(
      function_call=types.FunctionCall(
          name=target_part.function_call.name,
          partial_args=[types.PartialArg(string_value=delta_args)],
      )
  )
  return _partial_part_response(chunk_part, interaction_id)


def _handle_unknown_delta(
    delta: StepDeltaData, state: _StreamState, interaction_id: str | None
) -> LlmResponse | None:
  """Generic fallback: log the unhandled delta, emit nothing."""
  if isinstance(delta, UnknownStepDeltaData):
    # Forward-compat surprise: preserve the raw payload so it isn't lost.
    logger.warning(
        'Interactions streaming converter received unrecognized step delta;'
        ' skipping (no event emitted). raw=%r',
        delta.raw,
    )
  else:
    # Known delta type we deliberately don't handle yet: keep log noise low.
    logger.debug(
        'Interactions streaming converter received unhandled step delta type'
        ' %r; skipping (no event emitted).',
        delta.type,
    )
  return None


def _handle_thought_summary(
    delta: ThoughtSummaryDelta,
    state: _StreamState,
    interaction_id: str | None,
    index: int | None = None,
) -> LlmResponse | None:
  content = delta.content
  text = content.text if isinstance(content, TextContent) else None
  if not text:
    return None
  part = types.Part(text=text, thought=True)
  _append_text_part(part, state, index)
  return _partial_part_response(part, interaction_id)


def _handle_thought_signature(
    delta: ThoughtSignatureDelta,
    state: _StreamState,
    interaction_id: str | None,
) -> LlmResponse | None:
  signature = delta.signature
  if not signature:
    return None
  # Keep every signature on a part of its own, as the non-streaming conversion
  # does. On the step's thought summary part it would be re-encoded as a text
  # step, which drops the signature, and on an earlier step's signature part it
  # would overwrite that step's signature.
  state.parts.append(
      types.Part(thought=True, thought_signature=base64.b64decode(signature))
  )
  return None


def _handle_code_execution_call(
    delta: CodeExecutionCallDelta,
    state: _StreamState,
    interaction_id: str | None,
) -> LlmResponse | None:
  args = delta.arguments
  code = args.code if args else None
  if not code:
    return None
  language = (
      types.Language.PYTHON
      if args.language and args.language.lower() == 'python'
      else types.Language.LANGUAGE_UNSPECIFIED
  )
  part = types.Part(
      executable_code=types.ExecutableCode(code=code, language=language)
  )
  state.parts.append(part)
  return _partial_part_response(part, interaction_id)


def _handle_code_execution_result(
    delta: CodeExecutionResultDelta,
    state: _StreamState,
    interaction_id: str | None,
) -> LlmResponse | None:
  part = types.Part(
      code_execution_result=types.CodeExecutionResult(
          output=delta.result or '',
          outcome=types.Outcome.OUTCOME_FAILED
          if delta.is_error
          else types.Outcome.OUTCOME_OK,
      )
  )
  state.parts.append(part)
  return _partial_part_response(part, interaction_id)


def _handle_google_search_call(
    delta: GoogleSearchCallDelta,
    state: _StreamState,
    interaction_id: str | None,
) -> LlmResponse | None:
  queries = delta.arguments.queries if delta.arguments else None
  if not queries:
    return None
  state.web_search_queries.extend(queries)
  grounding_metadata = types.GroundingMetadata(web_search_queries=list(queries))
  return _partial_grounding_response(grounding_metadata, interaction_id)


def _handle_google_search_result(
    delta: GoogleSearchResultDelta,
    state: _StreamState,
    interaction_id: str | None,
) -> LlmResponse | None:
  rendered = None
  for search_result in delta.result or []:
    if search_result.search_suggestions:
      rendered = search_result.search_suggestions
      break
  if not rendered:
    return None
  entry_point = types.SearchEntryPoint(rendered_content=rendered)
  state.search_entry_point = entry_point
  grounding_metadata = types.GroundingMetadata(search_entry_point=entry_point)
  return _partial_grounding_response(grounding_metadata, interaction_id)


def _handle_text_annotation(
    delta: TextAnnotationDelta, state: _StreamState, interaction_id: str | None
) -> LlmResponse | None:
  new_chunks: list[types.GroundingChunk] = []
  new_supports: list[types.GroundingSupport] = []
  for annotation in delta.annotations or []:
    if not isinstance(annotation, URLCitation):
      continue
    chunk_index = len(state.grounding_chunks) + len(new_chunks)
    new_chunks.append(
        types.GroundingChunk(
            web=types.GroundingChunkWeb(
                uri=annotation.url, title=annotation.title
            )
        )
    )
    new_supports.append(
        types.GroundingSupport(
            segment=types.Segment(
                start_index=annotation.start_index,
                end_index=annotation.end_index,
            ),
            grounding_chunk_indices=[chunk_index],
        )
    )
  if not new_chunks:
    return None
  state.grounding_chunks.extend(new_chunks)
  state.grounding_supports.extend(new_supports)
  grounding_metadata = types.GroundingMetadata(
      grounding_chunks=new_chunks,
      grounding_supports=new_supports,
  )
  return _partial_grounding_response(grounding_metadata, interaction_id)


def _handle_function_result(
    delta: FunctionResultDelta,
    state: _StreamState,
    interaction_id: str | None,
    index: int,
) -> LlmResponse | None:
  step = state.function_result_steps_by_index.get(index)
  call_id = step.call_id if step is not None else None
  if call_id is None:
    # The delta type declares no call_id, but older servers send one anyway.
    extra_call_id = (delta.model_extra or {}).get('call_id')
    if isinstance(extra_call_id, str):
      call_id = extra_call_id
  part = types.Part(
      function_response=types.FunctionResponse(
          id=call_id or '',
          name=delta.name or (step.name if step is not None else None),
          response=_function_result_to_response(delta.result),
      )
  )
  state.parts.append(part)
  return _partial_part_response(part, interaction_id)


def _build_grounding_metadata(
    state: _StreamState,
) -> types.GroundingMetadata | None:
  if not (
      state.web_search_queries
      or state.grounding_chunks
      or state.grounding_supports
      or state.search_entry_point
  ):
    return None
  return types.GroundingMetadata(
      web_search_queries=state.web_search_queries or None,
      grounding_chunks=state.grounding_chunks or None,
      grounding_supports=state.grounding_supports or None,
      search_entry_point=state.search_entry_point,
  )


def convert_interaction_event_to_llm_response(
    event: InteractionSSEEvent,
    state: _StreamState,
    interaction_id: str | None = None,
) -> LlmResponse | None:
  """Convert an InteractionSSEEvent to an LlmResponse for streaming.

  Args:
    event: The streaming event from interactions API.
    state: Accumulates parts and grounding data across streamed events.
    interaction_id: The interaction ID to include in responses.

  Returns:
    LlmResponse if this event produces one, None otherwise.
  """

  if state.has_parse_error:
    return None

  if isinstance(event, StepStart):

    # Streaming function calls follow a sequence of events (https://ai.google.dev/gemini-api/docs/interactions-breaking-changes-may-2026#streaming):
    # 1. StepStart: Delivers the function id and name.
    # 2. StepDelta (multiple): Streams arguments as raw JSON strings via arguments.
    # 3. StepStop: Signals the end of the step, where arguments are finalized and parsed.
    if isinstance(event.step, FunctionCallStep):
      fc = types.FunctionCall(
          id=event.step.id,
          name=event.step.name,
          partial_args=[],
      )
      part = types.Part(function_call=fc)
      state.parts.append(part)
      if event.index is not None:
        state.fc_parts_by_index[event.index] = part

      return LlmResponse(
          content=types.Content(role='model', parts=[part]),
          partial=True,
          turn_complete=False,
          interaction_id=interaction_id,
      )
    if isinstance(event.step, FunctionResultStep):
      state.function_result_steps_by_index[event.index] = event.step

  elif isinstance(event, StepDelta):
    if event.metadata and event.metadata.total_usage is not None:
      state.total_usage = event.metadata.total_usage
    delta = event.delta

    # Dispatch on the delta class, not on its ``type`` tag, so each handler can
    # declare the one delta it reads. A renamed class fails at import; a renamed
    # tag string would leave a branch that silently never matches.
    if isinstance(delta, TextDelta):
      return _handle_text(delta, state, interaction_id, event.index)
    elif isinstance(delta, ThoughtSummaryDelta):
      return _handle_thought_summary(delta, state, interaction_id, event.index)
    elif isinstance(delta, ThoughtSignatureDelta):
      return _handle_thought_signature(delta, state, interaction_id)
    elif isinstance(delta, (ImageDelta, AudioDelta, VideoDelta, DocumentDelta)):
      return _handle_media(delta, state, interaction_id)
    elif isinstance(delta, ArgumentsDelta):
      return _handle_arguments_delta(delta, state, interaction_id, event.index)
    elif isinstance(delta, CodeExecutionCallDelta):
      return _handle_code_execution_call(delta, state, interaction_id)
    elif isinstance(delta, CodeExecutionResultDelta):
      return _handle_code_execution_result(delta, state, interaction_id)
    elif isinstance(delta, GoogleSearchCallDelta):
      return _handle_google_search_call(delta, state, interaction_id)
    elif isinstance(delta, GoogleSearchResultDelta):
      return _handle_google_search_result(delta, state, interaction_id)
    elif isinstance(delta, TextAnnotationDelta):
      return _handle_text_annotation(delta, state, interaction_id)
    elif isinstance(delta, FunctionResultDelta):
      return _handle_function_result(delta, state, interaction_id, event.index)
    else:
      return _handle_unknown_delta(delta, state, interaction_id)

  elif isinstance(event, StepStop):
    target_part = _resolve_streaming_function_call_part(event.index, state)
    if target_part is not None and target_part.function_call:
      fc = target_part.function_call
      if fc.partial_args is not None:
        arg_str = ''.join(pa.string_value or '' for pa in fc.partial_args)

        args: dict[str, Any] = {}
        if arg_str:
          parse_error: str | None = None
          try:
            parsed = json.loads(arg_str)
          except json.JSONDecodeError as e:
            parse_error = str(e)
          else:
            if isinstance(parsed, dict):
              args = parsed
            else:
              parse_error = f'expected JSON object, got {type(parsed).__name__}'
          if parse_error is not None:
            logger.error(
                'Failed to parse function call args: %s. arg_str: %s',
                parse_error,
                arg_str,
            )
            state.parts = [p for p in state.parts if p is not target_part]
            state.fc_parts_by_index = {
                idx: p
                for idx, p in state.fc_parts_by_index.items()
                if p is not target_part
            }
            state.has_parse_error = True
            return LlmResponse(
                error_code='JSON_PARSE_ERROR',
                error_message='Failed to parse function call arguments',
                turn_complete=True,
                finish_reason=types.FinishReason.STOP,
                interaction_id=interaction_id,
            )

        fc.args = args
        fc.partial_args = None

    return None

  elif isinstance(event, InteractionCompletedEvent):
    grounding_metadata = _build_grounding_metadata(state)
    # Only a finished turn may persist its buffered parts as a final response;
    # a failed, cancelled or over-budget interaction is an error even after
    # partial output streamed.
    finish_reason = _finished_turn_reason(event.interaction.status)
    if finish_reason is not None and (
        state.parts or grounding_metadata is not None
    ):
      content = (
          types.Content(role='model', parts=_coalesce_text_parts(state))
          if state.parts
          else None
      )
      error_code, error_message = _max_tokens_error(finish_reason, state.parts)
      return LlmResponse(
          content=content,
          grounding_metadata=grounding_metadata,
          usage_metadata=_build_usage_metadata(
              event.interaction.usage or state.total_usage
          ),
          partial=False,
          turn_complete=True,
          finish_reason=finish_reason,
          error_code=error_code,
          error_message=error_message,
          interaction_id=interaction_id,
          model_version=event.interaction.model,
      )
    if (
        state.has_status_error
        and event.interaction.status in _UNSUCCESSFUL_INTERACTION_STATUSES
    ):
      return None
    if (
        finish_reason is None
        and state.parts
        and event.interaction.status not in _UNSUCCESSFUL_INTERACTION_STATUSES
    ):
      logger.warning(
          'Interactions streaming converter discarded %d streamed part(s):'
          ' interaction %s completed with status %r.',
          len(state.parts),
          interaction_id,
          event.interaction.status,
      )
    # Unfinished, or no streaming parts or grounding collected: convert the
    # final interaction.
    response = convert_interaction_to_llm_response(event.interaction)
    if response.usage_metadata is None:
      response.usage_metadata = _build_usage_metadata(state.total_usage)
    return response

  elif isinstance(event, Interaction):
    # Fallback for legacy interaction events without lifecycle
    return convert_interaction_to_llm_response(event)

  elif isinstance(event, InteractionStatusUpdate):
    if event.status in _UNSUCCESSFUL_INTERACTION_STATUSES:
      state.has_status_error = True
      error_code, error_message = _unsuccessful_status_error(event.status)
      return LlmResponse(
          error_code=error_code,
          error_message=error_message,
          usage_metadata=_build_usage_metadata(
              event.usage or state.total_usage
          ),
          turn_complete=True,
          interaction_id=interaction_id,
      )

  elif isinstance(event, ErrorEvent):
    error = event.error
    return LlmResponse(
        error_code=error.code if error else 'UNKNOWN_ERROR',
        error_message=error.message if error else 'Unknown error',
        turn_complete=True,
        interaction_id=interaction_id,
    )

  return None


def _unwarned_params_set_on(
    config: types.GenerateContentConfig, names: tuple[str, ...]
) -> list[str]:
  """Return the names the caller set that have not been warned about yet."""
  return [
      name
      for name in names
      if getattr(config, name) is not None
      and name not in _WARNED_SAMPLING_PARAMS
  ]


def build_generation_config(
    config: types.GenerateContentConfig,
) -> GenerationConfigParam:
  """Build generation config dict for interactions API.

  Only the parameters that reach the interactions API are carried over. A
  sampling parameter that would be discarded before the request is sent is
  logged as ignored, once per parameter per process, naming whether the client
  or the API is the one that cannot carry it.

  Args:
    config: The GenerateContentConfig to extract parameters from.

  Returns:
    A dictionary containing generation configuration parameters.
  """
  generation_config: GenerationConfigParam = {}
  if config.max_output_tokens is not None:
    generation_config['max_output_tokens'] = config.max_output_tokens
  if config.stop_sequences:
    generation_config['stop_sequences'] = config.stop_sequences
  if config.seed is not None:
    generation_config['seed'] = config.seed
  for name in _DECLARED_SAMPLING_PARAMS:
    value = getattr(config, name)
    if value is not None:
      # Not a literal key: which of these the TypedDict declares depends on
      # the installed google-genai.
      generation_config[name] = value  # type: ignore[literal-required]
  thinking = config.thinking_config
  level = thinking.thinking_level if thinking else None
  if level and level != types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED:
    generation_config['thinking_level'] = cast('ThinkingLevel', level.lower())

  undeclared = _unwarned_params_set_on(config, _UNDECLARED_SAMPLING_PARAMS)
  if undeclared:
    _WARNED_SAMPLING_PARAMS.update(undeclared)
    logger.warning(
        'The installed google-genai has no field for %s on the interactions'
        ' request, so they are dropped before the request is sent even though'
        ' the API itself applies them. Applying them needs a google-genai'
        ' release that declares those fields.',
        ', '.join(undeclared),
    )

  unsupported = _unwarned_params_set_on(config, _UNSUPPORTED_SAMPLING_PARAMS)
  if unsupported:
    _WARNED_SAMPLING_PARAMS.update(unsupported)
    logger.warning(
        'The interactions API has no equivalent for %s, so the model decodes'
        ' with its own defaults instead. Unset them, or turn off'
        ' use_interactions_api to have them applied.',
        ', '.join(unsupported),
    )
  return generation_config


def extract_system_instruction(
    config: types.GenerateContentConfig,
) -> str | None:
  """Extract system instruction as a string from config.

  Args:
    config: The GenerateContentConfig containing the system instruction.

  Returns:
    The system instruction as a string, or None if not present.
  """
  if config.system_instruction is None:
    return None

  if isinstance(config.system_instruction, str):
    return config.system_instruction
  elif isinstance(config.system_instruction, types.Content):
    # Extract text from Content
    texts = []
    if config.system_instruction.parts:
      for part in config.system_instruction.parts:
        if part.text:
          texts.append(part.text)
    return '\n'.join(texts) if texts else None
  return None


def _build_tool_log(tool: ToolParam) -> str:
  """Build a log string for a single tool.

  Args:
    tool: The ToolParam dictionary.

  Returns:
    A formatted string describing the tool.
  """
  tool_type = tool.get('type', 'unknown')
  if tool_type == 'function':
    name = tool.get('name', 'unknown')
    desc = tool.get('description', '')
    params = tool.get('parameters', {})
    params_str = json.dumps(params, default=str) if params else '{}'
    return f'{name}({params_str}): {desc}'
  return f'{tool_type}'


def _format_step_result_log(result: object) -> str:
  result_str = (
      result if isinstance(result, str) else json.dumps(result, default=str)
  )
  if len(result_str) > 200:
    return result_str[:200] + '...'
  return result_str


def _format_request_step_log(step: StepParam) -> str:
  step_dict = cast('Mapping[str, object]', step)
  step_type = step_dict.get('type')
  label = step_type or step_dict.get('role') or 'unknown'

  if 'content' in step_dict:
    raw_content = step_dict.get('content')
    if isinstance(raw_content, str):
      truncated = (
          raw_content[:200] + '...' if len(raw_content) > 200 else raw_content
      )
      return f'  [{label}]: text: "{truncated}"'
    contents = cast('list[Mapping[str, object]]', raw_content or [])
    content_strs = []
    for content in contents:
      content_type = content.get('type', 'unknown')
      if content_type == 'text':
        text = content.get('text', '')
        if isinstance(text, str) and len(text) > 200:
          text = text[:200] + '...'
        content_strs.append(f'text: "{text}"')
      elif content_type == 'function_call':
        name = content.get('name', '')
        args = content.get('arguments', {})
        content_strs.append(
            f'function_call: {name}({json.dumps(args, default=str)})'
        )
      elif content_type == 'function_result':
        call_id = content.get('call_id', '')
        result_str = _format_step_result_log(content.get('result', ''))
        content_strs.append(f'function_result[{call_id}]: {result_str}')
      else:
        content_strs.append(f'{content_type}: ...')
    return f'  [{label}]: {", ".join(content_strs)}'

  if step_type == 'function_call':
    name = step_dict.get('name', '')
    args = step_dict.get('arguments', {})
    return f'  [function_call]: {name}({json.dumps(args, default=str)})'

  if step_type == 'function_result':
    call_id = step_dict.get('call_id', '')
    result_str = _format_step_result_log(step_dict.get('result', ''))
    call_prefix = f'[{call_id}] ' if call_id else ''
    return f'  [function_result]: {call_prefix}{result_str}'

  return f'  [{label}]: ...'


def build_interactions_request_log(
    model: str,
    input_steps: list[StepParam],
    system_instruction: str | None,
    tools: list[ToolParam] | None,
    generation_config: dict[str, object] | Mapping[str, object] | None,
    previous_interaction_id: str | None,
    stream: bool,
) -> str:
  """Build a log string for an interactions API request.

  Args:
    model: The model name.
    input_steps: The input steps to send.
    system_instruction: The system instruction.
    tools: The tools configuration.
    generation_config: The generation config.
    previous_interaction_id: The previous interaction ID for chaining.
    stream: Whether streaming is enabled.

  Returns:
    A formatted log string describing the request.
  """
  steps_logs = [_format_request_step_log(step) for step in input_steps]

  # Format tools for logging
  tools_logs = []
  if tools:
    for tool in tools:
      tools_logs.append(f'  {_build_tool_log(tool)}')

  # Format generation config
  config_str = (
      json.dumps(generation_config, default=str) if generation_config else '{}'
  )

  return f"""
Interactions API Request:
-----------------------------------------------------------
Model: {model}
Stream: {stream}
Previous Interaction ID: {previous_interaction_id}
-----------------------------------------------------------
System Instruction:
{system_instruction or '(none)'}
-----------------------------------------------------------
Generation Config:
{config_str}
-----------------------------------------------------------
Input Steps:
{_NEW_LINE.join(steps_logs) if steps_logs else '(none)'}
-----------------------------------------------------------
Tools:
{_NEW_LINE.join(tools_logs) if tools_logs else '(none)'}
-----------------------------------------------------------
"""


_MAX_LOGGED_TEXT_CHARS = 300


def _truncate_for_log(text: str, limit: int = _MAX_LOGGED_TEXT_CHARS) -> str:
  """Shortens text so one long output cannot flood the log."""
  return text if len(text) <= limit else text[:limit] + '...'


def build_interactions_response_log(interaction: Interaction) -> str:
  """Build a log string for an interactions API response.

  Args:
    interaction: The Interaction response object.

  Returns:
    A formatted log string describing the response.
  """
  # Extract basic info
  interaction_id = getattr(interaction, 'id', 'unknown')
  status = getattr(interaction, 'status', 'unknown')

  # Extract outputs
  outputs_logs = []
  if hasattr(interaction, 'steps') and interaction.steps:
    for step in interaction.steps:
      output_type = getattr(step, 'type', 'unknown')
      if output_type == 'text':
        text = getattr(step, 'text', '')
        if len(text) > 300:
          text = text[:300] + '...'
        outputs_logs.append(f'  text: "{text}"')
      elif output_type == 'function_call':
        name = getattr(step, 'name', '')
        args = getattr(step, 'arguments', {})
        outputs_logs.append(f'  function_call: {name}({json.dumps(args)})')
      elif output_type == 'model_output':
        for content in getattr(step, 'content', None) or []:
          content_type = getattr(content, 'type', 'unknown')
          if content_type == 'text':
            text = _truncate_for_log(getattr(content, 'text', '') or '')
            outputs_logs.append(f'  text: "{text}"')
          else:
            outputs_logs.append(f'  {content_type}: ...')
      else:
        outputs_logs.append(f'  {output_type}: ...')

  # Extract usage
  usage_str = '(none)'
  if hasattr(interaction, 'usage') and interaction.usage:
    usage = interaction.usage
    input_tokens = getattr(usage, 'total_input_tokens', 0) or 0
    output_tokens = getattr(usage, 'total_output_tokens', 0) or 0
    usage_str = f'input_tokens: {input_tokens}, output_tokens: {output_tokens}'

  error_str = '(none)'
  if interaction.errors:
    error_str = _NEW_LINE.join(
        f'{error.code or "unknown"}: {error.message or "unknown"}'
        for error in interaction.errors
    )

  return f"""
Interactions API Response:
-----------------------------------------------------------
Interaction ID: {interaction_id}
Status: {status}
-----------------------------------------------------------
Outputs:
{_NEW_LINE.join(outputs_logs) if outputs_logs else '(none)'}
-----------------------------------------------------------
Usage:
{usage_str}
-----------------------------------------------------------
Error:
{error_str}
-----------------------------------------------------------
"""


def build_interactions_event_log(event: InteractionSSEEvent) -> str:
  """Build a log string for an interactions API streaming event.

  Args:
    event: The streaming event from interactions API.

  Returns:
    A formatted log string describing the event.
  """
  event_type = getattr(event, 'event_type', 'unknown')
  event_id = getattr(event, 'id', None)

  details = []

  if event_type == 'step.delta':
    delta = getattr(event, 'delta', None)
    if delta:
      delta_type = getattr(delta, 'type', 'unknown')
      if delta_type == 'text':
        text = getattr(delta, 'text', '')
        if len(text) > 100:
          text = text[:100] + '...'
        details.append(f'text: "{text}"')
      elif delta_type == 'function_call':
        name = getattr(delta, 'name', '')
        args = getattr(delta, 'arguments', {})
        details.append(f'function_call: {name}({json.dumps(args)})')
      else:
        details.append(f'{delta_type}: ...')

  elif event_type in (
      'interaction.completed',
      'interaction.requires_action',
      'interaction.status_update',
  ):
    # Lifecycle events nest the status under ``interaction``; status updates
    # carry it at the top level.
    interaction = getattr(event, 'interaction', None)
    status = (
        getattr(interaction, 'status', None)
        or getattr(event, 'status', None)
        or 'unknown'
    )
    details.append(f'status: {status}')

  elif event_type in ('error', 'interaction.error'):
    # The SDK's ErrorEvent nests code and message under ``error``.
    error = getattr(event, 'error', None)
    code = (
        getattr(error, 'code', None)
        or getattr(event, 'code', None)
        or 'unknown'
    )
    message = (
        getattr(error, 'message', None)
        or getattr(event, 'message', None)
        or 'unknown'
    )
    details.append(f'error: {code} - {message}')

  details_str = ', '.join(details) if details else ''
  id_str = f' (id: {event_id})' if event_id else ''

  return f'Interactions SSE Event: {event_type}{id_str} [{details_str}]'


def _get_latest_user_contents(
    contents: list[types.Content],
) -> list[types.Content]:
  """Extract the latest turn contents for interactions API.

  For interactions API with previous_interaction_id, we only need to send
  the current turn's messages since prior history is maintained by
  the interaction chain. The preceding model turn with the function_call
  is already encapsulated in the previous_interaction_id state.

  Args:
    contents: The full list of content messages.

  Returns:
    A list containing the contents needed for the current turn.
  """
  if not contents:
    return []

  # Find the latest continuous user messages from the end
  latest_user_contents: list[types.Content] = []
  index = len(contents) - 1
  while index >= 0 and contents[index].role == 'user':
    latest_user_contents.append(contents[index])
    index -= 1

  latest_user_contents.reverse()

  # The thought signature Gemini model needs back sits on the preceding
  # model turn, outside the user-only window above. Carry just those parts
  # across; the rest of that turn is already server-side under
  # previous_interaction_id.
  if index >= 0:
    signature_parts = [
        part for part in contents[index].parts or [] if part.thought_signature
    ]
    if signature_parts:
      latest_user_contents.insert(
          0, types.Content(role='model', parts=signature_parts)
      )

  return latest_user_contents


async def _wait_for_interaction(
    api_client: Client,
    interaction: Interaction,
    *,
    extra_headers: dict[str, str] | None = None,
    api_version: str | None = None,
) -> Interaction:
  """Re-read a pending interaction until the API reports a final status.

  ``interactions.create`` returns once the work is accepted, not once it is
  done, so a deferred request comes back ``queued`` carrying an id and no
  output. Polling here keeps that off the callers: the generator still yields
  one response per turn, and it holds the finished result.

  There is no client-side deadline. The server already bounds the wait with
  the interaction's own completion timeout (24 hours by default) and reports
  the outcome as a final status, and nothing on the client can resume a queued
  interaction, so giving up early would abandon work that runs anyway. A
  caller that needs to stop sooner can cancel the surrounding task: the sleep
  between polls is a cancellation point.

  Args:
    api_client: The Google GenAI client.
    interaction: The pending interaction returned by ``interactions.create``.
    extra_headers: Optional per-request HTTP headers forwarded to each poll.
    api_version: Optional per-request API version forwarded to each poll.

  Returns:
    The interaction as of the first read that reported a final status.
  """
  logger.info(
      'Interaction %s is %s; waiting for the result.',
      interaction.id,
      interaction.status,
  )
  interaction_id = interaction.id
  delay = _POLL_INITIAL_DELAY_SECONDS
  consecutive_errors = 0
  request_kwargs: dict[str, Any] = {'extra_headers': extra_headers}
  if api_version is not None:
    request_kwargs['api_version'] = api_version
  while interaction.status in _PENDING_INTERACTION_STATUSES:
    if interaction_id is None:
      raise ValueError(
          f'Interaction is {interaction.status} but has no id to poll.'
      )
    await asyncio.sleep(delay)
    delay = min(delay * 2, _POLL_MAX_DELAY_SECONDS)
    try:
      interaction = await api_client.aio.interactions.get(
          interaction_id, stream=False, **request_kwargs
      )
    except Exception as e:  # pylint: disable=broad-except
      # Absorb a failed read rather than abandoning accepted work. Cancelling
      # the surrounding task still stops the wait: CancelledError derives from
      # BaseException, so it is not caught here.
      consecutive_errors += 1
      if consecutive_errors >= _POLL_MAX_CONSECUTIVE_ERRORS:
        logger.error(
            'Giving up on interaction %s after %d consecutive failed reads.',
            interaction_id,
            consecutive_errors,
        )
        raise
      logger.warning(
          'Failed to read interaction %s (%d/%d consecutive); retrying: %s',
          interaction_id,
          consecutive_errors,
          _POLL_MAX_CONSECUTIVE_ERRORS,
          e,
      )
      continue
    consecutive_errors = 0
    logger.debug('Interaction %s is %s.', interaction_id, interaction.status)

  logger.info(
      'Interaction %s reached status %s.', interaction.id, interaction.status
  )
  if logger.isEnabledFor(logging.DEBUG):
    logger.debug(build_interactions_response_log(interaction))
  return interaction


def _drop_echoed_input_steps(interaction: Interaction) -> Interaction:
  """Strip the request's own input steps from a polled interaction.

  ``interactions.get`` lists the steps the request sent (``user_input``,
  ``function_result``) ahead of the model's output, while
  ``interactions.create`` returns the output alone. Converting the echoed
  ``function_result`` would put a ``function_response`` part on the model's
  reply, so the turn never reads as final and the agent calls the model
  again on every turn.

  Keeps only the steps after the last input step. Locating the boundary by
  step type rather than by counting the sent steps keeps this correct when
  the API echoes only some of them (e.g. not the thought signature).

  Args:
    interaction: The interaction as read back by ``interactions.get``.

  Returns:
    The interaction holding only the model's output steps; the same object
    when it carries no input steps.
  """
  steps = interaction.steps or []
  last_input = max(
      (
          i
          for i, step in enumerate(steps)
          if isinstance(step, (UserInputStep, FunctionResultStep))
      ),
      default=None,
  )
  if last_input is None:
    return interaction
  return interaction.model_copy(update={'steps': steps[last_input + 1 :]})


async def _create_interactions(
    api_client: Client,
    *,
    create_kwargs: dict[str, Any],
    stream: bool,
    extra_headers: dict[str, str] | None = None,
    api_version: str | None = None,
) -> AsyncGenerator[LlmResponse, None]:
  """Issue ``interactions.create`` and convert the response(s) to LlmResponses.

  This is the shared transport + conversion loop. The caller assembles
  ``create_kwargs`` (``model`` or ``agent``, ``input``, ``tools``, etc.); this
  helper owns issuing the call and mapping the stream to ``LlmResponse``s.

  A non-streaming create that comes back still pending -- a deferred request
  returns ``queued`` as soon as it is accepted -- is polled to completion
  before anything is yielded, so every caller sees a finished result.

  Args:
    api_client: The Google GenAI client.
    create_kwargs: Keyword arguments passed verbatim to
      ``api_client.aio.interactions.create`` (excluding ``stream``,
      ``extra_headers``, and ``api_version``).
    stream: Whether to stream the response.
    extra_headers: Optional per-request HTTP headers forwarded to
      ``interactions.create`` (e.g. ADK tracking headers merged with any
      user-supplied headers). ``None`` sends no extra headers.
    api_version: Optional per-request API version, applied only for default
      Gemini Developer API clients (falling back to ``v1beta`` when ``None``).

  Yields:
    LlmResponse objects converted from interaction responses.
  """
  current_interaction_id: str | None = None
  current_environment_id: str | None = None
  resolved_api_version = _default_gemini_api_version(
      api_client, explicit_api_version=api_version
  )
  request_kwargs: dict[str, Any] = {'extra_headers': extra_headers}
  if resolved_api_version is not None:
    request_kwargs['api_version'] = resolved_api_version

  if stream:
    responses = await api_client.aio.interactions.create(
        **create_kwargs, stream=True, **request_kwargs
    )
    state = _StreamState()
    async for event in responses:
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(build_interactions_event_log(event))
      interaction_id = _extract_stream_interaction_id(event)
      if interaction_id:
        current_interaction_id = interaction_id
      environment_id = _extract_stream_environment_id(event)
      if environment_id:
        current_environment_id = environment_id
      llm_response = convert_interaction_event_to_llm_response(
          event, state, current_interaction_id
      )
      if llm_response:
        llm_response.environment_id = current_environment_id
        yield llm_response
  else:
    interaction = await api_client.aio.interactions.create(
        **create_kwargs, stream=False, **request_kwargs
    )
    logger.info('Interaction response received.')
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(build_interactions_response_log(interaction))
    if interaction.status in _PENDING_INTERACTION_STATUSES:
      interaction = await _wait_for_interaction(
          api_client,
          interaction,
          extra_headers=extra_headers,
          api_version=resolved_api_version,
      )
      interaction = _drop_echoed_input_steps(interaction)
    llm_response = convert_interaction_to_llm_response(interaction)
    llm_response.environment_id = interaction.environment_id
    yield llm_response


async def generate_content_via_interactions(
    api_client: Client,
    llm_request: LlmRequest,
    stream: bool,
    *,
    service_tier: ServiceTier | str | None = None,
    exclude_runtime_tag: bool = False,
) -> AsyncGenerator[LlmResponse, None]:
  """Generate content using the interactions API.

  The interactions API provides stateful conversation capabilities. When
  previous_interaction_id is set in the request, the API chains interactions
  instead of requiring full conversation history.

  Note: Context caching is not used with the Interactions API since it
  maintains conversation state via previous_interaction_id.

  Args:
    api_client: The Google GenAI client.
    llm_request: The LLM request to send.
    stream: Whether to stream the response.
    service_tier: Optional serving tier. ``deferred`` queues the request to run
      on off-peak capacity and cannot be combined with streaming.
    exclude_runtime_tag: Whether the tracking headers must leave out the hosting
      runtime tag. True when api_client targets a non-Google endpoint.

  Yields:
    LlmResponse objects converted from interaction responses.

  Raises:
    ValueError: If ``deferred`` is combined with streaming.
  """
  if service_tier == ServiceTier.DEFERRED and stream:
    raise ValueError(
        "service_tier='deferred' cannot be used with streaming. A deferred"
        ' request is queued to run on off-peak capacity and returns an'
        ' interaction id instead of a result, so there is nothing to stream.'
        ' Use StreamingMode.NONE.'
    )

  # When previous_interaction_id is set, only send the latest continuous
  # user messages (the current turn) instead of full conversation history
  contents = llm_request.contents
  if llm_request.previous_interaction_id and contents:
    contents = _get_latest_user_contents(contents)

  # Convert contents to interactions API format
  input_steps = _convert_contents_to_steps(contents)
  interaction_tools = convert_tools_config_to_interactions_format(
      llm_request.config
  )
  system_instruction = extract_system_instruction(llm_request.config)
  generation_config = build_generation_config(llm_request.config)

  # Get previous interaction ID for stateful conversations
  previous_interaction_id = llm_request.previous_interaction_id

  # Log the request
  logger.info(
      'Sending request via interactions API, model: %s, stream: %s, '
      'previous_interaction_id: %s',
      llm_request.model,
      stream,
      previous_interaction_id,
  )

  if logger.isEnabledFor(logging.DEBUG):
    logger.debug(
        build_interactions_request_log(
            model=llm_request.model or '',
            input_steps=input_steps,
            system_instruction=system_instruction,
            tools=interaction_tools if interaction_tools else None,
            generation_config=(
                generation_config if generation_config else None
            ),
            previous_interaction_id=previous_interaction_id,
            stream=stream,
        )
    )

  # Assemble the create() kwargs for the model path and delegate the
  # transport + conversion loop to the shared helper.
  create_kwargs: dict[str, Any] = {
      'model': llm_request.model,
      'input': input_steps,
      'system_instruction': system_instruction,
      'tools': interaction_tools if interaction_tools else None,
      'generation_config': generation_config if generation_config else None,
      'previous_interaction_id': previous_interaction_id,
  }

  if service_tier:
    create_kwargs['service_tier'] = service_tier
    if service_tier == ServiceTier.DEFERRED:
      # The API rejects deferred without this. 'store' is deliberately left
      # unset: it already defaults on for a background call, and sending
      # store=False is rejected outright.
      create_kwargs['background'] = True

  # Re-merge tracking headers into any request-time headers (idempotent) so the
  # interactions path forwards user-supplied headers instead of dropping them.
  config_headers = None
  request_api_version: str | None = None
  if llm_request.config and llm_request.config.http_options:
    config_headers = llm_request.config.http_options.headers
    request_api_version = llm_request.config.http_options.api_version
  extra_headers = merge_tracking_headers(
      config_headers, exclude_runtime_tag=exclude_runtime_tag
  )

  async for llm_response in _create_interactions(
      api_client,
      create_kwargs=create_kwargs,
      stream=stream,
      extra_headers=extra_headers,
      api_version=request_api_version,
  ):
    yield llm_response
