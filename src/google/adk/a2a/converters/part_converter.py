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

"""
module containing utilities for conversion between A2A Part and Google GenAI Part
"""

from __future__ import annotations

import base64
from collections.abc import Callable
import functools
import logging
from typing import Any

from a2a import types as a2a_types
from google.genai import types as genai_types
from pydantic import BaseModel

from .. import _compat
from ...utils.variant_utils import get_google_llm_variant
from ...utils.variant_utils import GoogleLLMVariant
from ._file_uri_policy import DEFAULT_POLICY
from ._file_uri_policy import DisallowedAction
from ._file_uri_policy import DisallowedFileUriError
from ._file_uri_policy import FileUriContext
from ._file_uri_policy import FileUriPolicy
from .utils import _get_adk_metadata_key

logger = logging.getLogger('google_adk.' + __name__)

A2A_DATA_PART_METADATA_TYPE_KEY = 'type'
A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY = 'is_long_running'
A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL = 'function_call'
A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE = 'function_response'
A2A_DATA_PART_METADATA_TYPE_CODE_EXECUTION_RESULT = 'code_execution_result'
A2A_DATA_PART_METADATA_TYPE_EXECUTABLE_CODE = 'executable_code'
A2A_DATA_PART_METADATA_TYPE_TOOL_CALL = 'tool_call'
A2A_DATA_PART_METADATA_TYPE_TOOL_RESPONSE = 'tool_response'
A2A_DATA_PART_TEXT_MIME_TYPE = 'text/plain'
A2A_DATA_PART_START_TAG = b'<a2a_datapart_json>'
A2A_DATA_PART_END_TAG = b'</a2a_datapart_json>'

# Per-part fields that qualify the caller's input media: which slice of it to
# read, at what fidelity. They describe the request the caller made, not the
# conversation it happens in, so a media part is only faithfully transported if
# they travel with it. Model conversation state does not belong on this list.
#
# Each field is spelled out against its own literal transport key rather than
# derived in the loops below, so that a reader looking for where a key is
# written still finds it here.
_MEDIA_CONTROL_PART_FIELDS: dict[str, str] = {
    'video_metadata': _get_adk_metadata_key('video_metadata'),
    'media_resolution': _get_adk_metadata_key('media_resolution'),
}


def _media_control_metadata(part: genai_types.Part) -> dict[str, Any]:
  """Builds the A2A metadata carrying a part's media control fields."""
  meta: dict[str, Any] = {}
  for name, key in _MEDIA_CONTROL_PART_FIELDS.items():
    value = getattr(part, name, None)
    if value is None:
      continue
    if isinstance(value, BaseModel):
      value = value.model_dump(mode='json', by_alias=True, exclude_none=True)
    meta[key] = value
  return meta


def _media_control_fields(meta: Any) -> tuple[dict[str, Any], Any]:
  """Reads the media control fields an A2A part is carrying, if any.

  Returns the fields to set on the genai part along with the remaining part
  metadata, which no longer carries the keys that were read: they are the part's
  own fields now, so leaving them behind would duplicate them on the way back
  out and make a second hop differ from the first.

  Unknown names are skipped so that a part sent by a peer built against a newer
  google-genai does not fail to convert here. Their keys stay in the metadata,
  which is the only place this build can still carry them.
  """
  if not meta:
    return {}, meta
  fields: dict[str, Any] = {}
  read_keys: set[str] = set()
  for name, key in _MEDIA_CONTROL_PART_FIELDS.items():
    if name not in genai_types.Part.model_fields:
      continue
    value = meta.get(key)
    if value is not None:
      fields[name] = value
      read_keys.add(key)
  if not read_keys:
    return fields, meta
  return fields, {k: v for k, v in meta.items() if k not in read_keys}


A2APartToGenAIPartConverter = Callable[
    [a2a_types.Part],
    genai_types.Part | None | list[genai_types.Part],
]
GenAIPartToA2APartConverter = Callable[
    [genai_types.Part],
    a2a_types.Part | None | list[a2a_types.Part],
]


def _decode_thought_signature(meta: dict[str, Any] | None) -> bytes | None:
  """Reads the shared text and data part signature metadata."""
  sig_value = (meta or {}).get(_get_adk_metadata_key('thought_signature'))
  if isinstance(sig_value, bytes):
    return sig_value
  if isinstance(sig_value, str):
    try:
      return base64.b64decode(sig_value)
    except ValueError:
      logger.warning('Failed to decode thought_signature: %s', sig_value)
  return None


_MAX_PLACEHOLDER_VALUE_LENGTH = 128
_LOGGED_URI_SCHEMES = ('gs', 'https', 'http', 'file', 'data', 'ftp', 's3')
_FILE_URI_PLACEHOLDER_PREFIX = '[A2A file reference not loaded:'


def is_file_uri_placeholder(part: genai_types.Part) -> bool:
  """Returns whether ``part`` is the text that replaced a blocked file URI."""
  return bool(part.text and part.text.startswith(_FILE_URI_PLACEHOLDER_PREFIX))


def _sanitize_for_placeholder(value: str | None) -> str:
  """Keeps a caller-chosen string on one line and inside quotes."""
  if not value:
    return ''
  chars = []
  for ch in value:
    code = ord(ch)
    if code < 0x20 or 0x7F <= code <= 0x9F or ch in ('\u2028', '\u2029'):
      chars.append(' ')
    elif ch not in ('"', '\\'):
      chars.append(ch)
  return ''.join(chars).strip()[:_MAX_PLACEHOLDER_VALUE_LENGTH]


def _uri_scheme(uri: str | None) -> str:
  """Names a URI's scheme for logs without echoing caller-chosen text."""
  if uri is None:
    return 'none'
  lower_uri = uri.lower()
  for scheme in _LOGGED_URI_SCHEMES:
    if lower_uri.startswith(f'{scheme}:'):
      return scheme
  return 'other'


def _disallowed_file_part(
    *,
    uri: str,
    name: str | None,
    mime_type: str | None,
    part_metadata: Any,
    action: DisallowedAction,
) -> genai_types.Part | None:
  logger.warning(
      'A2A file URI not allowed by the file URI policy (scheme: %s); action:'
      ' %s',
      _uri_scheme(uri),
      action.value,
  )
  if action is DisallowedAction.PLACEHOLDER:
    text = (
        f'{_FILE_URI_PLACEHOLDER_PREFIX}'
        f' name="{_sanitize_for_placeholder(name)}",'
        f' mime="{_sanitize_for_placeholder(mime_type)}"]'
    )
    return genai_types.Part(text=text, part_metadata=part_metadata)
  if action is DisallowedAction.DROP:
    return None
  raise DisallowedFileUriError()


def _filter_function_response_parts(
    function_response: genai_types.FunctionResponse,
    policy: FileUriPolicy,
) -> genai_types.FunctionResponse:
  if not function_response.parts:
    return function_response
  kept = []
  changed = False
  for response_part in function_response.parts:
    file_data = response_part.file_data
    if file_data is not None and file_data.file_uri is not None:
      ctx = FileUriContext(
          uri=file_data.file_uri,
          mime_type=file_data.mime_type,
          name=file_data.display_name,
      )
      if not policy.is_allowed(ctx):
        logger.warning(
            'A2A file URI not allowed by the file URI policy (scheme: %s);'
            ' action: %s',
            _uri_scheme(file_data.file_uri),
            policy.on_disallowed.value,
        )
        if policy.on_disallowed is DisallowedAction.REJECT:
          raise DisallowedFileUriError()
        changed = True
        continue
    kept.append(response_part)
  if not changed:
    return function_response
  return function_response.model_copy(update={'parts': kept or None})


def convert_a2a_part_to_genai_part(
    a2a_part: a2a_types.Part,
    *,
    file_uri_policy: FileUriPolicy | None = None,
) -> genai_types.Part | None:
  """Convert an A2A Part to a Google GenAI Part.

  Args:
    a2a_part: The A2A part to convert.
    file_uri_policy: Decides which file URIs may reach the model. A URI it does
      not admit is handled per ``file_uri_policy.on_disallowed``. When unset,
      ``DEFAULT_POLICY`` applies, which replaces every file URI with a text
      placeholder.

  Returns:
    The converted part, or None when the part has no GenAI equivalent or the
    policy drops it.

  Raises:
    DisallowedFileUriError: A file URI is not admitted and the policy action is
      ``DisallowedAction.REJECT``.
  """

  # part_metadata is only accepted by the Gemini Developer API. In Vertex AI /
  # Enterprise mode it must be omitted to avoid a client-side ValueError.
  def genai_metadata(meta: Any) -> Any:
    if get_google_llm_variant() == GoogleLLMVariant.VERTEX_AI:
      return None
    return meta or None

  if file_uri_policy is None:
    file_uri_policy = DEFAULT_POLICY

  meta = _compat.part_metadata(a2a_part)

  if _compat.is_text_part(a2a_part):
    thought = None
    if meta:
      thought = meta.get(_get_adk_metadata_key('thought'))
    text = _compat.part_text(a2a_part)
    return genai_types.Part(
        text=text,
        thought=thought,
        thought_signature=_decode_thought_signature(meta),
        part_metadata=genai_metadata(meta),
    )

  if _compat.is_file_part(a2a_part):
    media_control, file_meta = _media_control_fields(meta)
    file_uri = _compat.file_part_uri(a2a_part)
    if file_uri is not None:
      mime_type = _compat.file_part_mime_type(a2a_part)
      name = _compat.file_part_name(a2a_part)
      if not file_uri_policy.is_allowed(
          FileUriContext(uri=file_uri, mime_type=mime_type, name=name)
      ):
        return _disallowed_file_part(
            uri=file_uri,
            name=name,
            mime_type=mime_type,
            part_metadata=genai_metadata(file_meta),
            action=file_uri_policy.on_disallowed,
        )
      return genai_types.Part(
          file_data=genai_types.FileData(
              file_uri=file_uri,
              mime_type=mime_type,
              display_name=name,
          ),
          part_metadata=genai_metadata(file_meta),
          **media_control,
      )
    file_bytes = _compat.file_part_bytes(a2a_part)
    if file_bytes is not None:
      return genai_types.Part(
          inline_data=genai_types.Blob(
              data=file_bytes,
              mime_type=_compat.file_part_mime_type(a2a_part),
              display_name=_compat.file_part_name(a2a_part),
          ),
          part_metadata=genai_metadata(file_meta),
          **media_control,
      )
    logger.warning(
        'Cannot convert unsupported file part: %s',
        a2a_part,
    )
    return None

  if _compat.is_data_part(a2a_part):
    data_dict = _compat.data_part_dict(a2a_part)
    meta_key = _get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY)
    part_type = meta.get(meta_key) if meta else None

    thought_signature = _decode_thought_signature(meta)

    if part_type == A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL:
      return genai_types.Part(
          function_call=genai_types.FunctionCall.model_validate(
              data_dict, by_alias=True
          ),
          thought_signature=thought_signature,
          part_metadata=genai_metadata(meta),
      )

    if part_type == A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE:
      function_response = _filter_function_response_parts(
          genai_types.FunctionResponse.model_validate(data_dict, by_alias=True),
          file_uri_policy,
      )
      return genai_types.Part(
          function_response=function_response,
          thought_signature=thought_signature,
          part_metadata=genai_metadata(meta),
      )

    if part_type == A2A_DATA_PART_METADATA_TYPE_CODE_EXECUTION_RESULT:
      return genai_types.Part(
          code_execution_result=genai_types.CodeExecutionResult.model_validate(
              data_dict, by_alias=True
          ),
          thought_signature=thought_signature,
          part_metadata=genai_metadata(meta),
      )

    if part_type == A2A_DATA_PART_METADATA_TYPE_EXECUTABLE_CODE:
      return genai_types.Part(
          executable_code=genai_types.ExecutableCode.model_validate(
              data_dict, by_alias=True
          ),
          thought_signature=thought_signature,
          part_metadata=genai_metadata(meta),
      )

    if part_type == A2A_DATA_PART_METADATA_TYPE_TOOL_CALL:
      return genai_types.Part(
          tool_call=genai_types.ToolCall.model_validate(
              data_dict, by_alias=True
          ),
          thought_signature=thought_signature,
          part_metadata=genai_metadata(meta),
      )

    if part_type == A2A_DATA_PART_METADATA_TYPE_TOOL_RESPONSE:
      return genai_types.Part(
          tool_response=genai_types.ToolResponse.model_validate(
              data_dict, by_alias=True
          ),
          thought_signature=thought_signature,
          part_metadata=genai_metadata(meta),
      )

    # Generic data part: embed as inline blob.
    data_bytes = _compat.data_part_blob_bytes(a2a_part)

    return genai_types.Part(
        inline_data=genai_types.Blob(
            data=A2A_DATA_PART_START_TAG + data_bytes + A2A_DATA_PART_END_TAG,
            mime_type=A2A_DATA_PART_TEXT_MIME_TYPE,
        ),
        part_metadata=genai_metadata(meta),
    )

  logger.warning(
      'Cannot convert unsupported part type: %s for A2A part: %s',
      type(a2a_part),
      a2a_part,
  )
  return None


def make_a2a_part_converter(
    policy: FileUriPolicy,
) -> A2APartToGenAIPartConverter:
  """Returns an A2A-to-GenAI part converter that applies ``policy``."""
  return functools.partial(
      convert_a2a_part_to_genai_part, file_uri_policy=policy
  )


def convert_genai_part_to_a2a_part(
    part: genai_types.Part,
) -> a2a_types.Part | None:
  """Convert a Google GenAI Part to an A2A Part.

  Version-agnostic: A2A parts are built through the ``_compat`` builders
  (``make_text_part``/``make_file_part_with_uri``/``make_file_part_with_bytes``/
  ``make_data_part``/``make_data_part_from_blob``) and metadata is applied via
  ``set_part_metadata``, so the flat-proto (1.x) vs ``Part(root=…)`` (0.3.x)
  divergence stays entirely inside the shim.
  """

  def apply_meta(p: a2a_types.Part, meta: dict[str, Any]) -> None:
    if meta:
      _compat.set_part_metadata(p, meta)

  if part.text is not None:
    p = _compat.make_text_part(part.text)
    meta: dict[str, Any] = {}
    if part.thought is not None:
      meta[_get_adk_metadata_key('thought')] = part.thought
    if part.thought_signature is not None:
      meta[_get_adk_metadata_key('thought_signature')] = base64.b64encode(
          part.thought_signature
      ).decode('utf-8')
    if part.part_metadata:
      meta.update(part.part_metadata)
    apply_meta(p, meta)
    return p

  if part.file_data:
    p = _compat.make_file_part_with_uri(
        uri=part.file_data.file_uri or '',
        mime_type=part.file_data.mime_type or '',
        name=part.file_data.display_name,
    )
    meta = _media_control_metadata(part)
    if part.part_metadata:
      meta.update(part.part_metadata)
    apply_meta(p, meta)
    return p

  if part.inline_data:
    if (
        part.inline_data.mime_type == A2A_DATA_PART_TEXT_MIME_TYPE
        and part.inline_data.data is not None
        and part.inline_data.data.startswith(A2A_DATA_PART_START_TAG)
        and part.inline_data.data.endswith(A2A_DATA_PART_END_TAG)
    ):
      raw_json = part.inline_data.data[
          len(A2A_DATA_PART_START_TAG) : -len(A2A_DATA_PART_END_TAG)
      ]
      return _compat.make_data_part_from_blob(
          raw_json,
          extra_metadata=(
              dict(part.part_metadata) if part.part_metadata else None
          ),
      )
    # A blob with no payload cannot be converted.
    if part.inline_data.data is None:
      return None
    # Generic binary → bytes-backed file part.
    meta = _media_control_metadata(part)
    if part.part_metadata:
      meta.update(part.part_metadata)
    p = _compat.make_file_part_with_bytes(
        data=part.inline_data.data,
        mime_type=part.inline_data.mime_type or '',
        name=part.inline_data.display_name,
    )
    apply_meta(p, meta)
    return p

  # Convert the funcall and function response to A2A DataPart.
  # This is mainly for converting human in the loop and auth request and
  # response.
  # TODO once A2A defined how to service such information, migrate below
  # logic accordingly
  for attr, type_key in [
      ('function_call', A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL),
      ('function_response', A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE),
      (
          'code_execution_result',
          A2A_DATA_PART_METADATA_TYPE_CODE_EXECUTION_RESULT,
      ),
      ('executable_code', A2A_DATA_PART_METADATA_TYPE_EXECUTABLE_CODE),
      ('tool_call', A2A_DATA_PART_METADATA_TYPE_TOOL_CALL),
      ('tool_response', A2A_DATA_PART_METADATA_TYPE_TOOL_RESPONSE),
  ]:
    val = getattr(part, attr, None)
    if val is not None:
      meta = {_get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY): type_key}
      if part.thought_signature is not None:
        meta[_get_adk_metadata_key('thought_signature')] = base64.b64encode(
            part.thought_signature
        ).decode('utf-8')
      if part.part_metadata:
        meta.update(part.part_metadata)
      data_dict = val.model_dump(mode='json', by_alias=True, exclude_none=True)
      return _compat.make_data_part(data=data_dict, metadata=meta)

  logger.warning(
      'Cannot convert unsupported part for Google GenAI part: %s',
      part,
  )
  return None
