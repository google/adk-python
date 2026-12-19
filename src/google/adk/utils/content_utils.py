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

import json
from typing import Any

from google.genai import types
from pydantic import BaseModel
from pydantic_core import to_jsonable_python as _to_jsonable_python

SKIP_THOUGHT_SIGNATURE_VALIDATOR: bytes = b'skip_thought_signature_validator'
"""Placeholder ``Part.thought_signature`` that bypasses backend validation.

Set it on a part you synthesize yourself (a model turn or tool call/response
the model never produced) so the Gemini backend accepts the fabricated part
instead of rejecting it for a missing signature.
"""


def is_audio_part(part: types.Part) -> bool:
  return (
      part.inline_data is not None
      and part.inline_data.mime_type is not None
      and part.inline_data.mime_type.lower().startswith('audio/')
  ) or (
      part.file_data is not None
      and part.file_data.mime_type is not None
      and part.file_data.mime_type.lower().startswith('audio/')
  )


def filter_audio_parts(content: types.Content) -> types.Content | None:
  if not content.parts:
    return None
  filtered_parts = [part for part in content.parts if not is_audio_part(part)]
  if not filtered_parts:
    return None
  return types.Content(role=content.role, parts=filtered_parts)


def _is_adk_live_artifact_part(part: types.Part) -> bool:
  """Returns whether `part` references an internal `_adk_live` artifact."""
  if part.file_data is None:
    return False
  file_uri = part.file_data.file_uri or ''
  return file_uri.startswith('artifact://') and '/_adk_live/' in file_uri


def _filter_media_parts(content: types.Content) -> types.Content | None:
  """Filters media parts out of history replayed to a live connection.

  Removes internal `_adk_live` artifact references (audio and other media
  persisted when `save_live_blob` is enabled) and any remaining audio parts.
  Inline image and video parts (e.g. sent via `send_content`) are kept.

  Args:
    content: The content to filter. It is not modified.

  Returns:
    A new content with the same role and the remaining parts, or None if no
    parts remain.
  """
  if not content.parts:
    return None
  filtered_parts = [
      part
      for part in content.parts
      if not is_audio_part(part) and not _is_adk_live_artifact_part(part)
  ]
  if not filtered_parts:
    return None
  return types.Content(role=content.role, parts=filtered_parts)


def _filter_media_history(history: list[types.Content]) -> list[types.Content]:
  """Filters media parts out of every content in a replayed history.

  Applies `_filter_media_parts` to each content and leaves out the contents
  with no parts left.

  Args:
    history: The history to filter. It is not modified.

  Returns:
    The filtered contents, in their original order.
  """
  return [
      filtered
      for content in history
      if (filtered := _filter_media_parts(content)) is not None
  ]


def extract_text_from_content(
    content: types.Content | None, splitter: str = ''
) -> str:
  """Extracts text from a Content object, filtering out thoughts.

  Args:
    content: The content object to extract text from, or None.
    splitter: Separator used when joining text across parts. Defaults to `''`
      for chunked model output that forms a single logical string; callers
      joining distinct user text parts typically pass `' '`.

  Returns:
    The joined non-thought text from `content`, or `''` if `content` is None or
    contains no non-empty non-thought text parts.
  """
  if not content or not content.parts:
    return ''
  return splitter.join(
      p.text for p in content.parts if p.text and not p.thought
  )


def to_user_content(value: Any) -> types.Content:
  """Coerces an arbitrary value into a user-role Content.

  - types.Content -> re-wrapped with role='user' (parts list shared, not
    deep-copied)
  - str -> single text part
  - BaseModel -> model_dump_json() text part
  - dict/list -> JSON text part (rich Python types and dict keys converted to
    JSON values; non-ASCII preserved)
  - anything else -> str() text part
  """
  if isinstance(value, types.Content):
    return types.Content(role='user', parts=value.parts)
  if isinstance(value, str):
    text = value
  elif isinstance(value, BaseModel):
    text = value.model_dump_json()
  elif isinstance(value, (dict, list)):
    try:
      text = json.dumps(value, ensure_ascii=False)
    except TypeError:
      text = json.dumps(
          _to_jsonable_python(value, by_alias=False), ensure_ascii=False
      )
  else:
    text = str(value)
  return types.Content(role='user', parts=[types.Part(text=text)])
