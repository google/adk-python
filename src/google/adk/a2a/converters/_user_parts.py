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

"""Limits an A2A request message to the parts a caller may contribute."""

from __future__ import annotations

from collections.abc import Sequence

from google.genai import types as genai_types

from ...flows.llm_flows.context._fencing import quote_untrusted
from .utils import ADK_METADATA_KEY_PREFIX

_THOUGHT_SIGNATURE_METADATA_KEY = ADK_METADATA_KEY_PREFIX + 'thought_signature'


class DisallowedUserPartError(ValueError):
  """An A2A request carries a part that a caller may not send."""


def _code_part_as_text(part: genai_types.Part) -> genai_types.Part | None:
  """Returns a code execution part as quoted text, or None for other parts."""
  if part.executable_code is not None:
    label, content = 'Executed code', part.executable_code.code
  elif part.code_execution_result is not None:
    label, content = 'Code execution result', part.code_execution_result.output
  else:
    return None
  return genai_types.Part(text=f'{label}:\n{quote_untrusted(content or "")}')


def _without_thought_signature(
    part: genai_types.Part,
) -> genai_types.Part | None:
  """Returns the part without a thought signature, or None if it is empty."""
  metadata = part.part_metadata or {}
  if (
      part.thought_signature is None
      and _THOUGHT_SIGNATURE_METADATA_KEY not in metadata
  ):
    return part
  if not (
      part.text or part.inline_data or part.file_data or part.function_response
  ):
    return None
  remaining = {
      key: value
      for key, value in metadata.items()
      if key != _THOUGHT_SIGNATURE_METADATA_KEY
  }
  return part.model_copy(
      update={'thought_signature': None, 'part_metadata': remaining or None}
  )


def to_user_parts(parts: Sequence[genai_types.Part]) -> list[genai_types.Part]:
  """Returns the parts a caller may contribute to a user message.

  Thoughts, thought signatures, code execution and server-side tool parts are
  produced by a model, so a caller's copies are dropped or reduced to text.

  Args:
    parts: The parts converted from an A2A request message.

  Returns:
    The parts to use as the user message, in their original order.

  Raises:
    DisallowedUserPartError: If a part is a function call.
  """
  # The runner rejects a function response mixed with text parts, so code parts
  # are dropped instead of turned into text when one is present.
  has_function_response = any(
      part.function_response is not None for part in parts
  )
  user_parts = []
  for part in parts:
    if part.function_call is not None:
      raise DisallowedUserPartError(
          'A2A request cannot contain a function call'
      )
    if (
        part.thought
        or part.tool_call is not None
        or part.tool_response is not None
    ):
      continue
    code_text = _code_part_as_text(part)
    if code_text is not None:
      if not has_function_response:
        user_parts.append(code_text)
      continue
    user_part = _without_thought_signature(part)
    if user_part is not None:
      user_parts.append(user_part)
  return user_parts
