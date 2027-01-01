# Copyright 2027 Google LLC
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

"""The JSON of an A2A data part, which ADK keeps as a tagged text blob.

This lives outside the `a2a` package because that one needs the optional
`a2a-sdk` dependency.
"""

from __future__ import annotations

import json
from typing import Any

from google.genai import types

A2A_DATA_PART_START_TAG = b'<a2a_datapart_json>'
A2A_DATA_PART_END_TAG = b'</a2a_datapart_json>'


def _is_whole_data_part_stored() -> bool:
  """Whether `part_converter` stores a whole `DataPart`, not only its `data`.

  a2a-sdk 0.3 does and 1.x doesn't. The JSON alone can't tell them apart, since
  an answer can have `kind` and `data` keys of its own.
  """
  try:
    from ..a2a import _compat
  except ImportError:  # No a2a-sdk, so no `DataPart` either.
    return False
  return not _compat.IS_A2A_V1


def _is_internal_field(name: str, value: Any) -> bool:
  """Whether a field of a data part is one that carries no answer in a `Part`.

  A value that a part cannot have there belongs to the answer of an agent that
  uses the same name.
  """
  if name == 'thought':
    return value is True
  if name == 'thoughtSignature':
    return isinstance(value, str)
  return name in ('partMetadata', 'toolCall', 'toolResponse') and isinstance(
      value, dict
  )


def get_a2a_data(part: types.Part) -> Any:
  """Returns the value of an A2A data part, or None if `part` has no such value.

  Thoughts, files and data without an answer in it all give None.
  """
  data = (part.inline_data and part.inline_data.data) or b''
  if (
      part.thought
      or not data.startswith(A2A_DATA_PART_START_TAG)
      or not data.endswith(A2A_DATA_PART_END_TAG)
  ):
    return None
  try:
    value = json.loads(
        data[len(A2A_DATA_PART_START_TAG) : -len(A2A_DATA_PART_END_TAG)]
    )
  except ValueError:
    return None
  if not isinstance(value, dict):
    return value
  if (
      _is_whole_data_part_stored()
      and value.get('kind') == 'data'
      and isinstance(value.get('data'), dict)
  ):
    value = value['data']
  # ADK Go sends a part that it has no other form for as data, such as a thought
  # without text or a tool that the model ran on its own side, and `{}` to clear
  # a streamed draft.
  if all(_is_internal_field(name, field) for name, field in value.items()):
    return None
  return value
