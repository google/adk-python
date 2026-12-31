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

"""Keep OpenRouter tool-turn state separate from native provider signatures."""

from __future__ import annotations

from typing import Any

from google.genai import types
from pydantic import PrivateAttr

from ..events._internal_metadata import INTERNAL_METADATA_PREFIX

# Keep replay state in stored events, not in API/A2A output or caller input.
METADATA_KEY = INTERNAL_METADATA_PREFIX + 'openrouter_reasoning'


class _ToolTurn(types.Content):
  """Request-local state; only Event.custom_metadata persists the array."""

  _reasoning: dict[str, Any] = PrivateAttr(default_factory=dict)


def with_reasoning(
    content: types.Content, metadata: dict[str, Any] | None
) -> types.Content:
  """Associate details with their own turn, not a potentially reused call ID."""
  state = (metadata or {}).get(METADATA_KEY)
  if not isinstance(state, dict) or content.role != 'model':
    return content
  if not any(p.function_call for p in content.parts or []):
    return content
  turn = _ToolTurn(role=content.role, parts=content.parts)
  turn._reasoning = state
  return turn


def details_for(
    content: types.Content, model: str | None
) -> list[dict[str, Any]] | None:
  """Read a complete array only for the original OpenRouter request or resolution."""
  if not model or not isinstance(content, _ToolTurn):
    return None
  state = content._reasoning
  if model not in (state.get('request'), state.get('model')):
    return None
  details = state.get('details')
  if (
      isinstance(details, list)
      and details
      and all(isinstance(entry, dict) for entry in details)
  ):
    return details
  return None
