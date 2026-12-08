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

"""Recognizes the reasoning_details envelope stored on a thought part.

OpenRouter-style providers return the model's reasoning as an opaque
`reasoning_details` array that clients must replay unchanged on the next
turn. `LiteLlm` keeps that array in a thought part's `thought_signature`
(see `_attach_reasoning_details_envelope`), the same slot that carries
Anthropic and Gemini thought signatures. The native adapters read that slot
as their own provider's signature, so they need to tell an envelope apart
from a real signature without importing LiteLlm. Only that recognition lives
here; the envelope stays an implementation detail of `lite_llm`.

The envelope is a JSON object with one required key holding the entry list.
Provider signatures are opaque binary or base64 blobs and never decode to
that object.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any
from typing import TypeGuard

from google.genai import types

REASONING_DETAILS_ENVELOPE_KEY = "adk_reasoning_details"
REASONING_MODEL_ENVELOPE_KEY = "adk_reasoning_model"
REASONING_REQUEST_MODEL_ENVELOPE_KEY = "adk_reasoning_request_model"


def is_reasoning_details(value: Any) -> TypeGuard[list[dict[str, Any]]]:
  """Returns True if value is a non-empty reasoning_details entry list."""
  return (
      isinstance(value, list)
      and bool(value)
      and all(isinstance(entry, dict) for entry in value)
  )


def decode_reasoning_details_envelope(
    value: Any,
) -> list[dict[str, Any]] | None:
  """Decodes a reasoning_details envelope stored on a thought part.

  Args:
    value: The thought_signature bytes (or str) to decode.

  Returns:
    The stored reasoning_details entry list, or None when the value is some
    other kind of signature (Anthropic or Gemini), which must stay untouched.
  """
  if not isinstance(value, (bytes, str)) or not value:
    return None
  try:
    parsed = json.loads(value)
  except (ValueError, TypeError):
    return None
  if not isinstance(parsed, dict):
    return None
  details = parsed.get(REASONING_DETAILS_ENVELOPE_KEY)
  if is_reasoning_details(details):
    return details
  return None


def is_reasoning_details_envelope(value: Any) -> bool:
  """Returns True when a thought_signature holds a reasoning_details envelope."""
  return decode_reasoning_details_envelope(value) is not None


def without_reasoning_details_envelope(part: types.Part) -> types.Part | None:
  """Clears a recognized envelope, dropping a part with no payload left."""
  if part.text:
    return part.model_copy(update={"thought_signature": None})
  # Metadata can be attached by history converters even to a textless part.
  # It cannot be sent as a model part by itself.
  if not part.model_dump(
      exclude_none=True,
      exclude={
          "thought_signature",
          "thought",
          "text",
          "media_resolution",
          "video_metadata",
          "part_metadata",
          "media_processing",
          "speech_metadata",
      },
  ):
    return None
  # The thought flag and empty text belonged to the carrier, not to the
  # remaining payload. Some adapters check for text or thoughts before tools.
  return part.model_copy(
      update={"thought_signature": None, "thought": None, "text": None}
  )


def strip_reasoning_details_envelopes(
    contents: list[types.Content] | None,
) -> list[types.Content] | None:
  """Removes reasoning_details envelopes from the thought parts of contents.

  A native adapter sends `thought_signature` as its own provider's signature.
  An envelope there is another provider's state, not a signature, so it is
  cleared before the contents leave ADK. Everything else, real signatures
  included, is kept.

  Args:
    contents: The contents about to be sent, or cached, by a native adapter.

  Returns:
    The same list object when no part carries an envelope; otherwise a new
    list in which only the affected parts are copied with the envelope
    cleared. A thought part that held nothing but the envelope is left out,
    and so is a turn left without any part: providers reject an empty model
    turn, and a Live connection reads the last turn's role to decide whether
    the turn is complete. The caller's contents are never modified.
  """
  if not contents:
    return contents
  carries_envelope = any(
      part.thought_signature
      and is_reasoning_details_envelope(part.thought_signature)
      for content in contents
      for part in content.parts or []
  )
  if not carries_envelope:
    return contents
  stripped: list[types.Content] = []
  for content in contents:
    parts = content.parts or []
    if not any(
        part.thought_signature
        and is_reasoning_details_envelope(part.thought_signature)
        for part in parts
    ):
      stripped.append(content)
      continue
    new_parts: list[types.Part] = []
    for part in parts:
      if not (
          part.thought_signature
          and is_reasoning_details_envelope(part.thought_signature)
      ):
        new_parts.append(part)
        continue
      if (cleared := without_reasoning_details_envelope(part)) is not None:
        new_parts.append(cleared)
    if new_parts:
      stripped.append(content.model_copy(update={"parts": new_parts}))
  return stripped


def drop_reasoning_details_carrier_turns(
    contents: list[types.Content],
    *,
    keep_for_replay: Callable[[types.Content], bool] | None = None,
) -> list[types.Content]:
  """Leaves out the turns that hold nothing but reasoning_details carriers.

  A carrier-only turn carries no text and no function call, so a request
  built from it has an assistant message with no content. Dropping the whole
  turn restores the request shape the session had before the carrier was
  stored. Turns with any other part, carriers included, are kept untouched.

  Args:
    contents: The stored contents about to be sent or replayed.
    keep_for_replay: Whether an otherwise empty carrier turn can be replayed.

  Returns:
    The same list object when no turn is carrier-only; otherwise a new list
    without those turns. The caller's contents are never modified.
  """
  kept = [
      content
      for content in contents
      if content.role not in ("model", "assistant")
      or not _is_carrier_only(content)
      or (keep_for_replay is not None and keep_for_replay(content))
  ]
  return contents if len(kept) == len(contents) else kept


def _is_carrier_only(content: types.Content) -> bool:
  """Returns True when every part of the turn is a textless carrier."""
  parts = content.parts or []
  return bool(parts) and all(
      part.thought
      and not part.text
      and is_reasoning_details_envelope(part.thought_signature)
      and without_reasoning_details_envelope(part) is None
      for part in parts
  )
