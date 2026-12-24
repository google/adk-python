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

"""Plugin that clips oversized tool outputs before they enter LLM context."""

from __future__ import annotations

from collections.abc import Collection
from collections.abc import Mapping
import hashlib
import itertools
import json
import logging
import re
from typing import Any
from typing import Literal
from typing import TYPE_CHECKING
import uuid

from google.genai import types
from typing_extensions import override

from ..tools.base_tool import BaseTool
from ..tools.computer_use.computer_use_tool import ComputerUseTool
from .base_plugin import BasePlugin

if TYPE_CHECKING:
  from ..tools.tool_context import ToolContext

logger = logging.getLogger("google_adk." + __name__)

_ClippingStrategy = Literal["head", "tail", "head_tail"]

_VALID_STRATEGIES = frozenset({"head", "tail", "head_tail"})
_DEFAULT_MAX_CHARS = 20_000
_DEFAULT_MAX_ARTIFACT_BYTES = 20 * 1024 * 1024  # 20 MB
_MAX_FILENAME_TOOL_CHARS = 64
_MAX_FILENAME_SUFFIX_CHARS = 48
_LOAD_ARTIFACTS_TOOL_NAME = "load_artifacts"
_PRESERVED_STATUS_KEYS = ("status", "error", "error_message", "isError")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _is_media_part(value: Any) -> bool:
  """Returns whether `value` is a media `types.Part` (`inline_data`/`file_data`)."""
  return isinstance(value, types.Part) and (
      value.inline_data is not None or value.file_data is not None
  )


def _is_text_part(value: Any) -> bool:
  """Returns whether `value` is a text-only `types.Part`."""
  return (
      isinstance(value, types.Part)
      and not _is_media_part(value)
      and value.text is not None
  )


def _is_computer_use_tool(tool: BaseTool) -> bool:
  """Returns whether `tool` is a `ComputerUseTool` returning base64 PNGs."""
  return isinstance(tool, ComputerUseTool)


def _contains_media_part(value: Any) -> bool:
  """Returns whether `value` is or directly contains a media `types.Part`."""
  if _is_media_part(value):
    return True
  if isinstance(value, (list, tuple)):
    return any(_is_media_part(item) for item in value)
  if isinstance(value, dict):
    return any(_is_media_part(v) for v in value.values())
  return False


def _hoist_nested_media_from_sequence(
    seq: list[Any] | tuple[Any, ...],
) -> tuple[list[Any], list[types.Part]]:
  """Hoists depth-1 media Parts out of a bare sequence before dict wrapping.

  `_extract_multimodal_parts` only descends one container level below the root.
  Wrapping a bare `list`/`tuple` in `{"result": ...}` shifts nested elements to
  depth 2, so media inside nested dicts/lists/tuples would be skipped unless
  hoisted to top-level `_preserved_media`. When any nested media is found,
  direct (depth-0) media items are hoisted alongside them to preserve original
  ordering.
  """
  if not any(
      isinstance(item, (dict, list, tuple)) and _contains_media_part(item)
      for item in seq
  ):
    return [], []

  cleaned: list[Any] = []
  hoisted: list[types.Part] = []
  for item in seq:
    if _is_media_part(item):
      hoisted.append(item)
    elif isinstance(item, dict):
      kept_dict: dict[Any, Any] = {}
      for k, v in item.items():
        if _is_media_part(v):
          hoisted.append(v)
        else:
          kept_dict[k] = v
      if kept_dict or not item:
        cleaned.append(kept_dict)
    elif isinstance(item, (list, tuple)):
      kept_sub: list[Any] = []
      for sub in item:
        if _is_media_part(sub):
          hoisted.append(sub)
        else:
          kept_sub.append(sub)
      if kept_sub or not item:
        cleaned.append(kept_sub)
    else:
      cleaned.append(item)
  return cleaned, hoisted


def _extract_media_parts_shallow(value: dict[str, Any]) -> list[types.Part]:
  """Extracts top-level and depth-1 media `types.Part` values from a dict."""
  parts: list[types.Part] = []
  for val in value.values():
    if _is_media_part(val):
      parts.append(val)
    elif isinstance(val, (list, tuple)):
      for item in val:
        if _is_media_part(item):
          parts.append(item)
    elif isinstance(val, dict):
      for nested in val.values():
        if _is_media_part(nested):
          parts.append(nested)
  return parts


def _strip_parts(value: Any) -> Any:
  """Omits media `types.Part` entries and unwraps text `Part`s for sizing."""
  if _is_media_part(value):
    return ""
  if _is_text_part(value):
    return value.text
  if isinstance(value, (list, tuple)):
    return [_strip_parts(item) for item in value if not _is_media_part(item)]
  if isinstance(value, dict):
    return {
        k: _strip_parts(v) for k, v in value.items() if not _is_media_part(v)
    }
  return value


def _prepare_for_artifact(value: Any) -> Any:
  """Converts `types.Part` values into JSON-friendly metadata for artifacts."""
  if _is_media_part(value):
    if value.inline_data is not None:
      return {
          "_part_type": "inline_data",
          "mime_type": value.inline_data.mime_type,
          "size_bytes": len(value.inline_data.data or b""),
      }
    return {
        "_part_type": "file_data",
        "file_uri": value.file_data.file_uri,
        "mime_type": value.file_data.mime_type,
    }
  if _is_text_part(value):
    return value.text
  if isinstance(value, (list, tuple)):
    return [_prepare_for_artifact(item) for item in value]
  if isinstance(value, dict):
    return {k: _prepare_for_artifact(v) for k, v in value.items()}
  return value


def _serialize_json(value: Any) -> str:
  """Serializes a tool result to a compact JSON string for size measurement."""
  return json.dumps(_strip_parts(value), default=str, ensure_ascii=False)


def _serialize_for_artifact(value: Any) -> str:
  """Serializes a full tool result for artifact storage, preserving Part info."""
  return json.dumps(
      _prepare_for_artifact(value), default=str, ensure_ascii=False
  )


def _measured_json_len(value: Any) -> int:
  """Returns serialized JSON length excluding opaque media `types.Part`s."""
  if _is_media_part(value):
    return 0
  return len(_serialize_json(value))


def _bounded_json_len(value: Any, limit: int) -> int | None:
  """Returns serialized JSON length if `<= limit`, else `None` (early exit)."""
  if _is_media_part(value):
    return 0
  if _is_text_part(value):
    text_len = len(value.text)
    if text_len + 2 > limit:
      return None
    full_len = len(_serialize_json(value.text))
    return full_len if full_len <= limit else None
  if isinstance(value, str):
    if len(value) + 2 > limit:
      return None
    full_len = len(_serialize_json(value))
    return full_len if full_len <= limit else None
  if isinstance(value, (list, tuple)):
    total = 2  # "[]"
    if total > limit:
      return None
    non_media_seen = 0
    for item in value:
      if _is_media_part(item):
        continue
      sep = 2 if non_media_seen > 0 else 0
      if total + sep > limit:
        return None
      item_len = _bounded_json_len(item, limit - total - sep)
      if item_len is None:
        return None
      total += sep + item_len
      non_media_seen += 1
    return total
  if isinstance(value, dict):
    total = 2  # "{}"
    if total > limit:
      return None
    non_media_seen = 0
    for k, v in value.items():
      if _is_media_part(v):
        continue
      sep = 2 if non_media_seen > 0 else 0
      key_overhead = len(json.dumps(str(k), ensure_ascii=False)) + 2  # "k":
      if total + sep + key_overhead > limit:
        return None
      val_len = _bounded_json_len(v, limit - total - sep - key_overhead)
      if val_len is None:
        return None
      total += sep + key_overhead + val_len
      non_media_seen += 1
    return total
  full_len = len(_serialize_json(value))
  return full_len if full_len <= limit else None


def _exceeds_budget(value: Any, max_chars: int) -> bool:
  """Checks whether `value` exceeds `max_chars` with early exit."""
  return _bounded_json_len(value, max_chars) is None


def _slice_raw(
    text: str,
    keep: int,
    strategy: _ClippingStrategy,
    head_ratio: float,
) -> str:
  """Slices `keep` raw characters from `text` according to `strategy`."""
  if keep <= 0:
    return ""
  if keep >= len(text):
    return text
  if strategy == "head":
    return text[:keep]
  if strategy == "tail":
    return text[-keep:]
  if keep == 1:
    return text[:1]
  head_len = max(1, min(keep - 1, int(keep * head_ratio)))
  tail_len = keep - head_len
  return f"{text[:head_len]}{text[-tail_len:]}"


def _format_with_marker(
    text: str,
    keep: int,
    strategy: _ClippingStrategy,
    head_ratio: float,
) -> str:
  """Formats `text` keeping `keep` chars with an explicit clipped marker."""
  orig_len = len(text)
  dropped = orig_len - keep
  marker = f"... [clipped {dropped} chars; original {orig_len} chars] ..."
  if keep <= 0:
    return marker
  if strategy == "head":
    return f"{text[:keep]}{marker}"
  if strategy == "tail":
    return f"{marker}{text[-keep:]}"
  if keep == 1:
    return f"{text[:1]}{marker}"
  head_len = max(1, min(keep - 1, int(keep * head_ratio)))
  tail_len = keep - head_len
  return f"{text[:head_len]}{marker}{text[-tail_len:]}"


def _clip_json_string(
    text: str,
    max_chars: int,
    strategy: _ClippingStrategy,
    head_ratio: float,
) -> str:
  """Clips `text` so its JSON-serialized form fits within `max_chars`."""
  if len(text) + 2 <= max_chars and len(_serialize_json(text)) <= max_chars:
    return text

  # Binary-search the kept character count directly inside the marker template
  # so JSON escaping stays monotonic and the [clipped ...] marker is preserved
  # whenever the marker itself fits in `max_chars`.
  if (
      len(_serialize_json(_format_with_marker(text, 0, strategy, head_ratio)))
      <= max_chars
  ):
    lo = 0
    hi = min(len(text) - 1, max(0, max_chars - 2))
    best = _format_with_marker(text, 0, strategy, head_ratio)
    while lo <= hi:
      mid = (lo + hi) // 2
      candidate = _format_with_marker(text, mid, strategy, head_ratio)
      if len(_serialize_json(candidate)) <= max_chars:
        best = candidate
        lo = mid + 1
      else:
        hi = mid - 1
    return best

  # Tiny budget where even the marker alone cannot fit: binary-search raw slice.
  lo = 0
  hi = min(len(text), max(0, max_chars - 2))
  best = ""
  while lo <= hi:
    mid = (lo + hi) // 2
    candidate = _slice_raw(text, mid, strategy, head_ratio)
    if len(_serialize_json(candidate)) <= max_chars:
      best = candidate
      lo = mid + 1
    else:
      hi = mid - 1
  return best


def _clip_list(
    items: list[Any] | tuple[Any, ...],
    max_chars: int,
    strategy: _ClippingStrategy,
    head_ratio: float,
) -> list[Any]:
  """Clips a sequence so its JSON form fits within `max_chars`."""
  if not items or not _exceeds_budget(items, max_chars):
    return list(items)

  orig_count = len(items)
  non_media_total = sum(1 for x in items if not _is_media_part(x))
  has_media = non_media_total < orig_count
  per_item_cap = (
      max(1, max_chars - 2) if non_media_total <= 1 else max(1, max_chars // 2)
  )

  def _marker(dropped: int) -> str:
    return f"... [clipped {dropped} items; original {orig_count} items] ..."

  def _prepare_item(raw_item: Any) -> tuple[Any, int, int]:
    """Returns `(clipped_item, text_len, is_text_element)`."""
    if _is_media_part(raw_item):
      return raw_item, 0, 0
    clipped_item = _clip_value(raw_item, per_item_cap, strategy, head_ratio)
    return clipped_item, _measured_json_len(clipped_item), 1

  def _projected_len(
      payload_sum: int, text_elem_count: int, dropped: int
  ) -> int:
    total_elements = text_elem_count + (1 if dropped > 0 else 0)
    sep_overhead = 2 * max(0, total_elements - 1)
    marker_len = len(_serialize_json(_marker(dropped))) if dropped > 0 else 0
    return 2 + payload_sum + marker_len + sep_overhead

  if strategy == "head":
    kept: list[Any] = []
    payload_sum = 0
    text_count = 0
    for raw_item in items:
      item, item_len, is_text = _prepare_item(raw_item)
      dropped = non_media_total - (text_count + is_text)
      if (
          _projected_len(payload_sum + item_len, text_count + is_text, dropped)
          > max_chars
      ):
        break
      kept.append(item)
      payload_sum += item_len
      text_count += is_text
    rescued_media = (
        [
            x
            for x in itertools.islice(items, len(kept), None)
            if _is_media_part(x)
        ]
        if has_media
        else []
    )
    dropped = non_media_total - text_count
    return kept + ([_marker(dropped)] if dropped > 0 else []) + rescued_media

  if strategy == "tail":
    kept_rev: list[Any] = []
    payload_sum = 0
    text_count = 0
    for raw_item in reversed(items):
      item, item_len, is_text = _prepare_item(raw_item)
      dropped = non_media_total - (text_count + is_text)
      if (
          _projected_len(payload_sum + item_len, text_count + is_text, dropped)
          > max_chars
      ):
        break
      kept_rev.append(item)
      payload_sum += item_len
      text_count += is_text
    kept = list(reversed(kept_rev))
    rescued_media = (
        [
            x
            for x in itertools.islice(items, 0, orig_count - len(kept))
            if _is_media_part(x)
        ]
        if has_media
        else []
    )
    dropped = non_media_total - text_count
    return rescued_media + ([_marker(dropped)] if dropped > 0 else []) + kept

  # head_tail: lazily visit items from front and back according to head_ratio.
  head: list[Any] = []
  tail: list[Any] = []
  payload_sum = 0
  text_count = 0
  left = 0
  right = orig_count - 1
  cached_left: tuple[int, Any, int, int] | None = None
  cached_right: tuple[int, Any, int, int] | None = None

  def _try_take_left() -> bool:
    nonlocal payload_sum, text_count, left, cached_left
    if cached_left is None or cached_left[0] != left:
      l_item, l_len, l_text = _prepare_item(items[left])
      cached_left = (left, l_item, l_len, l_text)
    _, l_item, l_len, l_text = cached_left
    dropped = non_media_total - (text_count + l_text)
    if (
        _projected_len(payload_sum + l_len, text_count + l_text, dropped)
        <= max_chars
    ):
      head.append(l_item)
      payload_sum += l_len
      text_count += l_text
      left += 1
      return True
    return False

  def _try_take_right() -> bool:
    nonlocal payload_sum, text_count, right, cached_right
    if cached_right is None or cached_right[0] != right:
      r_item, r_len, r_text = _prepare_item(items[right])
      cached_right = (right, r_item, r_len, r_text)
    _, r_item, r_len, r_text = cached_right
    dropped = non_media_total - (text_count + r_text)
    if (
        _projected_len(payload_sum + r_len, text_count + r_text, dropped)
        <= max_chars
    ):
      tail.append(r_item)
      payload_sum += r_len
      text_count += r_text
      right -= 1
      return True
    return False

  while left <= right:
    total_kept = len(head) + len(tail)
    want_head = total_kept == 0 or (len(head) / total_kept) < head_ratio
    if want_head:
      if _try_take_left() or _try_take_right():
        continue
    else:
      if _try_take_right() or _try_take_left():
        continue
    break

  tail.reverse()
  rescued_media = (
      [x for x in itertools.islice(items, left, right + 1) if _is_media_part(x)]
      if has_media and left <= right
      else []
  )
  dropped = non_media_total - text_count
  if dropped <= 0:
    return head + rescued_media + tail
  return head + [_marker(dropped)] + rescued_media + tail


def _clip_value(
    value: Any,
    max_chars: int,
    strategy: _ClippingStrategy,
    head_ratio: float,
) -> Any:
  """Recursively clips strings, text Parts, lists, tuples, and dicts."""
  if _is_media_part(value):
    return value
  if _is_text_part(value):
    clipped_text = _clip_json_string(
        value.text, max_chars, strategy, head_ratio
    )
    return types.Part.from_text(text=clipped_text)
  if isinstance(value, str):
    return _clip_json_string(value, max_chars, strategy, head_ratio)
  if isinstance(value, (list, tuple)):
    return _clip_list(value, max_chars, strategy, head_ratio)
  if isinstance(value, dict):
    if not value or not _exceeds_budget(value, max_chars):
      return dict(value)
    # Identify entries that exceed an equal share so small metadata keys stay
    # intact while large payloads absorb the clipping budget. Media Parts are
    # preserved untouched and excluded from the text budget.
    clipped: dict[str, Any] = {}
    non_media_keys = []
    for k, v in value.items():
      if _is_media_part(v):
        clipped[k] = v
      else:
        non_media_keys.append(k)
    item_sizes: dict[Any, int] = {}
    for k in non_media_keys:
      bounded = _bounded_json_len(value[k], max_chars)
      item_sizes[k] = bounded if bounded is not None else max_chars + 1
    small_overhead = (
        sum(
            len(json.dumps(str(k), ensure_ascii=False)) + 4
            for k in non_media_keys
        )
        + 2
    )
    remaining = max(1, max_chars - small_overhead)
    sorted_keys = sorted(non_media_keys, key=lambda k: item_sizes[k])
    for idx, key in enumerate(sorted_keys):
      keys_left = len(sorted_keys) - idx
      fair_share = max(1, remaining // keys_left)
      if item_sizes[key] <= fair_share:
        clipped[key] = value[key]
        remaining = max(1, remaining - item_sizes[key])
      else:
        clipped_val = _clip_value(value[key], fair_share, strategy, head_ratio)
        clipped[key] = clipped_val
        remaining = max(1, remaining - _measured_json_len(clipped_val))
    # Preserve original key ordering.
    return {k: clipped[k] for k in value}
  return value


def _sanitize_filename_part(raw: str, max_len: int) -> str:
  """Sanitizes and bounds a string for safe embedding in an artifact filename."""
  cleaned = _SAFE_FILENAME_RE.sub("_", raw).strip("_") or "tool"
  if len(cleaned) <= max_len:
    return cleaned
  digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
  keep = max(1, max_len - len(digest) - 1)
  return f"{cleaned[:keep]}_{digest}"


class ToolOutputClippingPlugin(BasePlugin):
  """A plugin that clips oversized tool outputs before they enter LLM context.

  Unlike session-level event compaction (which summarizes older turns using an
  LLM call) or `ContextFilterPlugin` (which drops entire older invocations),
  this plugin operates inline in `after_tool_callback` to cap each individual
  tool response before it is persisted to session events or sent to the next
  model turn.

  When a tool result is within `max_chars`, the plugin returns `None` so the
  original result passes through untouched and downstream callbacks are not
  short-circuited.

  When `save_to_artifact=True`, the full unclipped JSON payload (up to
  `max_artifact_bytes`) is saved via `tool_context.save_artifact(...)` before
  clipping, and the saved artifact name is attached to the clipped response so
  the agent can inspect it later (for example with ADK's built-in
  `load_artifacts` tool).

  Note: Returning a clipped dict from `after_tool_callback` short-circuits not
  only later plugins, but also every agent-level `after_tool_callback`
  regardless of plugin registration order. Register this plugin *after* plugins
  that need to inspect unclipped tool results (such as
  `ReflectAndRetryToolPlugin` or `ModelArmorPlugin`), and note that agent-level
  redaction, logging, or state callbacks are skipped whenever a result is
  clipped.

  Example:
      >>> from google.adk.apps import App
      >>> from google.adk.plugins import ToolOutputClippingPlugin
      >>> app = App(
      ...     name="my_app",
      ...     root_agent=my_agent,
      ...     plugins=[
      ...         ToolOutputClippingPlugin(
      ...             max_chars=20_000,
      ...             strategy="head_tail",
      ...             save_to_artifact=True,
      ...         )
      ...     ],
      ... )
  """

  def __init__(
      self,
      *,
      max_chars: int = _DEFAULT_MAX_CHARS,
      per_tool_max_chars: Mapping[str, int] | None = None,
      strategy: Literal["head", "tail", "head_tail"] = "head_tail",
      head_ratio: float = 0.5,
      tool_names: Collection[str] | None = None,
      excluded_tool_names: Collection[str] | None = None,
      save_to_artifact: bool = False,
      max_artifact_bytes: int | None = _DEFAULT_MAX_ARTIFACT_BYTES,
      name: str = "tool_output_clipping_plugin",
  ) -> None:
    """Initializes the tool output clipping plugin.

    Args:
      max_chars: Default maximum serialized character budget for a tool response
        before clipping triggers. Must be a positive integer.
      per_tool_max_chars: Optional mapping from tool name to a positive integer
        character budget that overrides `max_chars` for that tool. Tools listed
        here are eligible for clipping even when `tool_names` is set, unless
        listed in `excluded_tool_names`.
      strategy: Clipping strategy for oversized text and lists: `"head"` keeps
        the beginning, `"tail"` keeps the end, and `"head_tail"` keeps both ends
        and clips the middle.
      head_ratio: Fraction of kept characters allocated to the head when
        `strategy="head_tail"`. Must be strictly between 0 and 1.
      tool_names: Optional allowlist of tool names to clip. If `None`, all tools
        (except those in `excluded_tool_names`) are eligible.
      excluded_tool_names: Optional denylist of tool names to never clip. When
        `save_to_artifact=True`, `"load_artifacts"` is excluded automatically
        unless explicitly included in `tool_names`.
      save_to_artifact: If `True`, saves the full unclipped JSON tool output as
        a session artifact via `tool_context.save_artifact(...)` and includes
        the artifact filename in the clipped response.
      max_artifact_bytes: Maximum UTF-8 byte size allowed for `save_artifact`
        when `save_to_artifact=True` (defaults to 20 MB; `None` disables the
        cap). Payloads exceeding this limit are still clipped without saving an
        artifact.
      name: The name of the plugin instance.

    Raises:
      TypeError: If `max_chars`, `max_artifact_bytes`, or `per_tool_max_chars`
        values are not `int` (or are `bool`), if `per_tool_max_chars` is not a
        mapping with `str` keys, or if `tool_names` / `excluded_tool_names` is a
        bare `str` or `bytes`.
      ValueError: If `max_chars <= 0`, `max_artifact_bytes <= 0`, any
        `per_tool_max_chars` key is empty or limit `<= 0`, `strategy` is
        invalid, or `head_ratio` is not in `(0, 1)`.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
      raise TypeError(
          f"max_chars must be an int, got {type(max_chars).__name__}."
      )
    if max_chars <= 0:
      raise ValueError(f"max_chars must be positive, got {max_chars}.")
    if per_tool_max_chars is not None:
      if not isinstance(per_tool_max_chars, Mapping):
        raise TypeError(
            "per_tool_max_chars must be a mapping of tool names to int, "
            f"got {type(per_tool_max_chars).__name__}."
        )
      for tool_key, limit in per_tool_max_chars.items():
        if not isinstance(tool_key, str):
          raise TypeError(
              "per_tool_max_chars keys must be str, "
              f"got {type(tool_key).__name__}."
          )
        if not tool_key:
          raise ValueError("per_tool_max_chars keys must be non-empty.")
        if isinstance(limit, bool) or not isinstance(limit, int):
          raise TypeError(
              f"per_tool_max_chars[{tool_key!r}] must be an int, "
              f"got {type(limit).__name__}."
          )
        if limit <= 0:
          raise ValueError(
              f"per_tool_max_chars[{tool_key!r}] must be positive, got {limit}."
          )
    if max_artifact_bytes is not None:
      if isinstance(max_artifact_bytes, bool) or not isinstance(
          max_artifact_bytes, int
      ):
        raise TypeError(
            "max_artifact_bytes must be an int or None, "
            f"got {type(max_artifact_bytes).__name__}."
        )
      if max_artifact_bytes <= 0:
        raise ValueError(
            f"max_artifact_bytes must be positive, got {max_artifact_bytes}."
        )
    for arg_name, value in (
        ("tool_names", tool_names),
        ("excluded_tool_names", excluded_tool_names),
    ):
      if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{arg_name} must be a collection of tool names, "
            f"not {type(value).__name__}."
        )
    if strategy not in _VALID_STRATEGIES:
      raise ValueError(
          f"strategy must be one of {sorted(_VALID_STRATEGIES)}, "
          f"got {strategy!r}."
      )
    if not (0.0 < head_ratio < 1.0):
      raise ValueError(
          f"head_ratio must be strictly between 0 and 1, got {head_ratio}."
      )

    super().__init__(name)
    self._max_chars = max_chars
    self._per_tool_max_chars: dict[str, int] = (
        dict(per_tool_max_chars) if per_tool_max_chars is not None else {}
    )
    self._strategy: _ClippingStrategy = strategy
    self._head_ratio = head_ratio
    self._tool_names = frozenset(tool_names) if tool_names is not None else None
    excluded = set(excluded_tool_names) if excluded_tool_names else set()
    if save_to_artifact and (
        (
            self._tool_names is None
            or _LOAD_ARTIFACTS_TOOL_NAME not in self._tool_names
        )
        and _LOAD_ARTIFACTS_TOOL_NAME not in self._per_tool_max_chars
    ):
      excluded.add(_LOAD_ARTIFACTS_TOOL_NAME)
    self._excluded_tool_names = frozenset(excluded)
    self._save_to_artifact = save_to_artifact
    self._max_artifact_bytes = max_artifact_bytes

  def _max_chars_for_tool(self, tool_name: str) -> int:
    """Returns the effective character budget for `tool_name`."""
    return self._per_tool_max_chars.get(tool_name, self._max_chars)

  def _should_clip_tool(self, tool_name: str) -> bool:
    """Returns whether `tool_name` is eligible for output clipping."""
    if tool_name in self._excluded_tool_names:
      return False
    if tool_name in self._per_tool_max_chars:
      return True
    if self._tool_names is not None and tool_name not in self._tool_names:
      return False
    return True

  async def _maybe_save_artifact(
      self,
      tool_name: str,
      tool_context: ToolContext,
      working: dict[str, Any],
  ) -> str | None:
    """Saves the full serialized result as a session artifact if enabled."""
    if not self._save_to_artifact:
      return None

    # Short-circuit before allocating the full JSON string / UTF-8 bytes when
    # the stripped payload already exceeds max_artifact_bytes.
    if self._max_artifact_bytes is not None and _exceeds_budget(
        working, self._max_artifact_bytes
    ):
      logger.warning(
          "Output for tool '%s' exceeds max_artifact_bytes (%d); "
          "skipping artifact save and returning clipped output.",
          tool_name,
          self._max_artifact_bytes,
      )
      return None

    try:
      payload_bytes = _serialize_for_artifact(working).encode("utf-8")
      if (
          self._max_artifact_bytes is not None
          and len(payload_bytes) > self._max_artifact_bytes
      ):
        logger.warning(
            "Output for tool '%s' (%d bytes) exceeds max_artifact_bytes (%d); "
            "skipping artifact save and returning clipped output.",
            tool_name,
            len(payload_bytes),
            self._max_artifact_bytes,
        )
        return None

      safe_tool = _sanitize_filename_part(tool_name, _MAX_FILENAME_TOOL_CHARS)
      raw_call_id = getattr(tool_context, "function_call_id", None)
      suffix = (
          _sanitize_filename_part(str(raw_call_id), _MAX_FILENAME_SUFFIX_CHARS)
          if raw_call_id
          else uuid.uuid4().hex[:8]
      )
      filename = f"clipped_{safe_tool}_{suffix}.json"
      part = types.Part.from_bytes(
          data=payload_bytes,
          mime_type="application/json",
      )
      await tool_context.save_artifact(filename=filename, artifact=part)
      return filename
    except Exception:  # pylint: disable=broad-exception-caught
      logger.warning(
          "Failed to save full output for tool '%s' as artifact; "
          "returning clipped output without artifact reference.",
          tool_name,
          exc_info=True,
      )
      return None

  @override
  async def after_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: dict[str, Any],
  ) -> dict[str, Any] | None:
    """Clips oversized tool results after tool execution.

    Args:
      tool: The tool instance that was executed.
      tool_args: The arguments passed to the tool.
      tool_context: The execution context for this tool call.
      result: The tool result (typically a dict; bare `str`, `list`, `tuple`,
        or text-only `types.Part` results are normalized to `{"result": ...}`
        when clipped).

    Returns:
      A clipped `dict` replacing the tool response when the serialized result
      exceeds `max_chars` (or the tool's override in `per_tool_max_chars`), or
      `None` when the result is within budget, excluded, a `ComputerUseTool`
      response, or a media-only `types.Part`. Returning a non-`None` dict
      short-circuits subsequent plugins and agent-level `after_tool_callback`s.
    """
    del tool_args  # Unused.
    if _is_media_part(result):
      return None
    if not self._should_clip_tool(tool.name):
      return None
    if (
        _is_computer_use_tool(tool)
        and self._tool_names is None
        and tool.name not in self._per_tool_max_chars
    ):
      return None

    is_bare_sequence = isinstance(result, (list, tuple))
    if isinstance(result, dict):
      working: dict[str, Any] = result
    elif is_bare_sequence or isinstance(result, str) or _is_text_part(result):
      working = {"result": result}
    else:
      return None

    max_chars = self._max_chars_for_tool(tool.name)
    if not _exceeds_budget(working, max_chars):
      return None

    artifact_source = working
    hoisted_media: list[types.Part] = []
    if isinstance(result, (list, tuple)):
      cleaned_seq, hoisted_media = _hoist_nested_media_from_sequence(result)
      if hoisted_media:
        working = {"result": cleaned_seq}

    artifact_filename = await self._maybe_save_artifact(
        tool.name,
        tool_context,
        artifact_source,
    )
    artifact_meta: dict[str, str] = {}
    if artifact_filename is not None:
      artifact_meta = {
          "_clipped_artifact": artifact_filename,
          "_clipped_hint": (
              f"Full output saved to artifact '{artifact_filename}'. "
              "Use an artifact tool to inspect it if needed."
          ),
      }
    # Reserve space for artifact metadata before clipping so the combined
    # response still respects `max_chars`.
    artifact_overhead = (
        len(_serialize_json(artifact_meta)) if artifact_meta else 0
    )
    clip_budget = max(1, max_chars - artifact_overhead)

    clipped = _clip_value(
        working, clip_budget, self._strategy, self._head_ratio
    )
    if isinstance(clipped, dict) and artifact_meta:
      clipped.update(artifact_meta)

    if not isinstance(clipped, dict) or _exceeds_budget(clipped, max_chars):
      # Fallback for pathological dicts (e.g. thousands of tiny keys) that
      # cannot fit under `max_chars` via per-field clipping alone.
      serialized = _serialize_json(working)
      original_len = len(serialized)
      preview: dict[str, Any] = {
          "clipped": True,
          "original_chars": original_len,
      }
      if artifact_meta:
        preview.update(artifact_meta)
      for key in _PRESERVED_STATUS_KEYS:
        if key in working and key not in preview:
          val = working[key]
          if _contains_media_part(val):
            continue
          val_len = _measured_json_len(val)
          if val_len <= 256:
            candidate_preview = {**preview, key: val}
            if (
                _measured_json_len(candidate_preview) + len('"output": ""') + 4
                <= max_chars
            ):
              preview[key] = val
      # Clip `serialized` to fit the remaining budget in `preview["output"]`
      # accounting for JSON escaping of quotes/backslashes, then attach media
      # Parts outside the text budget so `_preserved_media` does not consume
      # text budget.
      base_overhead = _measured_json_len(preview) + len(', "output": ')
      output_budget = max(2, max_chars - base_overhead)
      preview["output"] = _clip_json_string(
          serialized, output_budget, self._strategy, self._head_ratio
      )
      preserved_media = _extract_media_parts_shallow(working) + hoisted_media
      if preserved_media:
        preview["_preserved_media"] = preserved_media
      return preview

    if hoisted_media:
      clipped["_preserved_media"] = hoisted_media
    return clipped
