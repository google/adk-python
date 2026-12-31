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

"""Anthropic integration for Claude models."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Collection
from collections.abc import Mapping
import contextlib
import copy
import dataclasses
from functools import cached_property
import json
import logging
import os
import re
from typing import Any
from typing import AsyncGenerator
from typing import cast
from typing import get_args
from typing import Iterable
from typing import Literal
from typing import TYPE_CHECKING
from typing import TypeAlias
import warnings

import anthropic
from anthropic import AsyncAnthropic
from anthropic import AsyncAnthropicVertex
from anthropic import NOT_GIVEN
from anthropic import NotGiven
from anthropic import RateLimitError
from anthropic import types as anthropic_types
from google.genai import types
from pydantic import BaseModel
from pydantic import Field
from pydantic import model_validator
from pydantic import PrivateAttr
from typing_extensions import override

from . import _prompt_cache
from ..features import FeatureName
from ..features import is_feature_enabled
from ..utils import _json_utils
from ..utils import _schema_utils
from ..utils import streaming_utils
from ..utils._dependency import missing_extra
from ..utils._google_client_headers import get_tracking_headers
from ..utils._google_client_headers import merge_tracking_headers
from ..utils._schema_utils import lowercase_schema_types
from ..utils._schema_utils import schema_to_json_schema
from .base_llm import BaseLlm
from .interactions_utils import extract_system_instruction
from .llm_request import _is_transient_user_content
from .llm_response import LlmResponse

if TYPE_CHECKING:
  from ..agents.context_cache_config import ContextCacheConfig
  from .llm_request import LlmRequest

__all__ = ["AnthropicLlm", "Claude", "AnthropicGenerateContentConfig"]

logger = logging.getLogger("google_adk." + __name__)

_ImageMediaType: TypeAlias = Literal[
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
]
_ANTHROPIC_IMAGE_MEDIA_TYPES = frozenset[str](get_args(_ImageMediaType))

# Base64 grows a file by 4/3, so 21 MiB encodes to under 30 MB, the smallest
# whole-request cap (Claude on Vertex AI). A coarse per-file guard: several
# files in one request can still exceed it together.
_MAX_FILE_DATA_SIZE = 21 * 1024 * 1024


def _download_gcs_uri(uri: str, downloads: dict[str, bytes]) -> bytes:
  """Downloads the object a gs:// file_data URI points at.

  Claude accepts only inline base64 sources, so the bytes travel in the
  request itself. The part stays a gs:// reference in session history, so the
  object is fetched again on every later turn and must stay readable for the
  life of the session. `downloads` caches objects by URI for one request.
  Raises ValueError when the object exceeds `_MAX_FILE_DATA_SIZE`, or when the
  URI does not name a bucket and an object.
  """
  if uri in downloads:
    return downloads[uri]
  bucket_name, _, object_name = uri.removeprefix("gs://").partition("/")
  if not bucket_name or not object_name:
    raise ValueError(f"gs:// URI must name a bucket and an object: {uri}")
  try:
    from google.cloud.storage import Client
  except ImportError as e:
    raise missing_extra("google-cloud-storage", "gcp") from e
  # project=None skips project inference, which raises OSError under ADC
  # without a project; reading an object needs no project.
  with contextlib.closing(Client(project=None)) as client:
    blob = client.bucket(bucket_name).get_blob(object_name)
    if blob is None:
      raise ValueError(f"gs:// object not found: {uri}")
    size = blob.size
    if size is not None and size > _MAX_FILE_DATA_SIZE:
      raise ValueError(
          f"gs:// object too large: {uri} is {size} bytes, over ADK's inline"
          f" file size cap ({_MAX_FILE_DATA_SIZE} bytes)."
      )
    data: bytes = blob.download_as_bytes()
  if len(data) > _MAX_FILE_DATA_SIZE:
    raise ValueError(
        f"gs:// object too large: {uri} is {len(data)} bytes, over ADK's"
        f" inline file size cap ({_MAX_FILE_DATA_SIZE} bytes)."
    )
  downloads[uri] = data
  return data


_MessageBlockParam: TypeAlias = (
    anthropic_types.TextBlockParam
    | anthropic_types.ThinkingBlockParam
    | anthropic_types.RedactedThinkingBlockParam
    | anthropic_types.ImageBlockParam
    | anthropic_types.DocumentBlockParam
    | anthropic_types.ToolUseBlockParam
    | anthropic_types.ToolResultBlockParam
)

# The subset of block types Claude accepts inside a tool result.
_ToolResultContentBlockParam: TypeAlias = (
    anthropic_types.TextBlockParam
    | anthropic_types.ImageBlockParam
    | anthropic_types.DocumentBlockParam
)

# Attributes an Anthropic client exposes once it has resolved a credential,
# whichever source it came from: a static API key, a static bearer token, or a
# credential provider discovered from the environment or from the on-disk
# Anthropic configuration. Only these three carry a credential - the client's
# own "could not resolve authentication method" error names the same three.
# `credentials` is absent on older supported SDK versions, so the lookup below
# tolerates a missing attribute.
_ANTHROPIC_CREDENTIAL_ATTRS = ("api_key", "auth_token", "credentials")

_RATE_LIMIT_POSSIBLE_FIX_MESSAGE = (
    "On how to mitigate this issue, please refer to:\n\n"
    "https://docs.anthropic.com/en/api/errors#http-errors"
)

# Claude rejects a cache breakpoint on a reasoning block.
_UNCACHEABLE_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})

# The tool a requested response schema is delivered as; see _OutputSchemaTool.
_OUTPUT_SCHEMA_TOOL_NAME = "structured_output"
_OUTPUT_SCHEMA_TOOL_DESCRIPTION = (
    "Provide your final answer. Call this tool exactly once, with your whole "
    "answer in the structure its input describes."
)
_OUTPUT_SCHEMA_VALUE_KEY = "response"

# Claude models that reject a forced tool_choice ("any" or "tool") with a 400.
# They take a response schema through output_config.format instead.
_FORCED_TOOL_CHOICE_UNSUPPORTED_MODELS = re.compile(
    r"claude-(?:opus-5-5|sonnet-5-5|fable-5-[12]|mythos-5-[12])(?![0-9])"
)


# anthropic is an optional dependency, so mypy resolves the base class to Any.
class _AnthropicRateLimitError(RateLimitError):  # type: ignore[misc]
  """Represents a rate limit error received from Anthropic."""

  def __init__(self, rate_limit_error: RateLimitError):
    super().__init__(
        str(rate_limit_error),
        response=rate_limit_error.response,
        body=getattr(rate_limit_error, "body", None),
    )

  def __str__(self) -> str:
    base_message = super().__str__()
    return f"{_RATE_LIMIT_POSSIBLE_FIX_MESSAGE}\n\n{base_message}"


@dataclasses.dataclass
class _ToolUseAccumulator:
  """Accumulates streamed tool_use content block data."""

  id: str
  name: str
  args_json: str
  tracker: streaming_utils._JsonPathTracker | None = None


@dataclasses.dataclass
class _ThinkingAccumulator:
  """Accumulates streamed thinking content block data."""

  thinking: str
  signature: str


def _build_anthropic_thinking_param(
    config: types.GenerateContentConfig | None,
) -> (
    anthropic_types.ThinkingConfigEnabledParam
    | anthropic_types.ThinkingConfigDisabledParam
    | anthropic_types.ThinkingConfigAdaptiveParam
    | NotGiven
):
  """Maps genai ThinkingConfig to Anthropic's thinking parameter.

  Per ``google.genai.types.ThinkingConfig``, ``thinking_budget`` semantics are:
    * ``None``: not specified; the genai default is model-dependent. Anthropic
      requires an explicit choice whenever thinking is configured, so we
      surface this as a ``ValueError`` to keep the developer's intent
      explicit (mirroring the Anthropic API).
    * ``0``: thinking is DISABLED (``thinking.type: "disabled"``).
    * negative (e.g. ``-1`` AUTOMATIC): maps to Anthropic's adaptive thinking
      (``thinking.type: "adaptive"``, ``thinking.display: "summarized"``). The
      model picks the depth itself (controlled by the separate
      ``output_config.effort`` parameter when set) and returns its reasoning
      as summarized thoughts. REQUIRED for Claude Opus 4.7 and later models
      that reject ``"enabled"`` with a 400 error; also recommended for Opus
      4.6 and Sonnet 4.6 where ``"enabled"`` is deprecated.
    * positive int: budget in tokens for legacy manual mode
      (``thinking.type: "enabled"``; Anthropic requires ``>= 1024`` and
      ``< max_tokens``; validation is delegated to the Anthropic API so the
      caller gets the canonical error message). Rejected by Claude Opus 4.7
      -- callers targeting 4.7+ must use a negative value (adaptive) or
      ``0`` (disabled).

  Args:
    config: Optional GenerateContentConfig object.

  Returns:
    Mapped thinking parameter or NotGiven.
  """
  if not config or not config.thinking_config:
    return NOT_GIVEN

  thinking_budget = config.thinking_config.thinking_budget

  if thinking_budget is None:
    raise ValueError(
        "thinking_budget must be set explicitly when ThinkingConfig is"
        " provided for Anthropic models. Use 0 to disable thinking, -1 for"
        " adaptive (model-chosen depth), or a positive integer (>= 1024)"
        " for manual budgeting."
    )

  if thinking_budget == 0:
    return anthropic_types.ThinkingConfigDisabledParam(type="disabled")

  if thinking_budget < 0:
    # genai AUTOMATIC (-1) and any other negative value map to Anthropic
    # adaptive thinking. Required for Claude Opus 4.7 (which returns a 400
    # error for ``"enabled"``) and recommended for Opus 4.6 / Sonnet 4.6
    # where ``"enabled"`` is deprecated. Adaptive does not accept a budget;
    # depth is controlled by the model itself (or by the separate
    # ``output_config.effort`` parameter when set).
    # Without ``display``, Claude redacts the reasoning it just billed for.
    return anthropic_types.ThinkingConfigAdaptiveParam(
        type="adaptive",
        display="summarized",
    )

  return anthropic_types.ThinkingConfigEnabledParam(
      type="enabled",
      budget_tokens=thinking_budget,
  )


def _thinking_is_enabled(
    thinking: (
        anthropic_types.ThinkingConfigEnabledParam
        | anthropic_types.ThinkingConfigDisabledParam
        | anthropic_types.ThinkingConfigAdaptiveParam
        | NotGiven
    ),
) -> bool:
  """Whether the mapped thinking parameter asks Claude to reason."""
  if not isinstance(thinking, dict):
    return False
  return thinking.get("type") in ("enabled", "adaptive")


def _build_tool_choice(
    config: types.GenerateContentConfig | None,
    *,
    forced_tool_use_blocked: bool,
    model_rejects_forced_tool_use: bool = False,
) -> anthropic_types.ToolChoiceParam:
  """Maps the request's function calling mode to Claude's tool_choice.

  Claude cannot restrict a call to a subset of several tools, so ``ANY`` with
  more than one allowed function name becomes ``any``. Claude rejects forced
  tool use with manual extended thinking, and some models reject it always,
  so ``ANY`` falls back to ``auto`` then.
  """
  function_calling_config = (
      config.tool_config.function_calling_config
      if config and config.tool_config
      else None
  )
  if function_calling_config is None:
    return anthropic_types.ToolChoiceAutoParam(type="auto")
  mode = function_calling_config.mode
  if mode == types.FunctionCallingConfigMode.NONE:
    return anthropic_types.ToolChoiceNoneParam(type="none")
  if mode == types.FunctionCallingConfigMode.ANY:
    if forced_tool_use_blocked:
      logger.warning(
          "Claude does not allow forcing a tool call with manual extended"
          " thinking; sending tool_choice 'auto' instead of the configured"
          " function calling mode ANY."
      )
      return anthropic_types.ToolChoiceAutoParam(type="auto")
    if model_rejects_forced_tool_use:
      logger.warning(
          "This Claude model does not allow forcing a tool call; sending"
          " tool_choice 'auto' instead of the configured function calling"
          " mode ANY."
      )
      return anthropic_types.ToolChoiceAutoParam(type="auto")
    allowed_names = function_calling_config.allowed_function_names or []
    if len(allowed_names) == 1:
      return anthropic_types.ToolChoiceToolParam(
          type="tool", name=allowed_names[0]
      )
    return anthropic_types.ToolChoiceAnyParam(type="any")
  return anthropic_types.ToolChoiceAutoParam(type="auto")


class AnthropicGenerateContentConfig(types.GenerateContentConfig):
  """Configuration options for Anthropic Claude content generation.

  This specialized configuration class is the recommended way to
  configure reasoning and extended thinking for newer Claude models.

  Attributes:
    effort: The reasoning effort level for adaptive extended thinking. Set
      directly to guide the reasoning depth ("low", "medium", "high", "xhigh",
      "max"). This is the preferred alternative to the deprecated manual
      `thinking_budget` on newer Claude models.
  """

  effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
      default=None,
      description=(
          "Configures the Claude-specific reasoning effort level for adaptive"
          " extended thinking. This is the recommended, future-proof way to"
          " control reasoning depth on newer Claude models."
      ),
  )

  @model_validator(mode="after")
  def validate_no_thinking_level(self) -> AnthropicGenerateContentConfig:
    """Ensures thinking_level is not configured on Anthropic-specific config."""

    if self.thinking_config and self.thinking_config.thinking_level is not None:
      raise ValueError(
          "thinking_level is not supported in AnthropicGenerateContentConfig. "
          "Use the `effort` field directly to configure reasoning effort."
      )
    return self


def _build_effort_param(
    config: types.GenerateContentConfig | None,
) -> str | None:
  """Extracts Anthropic's effort parameter from the configuration.

  To configure a specific reasoning effort level for Anthropic models,
  callers must use ``google.adk.models.AnthropicGenerateContentConfig`` and
  set the ``effort`` field directly.
  Using the standard ``thinking_config.thinking_level`` is explicitly
  unsupported because the standard `ThinkingLevel` enum (4 levels) cannot map
  consistently to Anthropic's 5 effort levels
  ("low", "medium", "high", "xhigh", "max").

  Any attempt to set `thinking_level` will not be passed to the model and will
  log a warning.

  If `effort` is not set, we return `None`.
  If `effort` and `thinking_level` are both set, `effort` takes precedence.

  Args:
    config: Optional GenerateContentConfig object.

  Returns:
    The effort level string (e.g., "xhigh") if specified via
    AnthropicGenerateContentConfig, or None.
  """
  if not config:
    return None

  if isinstance(config, AnthropicGenerateContentConfig) and config.effort:
    return config.effort

  # If effort is not set, but thinking_level is, log a warning and ignore it.
  if config.thinking_config and config.thinking_config.thinking_level:
    warnings.warn(
        "Standard thinking_config.thinking_level is not supported for Anthropic"
        " models and will be ignored. Use AnthropicGenerateContentConfig and"
        " set the `effort` field directly to configure reasoning effort.",
        category=UserWarning,
        stacklevel=4,
    )

  return None


class ClaudeRequest(BaseModel):
  system_instruction: str
  messages: Iterable[anthropic_types.MessageParam]
  tools: list[anthropic_types.ToolParam]


def to_claude_role(role: str | None) -> Literal["user", "assistant"]:
  if role in ["model", "assistant"]:
    return "assistant"
  return "user"


# Mapping of Anthropic stop_reason strings to FinishReason enum values
# Keyed by str: "model_context_window_exceeded" is missing from the anthropic
# SDK's StopReason literal.
_STOP_REASON_MAPPING: dict[str, types.FinishReason] = {
    "end_turn": types.FinishReason.STOP,
    "stop_sequence": types.FinishReason.STOP,
    "tool_use": types.FinishReason.STOP,
    "pause_turn": types.FinishReason.STOP,
    "max_tokens": types.FinishReason.MAX_TOKENS,
    # Generation stopped because the context window filled up, so the output
    # is truncated just as with max_tokens.
    "model_context_window_exceeded": types.FinishReason.MAX_TOKENS,
    "refusal": types.FinishReason.SAFETY,
}

# Stop reasons that can cut a tool_use block off before its input is complete.
_TRUNCATING_STOP_REASONS = frozenset(
    {"max_tokens", "model_context_window_exceeded"}
)


def to_google_genai_finish_reason(
    anthropic_stop_reason: anthropic_types.StopReason | None,
) -> types.FinishReason | None:
  """Maps Anthropic stop_reason to Google GenAI FinishReason."""
  if anthropic_stop_reason is None:
    return None
  return _STOP_REASON_MAPPING.get(
      anthropic_stop_reason, types.FinishReason.FINISH_REASON_UNSPECIFIED
  )


def _truncated_tool_use_response(
    *,
    usage_metadata: types.GenerateContentResponseUsageMetadata,
    cache_creation_token_count: int | None,
    model_version: str | None,
) -> LlmResponse:
  """Reports a response that was cut off inside a tool_use block.

  The last tool call's input is incomplete, so no call from the response is
  returned: running one would act on arguments Claude never finished.
  """
  return LlmResponse(
      error_code=types.FinishReason.MAX_TOKENS,
      error_message=(
          "The response was cut off by the max_tokens or context window limit"
          " before a tool call or structured output was complete, so it was"
          " not returned. Increase `max_output_tokens` or shorten the context"
          " and retry."
      ),
      finish_reason=types.FinishReason.MAX_TOKENS,
      usage_metadata=usage_metadata,
      cache_creation_token_count=cache_creation_token_count,
      model_version=model_version,
  )


def _empty_response_error(
    *,
    stop_reason: anthropic_types.StopReason | None,
    finish_reason: types.FinishReason | None,
    parts: list[types.Part],
) -> tuple[types.FinishReason | None, str | None]:
  """Returns the error code and message for a non-STOP turn with no content.

  Only non-thought text or a function call counts as content.
  """
  if (
      any(
          not part.thought and (part.text or part.function_call)
          for part in parts
      )
      or finish_reason is None
      or finish_reason == types.FinishReason.STOP
  ):
    return None, None
  return finish_reason, (
      f"Claude stopped with {finish_reason.value} ({stop_reason!r}) and no"
      " content."
  )


def _base_media_type(mime_type: str) -> str:
  return mime_type.split(";", 1)[0].strip().lower()


def _is_image_part(part: types.Part) -> bool:
  inline_data = part.inline_data
  return bool(
      inline_data is not None
      and inline_data.mime_type is not None
      and _base_media_type(inline_data.mime_type).startswith("image/")
  )


def _is_pdf_part(part: types.Part) -> bool:
  inline_data = part.inline_data
  return bool(
      inline_data is not None
      and inline_data.mime_type is not None
      and _base_media_type(inline_data.mime_type) == "application/pdf"
  )


# The fields that mean a part carries something to send. The rest of a Part is
# annotation -- `part_metadata`, `video_metadata`, `media_resolution` and the
# like -- and ADK's own A2A converter sets some of them, so asking "is anything
# else set?" would leave the part in place and the session wedged.
_PART_CONTENT_FIELDS = (
    "audio_transcription",
    "code_execution_result",
    "executable_code",
    "file_data",
    "function_call",
    "function_response",
    "inline_data",
    "tool_call",
    "tool_response",
)


def _is_empty_text_part(part: types.Part) -> bool:
  """Returns True for parts that carry nothing but an empty text string.

  ADK itself can produce such parts (e.g. code execution with no output writes
  `Part(text='')` into the content), and Anthropic rejects empty text blocks.
  """
  if part.text != "" or part.thought_signature:
    return False
  return not any(getattr(part, f, None) for f in _PART_CONTENT_FIELDS)


def _is_content_free_signature(part: types.Part) -> bool:
  """Whether a part is a thought signature with nothing to send beside it.

  A part that still has its `thought` flag is redacted thinking Claude issued
  itself, and the branches in `_part_to_message_block` handle it.
  """
  if not part.thought_signature or part.thought or part.text:
    return False
  return not any(getattr(part, f, None) for f in _PART_CONTENT_FIELDS)


def _normalize_image_media_type(mime_type: str) -> _ImageMediaType:
  normalized = _base_media_type(mime_type)
  if normalized not in _ANTHROPIC_IMAGE_MEDIA_TYPES:
    raise ValueError(f"Unsupported Anthropic image MIME type: {mime_type}")
  return cast(_ImageMediaType, normalized)


def _function_response_media_blocks(
    function_response: types.FunctionResponse,
    downloads: dict[str, bytes],
) -> list[_ToolResultContentBlockParam]:
  """Converts media a tool attached to its response into tool result blocks.

  Media Claude cannot carry in a tool result is dropped with a warning rather
  than raised on, because the tool that produced it is often third-party code
  the caller cannot change, and losing one image is better than losing the
  conversation.
  """
  blocks: list[_ToolResultContentBlockParam] = []
  for response_part in function_response.parts or []:
    blob = response_part.inline_data
    file_data = response_part.file_data
    raw: bytes | None
    uri = ""
    if blob is not None and blob.data is not None and blob.mime_type:
      mime_type, raw = blob.mime_type, blob.data
    elif file_data is not None and file_data.file_uri and file_data.mime_type:
      mime_type, uri, raw = file_data.mime_type, file_data.file_uri, None
    else:
      continue
    media_type = _base_media_type(mime_type)
    if (
        media_type not in _ANTHROPIC_IMAGE_MEDIA_TYPES
        and media_type != "application/pdf"
    ):
      logger.warning(
          "Dropping tool result media of type %s, which Claude cannot receive"
          " in a tool result.",
          media_type,
      )
      continue
    if raw is None:
      if not uri.startswith("gs://"):
        logger.warning(
            "Dropping tool result file %s; only gs:// URIs can be sent.", uri
        )
        continue
      try:
        raw = _download_gcs_uri(uri, downloads)
      # Auth, network and missing-extra errors are dropped too: the part stays
      # in history, so raising would fail every later turn.
      except Exception as e:  # pylint: disable=broad-except
        logger.warning("Dropping tool result file %s: %s", uri, e)
        continue
    data = base64.b64encode(raw).decode()
    if media_type in _ANTHROPIC_IMAGE_MEDIA_TYPES:
      blocks.append(
          anthropic_types.ImageBlockParam(
              type="image",
              source=anthropic_types.Base64ImageSourceParam(
                  type="base64",
                  # Narrowed by the membership test above.
                  media_type=cast(_ImageMediaType, media_type),
                  data=data,
              ),
          )
      )
    else:
      blocks.append(
          anthropic_types.DocumentBlockParam(
              type="document",
              source=anthropic_types.Base64PDFSourceParam(
                  type="base64",
                  media_type="application/pdf",
                  data=data,
              ),
          )
      )
  return blocks


class _ToolUseIdSanitizer:
  """Maps invalid or empty tool_use IDs to deterministic unique fallbacks.

  Reuse one instance per conversation so a tool_use and its paired
  tool_result get matching unique outputs without collision across turns.

  Anthropic only accepts [a-zA-Z0-9_-]+, so a call whose ID is present but
  invalid is as unusable as one whose ID is missing, and both are recorded as
  pending. An ID-less result can therefore be paired with either form by tool
  name. A fallback stops being pending as soon as a result answers it through
  the call's own ID, so one call is never claimed by two results.
  """

  def __init__(self) -> None:
    self._mapping: dict[str, str] = {}
    self._unpaired_calls_by_name: dict[str, list[str]] = {}
    self._unpaired_calls_list: list[str] = []
    self._next_fallback: int = 0

  def _new_fallback(self) -> str:
    assigned_id = f"toolu_fallback_{self._next_fallback}"
    self._next_fallback += 1
    return assigned_id

  def _withdraw(self, assigned_id: str) -> None:
    """Removes an already answered fallback from the pending registries."""
    if assigned_id in self._unpaired_calls_list:
      self._unpaired_calls_list.remove(assigned_id)
    for ids in self._unpaired_calls_by_name.values():
      if assigned_id in ids:
        ids.remove(assigned_id)

  def sanitize(
      self,
      tool_id: str | None,
      tool_name: str | None = None,
      is_call: bool = False,
  ) -> str:
    if tool_id and re.fullmatch(r"[a-zA-Z0-9_-]+", tool_id):
      return tool_id
    if tool_id and tool_id in self._mapping:
      assigned_id = self._mapping[tool_id]
      if not is_call:
        # The result answered this call through the call's own ID, so an
        # ID-less result of the same tool must not claim the same fallback.
        self._withdraw(assigned_id)
      return assigned_id

    if is_call:
      assigned_id = self._new_fallback()
      if tool_id:
        self._mapping[tool_id] = assigned_id
      # Registered for name-based pairing even when an invalid ID was present,
      # because the paired result may arrive without any ID at all.
      if tool_name:
        self._unpaired_calls_by_name.setdefault(tool_name, []).append(
            assigned_id
        )
      self._unpaired_calls_list.append(assigned_id)
      return assigned_id

    if tool_id:
      # A result whose ID was never seen cannot be paired with a call, so it
      # gets a fallback of its own and stays out of the pending registries:
      # otherwise an ID-less result could later claim it as if it were a call.
      assigned_id = self._new_fallback()
      self._mapping[tool_id] = assigned_id
      return assigned_id

    # Response with empty/None tool_id: pair with oldest pending call. Prefer
    # a call that had no ID either, since a call with an invalid ID may still
    # be answered through that ID later in the same request.
    pending = self._unpaired_calls_list
    if tool_name and self._unpaired_calls_by_name.get(tool_name):
      pending = self._unpaired_calls_by_name[tool_name]
    if pending:
      calls_with_own_id = set(self._mapping.values())
      assigned_id = next(
          (call for call in pending if call not in calls_with_own_id),
          pending[0],
      )
      self._withdraw(assigned_id)
      return assigned_id
    return self._new_fallback()


def _part_to_message_block(
    part: types.Part,
    sanitizer: _ToolUseIdSanitizer,
    downloads: dict[str, bytes],
) -> _MessageBlockParam:
  if part.thought and part.text is not None:
    signature = ""
    if part.thought_signature:
      signature = part.thought_signature.decode("utf-8")
    return anthropic_types.ThinkingBlockParam(
        type="thinking",
        thinking=part.text,
        signature=signature,
    )
  if part.thought and part.thought_signature:
    # Redacted thinking: no plaintext, only the encrypted blob produced by
    # content_block_to_part for round-tripping back to Claude.
    return anthropic_types.RedactedThinkingBlockParam(
        type="redacted_thinking",
        data=part.thought_signature.decode("utf-8"),
    )
  if part.text:
    return anthropic_types.TextBlockParam(text=part.text, type="text")
  elif part.function_call:
    function_call = part.function_call
    assert function_call.name
    tool_input: dict[str, object] = dict(function_call.args or {})

    return anthropic_types.ToolUseBlockParam(
        id=sanitizer.sanitize(
            function_call.id, tool_name=function_call.name, is_call=True
        ),
        name=function_call.name,
        input=tool_input,
        type="tool_use",
    )
  elif part.function_response:
    function_response = part.function_response
    content = ""
    response_data = function_response.response or {}

    if (
        "content" in response_data
        and isinstance(response_data["content"], list)
        and response_data["content"]
    ):
      content_items = []
      for item in response_data["content"]:
        if isinstance(item, dict):
          if item.get("type") == "text" and "text" in item:
            content_items.append(item["text"])
          else:
            content_items.append(str(item))
        else:
          content_items.append(str(item))
      content = "\n".join(content_items) if content_items else ""
    elif (
        "content" in response_data
        and isinstance(response_data["content"], str)
        and response_data["content"]
    ):
      content = response_data["content"]
    # We serialize to str here
    # SDK ref: anthropic.types.tool_result_block_param
    # https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/tool_result_block_param.py
    # Exactly {"result": value} is ADK's wrapper for a non-dict tool return.
    elif (
        response_data.keys() == {"result"}
        and response_data["result"] is not None
    ):
      result = response_data["result"]
      if isinstance(result, (dict, list)):
        content = json.dumps(result)
      else:
        content = str(result)
    elif response_data:
      # Fallback: serialize the entire response dict as JSON so that tools
      # returning arbitrary key structures (e.g. load_skill returning
      # {"skill_name", "instructions", "frontmatter"}) are not silently
      # dropped.
      content = json.dumps(response_data)

    # A tool can attach media alongside the serializable part of its result.
    # It travels in a dedicated field, so it has to be mapped over explicitly
    # or the model never sees it.
    media_blocks = _function_response_media_blocks(function_response, downloads)
    tool_result_content: str | list[_ToolResultContentBlockParam]
    if media_blocks:
      leading_text: list[_ToolResultContentBlockParam] = (
          [anthropic_types.TextBlockParam(type="text", text=content)]
          if content
          else []
      )
      tool_result_content = leading_text + media_blocks
    else:
      tool_result_content = content

    # An MCP CallToolResult reports a failed call with `isError`, spelled
    # `is_error` in dumps made with MCP SDK 2.x field names.
    is_error = bool(
        response_data.get("isError") or response_data.get("is_error")
    )

    return anthropic_types.ToolResultBlockParam(
        tool_use_id=sanitizer.sanitize(
            function_response.id,
            tool_name=function_response.name,
            is_call=False,
        ),
        type="tool_result",
        content=tool_result_content,
        is_error=is_error,
    )
  elif _is_image_part(part):
    inline_data = part.inline_data
    if (
        inline_data is None
        or inline_data.data is None
        or inline_data.mime_type is None
    ):
      raise ValueError("Anthropic image parts require MIME type and data")
    data = base64.b64encode(inline_data.data).decode()
    image_source = anthropic_types.Base64ImageSourceParam(
        type="base64",
        media_type=_normalize_image_media_type(inline_data.mime_type),
        data=data,
    )
    return anthropic_types.ImageBlockParam(
        type="image",
        source=image_source,
    )
  elif _is_pdf_part(part):
    inline_data = part.inline_data
    if inline_data is None or inline_data.data is None:
      raise ValueError("Anthropic PDF parts require data")
    data = base64.b64encode(inline_data.data).decode()
    pdf_source = anthropic_types.Base64PDFSourceParam(
        type="base64",
        media_type="application/pdf",
        data=data,
    )
    return anthropic_types.DocumentBlockParam(
        type="document",
        source=pdf_source,
    )
  elif part.file_data:
    file_data = part.file_data
    uri = file_data.file_uri or ""
    mime_type = _base_media_type(file_data.mime_type or "")
    # Claude rejects URL sources upstream, so gs:// objects are downloaded
    # and sent inline as base64. Any other URI scheme stays unsupported.
    if not uri.startswith("gs://"):
      raise NotImplementedError(f"Not supported yet: {part}")
    is_pdf = mime_type == "application/pdf"
    if not is_pdf and not mime_type.startswith("image/"):
      raise NotImplementedError(f"Not supported yet: {part}")
    if is_pdf:
      return anthropic_types.DocumentBlockParam(
          type="document",
          source=anthropic_types.Base64PDFSourceParam(
              type="base64",
              media_type="application/pdf",
              data=base64.b64encode(_download_gcs_uri(uri, downloads)).decode(),
          ),
      )
    # Validated before the download so an unsupported image is never fetched.
    media_type = _normalize_image_media_type(mime_type)
    return anthropic_types.ImageBlockParam(
        type="image",
        source=anthropic_types.Base64ImageSourceParam(
            type="base64",
            media_type=media_type,
            data=base64.b64encode(_download_gcs_uri(uri, downloads)).decode(),
        ),
    )
  elif part.executable_code:
    return anthropic_types.TextBlockParam(
        type="text",
        text="Code:```python\n" + (part.executable_code.code or "") + "\n```",
    )
  elif part.code_execution_result:
    return anthropic_types.TextBlockParam(
        text="Execution Result:```code_output\n"
        + (part.code_execution_result.output or "")
        + "\n```",
        type="text",
    )

  raise NotImplementedError(f"Not supported yet: {part}")


def _content_to_message_param(
    content: types.Content,
    sanitizer: _ToolUseIdSanitizer,
    downloads: dict[str, bytes],
) -> anthropic_types.MessageParam:
  message_block = []
  had_empty_text = False
  for part in content.parts or []:
    # Image data is not supported in Claude for assistant turns.
    if content.role != "user" and _is_image_part(part):
      logger.warning(
          "Image data is not supported in Claude for assistant turns."
      )
      continue

    # PDF data is not supported in Claude for assistant turns.
    if content.role != "user" and _is_pdf_part(part):
      logger.warning("PDF data is not supported in Claude for assistant turns.")
      continue

    # Claude takes no image or document block on an assistant turn, so file
    # media there would fail the whole request.
    if content.role != "user" and part.file_data:
      logger.warning(
          "File data is not supported in Claude for assistant turns."
      )
      continue

    # A signature with nothing to send beside it: there is no block to build
    # from it, and it used to raise and wedge the session for good.
    if _is_content_free_signature(part):
      logger.warning("Dropping a thought signature from another model.")
      continue

    # Anthropic rejects empty text blocks; skip them rather than failing the
    # whole request with NotImplementedError.
    if _is_empty_text_part(part):
      logger.debug("Skipping empty text part for Claude request.")
      had_empty_text = True
      continue

    message_block.append(_part_to_message_block(part, sanitizer, downloads))

  # Anthropic rejects empty text blocks, but dropping a turn whose only part
  # was empty text causes problems: e.g. code execution with no output produces
  # a user turn holding `Part(text='')` as the final message, and dropping it
  # would end the conversation on an assistant turn, which Anthropic treats
  # as assistant prefill. A non-whitespace placeholder keeps the turn valid,
  # but only for user turns: a trailing assistant message is treated as
  # assistant prefill.
  role = to_claude_role(content.role)
  if not message_block and had_empty_text and role == "user":
    message_block.append(anthropic_types.TextBlockParam(type="text", text="."))

  return {
      "role": role,
      "content": message_block,
  }


def part_to_message_block(
    part: types.Part,
) -> _MessageBlockParam:
  return _part_to_message_block(part, _ToolUseIdSanitizer(), {})


def content_to_message_param(
    content: types.Content,
) -> anthropic_types.MessageParam:
  return _content_to_message_param(content, _ToolUseIdSanitizer(), {})


def content_block_to_part(
    content_block: anthropic_types.ContentBlock,
) -> types.Part:
  """Converts an Anthropic content block to a genai Part."""
  if isinstance(content_block, anthropic_types.ThinkingBlock):
    part = types.Part(text=content_block.thinking, thought=True)
    if content_block.signature:
      part.thought_signature = content_block.signature.encode("utf-8")
    return part
  if isinstance(content_block, anthropic_types.RedactedThinkingBlock):
    # Preserve the encrypted blob so it can round-trip back to Claude in
    # the next turn; required to keep the model's reasoning chain intact.
    return types.Part(
        thought=True,
        thought_signature=content_block.data.encode("utf-8"),
    )
  if isinstance(content_block, anthropic_types.TextBlock):
    return types.Part.from_text(text=content_block.text)
  if isinstance(content_block, anthropic_types.ToolUseBlock):
    assert isinstance(content_block.input, dict)
    part = types.Part.from_function_call(
        name=content_block.name, args=content_block.input
    )
    function_call = part.function_call
    if function_call is None:
      raise ValueError("Function-call part factory returned no function call")
    function_call.id = content_block.id
    return part
  raise NotImplementedError(
      f"Unsupported content block type: {type(content_block)}"
  )


def _extract_cached_token_count(usage: Any) -> int | None:
  """Returns Anthropic cache-read tokens, the analog of cached_content tokens."""
  cached = getattr(usage, "cache_read_input_tokens", None)
  return cached if isinstance(cached, int) else None


def _extract_uncached_input_token_count(usage: Any) -> int | None:
  """Returns ``input_tokens``, the part of the prompt outside the cache."""
  value = getattr(usage, "input_tokens", None)
  return value if isinstance(value, int) else None


def _prompt_token_count(
    *, uncached: int | None, cached: int | None, cache_creation: int | None
) -> int:
  """Returns every input token billed for the turn.

  Anthropic reports tokens served from the prompt cache and tokens written to
  it in their own fields, disjoint from ``input_tokens``. The GenAI shape
  instead expects a single prompt count with the cached portion folded in --
  ``cached_content_token_count`` is a breakdown of it, not an addition to it.
  """
  return (uncached or 0) + (cached or 0) + (cache_creation or 0)


def _extract_thinking_token_count(
    usage: anthropic_types.Usage | anthropic_types.MessageDeltaUsage,
) -> int | None:
  """Returns Anthropic thinking tokens, the analog of thoughts tokens.

  Anthropic counts extended-thinking tokens inside ``output_tokens``, whereas
  the GenAI shape keeps the candidate and thought counts disjoint and sums them
  downstream. Callers therefore subtract this from ``output_tokens`` to get the
  candidate count; the value is clamped so that subtraction stays non-negative
  even if the two counters ever disagree.
  """
  details = getattr(usage, "output_tokens_details", None)
  thinking = getattr(details, "thinking_tokens", None)
  if not isinstance(thinking, int):
    return None
  output_tokens = getattr(usage, "output_tokens", None)
  if not isinstance(output_tokens, int):
    return thinking
  return min(thinking, output_tokens)


def _extract_cache_creation_token_count(usage: Any) -> int | None:
  """Returns Anthropic cache-write tokens, the analog of cache_creation tokens."""
  cached = getattr(usage, "cache_creation_input_tokens", None)
  return cached if isinstance(cached, int) else None


def message_to_generate_content_response(
    message: anthropic_types.Message,
) -> LlmResponse:
  logger.info("Received response from Claude.")
  logger.debug(
      "Claude response: %s",
      message.model_dump_json(indent=2, exclude_none=True),
  )

  cached = _extract_cached_token_count(message.usage)
  cache_creation = _extract_cache_creation_token_count(message.usage)
  prompt_tokens = _prompt_token_count(
      uncached=_extract_uncached_input_token_count(message.usage),
      cached=cached,
      cache_creation=cache_creation,
  )
  thinking_tokens = _extract_thinking_token_count(message.usage)
  usage_metadata = types.GenerateContentResponseUsageMetadata(
      prompt_token_count=prompt_tokens,
      candidates_token_count=(
          message.usage.output_tokens - (thinking_tokens or 0)
      ),
      total_token_count=prompt_tokens + message.usage.output_tokens,
      cached_content_token_count=cached,
      thoughts_token_count=thinking_tokens,
  )
  if cache_creation is not None:
    object.__setattr__(
        usage_metadata, "cache_creation_input_tokens", cache_creation
    )

  if (
      message.stop_reason in _TRUNCATING_STOP_REASONS
      and message.content
      and message.content[-1].type == "tool_use"
  ):
    return _truncated_tool_use_response(
        usage_metadata=usage_metadata,
        cache_creation_token_count=cache_creation,
        model_version=message.model,
    )

  parts = [content_block_to_part(cb) for cb in message.content]
  finish_reason = to_google_genai_finish_reason(message.stop_reason)
  error_code, error_message = _empty_response_error(
      stop_reason=message.stop_reason,
      finish_reason=finish_reason,
      parts=parts,
  )
  return LlmResponse(
      content=types.Content(
          role="model",
          parts=parts,
      ),
      usage_metadata=usage_metadata,
      cache_creation_token_count=cache_creation,
      finish_reason=finish_reason,
      error_code=error_code,
      error_message=error_message,
      model_version=message.model,
  )


def function_declaration_to_tool_param(
    function_declaration: types.FunctionDeclaration,
    *,
    fenced: bool = False,
) -> anthropic_types.ToolParam:
  """Converts a function declaration to an Anthropic tool param."""
  assert function_declaration.name

  # Use parameters_json_schema if available, otherwise convert from parameters
  if function_declaration.parameters_json_schema:
    input_schema = copy.deepcopy(function_declaration.parameters_json_schema)
    lowercase_schema_types(input_schema)
  else:
    properties = {}
    required_params = []
    if function_declaration.parameters:
      if function_declaration.parameters.properties:
        for key, value in function_declaration.parameters.properties.items():
          properties[key] = value.model_dump(by_alias=True, exclude_none=True)
      if function_declaration.parameters.required:
        required_params = function_declaration.parameters.required

    input_schema = {
        "type": "object",
        "properties": properties,
    }
    if required_params:
      input_schema["required"] = required_params
    lowercase_schema_types(input_schema)

  description = function_declaration.description or ""
  if is_feature_enabled(FeatureName.TOOL_OUTPUT_SCHEMA_IN_DESCRIPTION):
    description = _schema_utils.append_response_schema_to_description(
        description, function_declaration, fenced=fenced
    )
  return anthropic_types.ToolParam(
      name=function_declaration.name,
      description=description,
      input_schema=input_schema,
  )


def _response_json_schema(
    response_schema: types.SchemaUnion,
) -> dict[str, Any]:
  """Returns ``response_schema`` as a JSON schema with lowercase types."""
  if isinstance(response_schema, types.Schema):
    json_schema = response_schema.model_dump(
        by_alias=True, exclude_none=True, mode="json"
    )
  else:
    json_schema = copy.deepcopy(schema_to_json_schema(response_schema))
  lowercase_schema_types(json_schema)
  return json_schema


def _rejects_forced_tool_choice(model: str) -> bool:
  """Whether ``model`` returns a 400 for tool_choice "any" or "tool"."""
  return _FORCED_TOOL_CHOICE_UNSUPPORTED_MODELS.search(model) is not None


def _type_lists_to_any_of(schema: Any) -> Any:
  """Rewrites ``"type": [a, b]`` as ``anyOf``, which transform_schema reads."""
  if isinstance(schema, list):
    return [_type_lists_to_any_of(item) for item in schema]
  if not isinstance(schema, dict):
    return schema
  schema = {key: _type_lists_to_any_of(value) for key, value in schema.items()}
  type_ = schema.get("type")
  if not isinstance(type_, list):
    return schema
  annotations = {
      key: schema.pop(key) for key in ("title", "description") if key in schema
  }
  del schema["type"]
  variants = [
      {"type": "null"} if t == "null" else {**schema, "type": t} for t in type_
  ]
  return {**annotations, "anyOf": variants}


def _allows_extra_properties(schema: Any) -> bool:
  """Whether any object in ``schema`` accepts properties it does not name."""
  if isinstance(schema, list):
    return any(_allows_extra_properties(item) for item in schema)
  if not isinstance(schema, dict):
    return False
  if schema.get("additionalProperties") not in (None, False):
    return True
  return any(_allows_extra_properties(value) for value in schema.values())


def _output_format_for_schema(
    response_schema: types.SchemaUnion,
) -> dict[str, Any] | None:
  """Builds the ``output_config.format`` that carries ``response_schema``.

  Structured outputs accept a subset of JSON Schema: every object is closed
  and some constraints are not enforced. ``anthropic.transform_schema`` moves
  those constraints into descriptions. Returns None when the schema needs an
  open object, which output_config.format cannot express, so the caller can
  fall back to the output schema tool.
  """
  json_schema = _response_json_schema(response_schema)
  if _allows_extra_properties(json_schema):
    return None
  try:
    schema = anthropic.transform_schema(_type_lists_to_any_of(json_schema))
  except (AssertionError, TypeError, ValueError) as e:
    logger.debug("Response schema not sent as output_config.format: %s", e)
    return None
  return {"type": "json_schema", "schema": schema}


@dataclasses.dataclass(frozen=True)
class _OutputSchemaTool:
  """A response schema delivered as the one tool Claude is asked to call.

  Used where the schema is not sent as ``output_config.format`` (only models
  that reject a forced tool choice get it that way): a request that asks for
  structured output and declares no tools of its own carries the schema as a
  tool definition instead. The call Claude makes is turned back into the response
  text the rest of the framework already expects.
  """

  param: anthropic_types.ToolParam
  nests_value: bool
  """Whether the schema had to be nested to make the tool input an object."""

  @classmethod
  def for_schema(cls, response_schema: types.SchemaUnion) -> _OutputSchemaTool:
    """Builds the tool that carries ``response_schema``."""
    input_schema = _response_json_schema(response_schema)

    # A tool's input schema must be an object, so a list or a scalar schema
    # becomes the single property of one.
    nests_value = input_schema.get("type") != "object"
    if nests_value:
      # A $ref is resolved from the document root, so the $defs it points at
      # have to stay there rather than move under the new property.
      defs = input_schema.pop("$defs", None)
      input_schema = {
          "type": "object",
          "properties": {_OUTPUT_SCHEMA_VALUE_KEY: input_schema},
          "required": [_OUTPUT_SCHEMA_VALUE_KEY],
      }
      if defs:
        input_schema["$defs"] = defs

    return cls(
        param=anthropic_types.ToolParam(
            name=_OUTPUT_SCHEMA_TOOL_NAME,
            description=_OUTPUT_SCHEMA_TOOL_DESCRIPTION,
            input_schema=input_schema,
        ),
        nests_value=nests_value,
    )

  def choice(
      self, *, thinking_enabled: bool, forced_supported: bool = True
  ) -> anthropic_types.ToolChoiceParam:
    """The tool choice that asks for exactly one call to this tool.

    Claude rejects forced tool use outright while extended thinking is on, and
    some models reject it always, so such a request offers the tool and takes
    back whatever text it gets.
    """
    if thinking_enabled or not forced_supported:
      return anthropic_types.ToolChoiceAutoParam(
          type="auto",
          disable_parallel_tool_use=True,
      )
    return anthropic_types.ToolChoiceToolParam(
        type="tool",
        name=_OUTPUT_SCHEMA_TOOL_NAME,
        disable_parallel_tool_use=True,
    )

  def to_text(self, args: dict[str, Any]) -> str:
    """Returns the structured response a call to this tool carries."""
    value = args.get(_OUTPUT_SCHEMA_VALUE_KEY) if self.nests_value else args
    return json.dumps(value, ensure_ascii=False)

  def unwrap(self, response: LlmResponse) -> LlmResponse:
    """Replaces the tool call, in place, with the response it carries."""
    if not response.content or not response.content.parts:
      return response
    call = next(
        (
            part.function_call
            for part in response.content.parts
            if part.function_call is not None
            and part.function_call.name == _OUTPUT_SCHEMA_TOOL_NAME
        ),
        None,
    )
    if call is None:
      return response
    # Offered rather than forced, Claude may narrate before it calls the tool,
    # and that prose would be read as part of the structured answer.
    parts = [part for part in response.content.parts if part.thought]
    parts.append(types.Part.from_text(text=self.to_text(call.args or {})))
    response.content.parts = parts
    return response


def _to_cache_control(
    cache_config: ContextCacheConfig,
) -> anthropic_types.CacheControlEphemeralParam:
  """Maps the configured cache lifetime onto one Claude actually offers."""
  if _prompt_cache.use_one_hour_ttl(cache_config):
    return anthropic_types.CacheControlEphemeralParam(
        type="ephemeral", ttl="1h"
    )
  return anthropic_types.CacheControlEphemeralParam(type="ephemeral")


def _set_cache_control(
    block: anthropic_types.ToolUnionParam | _MessageBlockParam,
    cache_control: anthropic_types.CacheControlEphemeralParam,
) -> None:
  """Attaches a cache breakpoint to a tool definition or a content block.

  Every param the Anthropic SDK accepts is a plain dict at runtime; the unions
  of TypedDicts only describe their shape.
  """
  cast(dict[str, Any], block)["cache_control"] = cache_control


def _mark_last_cacheable_message_block(
    messages: list[anthropic_types.MessageParam],
    cache_control: anthropic_types.CacheControlEphemeralParam,
) -> None:
  """Puts a cache breakpoint at the end of the conversation so far.

  The search runs backwards because a turn can end in a reasoning block, which
  Claude refuses to cache, or carry no blocks at all once parts Claude cannot
  receive have been dropped.

  Args:
    messages: Conversation to mark, modified in place.
    cache_control: Breakpoint to attach.
  """
  for message in reversed(messages):
    content = message.get("content")
    if not isinstance(content, list):
      continue
    for block in reversed(content):
      block_type = cast(dict[str, Any], block).get("type")
      if block_type in _UNCACHEABLE_BLOCK_TYPES:
        continue
      _set_cache_control(block, cache_control)
      return


def _apply_cache_breakpoints(
    *,
    cache_config: ContextCacheConfig,
    system: str | NotGiven,
    messages: list[anthropic_types.MessageParam],
    tools: Iterable[anthropic_types.ToolUnionParam] | NotGiven,
) -> str | list[anthropic_types.TextBlockParam] | NotGiven:
  """Marks the reusable prefix of a request so Claude bills it as a cache hit.

  Claude charges the full input rate for the whole prompt on every turn unless
  a block carries a breakpoint. A breakpoint tells it to store the prefix
  ending at that block and to serve that prefix at the much lower cache-read
  rate on later turns.

  Claude reads the prompt as tools, then system, then messages, so a breakpoint
  on each of the three keeps the levels above a change still cached: editing
  the conversation leaves the tools and the system instruction cached, and
  editing the system instruction leaves the tools cached. Claude allows four
  breakpoints per request and these are three of them.

  The conversation breakpoint moves to the end of each request, and Claude
  finds the previous one by looking back at most twenty blocks. A turn that
  adds more blocks than that, such as one calling nine or more tools at once,
  therefore rewrites the conversation cache instead of reading it. The tools
  and system breakpoints are unaffected, so the stable head of the prompt is
  still served from the cache.

  Args:
    cache_config: Cache configuration for the request.
    system: System instruction to mark.
    messages: Conversation to mark, modified in place.
    tools: Tool definitions to mark, modified in place.

  Returns:
    The system instruction to send. Carrying a breakpoint turns it into a
    block list, so it is returned rather than modified in place.
  """
  cache_control = _to_cache_control(cache_config)

  if isinstance(tools, list) and tools:
    _set_cache_control(tools[-1], cache_control)

  _mark_last_cacheable_message_block(messages, cache_control)

  if isinstance(system, str):
    return [
        anthropic_types.TextBlockParam(
            type="text", text=system, cache_control=cache_control
        )
    ]
  return system


def _ensure_messages_end_with_user(
    messages: list[anthropic_types.MessageParam],
    *,
    transient_indices: Collection[int] = (),
) -> None:
  """Appends a user turn when the conversation does not end on one.

  Claude treats a final assistant message as prefill: Claude 4.6 and later
  reject it with a 400, and older models continue the previous reply instead
  of answering again. The texts match `BaseLlm._maybe_append_user_content`,
  which the other model classes call on `llm_request.contents`. This runs on
  the converted messages instead, so that a turn dropped for having no content
  is accounted for and the synthetic turn stays outside the cached prefix.

  Args:
    messages: Converted conversation messages, modified in place.
    transient_indices: Message indices carrying request-scoped ADK content.
  """
  last_non_transient = None
  for index in range(len(messages) - 1, -1, -1):
    if index not in transient_indices:
      last_non_transient = messages[index]
      break
  if (
      last_non_transient is not None
      and last_non_transient["role"] == "user"
      and messages[-1]["role"] == "user"
  ):
    return
  if last_non_transient is not None:
    text = (
        "Continue processing previous requests as instructed."
        " Exit or provide a summary if no more outputs are needed."
    )
  else:
    text = "Handle the requests as specified in the System Instruction."
  messages.append({
      "role": "user",
      "content": [anthropic_types.TextBlockParam(type="text", text=text)],
  })


_SAMPLING_REMOVED_API_VERSION = "2026-10-21"
_API_VERSION_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _anthropic_sdk_major_version() -> int | None:
  version = getattr(anthropic, "__version__", "")
  if not isinstance(version, str):
    return None
  major, _, _ = version.partition(".")
  return int(major) if major.isdigit() else None


def _extract_anthropic_version_header(
    client: AsyncAnthropic | None,
    request_headers: Mapping[str, str] | None = None,
) -> str | None:
  """Returns the request's effective anthropic-version header, if set."""
  # Per-request headers override the client's; _custom_headers holds caller
  # overrides ahead of the SDK's lowercase default.
  for headers in (
      request_headers,
      getattr(client, "_custom_headers", None),
      getattr(client, "default_headers", None),
  ):
    if not isinstance(headers, Mapping):
      continue
    found = False
    api_version: str | None = None
    for key, value in headers.items():
      if isinstance(key, str) and key.lower() == "anthropic-version":
        found = True
        api_version = value.strip() if isinstance(value, str) else None
    if found:
      return api_version
  return None


def _client_rejects_sampling(
    client: AsyncAnthropic | AsyncAnthropicVertex | None,
    request_headers: Mapping[str, str] | None = None,
) -> bool:
  """Returns whether the request targets API version 2026-10-21 or later."""
  # Vertex sends anthropic_version in the body, not as an HTTP header.
  if not isinstance(client, AsyncAnthropicVertex):
    api_version = _extract_anthropic_version_header(client, request_headers)
    if api_version is not None and _API_VERSION_DATE_RE.match(api_version):
      return api_version >= _SAMPLING_REMOVED_API_VERSION
  major = _anthropic_sdk_major_version()
  return major is not None and major >= 2


class AnthropicLlm(BaseLlm):
  """Integration with Claude models via the Anthropic API.

  Note:
    Anthropic Claude supports 5 distinct effort levels ("low", "medium",
    "high", "xhigh", "max") while the standard `ThinkingLevel` enum defines 4
    levels (MINIMAL, LOW, MEDIUM, HIGH), the standard
    `thinking_config.thinking_level` is not supported for Anthropic models.
    To configure thinking effort, user must use `AnthropicGenerateContentConfig`
    and set its `effort` field directly (e.g., `effort="xhigh"`).

    Some Claude models (Opus 5.5, Sonnet 5.5, Fable 5.1 and 5.2, Mythos 5.1
    and 5.2) reject forced tool use. On these models, function calling mode
    ``ANY`` is sent as tool_choice ``auto``, so the model may answer without
    calling a tool. A response schema is sent as ``output_config.format``; a
    schema with an open object (such as ``dict[str, int]``) cannot be sent
    that way, so it is offered as a tool, and the model may answer in plain
    text. Use schemas with fixed fields for a reliable structured response.

  Attributes:
    model: The name of the Claude model.
    max_tokens: The maximum number of tokens to generate.
  """

  model: str = "claude-sonnet-4-20250514"
  max_tokens: int = 8192

  client: AsyncAnthropic | AsyncAnthropicVertex | None = Field(
      default=None, exclude=True
  )
  """An optional pre-configured Anthropic client."""

  # Coordinates concurrent coroutines initializing the client.
  _client_init_task: (
      asyncio.Task[AsyncAnthropic | AsyncAnthropicVertex] | None
  ) = PrivateAttr(default=None)

  @classmethod
  @override
  def supported_models(cls) -> list[str]:
    return [r"claude-.*"]

  def _resolve_model_name(self, model: str | None) -> str:
    if not model:
      return self.model
    if model.startswith("projects/"):
      match = re.search(
          r"projects/[^/]+/locations/[^/]+/(?:publishers/anthropic/models|endpoints)/([^/:]+)",
          model,
      )
      if match:
        return match.group(1)
    return model

  def _resolved_anthropic_client(
      self,
  ) -> AsyncAnthropic | AsyncAnthropicVertex | None:
    cached_client = self.__dict__.get("_anthropic_client")
    if cached_client is not None:
      return cast(AsyncAnthropic | AsyncAnthropicVertex, cached_client)
    return self.client

  def _build_anthropic_kwargs(
      self,
      llm_request: LlmRequest,
      messages: list[anthropic_types.MessageParam],
      tools: Iterable[anthropic_types.ToolUnionParam] | NotGiven,
      tool_choice: anthropic_types.ToolChoiceParam | NotGiven,
      thinking: (
          anthropic_types.ThinkingConfigEnabledParam
          | anthropic_types.ThinkingConfigDisabledParam
          | anthropic_types.ThinkingConfigAdaptiveParam
          | NotGiven
      ),
      *,
      client: AsyncAnthropic | AsyncAnthropicVertex | None = None,
      transient_message_indices: Collection[int] = (),
      output_format: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    system: str | NotGiven = NOT_GIVEN
    if llm_request.config:
      system_str = extract_system_instruction(llm_request.config)
      if system_str:
        system = system_str

    system_param: str | list[anthropic_types.TextBlockParam] | NotGiven = system
    cache_config = _prompt_cache.resolve_cache_config(llm_request)
    if cache_config is not None:
      cache_end = min(transient_message_indices, default=len(messages))
      system_param = _apply_cache_breakpoints(
          cache_config=cache_config,
          system=system,
          messages=messages[:cache_end],
          tools=tools,
      )

    # After the cache breakpoints, so the synthetic turn is never cached.
    _ensure_messages_end_with_user(
        messages, transient_indices=transient_message_indices
    )

    model_to_use = self._resolve_model_name(llm_request.model)
    kwargs: dict[str, Any] = {
        "model": model_to_use,
        "system": system_param,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "thinking": thinking,
    }

    effort = _build_effort_param(llm_request.config)
    output_config: dict[str, Any] = {}
    if effort:
      output_config["effort"] = effort
    if output_format is not None:
      output_config["format"] = output_format
    if output_config:
      kwargs["output_config"] = output_config

    exclude_sampling = _thinking_is_enabled(thinking) or (effort is not None)

    http_opts = llm_request.config.http_options if llm_request.config else None
    http_headers = dict(http_opts.headers or {}) if http_opts else {}

    if llm_request.config:
      has_sampling = (
          llm_request.config.temperature is not None
          or llm_request.config.top_p is not None
          or llm_request.config.top_k is not None
      )
      if has_sampling:
        if client is None:
          client = self._resolved_anthropic_client()
        # Models after Claude Opus 4.6 reject sampling params with thinking or
        # effort enabled.
        if exclude_sampling:
          warnings.warn(
              "Sampling parameters (temperature, top_p, top_k) are ignored "
              "because thinking/effort is enabled.",
              category=UserWarning,
              stacklevel=3,
          )
        elif _client_rejects_sampling(client, http_headers):
          warnings.warn(
              "Sampling parameters (temperature, top_p, top_k) are ignored "
              "because Claude API version 2026-10-21 removed them.",
              category=UserWarning,
              stacklevel=3,
          )
        else:
          # SDK 1.0 dropped these from create(); pre-2026-10-21 APIs take them.
          sampling: dict[str, float | int] = {}
          if llm_request.config.temperature is not None:
            sampling["temperature"] = llm_request.config.temperature
          if llm_request.config.top_p is not None:
            sampling["top_p"] = llm_request.config.top_p
          if llm_request.config.top_k is not None:
            sampling["top_k"] = int(llm_request.config.top_k)
          kwargs["extra_body"] = sampling

      if llm_request.config.stop_sequences:
        kwargs["stop_sequences"] = llm_request.config.stop_sequences

      if llm_request.config.max_output_tokens is not None:
        kwargs["max_tokens"] = llm_request.config.max_output_tokens
      else:
        kwargs["max_tokens"] = self.max_tokens
    else:
      kwargs["max_tokens"] = self.max_tokens

    if http_opts:
      if http_headers:
        if client is None:
          client = self._resolved_anthropic_client()
        # Replacing a Vertex client's default tracking headers would drop them.
        if isinstance(client, AsyncAnthropicVertex):
          http_headers = merge_tracking_headers(http_headers)
        kwargs["extra_headers"] = http_headers
      if http_opts.timeout is not None:
        # HttpOptions.timeout is in milliseconds; Anthropic expects seconds.
        kwargs["timeout"] = http_opts.timeout / 1000
      if http_opts.extra_body is not None:
        kwargs["extra_body"] = {
            **kwargs.get("extra_body", {}),
            **http_opts.extra_body,
        }

    return kwargs

  @override
  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    sanitizer = _ToolUseIdSanitizer()
    downloads: dict[str, bytes] = {}

    # A turn whose parts are all dropped above leaves no blocks behind, and
    # Anthropic rejects a message with empty content. Sending one re-wedges the
    # session exactly as the NotImplementedError did: the offending part stays
    # in history, so every later turn fails the same way.
    def _build_messages() -> (
        tuple[list[anthropic_types.MessageParam], set[int]]
    ):
      built_messages: list[anthropic_types.MessageParam] = []
      transient_indices: set[int] = set()
      for content in llm_request.contents or []:
        message = _content_to_message_param(content, sanitizer, downloads)
        if message["content"]:
          if _is_transient_user_content(llm_request, content):
            transient_indices.add(len(built_messages))
          built_messages.append(message)
      return built_messages, transient_indices

    # Converting a gs:// file part downloads it, which would block the loop.
    messages, transient_message_indices = await asyncio.to_thread(
        _build_messages
    )
    tools: Iterable[anthropic_types.ToolUnionParam] | NotGiven = NOT_GIVEN
    function_declarations: list[types.FunctionDeclaration] = []
    if llm_request.config and llm_request.config.tools:
      for configured_tool in llm_request.config.tools:
        if isinstance(configured_tool, types.Tool):
          function_declarations.extend(
              configured_tool.function_declarations or []
          )
    if function_declarations:
      fenced_names = _schema_utils.fenced_tool_names(llm_request)
      tools = [
          function_declaration_to_tool_param(
              tool, fenced=tool.name in fenced_names
          )
          for tool in function_declarations
      ]
    thinking = _build_anthropic_thinking_param(llm_request.config)
    forced_supported = not _rejects_forced_tool_choice(
        self._resolve_model_name(llm_request.model)
    )
    tool_choice: anthropic_types.ToolChoiceParam | NotGiven = (
        _build_tool_choice(
            llm_request.config,
            forced_tool_use_blocked=(
                isinstance(thinking, dict) and thinking.get("type") == "enabled"
            ),
            model_rejects_forced_tool_use=not forced_supported,
        )
        if llm_request.tools_dict
        else NOT_GIVEN
    )
    # A requested schema rides along as a tool, since forcing a call on a
    # request that already declares tools would cut that turn short.
    output_schema_tool: _OutputSchemaTool | None = None
    output_format: dict[str, Any] | None = None
    if (
        llm_request.config
        and llm_request.config.response_schema
        and not function_declarations
    ):
      response_schema = llm_request.config.response_schema
      if not forced_supported:
        output_format = _output_format_for_schema(response_schema)
        if output_format is None:
          logger.warning(
              "This Claude model does not allow forcing a tool call, and the"
              " response schema cannot be sent as output_config.format (for"
              " example, it has an open object such as a dict). The schema"
              " is offered as a tool instead, so the model may answer in"
              " plain text."
          )
      if output_format is None:
        output_schema_tool = _OutputSchemaTool.for_schema(response_schema)
        tools = [output_schema_tool.param]
        tool_choice = output_schema_tool.choice(
            thinking_enabled=_thinking_is_enabled(thinking),
            forced_supported=forced_supported,
        )

    try:
      client = await self._get_anthropic_client()
      transient_kwargs: dict[str, Any] = (
          {"transient_message_indices": transient_message_indices}
          if transient_message_indices
          else {}
      )
      # Passed only when set, so subclasses that override these methods with
      # the older signature keep working for every other request.
      if output_format is not None:
        transient_kwargs["output_format"] = output_format
      if not stream:
        extra_kwargs: dict[str, Any] = dict(transient_kwargs)
        if client is not self._resolved_anthropic_client():
          extra_kwargs["client"] = client
        kwargs = self._build_anthropic_kwargs(
            llm_request,
            messages,
            tools,
            tool_choice,
            thinking,
            **extra_kwargs,
        )
        message = await client.messages.create(**kwargs)
        response = message_to_generate_content_response(message)
        if output_schema_tool is not None:
          response = output_schema_tool.unwrap(response)
        yield response
      else:
        async for response in self._generate_content_streaming(
            llm_request,
            messages,
            tools,
            tool_choice,
            thinking,
            output_schema_tool=output_schema_tool,
            **transient_kwargs,
        ):
          yield response
    except RateLimitError as rate_limit_error:
      raise _AnthropicRateLimitError(rate_limit_error) from rate_limit_error

  async def _generate_content_streaming(
      self,
      llm_request: LlmRequest,
      messages: list[anthropic_types.MessageParam],
      tools: Iterable[anthropic_types.ToolUnionParam] | NotGiven,
      tool_choice: anthropic_types.ToolChoiceParam | NotGiven,
      thinking: (
          anthropic_types.ThinkingConfigEnabledParam
          | anthropic_types.ThinkingConfigDisabledParam
          | anthropic_types.ThinkingConfigAdaptiveParam
          | NotGiven
      ) = NOT_GIVEN,
      *,
      output_schema_tool: _OutputSchemaTool | None = None,
      output_format: dict[str, Any] | None = None,
      transient_message_indices: Collection[int] = (),
  ) -> AsyncGenerator[LlmResponse, None]:
    """Handles streaming responses from Anthropic models.

    Args:
      llm_request: LlmRequest containing configurations and contents.
      messages: List of formatted Anthropic messages.
      tools: Optional tool configurations.
      tool_choice: Optional tool choice setting.
      thinking: Optional thinking details.
      output_schema_tool: The tool carrying a requested response schema, whose
        call is streamed as the response text rather than as a function call.
      output_format: The ``output_config.format`` carrying a requested
        response schema, whose JSON answer streams as ordinary text.
      transient_message_indices: Message indices carrying request-scoped ADK
        content.

    Yields:
      Partial LlmResponse objects as content arrives, followed by
      a final aggregated LlmResponse with all content.
    """
    client = await self._get_anthropic_client()
    extra_kwargs: dict[str, Any] = (
        {"transient_message_indices": transient_message_indices}
        if transient_message_indices
        else {}
    )
    if output_format is not None:
      extra_kwargs["output_format"] = output_format
    if client is not self._resolved_anthropic_client():
      extra_kwargs["client"] = client
    kwargs = self._build_anthropic_kwargs(
        llm_request,
        messages,
        tools,
        tool_choice,
        thinking,
        **extra_kwargs,
    )
    raw_stream = await client.messages.create(
        stream=True,
        **kwargs,
    )

    # Track content blocks being built during streaming.
    # Each entry maps a block index to its accumulated state.
    text_blocks: dict[int, str] = {}
    tool_use_blocks: dict[int, _ToolUseAccumulator] = {}
    thinking_blocks: dict[int, _ThinkingAccumulator] = {}
    redacted_thinking_blocks: dict[int, str] = {}
    uncached_input_tokens: int | None = None
    output_tokens = 0
    thinking_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_creation_tokens: int | None = None
    stop_reason: anthropic_types.StopReason | None = None
    model_version: str | None = None

    async for event in raw_stream:
      if event.type == "message_start":
        uncached_input_tokens = _extract_uncached_input_token_count(
            event.message.usage
        )
        output_tokens = event.message.usage.output_tokens
        thinking_tokens = _extract_thinking_token_count(event.message.usage)
        cached_input_tokens = _extract_cached_token_count(event.message.usage)
        cache_creation_tokens = _extract_cache_creation_token_count(
            event.message.usage
        )
        model_version = event.message.model

      elif event.type == "content_block_start":
        block = event.content_block
        if isinstance(block, anthropic_types.ThinkingBlock):
          thinking_blocks[event.index] = _ThinkingAccumulator(
              thinking=block.thinking,
              signature=block.signature,
          )
        elif isinstance(block, anthropic_types.RedactedThinkingBlock):
          # Redacted blocks arrive fully formed at start; no deltas follow.
          redacted_thinking_blocks[event.index] = block.data
        elif isinstance(block, anthropic_types.TextBlock):
          text_blocks[event.index] = block.text
        elif isinstance(block, anthropic_types.ToolUseBlock):
          tool_use_blocks[event.index] = _ToolUseAccumulator(
              id=block.id,
              name=block.name,
              args_json="",
          )
          if output_schema_tool is not None and (
              block.name == _OUTPUT_SCHEMA_TOOL_NAME
          ):
            continue
          yield LlmResponse(
              partial=True,
              content=types.Content(
                  role="model",
                  parts=[
                      types.Part(
                          function_call=types.FunctionCall(
                              id=block.id,
                              name=block.name,
                              will_continue=True,
                          )
                      )
                  ],
              ),
              model_version=llm_request.model or self.model,
          )

      elif event.type == "content_block_delta":
        delta = event.delta
        if isinstance(delta, anthropic_types.ThinkingDelta):
          thinking_blocks.setdefault(
              event.index,
              _ThinkingAccumulator(thinking="", signature=""),
          )
          thinking_blocks[event.index].thinking += delta.thinking
          yield LlmResponse(
              content=types.Content(
                  role="model",
                  parts=[types.Part(text=delta.thinking, thought=True)],
              ),
              model_version=model_version,
              partial=True,
          )
        elif isinstance(delta, anthropic_types.SignatureDelta):
          # Claude streams the thinking block's cryptographic signature as a
          # separate delta near the end of the block. Accumulate it so the
          # aggregated thinking Part below carries ``thought_signature``.
          # Without it the reasoning block cannot round-trip back to Claude on
          # the next request -- extended thinking + tool use requires echoing
          # the signed thinking blocks, and re-serializing history for the
          # follow-up call would otherwise fail. Not surfaced as a partial (the
          # signature is opaque, not user-visible text).
          thinking_blocks.setdefault(
              event.index,
              _ThinkingAccumulator(thinking="", signature=""),
          )
          thinking_blocks[event.index].signature += delta.signature
        elif isinstance(delta, anthropic_types.TextDelta):
          text_blocks.setdefault(event.index, "")
          text_blocks[event.index] += delta.text
          yield LlmResponse(
              content=types.Content(
                  role="model",
                  parts=[types.Part.from_text(text=delta.text)],
              ),
              model_version=model_version,
              partial=True,
          )
        elif isinstance(delta, anthropic_types.InputJSONDelta):
          if event.index in tool_use_blocks:
            tool_use_blocks[event.index].args_json += delta.partial_json
            accumulator = tool_use_blocks[event.index]
            if output_schema_tool is not None and (
                accumulator.name == _OUTPUT_SCHEMA_TOOL_NAME
            ):
              # The streamed tool input is the structured answer itself, except
              # where the schema had to be nested to become an object.
              if delta.partial_json and not output_schema_tool.nests_value:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=delta.partial_json)],
                    ),
                    model_version=model_version,
                    partial=True,
                )
              continue
            partial_args = None
            if delta.partial_json:
              if accumulator.tracker is None:
                accumulator.tracker = streaming_utils._JsonPathTracker()
              partial_args = accumulator.tracker.handle_chunk(
                  delta.partial_json
              )
            yield LlmResponse(
                partial=True,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=accumulator.id,
                                name=accumulator.name,
                                partial_args=partial_args or None,
                                will_continue=True,
                            )
                        )
                    ],
                ),
                model_version=llm_request.model or self.model,
            )

      elif event.type == "message_delta":
        # ``message_delta`` carries the authoritative cumulative counts, so the
        # thinking detail is refreshed alongside the total it is nested in.
        output_tokens = event.usage.output_tokens
        thinking_tokens = _extract_thinking_token_count(event.usage)
        # The input and cache counts are cumulative here too, and are final
        # where ``message_start`` could only report what it knew up front.
        final_uncached = _extract_uncached_input_token_count(event.usage)
        if final_uncached is not None:
          uncached_input_tokens = final_uncached
        final_cached = _extract_cached_token_count(event.usage)
        if final_cached is not None:
          cached_input_tokens = final_cached
        final_creation = _extract_cache_creation_token_count(event.usage)
        if final_creation is not None:
          cache_creation_tokens = final_creation
        if event.delta and event.delta.stop_reason:
          stop_reason = event.delta.stop_reason

    input_tokens = _prompt_token_count(
        uncached=uncached_input_tokens,
        cached=cached_input_tokens,
        cache_creation=cache_creation_tokens,
    )
    usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=input_tokens,
        candidates_token_count=output_tokens - (thinking_tokens or 0),
        total_token_count=input_tokens + output_tokens,
        cached_content_token_count=cached_input_tokens,
        thoughts_token_count=thinking_tokens,
    )
    if cache_creation_tokens is not None:
      object.__setattr__(
          usage_metadata, "cache_creation_input_tokens", cache_creation_tokens
      )

    # Build the final aggregated response with all content.
    all_parts: list[types.Part] = []
    all_indices = sorted(
        set(
            list(thinking_blocks.keys())
            + list(redacted_thinking_blocks.keys())
            + list(text_blocks.keys())
            + list(tool_use_blocks.keys())
        )
    )
    if (
        stop_reason in _TRUNCATING_STOP_REASONS
        and all_indices
        and all_indices[-1] in tool_use_blocks
    ):
      yield _truncated_tool_use_response(
          usage_metadata=usage_metadata,
          cache_creation_token_count=cache_creation_tokens,
          model_version=model_version,
      )
      return
    for idx in all_indices:
      if idx in thinking_blocks:
        thinking_acc = thinking_blocks[idx]
        part = types.Part(text=thinking_acc.thinking, thought=True)
        if thinking_acc.signature:
          part.thought_signature = thinking_acc.signature.encode("utf-8")
        all_parts.append(part)
      if idx in redacted_thinking_blocks:
        all_parts.append(
            types.Part(
                thought=True,
                thought_signature=redacted_thinking_blocks[idx].encode("utf-8"),
            )
        )
      if idx in text_blocks:
        all_parts.append(types.Part.from_text(text=text_blocks[idx]))
      if idx in tool_use_blocks:
        tool_acc = tool_use_blocks[idx]
        args = (
            _json_utils.safe_json_loads(tool_acc.args_json)
            if tool_acc.args_json
            else {}
        )
        part = types.Part.from_function_call(name=tool_acc.name, args=args)
        function_call = part.function_call
        if function_call is None:
          raise ValueError(
              "Function-call part factory returned no function call"
          )
        function_call.id = tool_acc.id
        all_parts.append(part)

    finish_reason = to_google_genai_finish_reason(stop_reason)
    error_code, error_message = _empty_response_error(
        stop_reason=stop_reason,
        finish_reason=finish_reason,
        parts=all_parts,
    )
    final_response = LlmResponse(
        content=types.Content(role="model", parts=all_parts),
        usage_metadata=usage_metadata,
        cache_creation_token_count=cache_creation_tokens,
        finish_reason=finish_reason,
        error_code=error_code,
        error_message=error_message,
        model_version=model_version,
        partial=False,
    )
    if output_schema_tool is not None:
      final_response = output_schema_tool.unwrap(final_response)
    yield final_response

  async def _get_anthropic_client(
      self,
  ) -> AsyncAnthropic | AsyncAnthropicVertex:
    """Returns the client without blocking the caller's event loop."""
    cached_client = self.__dict__.get("_anthropic_client")
    if cached_client is not None:
      return cast(AsyncAnthropic | AsyncAnthropicVertex, cached_client)

    task = self._client_init_task
    if task is None:
      task = asyncio.create_task(
          asyncio.to_thread(lambda: self._anthropic_client)
      )

      def _on_done(
          t: asyncio.Task[AsyncAnthropic | AsyncAnthropicVertex],
      ) -> None:
        if self._client_init_task is t:
          self._client_init_task = None
        if not t.cancelled():
          t.exception()

      task.add_done_callback(_on_done)
      self._client_init_task = task

    return await asyncio.shield(task)

  @cached_property
  def _anthropic_client(self) -> AsyncAnthropic | AsyncAnthropicVertex:
    if self.client:
      return self.client
    client = AsyncAnthropic()
    # Let the SDK run its own credential resolution first, then ask the client
    # what it found. Enumerating credential sources here would reject setups
    # the SDK handles perfectly well, such as a signed-in on-disk profile with
    # no credential environment variable set at all.
    if not any(
        getattr(client, attr, None) for attr in _ANTHROPIC_CREDENTIAL_ATTRS
    ):
      raise ValueError(
          "No Anthropic credential was found for calling Claude through the"
          " Anthropic API. Set ANTHROPIC_API_KEY to a key from the Anthropic"
          " Console, e.g. `export ANTHROPIC_API_KEY=<your-key>`, or configure"
          " any other credential the Anthropic SDK can discover."
      )
    return client


class Claude(AnthropicLlm):
  """Integration with Claude models served from Vertex AI.

  Note:
    Because Anthropic Claude supports 5 distinct effort levels ("low", "medium",
    "high", "xhigh", "max") while the standard `ThinkingLevel` enum defines 4
    levels (MINIMAL, LOW, MEDIUM, HIGH), the standard
    `thinking_config.thinking_level` is not supported for Anthropic models.

    To configure thinking effort, user must use `AnthropicGenerateContentConfig`
    and set its `effort` field directly (e.g., `effort="xhigh"`).

  Attributes:
    model: The name of the Claude model.
    max_tokens: The maximum number of tokens to generate.
  """

  model: str = "claude-3-5-sonnet-v2@20241022"

  @cached_property
  @override
  def _anthropic_client(self) -> AsyncAnthropicVertex:
    if self.client is not None:
      if not isinstance(self.client, AsyncAnthropicVertex):
        raise ValueError("Claude requires an AsyncAnthropicVertex client.")
      return self.client
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION")

    if self.model.startswith("projects/"):
      match = re.search(
          r"projects/([^/]+)/locations/([^/]+)/",
          self.model,
      )
      if match:
        project_id = match.group(1)
        location = match.group(2)

    if not project_id or not location:
      raise ValueError(
          f"Model {self.model!r} resolves to Claude served from Vertex AI, so"
          " GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION must be set to the"
          " project and region serving the model. To call the Anthropic API"
          " directly with an ANTHROPIC_API_KEY instead, pass a model instance"
          " configured for the Anthropic API rather than a bare model name."
      )

    return AsyncAnthropicVertex(
        project_id=project_id,
        region=location,
        default_headers=get_tracking_headers(),
    )
