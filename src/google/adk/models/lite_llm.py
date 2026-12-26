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

import base64
import binascii
from collections.abc import Mapping
import copy
import importlib.util
import json
import logging
import mimetypes
import os
import re
import sys
from typing import Any
from typing import AsyncGenerator
from typing import cast
from typing import Dict
from typing import Generator
from typing import Iterable
from typing import List
from typing import Literal
from typing import Optional
from typing import Tuple
from typing import TYPE_CHECKING
from typing import TypedDict
from typing import Union
from urllib.parse import urlparse
import uuid
import warnings

from google.genai import types

if not TYPE_CHECKING and importlib.util.find_spec("litellm") is None:
  raise ImportError(
      "LiteLLM support requires: pip install google-adk[extensions]"
  )

from pydantic import BaseModel
from pydantic import Field
from typing_extensions import override

from ..utils._google_client_headers import merge_tracking_headers
from .base_llm import BaseLlm
from .llm_request import LlmRequest
from .llm_response import LlmResponse

if TYPE_CHECKING:
  import litellm
  from litellm import acompletion
  from litellm import ChatCompletionAssistantMessage
  from litellm import ChatCompletionAssistantToolCall
  from litellm import ChatCompletionMessageToolCall
  from litellm import ChatCompletionSystemMessage
  from litellm import ChatCompletionToolMessage
  from litellm import ChatCompletionUserMessage
  from litellm import completion
  from litellm import CustomStreamWrapper
  from litellm import Function
  from litellm import Message
  from litellm import ModelResponse
  from litellm import ModelResponseStream
  from litellm import OpenAIMessageContent
  from litellm.types.utils import Delta
else:
  litellm = None
  acompletion = None
  ChatCompletionAssistantMessage = None
  ChatCompletionAssistantToolCall = None
  ChatCompletionMessageToolCall = None
  ChatCompletionSystemMessage = None
  ChatCompletionToolMessage = None
  ChatCompletionUserMessage = None
  completion = None
  CustomStreamWrapper = None
  Function = None
  Message = None
  ModelResponse = None
  Delta = None
  OpenAIMessageContent = None
  ModelResponseStream = None

logger = logging.getLogger("google_adk." + __name__)

_NEW_LINE = "\n"
_EXCLUDED_PART_FIELD = {"inline_data": {"data"}}
_LITELLM_STRUCTURED_TYPES = {"json_object", "json_schema"}
_JSON_DECODER = json.JSONDecoder()

# Mapping of major MIME type prefixes to LiteLLM content types for URL blocks.
# Audio is handled separately as `input_audio` content blocks because LiteLLM
# (and OpenAI) do not accept an `audio_url` content type.
_MEDIA_URL_CONTENT_TYPE_BY_MAJOR_MIME_TYPE = {
    "image": "image_url",
    "video": "video_url",
}

# Mapping of LiteLLM finish_reason strings to FinishReason enum values
# Note: tool_calls/function_call map to STOP because:
# 1. FinishReason.TOOL_CALL enum does not exist (as of google-genai 0.8.0)
# 2. Tool calls represent normal completion (model stopped to invoke tools)
# 3. Gemini native responses use STOP for tool calls (see lite_llm.py:910)
_FINISH_REASON_MAPPING = {
    "length": types.FinishReason.MAX_TOKENS,
    "stop": types.FinishReason.STOP,
    "tool_calls": (
        types.FinishReason.STOP
    ),  # Normal completion with tool invocation
    "function_call": types.FinishReason.STOP,  # Legacy function call variant
    "content_filter": types.FinishReason.SAFETY,
}

# File MIME types supported for upload as file content (not decoded as text).
# Note: text/* types are handled separately and decoded as text content.
# These types are uploaded as files to providers that support it.
_SUPPORTED_FILE_CONTENT_MIME_TYPES = frozenset({
    # Documents
    "application/pdf",
    "application/msword",  # .doc
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # .docx
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # .pptx
    # Data formats
    "application/json",
    # Scripts (when not detected as text/*)
    "application/x-sh",  # .sh (Python mimetypes returns this)
})

# Providers that require file_id instead of inline file_data
_FILE_ID_REQUIRED_PROVIDERS = frozenset({"openai", "azure"})

_PROXY_PROVIDER = "litellm_proxy"
_UPLOAD_ENDPOINT_KEYS = ("api_base", "api_key", "api_version")

# LiteLLM reads these when the completion call carries no explicit endpoint,
# so a proxy configured only through the environment still has to be honored
# by the upload.
_PROXY_ENV_FALLBACKS = {
    "api_base": "LITELLM_PROXY_API_BASE",
    "api_key": "LITELLM_PROXY_API_KEY",
}
_PROXY_SESSION_ID_HEADER = "x-litellm-session-id"
_MAX_PROXY_SESSION_ID_HEADER_LEN = 512
_PROXY_CORRELATION_HEADERS = frozenset({
    _PROXY_SESSION_ID_HEADER,
    "x-litellm-trace-id",
    "x-session-id",
    "traceparent",
})
_PROXY_CORRELATION_BODY_KEYS = ("litellm_session_id", "litellm_trace_id")
_PROXY_CORRELATION_METADATA_KEYS = ("session_id", "trace_id")


def _is_valid_header_value(value: str) -> bool:
  """Returns whether `value` is a safe ASCII HTTP header value without CTLs."""
  return (
      bool(value)
      and len(value) <= _MAX_PROXY_SESSION_ID_HEADER_LEN
      and value[0] != " "
      and value[-1] != " "
      and all(0x20 <= ord(c) <= 0x7E for c in value)
  )


def _normalize_ascii_header_name(key: object) -> str | None:
  """Returns the lowercased ASCII header name, or None otherwise."""
  if isinstance(key, str) and key.isascii():
    return key.lower()
  if isinstance(key, bytes) and key.isascii():
    return key.decode("ascii").lower()
  return None


def _baggage_has_session_id(value: object) -> bool:
  """Returns whether a W3C `baggage` header has a non-empty `session.id`."""
  if isinstance(value, bytes):
    text = value.decode("latin-1")
  elif isinstance(value, str):
    text = value
  else:
    return False
  for pair in text.split(","):
    member_key, _, member_val = pair.strip().partition("=")
    if member_key.strip() == "session.id" and member_val.strip():
      return True
  return False


def _has_proxy_correlation_header(mapping: Mapping[Any, Any]) -> bool:
  """Returns whether `mapping` sets a LiteLLM Proxy session/trace header."""
  for key, value in mapping.items():
    name = _normalize_ascii_header_name(key)
    if name is None:
      continue
    if name == "baggage":
      if _baggage_has_session_id(value):
        return True
      continue
    if name in _PROXY_CORRELATION_HEADERS or (
        name.startswith("x-")
        and name.endswith("-session-id")
        and len(name) > len("x--session-id")
    ):
      return True
  return False


def _has_proxy_correlation_body(completion_args: Mapping[str, Any]) -> bool:
  """Returns whether request args or `extra_body` set session/trace IDs."""
  containers: list[Mapping[Any, Any]] = [completion_args]
  extra_body = completion_args.get("extra_body")
  if isinstance(extra_body, Mapping):
    containers.append(extra_body)
  for container in containers:
    if any(container.get(k) for k in _PROXY_CORRELATION_BODY_KEYS):
      return True
    for meta_key in ("metadata", "litellm_metadata"):
      meta = container.get(meta_key)
      if isinstance(meta, Mapping) and any(
          meta.get(k) for k in _PROXY_CORRELATION_METADATA_KEYS
      ):
        return True
  return False


def _maybe_set_proxy_session_id_header(
    completion_args: dict[str, Any],
    effective_model: str,
    session_id: str | None,
) -> None:
  """Adds `x-litellm-session-id` for proxied calls if unset."""
  if (
      not session_id
      or not _is_proxied_model(effective_model, completion_args)
      or _has_proxy_correlation_body(completion_args)
  ):
    return
  if not _is_valid_header_value(session_id):
    logger.debug(
        "Skipping %s header: session_id is not a valid ASCII header value.",
        _PROXY_SESSION_ID_HEADER,
    )
    return

  raw_extra = completion_args.get("extra_headers")
  if raw_extra is not None and not isinstance(raw_extra, Mapping):
    logger.debug(
        "Skipping %s header: extra_headers is not a mapping.",
        _PROXY_SESSION_ID_HEADER,
    )
    return
  raw_headers = completion_args.get("headers")
  if raw_headers is not None and not isinstance(raw_headers, Mapping):
    logger.debug(
        "Skipping %s header: headers is not a mapping.",
        _PROXY_SESSION_ID_HEADER,
    )
    return

  # LiteLLM folds `extra_headers` into `headers` before falling back via
  # `headers = headers or litellm.headers`, so injecting `extra_headers` when
  # no per-call headers are present would drop global headers.
  global_headers: object = None
  if not raw_extra and not raw_headers:
    litellm_mod = sys.modules.get("litellm") or litellm
    if litellm_mod is not None:
      global_headers = getattr(litellm_mod, "headers", None)
  if global_headers and not isinstance(global_headers, Mapping):
    logger.debug(
        "Skipping %s header: litellm.headers is not a mapping.",
        _PROXY_SESSION_ID_HEADER,
    )
    return

  if any(
      _has_proxy_correlation_header(m)
      for m in (raw_extra, raw_headers, global_headers)
      if isinstance(m, Mapping)
  ):
    return

  if raw_headers is not None:
    # Copy caller headers so litellm's in-place `headers.update(extra_headers)`
    # cannot leak this session's ID onto subsequent calls or fail on a
    # read-only Mapping.
    completion_args["headers"] = dict(raw_headers)
  if isinstance(global_headers, Mapping) and global_headers:
    extra_headers = dict(global_headers)
  elif raw_extra is not None:
    extra_headers = dict(raw_extra)
  else:
    extra_headers = {}
  extra_headers[_PROXY_SESSION_ID_HEADER] = session_id
  completion_args["extra_headers"] = extra_headers


_MISSING_TOOL_RESULT_MESSAGE = (
    "Error: Missing tool result (tool execution may have been interrupted "
    "before a response was recorded)."
)

# Separator LiteLLM uses to embed thought_signature in tool call IDs.
# Gemini's thoughtSignature requirement is documented here:
# https://ai.google.dev/gemini-api/docs/thought-signatures
_THOUGHT_SIGNATURE_SEPARATOR = "__thought__"

_LITELLM_IMPORTED = False
_LITELLM_GLOBAL_SYMBOLS = (
    "ChatCompletionAssistantMessage",
    "ChatCompletionAssistantToolCall",
    "ChatCompletionMessageToolCall",
    "ChatCompletionSystemMessage",
    "ChatCompletionToolMessage",
    "ChatCompletionUserMessage",
    "CustomStreamWrapper",
    "Function",
    "Message",
    "ModelResponse",
    "ModelResponseStream",
    "OpenAIMessageContent",
    "acompletion",
    "completion",
)


def _ensure_litellm_imported() -> None:
  """Imports LiteLLM with safe defaults.

  LiteLLM defaults to DEV mode, which autoloads a local `.env` at import time.
  ADK should not implicitly load `.env` just because LiteLLM is installed.

  Users can opt into LiteLLM's default behavior by setting LITELLM_MODE=DEV.
  """
  global _LITELLM_IMPORTED
  if _LITELLM_IMPORTED:
    return

  # https://github.com/BerriAI/litellm/blob/main/litellm/__init__.py#L80-L82
  os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

  import litellm as litellm_module

  litellm_module.add_function_to_prompt = True

  globals()["litellm"] = litellm_module
  for symbol in _LITELLM_GLOBAL_SYMBOLS:
    globals()[symbol] = getattr(litellm_module, symbol)

  _redirect_litellm_loggers_to_stdout()
  _LITELLM_IMPORTED = True


def _map_finish_reason(
    finish_reason: Any,
) -> types.FinishReason | None:
  """Maps a LiteLLM finish_reason value to a google-genai FinishReason enum."""
  if not finish_reason:
    return None
  if isinstance(finish_reason, types.FinishReason):
    return finish_reason
  finish_reason_str = str(finish_reason).lower()
  return _FINISH_REASON_MAPPING.get(finish_reason_str, types.FinishReason.OTHER)


def _normalize_endpoint_value(key: str, value: Any) -> Any:
  """Strips whitespace and trailing api_base slashes from endpoint values."""
  if isinstance(value, str):
    value = value.strip()
    if key == "api_base":
      value = value.rstrip("/")
  return value


def _get_upload_params(
    model: str, completion_args: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
  """Endpoint overrides to forward to `litellm.acreate_file`.

  File uploads resolve their endpoint independently of the completion call, so
  without these they fall back to the underlying provider's own credentials.
  For a proxied model that splits the request in two: the completion goes to
  the proxy while the upload goes straight to the provider. That fails when the
  caller holds only proxy credentials, and when the provider resolves to
  ``openai`` it is worse than a failure: `get_openai_credentials` defaults to
  ``https://api.openai.com/v1``, so a stray ``OPENAI_API_KEY`` in the
  environment sends proxied file content to the public OpenAI API instead.
  Direct models with an explicit endpoint (e.g. `api_base` pointing to a
  custom or local OpenAI gateway) suffer the same leak without these overrides
  forwarded.

  Explicit completion arguments win, falling back for proxied models to the
  proxy's own environment variables and module attributes so that proxies
  configured purely through the environment are still routed correctly.

  Args:
    model: The LiteLLM model string.
    completion_args: The arguments the caller passes to the completion call.

  Returns:
    The subset of endpoint overrides to forward, or None when no overrides
    exist.
  """
  upload_params: Dict[str, Any] = {}
  for key in _UPLOAD_ENDPOINT_KEYS:
    if key in completion_args and completion_args[key] is not None:
      val = _normalize_endpoint_value(key, completion_args[key])
      if val:
        upload_params[key] = val
  if _is_proxied_model(model, completion_args):
    # LiteLLM resolves the proxy endpoint from these when the completion call
    # does not carry one, so the upload has to follow the same fallback. Strip
    # whitespace and trailing slashes so empty, whitespace-only, or slash-only
    # environment variables do not pass the endpoint guard and reach
    # acreate_file as malformed endpoints.
    for key, env_var in _PROXY_ENV_FALLBACKS.items():
      if not upload_params.get(key):
        value = _normalize_endpoint_value(key, os.environ.get(env_var, ""))
        if value:
          upload_params[key] = value
    litellm_mod = sys.modules.get("litellm") or litellm
    if litellm_mod is not None:
      for key in _UPLOAD_ENDPOINT_KEYS:
        if not upload_params.get(key):
          litellm_val = _normalize_endpoint_value(
              key, getattr(litellm_mod, key, None)
          )
          if litellm_val:
            upload_params[key] = litellm_val
    if not upload_params.get("api_base"):
      openai_base = _normalize_endpoint_value(
          "api_base", os.environ.get("OPENAI_BASE_URL", "")
      ) or _normalize_endpoint_value(
          "api_base", os.environ.get("OPENAI_API_BASE", "")
      )
      if openai_base:
        upload_params["api_base"] = openai_base
    if not upload_params.get("api_key"):
      openai_key = _normalize_endpoint_value(
          "api_key", os.environ.get("OPENAI_API_KEY", "")
      )
      if openai_key:
        upload_params["api_key"] = openai_key
  return upload_params or None


def _is_proxied_model(
    model: str, completion_args: Optional[Dict[str, Any]] = None
) -> bool:
  """Returns True if the model is served through a LiteLLM Proxy.

  Covers the explicit ``litellm_proxy/`` prefix, ``custom_llm_provider`` set to
  ``litellm_proxy``, the ``use_litellm_proxy`` argument in completion args or
  the ``litellm.use_litellm_proxy`` module flag, and LiteLLM's
  ``USE_LITELLM_PROXY`` environment variable, which route unprefixed models
  through the proxy as well.
  """
  if not model:
    return False
  if model.lower().startswith(_PROXY_PROVIDER + "/"):
    return True
  if completion_args:
    custom_provider = completion_args.get("custom_llm_provider")
    if (
        isinstance(custom_provider, str)
        and custom_provider.strip().lower() == _PROXY_PROVIDER
    ):
      return True
    val = completion_args.get("use_litellm_proxy")
    if isinstance(val, str):
      if val.strip().lower() == "true":
        return True
    elif bool(val):
      return True
  litellm_mod = sys.modules.get("litellm") or litellm
  if litellm_mod is not None and getattr(
      litellm_mod, "use_litellm_proxy", False
  ):
    return True
  return os.environ.get("USE_LITELLM_PROXY", "").strip().lower() == "true"


def _get_provider_from_model(model: str) -> str:
  """Extracts the provider name from a LiteLLM model string.

  Args:
    model: The model string (e.g., "openai/gpt-4o", "azure/gpt-4").

  Returns:
    The provider name or empty string if not determinable.
  """
  if not model:
    return ""
  # LiteLLM uses "provider/model" format
  if "/" in model:
    provider, _ = model.split("/", 1)
    return provider.lower()
  # Fallback heuristics for common patterns
  model_lower = model.lower()
  if "azure" in model_lower:
    return "azure"
  # Note: The 'openai' check is based on current naming conventions (e.g., gpt-, o1).
  # This might need updates if OpenAI introduces new model families with different prefixes.
  if model_lower.startswith("gpt-") or model_lower.startswith("o1"):
    return "openai"
  return ""


# Default MIME type when none can be inferred
_DEFAULT_MIME_TYPE = "application/octet-stream"


def _infer_mime_type_from_uri(uri: str) -> Optional[str]:
  """Attempts to infer MIME type from a URI's path extension.

  Args:
    uri: A URI string (e.g., 'gs://bucket/file.pdf' or
      'https://example.com/doc.json')

  Returns:
    The inferred MIME type, or None if it cannot be determined.
  """
  try:
    parsed = urlparse(uri)
    # Get the path component and extract filename
    path = parsed.path
    if not path:
      return None

    # Many artifact URIs are versioned (for example, ".../filename/0" or
    # ".../filename/versions/0"). If the last path segment looks like a numeric
    # version, infer from the preceding filename instead.
    segments = [segment for segment in path.split("/") if segment]
    if not segments:
      return None

    candidate = segments[-1]
    if candidate.isdigit():
      segments = segments[:-1]
      if segments and segments[-1].lower() in ("versions", "version"):
        segments = segments[:-1]

    if not segments:
      return None

    candidate = segments[-1]
    mime_type, _ = mimetypes.guess_type(candidate)
    return mime_type
  except (ValueError, AttributeError) as e:
    logger.debug("Could not infer MIME type from URI %s: %s", uri, e)
    return None


def _looks_like_openai_file_id(file_uri: str) -> bool:
  """Returns True when file_uri resembles an OpenAI/Azure file id."""
  return file_uri.startswith("file-")


def _is_http_url(uri: str) -> bool:
  """Returns True when `uri` is an HTTP(S) URL."""
  try:
    parsed = urlparse(uri)
  except ValueError:
    return False
  return parsed.scheme in ("http", "https")


def _redact_file_uri_for_log(
    file_uri: str, *, display_name: str | None = None
) -> str:
  """Returns a privacy-preserving identifier for logs."""
  if display_name:
    return display_name
  if _looks_like_openai_file_id(file_uri):
    return "file-<redacted>"
  try:
    parsed = urlparse(file_uri)
  except ValueError:
    return "<unparseable>"
  if not parsed.scheme:
    return "<unknown>"
  segments = [segment for segment in parsed.path.split("/") if segment]
  tail = segments[-1] if segments else ""
  if tail:
    return f"{parsed.scheme}://<redacted>/{tail}"
  return f"{parsed.scheme}://<redacted>"


def _requires_file_uri_fallback(
    provider: str,
    model: str,
    file_uri: str,
    *,
    is_proxied: bool = False,
) -> bool:
  """Returns True when `file_uri` should not be sent as a file content block."""
  # If the model is proxied, the proxy might accept arbitrary URIs.
  if is_proxied or _is_proxied_model(model):
    return False
  if provider in _FILE_ID_REQUIRED_PROVIDERS:
    return not _looks_like_openai_file_id(file_uri)
  if provider == "anthropic":
    return True
  if provider == "vertex_ai" and not _is_litellm_gemini_model(model):
    return True
  return False


def _decode_inline_text_data(raw_bytes: bytes) -> str:
  """Decodes inline file bytes that represent textual content."""
  try:
    return raw_bytes.decode("utf-8")
  except UnicodeDecodeError:
    logger.debug("Falling back to latin-1 decoding for inline file bytes.")
    return raw_bytes.decode("latin-1", errors="replace")


def _normalize_mime_type(mime_type: str) -> str:
  """Normalizes MIME types for comparisons."""
  return mime_type.split(";", 1)[0].strip().lower()


def _media_url_content_type(mime_type: str) -> str | None:
  """Returns the LiteLLM URL content type for known media MIME types."""
  major_mime_type = _normalize_mime_type(mime_type).split("/", 1)[0]
  return _MEDIA_URL_CONTENT_TYPE_BY_MAJOR_MIME_TYPE.get(major_mime_type)


def _audio_format_from_mime_type(mime_type: str) -> str:
  """Maps an audio MIME type to the format string for `input_audio` blocks."""
  subtype = _normalize_mime_type(mime_type).split("/", 1)[1]
  if subtype.startswith("x-"):
    subtype = subtype[2:]
  if subtype == "mpeg":
    return "mp3"
  if subtype in ("wave", "vnd.wave"):
    return "wav"
  return subtype


def _iter_reasoning_texts(reasoning_value: Any) -> Iterable[str]:
  """Yields textual fragments from provider specific reasoning payloads."""
  if reasoning_value is None:
    return

  if isinstance(reasoning_value, types.Content):
    if not reasoning_value.parts:
      return
    for part in reasoning_value.parts:
      if part and part.text:
        yield part.text
    return

  if isinstance(reasoning_value, str):
    yield reasoning_value
    return

  if isinstance(reasoning_value, list):
    for value in reasoning_value:
      yield from _iter_reasoning_texts(value)
    return

  if isinstance(reasoning_value, dict):
    # LiteLLM currently nests “reasoning” text under a few known keys.
    # (Documented in https://docs.litellm.ai/docs/openai#reasoning-outputs)
    for key in ("text", "content", "reasoning", "reasoning_content"):
      text_value = reasoning_value.get(key)
      if isinstance(text_value, str):
        yield text_value
    return

  text_attr = getattr(reasoning_value, "text", None)
  if isinstance(text_attr, str):
    yield text_attr
  elif isinstance(reasoning_value, (int, float, bool)):
    yield str(reasoning_value)


def _is_thinking_blocks_format(reasoning_value: Any) -> bool:
  """Returns True if reasoning_value is Anthropic thinking_blocks format.

  Anthropic thinking_blocks is a list of dicts, each with 'type', 'thinking',
  and 'signature' keys.
  """
  if not isinstance(reasoning_value, list) or not reasoning_value:
    return False
  first = reasoning_value[0]
  return isinstance(first, dict) and "signature" in first


def _convert_reasoning_value_to_parts(reasoning_value: Any) -> List[types.Part]:
  """Converts provider reasoning payloads into Gemini thought parts.

  Handles Anthropic thinking_blocks (list of dicts with type/thinking/signature)
  by preserving the signature on each part's thought_signature field. This is
  required for Anthropic to maintain thinking across tool call boundaries.
  """
  if _is_thinking_blocks_format(reasoning_value):
    parts: List[types.Part] = []
    for block in reasoning_value:
      if not isinstance(block, dict):
        continue
      block_type = block.get("type", "")
      if block_type == "redacted":
        continue
      thinking_text = block.get("thinking") or ""
      signature = block.get("signature", "")
      if not thinking_text and not signature:
        continue
      part = types.Part(text=thinking_text, thought=True)
      if signature:
        part.thought_signature = signature.encode("utf-8")
      parts.append(part)
    return parts
  return [
      types.Part(text=text, thought=True)
      for text in _iter_reasoning_texts(reasoning_value)
      if text
  ]


def _extract_reasoning_value(message: Message | Delta | None) -> Any:
  """Fetches the reasoning payload from a LiteLLM message.

  Checks for 'thinking_blocks' (Anthropic structured format with signatures),
  'reasoning_content' (LiteLLM standard, used by Azure/Foundry, Ollama via
  LiteLLM) and 'reasoning' (used by LM Studio, vLLM).
  Prioritizes 'thinking_blocks' when present (Anthropic models), then
  'reasoning_content', then 'reasoning'.
  """
  if message is None:
    return None
  # Anthropic models return thinking_blocks with type/thinking/signature fields.
  # This must be preserved to maintain thinking across tool call boundaries.
  thinking_blocks = message.get("thinking_blocks")
  if thinking_blocks is not None:
    return thinking_blocks
  reasoning_content = message.get("reasoning_content")
  if reasoning_content is not None:
    return reasoning_content
  return message.get("reasoning")


class ChatCompletionFileUrlObject(TypedDict, total=False):
  file_data: str
  file_id: str
  format: str


class FunctionChunk(BaseModel):
  id: Optional[str]
  name: Optional[str]
  args: Optional[str]
  index: Optional[int] = 0


class TextChunk(BaseModel):
  text: str


class ReasoningChunk(BaseModel):
  parts: List[types.Part]


class UsageMetadataChunk(BaseModel):
  prompt_tokens: int
  completion_tokens: int
  total_tokens: int
  cached_prompt_tokens: int = 0
  reasoning_tokens: int = 0


class LiteLLMClient:
  """Provides acompletion method (for better testability)."""

  async def acompletion(
      self, model, messages, tools, **kwargs
  ) -> Union[ModelResponse, CustomStreamWrapper]:
    """Asynchronously calls acompletion.

    Args:
      model: The model name.
      messages: The messages to send to the model.
      tools: The tools to use for the model.
      **kwargs: Additional arguments to pass to acompletion.

    Returns:
      The model response as a message.
    """
    _ensure_litellm_imported()

    return await acompletion(
        model=model,
        messages=messages,
        tools=tools,
        **kwargs,
    )

  def completion(
      self, model, messages, tools, stream=False, **kwargs
  ) -> Union[ModelResponse, CustomStreamWrapper]:
    """Synchronously calls completion. This is used for streaming only.

    Args:
      model: The model to use.
      messages: The messages to send.
      tools: The tools to use for the model.
      stream: Whether to stream the response.
      **kwargs: Additional arguments to pass to completion.

    Returns:
      The response from the model.
    """
    _ensure_litellm_imported()

    return completion(
        model=model,
        messages=messages,
        tools=tools,
        stream=stream,
        **kwargs,
    )


def _safe_json_serialize(obj) -> str:
  """Convert any Python object to a JSON-serializable type or string.

  Args:
    obj: The object to serialize.

  Returns:
    The JSON-serialized object string or string.
  """

  try:
    # Try direct JSON serialization first
    return json.dumps(obj, ensure_ascii=False)
  except (TypeError, ValueError, OverflowError):
    return str(obj)


def _part_has_payload(part: types.Part) -> bool:
  """Checks whether a Part contains usable payload for the model."""
  if part.text:
    return True
  if part.inline_data and part.inline_data.data:
    return True
  if part.file_data and (part.file_data.file_uri or part.file_data.data):
    return True
  if part.function_response:
    return True
  return False


def _append_fallback_user_content_if_missing(
    llm_request: LlmRequest,
) -> None:
  """Ensures there is a user message with content for LiteLLM backends.

  Args:
    llm_request: The request that may need a fallback user message.
  """
  for content in reversed(llm_request.contents):
    if content.role == "user":
      parts = content.parts or []
      if any(_part_has_payload(part) for part in parts):
        return
      if not parts:
        content.parts = []
      content.parts.append(
          types.Part.from_text(
              text="Handle the requests as specified in the System Instruction."
          )
      )
      return
  llm_request.contents.append(
      types.Content(
          role="user",
          parts=[
              types.Part.from_text(
                  text=(
                      "Handle the requests as specified in the System"
                      " Instruction."
                  )
              ),
          ],
      )
  )


def _extract_cached_prompt_tokens(usage: Any) -> int:
  """Extracts cached prompt tokens from LiteLLM usage.

  Providers expose cached token metrics in different shapes. Common patterns:
  - usage["prompt_tokens_details"]["cached_tokens"] (OpenAI/Azure style)
  - usage["prompt_tokens_details"] is a list of dicts with cached_tokens
  - usage["cached_prompt_tokens"] (LiteLLM-normalized for some providers)
  - usage["cached_tokens"] (flat)

  Args:
    usage: Usage dictionary from LiteLLM response.

  Returns:
    Integer number of cached prompt tokens if present; otherwise 0.
  """
  try:
    usage_dict = usage
    if hasattr(usage, "model_dump"):
      usage_dict = usage.model_dump()
    elif isinstance(usage, str):
      try:
        usage_dict = json.loads(usage)
      except json.JSONDecodeError:
        return 0

    if not isinstance(usage_dict, dict):
      return 0

    details = usage_dict.get("prompt_tokens_details")
    if isinstance(details, dict):
      value = details.get("cached_tokens")
      if isinstance(value, int):
        return value
    elif isinstance(details, list):
      total = sum(
          item.get("cached_tokens", 0)
          for item in details
          if isinstance(item, dict)
          and isinstance(item.get("cached_tokens"), int)
      )
      if total > 0:
        return total

    for key in ("cached_prompt_tokens", "cached_tokens"):
      value = usage_dict.get(key)
      if isinstance(value, int):
        return value
  except (TypeError, AttributeError) as e:
    logger.debug("Error extracting cached prompt tokens: %s", e)

  return 0


def _decode_thought_signature(value: Any) -> Optional[bytes]:
  """Safely decodes a thought_signature value to bytes.

  Args:
    value: A base64 string or raw bytes thought_signature.

  Returns:
    The decoded bytes, or None if decoding fails.
  """
  if isinstance(value, bytes):
    return value
  try:
    return base64.b64decode(value, validate=True)
  except (binascii.Error, TypeError, ValueError):
    logger.debug(
        "Failed to decode thought_signature of type %s.",
        type(value).__name__,
    )
    return None


def _extract_reasoning_tokens(usage: Any) -> int:
  """Extracts reasoning tokens from LiteLLM usage.

  Providers expose reasoning token metrics under completion_tokens_details.

  Args:
    usage: Usage dictionary or object from LiteLLM response.

  Returns:
    Integer number of reasoning tokens if present; otherwise 0.
  """
  try:
    usage_dict = usage
    if hasattr(usage, "model_dump"):
      usage_dict = usage.model_dump()
    elif isinstance(usage, str):
      try:
        usage_dict = json.loads(usage)
      except json.JSONDecodeError:
        return 0

    if not isinstance(usage_dict, dict):
      return 0

    details = usage_dict.get("completion_tokens_details")
    if isinstance(details, dict):
      value = details.get("reasoning_tokens")
      if isinstance(value, int):
        return value
  except (TypeError, AttributeError) as e:
    logger.debug("Error extracting reasoning tokens: %s", e)

  return 0


def _extract_thought_signature_from_tool_call(
    tool_call: ChatCompletionMessageToolCall,
) -> Optional[bytes]:
  """Extracts thought_signature from a litellm tool call if present.

  Gemini thinking models attach a thought_signature to function call parts.
  See https://ai.google.dev/gemini-api/docs/thought-signatures.
  This signature may appear in several locations depending on the
  provider path:
  1. extra_content.google.thought_signature (OpenAI-compatible API).
  2. provider_specific_fields on the tool call or function (Vertex).
  3. Embedded in the tool call ID via __thought__ separator.

  Args:
    tool_call: A litellm tool call object.

  Returns:
    The thought_signature as bytes, or None if not present.
  """
  # Check extra_content.google.thought_signature (OpenAI format)
  extra_content = tool_call.get("extra_content")
  if isinstance(extra_content, dict):
    google_fields = extra_content.get("google")
    if isinstance(google_fields, dict):
      signature = google_fields.get("thought_signature")
      if signature:
        return _decode_thought_signature(signature)

  # Check provider_specific_fields on the tool call
  provider_fields = tool_call.get("provider_specific_fields")
  if isinstance(provider_fields, dict):
    signature = provider_fields.get("thought_signature")
    if signature:
      return _decode_thought_signature(signature)

  # Check provider_specific_fields on the function
  function = tool_call.get("function")
  if function:
    func_provider_fields = None
    if isinstance(function, dict):
      func_provider_fields = function.get("provider_specific_fields")
    elif hasattr(function, "provider_specific_fields"):
      func_provider_fields = function.provider_specific_fields
    if isinstance(func_provider_fields, dict):
      signature = func_provider_fields.get("thought_signature")
      if signature:
        return _decode_thought_signature(signature)

  # Check if thought signature is embedded in the tool call ID
  tool_call_id = tool_call.get("id") or ""
  if _THOUGHT_SIGNATURE_SEPARATOR in tool_call_id:
    parts = tool_call_id.split(_THOUGHT_SIGNATURE_SEPARATOR, 1)
    if len(parts) == 2:
      return _decode_thought_signature(parts[1])

  return None


async def _content_to_message_param(
    content: types.Content,
    *,
    provider: str = "",
    model: str = "",
    upload_params: Optional[Dict[str, Any]] = None,
    is_proxied: bool = False,
) -> Union[Message, list[Message]]:
  """Converts a types.Content to a litellm Message or list of Messages.

  Handles multipart function responses by returning a list of
  ChatCompletionToolMessage objects if multiple function_response parts exist.

  Args:
    content: The content to convert.
    provider: The LLM provider name (e.g., "openai", "azure").
    model: The LiteLLM model string, used for provider-specific behavior.
    upload_params: Endpoint overrides forwarded to file uploads.
    is_proxied: Whether the request is routed through a LiteLLM Proxy.

  Returns:
    A litellm Message, a list of litellm Messages.
  """
  _ensure_litellm_imported()

  tool_messages: list[Message] = []
  non_tool_parts: list[types.Part] = []
  for part in content.parts:
    if part.function_response:
      response = part.function_response.response
      response_content = (
          response
          if isinstance(response, str)
          else _safe_json_serialize(response)
      )
      # gemma4 requires role='tool_responses' for recognizing function_response parts as responses
      # from the tool call, instead of OpenAI-compatible 'tool' role used by other models.
      # Earlier Gemma versions before version 4 do not support tool use,
      # so this check is intentionally scoped to only look for "gemma4" in the model name.
      tool_role = "tool_responses" if "gemma4" in model.lower() else "tool"
      tool_messages.append(
          ChatCompletionToolMessage(
              role=tool_role,
              tool_call_id=part.function_response.id,
              content=response_content,
          )
      )
    else:
      non_tool_parts.append(part)

  if tool_messages and not non_tool_parts:
    return tool_messages if len(tool_messages) > 1 else tool_messages[0]

  if tool_messages and non_tool_parts:
    follow_up = await _content_to_message_param(
        types.Content(role=content.role, parts=non_tool_parts),
        provider=provider,
        model=model,
        upload_params=upload_params,
        is_proxied=is_proxied,
    )
    follow_up_messages = (
        follow_up if isinstance(follow_up, list) else [follow_up]
    )
    return tool_messages + follow_up_messages

  # Handle user or assistant messages
  role = _to_litellm_role(content.role)

  if role == "user":
    user_parts = [part for part in content.parts if not part.thought]
    message_content = (
        await _get_content(
            user_parts,
            provider=provider,
            model=model,
            upload_params=upload_params,
            is_proxied=is_proxied,
        )
        or None
    )
    return ChatCompletionUserMessage(role="user", content=message_content)
  else:  # assistant/model
    tool_calls = []
    content_parts: list[types.Part] = []
    reasoning_parts: list[types.Part] = []
    for part in content.parts:
      if part.function_call:
        tool_call_id = part.function_call.id or ""
        tool_call_dict: ChatCompletionAssistantToolCall = {
            "type": "function",
            "id": tool_call_id,
            "function": {
                "name": part.function_call.name,
                "arguments": _safe_json_serialize(part.function_call.args),
            },
        }
        # Preserve thought_signature for Gemini thinking models.
        # LiteLLM's Gemini prompt conversion reads provider_specific_fields,
        # while the OpenAI-compatible Gemini endpoint path expects the
        # extra_content.google.thought_signature payload to survive.
        # See https://ai.google.dev/gemini-api/docs/thought-signatures.
        if part.thought_signature:
          sig = part.thought_signature
          if isinstance(sig, bytes):
            sig = base64.b64encode(sig).decode("utf-8")
          tool_call_dict["provider_specific_fields"] = {
              "thought_signature": sig
          }
          tool_call_dict["extra_content"] = {
              "google": {"thought_signature": sig}
          }
        tool_calls.append(tool_call_dict)
      elif part.thought:
        reasoning_parts.append(part)
      else:
        content_parts.append(part)

    final_content = (
        await _get_content(
            content_parts,
            provider=provider,
            model=model,
            upload_params=upload_params,
            is_proxied=is_proxied,
        )
        if content_parts
        else None
    )
    if final_content and isinstance(final_content, list):
      # when the content is a single text object, we can use it directly.
      # this is needed for ollama_chat provider which fails if content is a list
      final_content = (
          final_content[0].get("text", "")
          if final_content[0].get("type", None) == "text"
          else final_content
      )

    # For Anthropic models, rebuild thinking_blocks with signatures so that
    # thinking is preserved across tool call boundaries. Without this,
    # Anthropic silently drops thinking after the first turn.
    if model and _is_anthropic_model(model) and reasoning_parts:
      thinking_blocks = []
      for part in reasoning_parts:
        if part.text is not None and part.thought_signature:
          sig = part.thought_signature
          if isinstance(sig, bytes):
            sig = sig.decode("utf-8")
          thinking_blocks.append({
              "type": "thinking",
              "thinking": part.text,
              "signature": sig,
          })
      if thinking_blocks:
        msg = ChatCompletionAssistantMessage(
            role=role,
            content=final_content,
            tool_calls=tool_calls or None,
        )
        msg["thinking_blocks"] = thinking_blocks  # type: ignore[typeddict-unknown-key]
        return msg

    reasoning_texts = []
    for part in reasoning_parts:
      if part.text:
        reasoning_texts.append(part.text)
      elif (
          part.inline_data
          and part.inline_data.data
          and part.inline_data.mime_type
          and part.inline_data.mime_type.startswith("text/")
      ):
        reasoning_texts.append(_decode_inline_text_data(part.inline_data.data))

    reasoning_content = _NEW_LINE.join(text for text in reasoning_texts if text)
    return ChatCompletionAssistantMessage(
        role=role,
        content=final_content,
        tool_calls=tool_calls or None,
        reasoning_content=reasoning_content or None,
    )


def _ensure_tool_results(messages: List[Message], model: str) -> List[Message]:
  """Insert placeholder tool messages for missing tool results.

  LiteLLM-backed providers like OpenAI and Anthropic reject histories where an
  assistant tool call is not followed by tool responses before the next
  non-tool message. This helps recover from interrupted tool execution.

  For models that expect a different tool response role (e.g. Gemma4 models,
  which require 'tool_responses' instead of 'tool'), the role is adjusted
  accordingly.
  """
  if not messages:
    return messages

  _ensure_litellm_imported()

  healed_messages: List[Message] = []
  pending_tool_call_ids: List[str] = []
  expected_tool_role = "tool_responses" if "gemma4" in model.lower() else "tool"

  for message in messages:
    role = message.get("role")

    if pending_tool_call_ids and role != expected_tool_role:
      logger.warning(
          "Missing tool results for tool_call_id(s): %s",
          pending_tool_call_ids,
      )
      healed_messages.extend(
          ChatCompletionToolMessage(
              role=expected_tool_role,
              tool_call_id=tool_call_id,
              content=_MISSING_TOOL_RESULT_MESSAGE,
          )
          for tool_call_id in pending_tool_call_ids
      )
      pending_tool_call_ids = []

    if role == "assistant":
      tool_calls = message.get("tool_calls") or []
      pending_tool_call_ids = [
          tool_call.get("id") for tool_call in tool_calls if tool_call.get("id")
      ]
    elif role == expected_tool_role:
      tool_call_id = message.get("tool_call_id")
      if tool_call_id in pending_tool_call_ids:
        pending_tool_call_ids.remove(tool_call_id)

    healed_messages.append(message)

  # Final block also uses expected_tool_role
  if pending_tool_call_ids:
    logger.warning(
        "Missing tool results for tool_call_id(s): %s",
        pending_tool_call_ids,
    )
    healed_messages.extend(
        ChatCompletionToolMessage(
            role=expected_tool_role,
            tool_call_id=tool_call_id,
            content=_MISSING_TOOL_RESULT_MESSAGE,
        )
        for tool_call_id in pending_tool_call_ids
    )

  return healed_messages


async def _get_content(
    parts: Iterable[types.Part],
    *,
    provider: str = "",
    model: str = "",
    upload_params: Optional[Dict[str, Any]] = None,
    is_proxied: bool = False,
) -> OpenAIMessageContent:
  """Converts a list of parts to litellm content.

  Callers may need to filter out thought parts before calling this helper if
  thought parts are not needed.

  Args:
    parts: The parts to convert.
    provider: The LLM provider name (e.g., "openai", "azure").
    model: The LiteLLM model string (e.g., "openai/gpt-4o",
      "vertex_ai/gemini-2.5-flash").
    upload_params: Endpoint overrides (``api_base``, ``api_key``,
      ``api_version``) forwarded to the file upload. Needed when the model is
      served through a LiteLLM Proxy, since the upload would otherwise fall
      back to provider environment variables and bypass the proxy.
    is_proxied: Whether the request is routed through a LiteLLM Proxy.

  Returns:
    The litellm content.
  """
  _ensure_litellm_imported()

  parts_list = list(parts)
  if len(parts_list) == 1:
    part = parts_list[0]
    if part.text:
      return part.text
    if (
        part.inline_data
        and part.inline_data.data
        and part.inline_data.mime_type
        and _normalize_mime_type(part.inline_data.mime_type).startswith("text/")
    ):
      return _decode_inline_text_data(part.inline_data.data)

  content_objects = []
  for part in parts_list:
    if part.text:
      content_objects.append({
          "type": "text",
          "text": part.text,
      })
    elif (
        part.inline_data
        and part.inline_data.data
        and part.inline_data.mime_type
    ):
      mime_type = _normalize_mime_type(part.inline_data.mime_type)
      if mime_type.startswith("text/"):
        decoded_text = _decode_inline_text_data(part.inline_data.data)
        content_objects.append({
            "type": "text",
            "text": decoded_text,
        })
        continue
      base64_string = base64.b64encode(part.inline_data.data).decode("utf-8")
      if mime_type.startswith("audio/"):
        content_objects.append({
            "type": "input_audio",
            "input_audio": {
                "data": base64_string,
                "format": _audio_format_from_mime_type(mime_type),
            },
        })
        continue
      data_uri = f"data:{mime_type};base64,{base64_string}"
      # LiteLLM providers extract the MIME type from the data URI; avoid
      # passing a separate `format` field that some backends reject.

      url_content_type = _media_url_content_type(mime_type)
      if url_content_type:
        content_objects.append({
            "type": url_content_type,
            url_content_type: {"url": data_uri},
        })
      elif mime_type in _SUPPORTED_FILE_CONTENT_MIME_TYPES:
        # OpenAI/Azure require file_id from uploaded file, not inline data
        if provider in _FILE_ID_REQUIRED_PROVIDERS:
          proxied = is_proxied or _is_proxied_model(model)
          if proxied and not (upload_params or {}).get("api_base"):
            # Without an endpoint the upload would fall back to the provider's
            # own credentials. For `openai` that default is the public
            # https://api.openai.com/v1, so proxied file content would leave
            # the proxy entirely. Fail instead of silently sending it there.
            raise ValueError(
                f"Cannot upload file for proxied model {model!r}: the LiteLLM"
                " Proxy endpoint is unknown. Pass `api_base` (and `api_key`) to"
                " LiteLlm(...), or set LITELLM_PROXY_API_BASE and"
                " LITELLM_PROXY_API_KEY, so the upload reaches the proxy"
                " instead of the provider's default endpoint."
            )
          upload_provider = "openai" if proxied else provider
          file_response = await litellm.acreate_file(
              file=part.inline_data.data,
              purpose="assistants",
              custom_llm_provider=upload_provider,
              **(upload_params or {}),
          )
          content_objects.append({
              "type": "file",
              "file": {"file_id": file_response.id},
          })
        else:
          content_objects.append({
              "type": "file",
              "file": {"file_data": data_uri},
          })
      else:
        raise ValueError(
            "LiteLlm(BaseLlm) does not support content part with MIME type "
            f"{part.inline_data.mime_type}."
        )
    elif part.file_data and part.file_data.file_uri:
      if (
          provider in _FILE_ID_REQUIRED_PROVIDERS
          and _looks_like_openai_file_id(part.file_data.file_uri)
      ):
        content_objects.append({
            "type": "file",
            "file": {"file_id": part.file_data.file_uri},
        })
        continue

      # Determine MIME type: use explicit value, infer from URI, or use default.
      mime_type = part.file_data.mime_type
      if not mime_type:
        mime_type = _infer_mime_type_from_uri(part.file_data.file_uri)
      if not mime_type and part.file_data.display_name:
        guessed_mime_type, _ = mimetypes.guess_type(part.file_data.display_name)
        mime_type = guessed_mime_type
      if not mime_type:
        # LiteLLM's Vertex AI backend requires format for GCS URIs.
        mime_type = _DEFAULT_MIME_TYPE
        logger.debug(
            "Could not determine MIME type for file_uri %s, using default: %s",
            part.file_data.file_uri,
            mime_type,
        )
      mime_type = _normalize_mime_type(mime_type)

      if provider in _FILE_ID_REQUIRED_PROVIDERS and _is_http_url(
          part.file_data.file_uri
      ):
        url_content_type = _media_url_content_type(mime_type)
        if url_content_type:
          content_objects.append({
              "type": url_content_type,
              url_content_type: {"url": part.file_data.file_uri},
          })
          continue

      if _requires_file_uri_fallback(
          provider,
          model,
          part.file_data.file_uri,
          is_proxied=is_proxied or _is_proxied_model(model),
      ):
        logger.debug(
            "File URI %s not supported for provider %s, using text fallback",
            _redact_file_uri_for_log(
                part.file_data.file_uri,
                display_name=part.file_data.display_name,
            ),
            provider,
        )
        identifier = part.file_data.display_name or part.file_data.file_uri
        content_objects.append({
            "type": "text",
            "text": f'[File reference: "{identifier}"]',
        })
        continue

      file_object: ChatCompletionFileUrlObject = {
          "file_id": part.file_data.file_uri,
      }
      file_object["format"] = mime_type
      content_objects.append({
          "type": "file",
          "file": file_object,
      })

  return content_objects


def _is_ollama_chat_provider(
    model: Optional[str], custom_llm_provider: Optional[str]
) -> bool:
  """Returns True when requests should be normalized for ollama_chat."""
  if (
      custom_llm_provider
      and custom_llm_provider.strip().lower() == "ollama_chat"
  ):
    return True
  if model and model.strip().lower().startswith("ollama_chat"):
    return True
  return False


def _flatten_ollama_content(
    content: OpenAIMessageContent | str | None,
) -> str | None:
  """Flattens multipart content to text for ollama_chat compatibility.

  Ollama's chat endpoint rejects arrays for `content`. We keep textual parts,
  join them with newlines, and fall back to a JSON string for non-text content.
  If both text and non-text parts are present, only the text parts are kept.
  """
  if content is None or isinstance(content, str):
    return content

  # `OpenAIMessageContent` is typed as `Iterable[...]` in LiteLLM. Some
  # providers or LiteLLM versions may hand back tuples or other iterables.
  if isinstance(content, dict):
    try:
      return json.dumps(content)
    except TypeError:
      return str(content)

  try:
    blocks = list(content)
  except TypeError:
    return str(content)

  text_parts = []
  for block in blocks:
    if isinstance(block, dict) and block.get("type") == "text":
      text_value = block.get("text")
      if text_value:
        text_parts.append(text_value)

  if text_parts:
    return _NEW_LINE.join(text_parts)

  try:
    return json.dumps(blocks)
  except TypeError:
    return str(blocks)


def _normalize_ollama_chat_messages(
    messages: list[Message],
    *,
    model: Optional[str] = None,
    custom_llm_provider: Optional[str] = None,
) -> list[Message]:
  """Normalizes message payloads for ollama_chat provider.

  The provider expects string content. Convert multipart content to text while
  leaving other providers untouched.
  """
  if not _is_ollama_chat_provider(model, custom_llm_provider):
    return messages

  normalized_messages: list[Message] = []
  for message in messages:
    if isinstance(message, dict):
      message_copy = dict(message)
      message_copy["content"] = _flatten_ollama_content(
          message_copy.get("content")
      )
      normalized_messages.append(message_copy)
      continue

    message_copy = (
        message.model_copy()
        if hasattr(message, "model_copy")
        else copy.copy(message)
    )
    if hasattr(message_copy, "content"):
      flattened_content = _flatten_ollama_content(
          getattr(message_copy, "content")
      )
      try:
        setattr(message_copy, "content", flattened_content)
      except AttributeError as e:
        logger.debug(
            "Failed to set 'content' attribute on message of type %s: %s",
            type(message_copy).__name__,
            e,
        )
    normalized_messages.append(message_copy)

  return normalized_messages


def _build_tool_call_from_json_dict(
    candidate: Any, *, index: int
) -> Optional[ChatCompletionMessageToolCall]:
  """Creates a tool call object from JSON content embedded in text."""
  _ensure_litellm_imported()

  if not isinstance(candidate, dict):
    return None

  name = candidate.get("name")
  args = candidate.get("arguments")
  if not isinstance(name, str) or args is None:
    return None

  if isinstance(args, str):
    arguments_payload = args
  else:
    try:
      arguments_payload = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
      arguments_payload = _safe_json_serialize(args)

  call_id = candidate.get("id") or f"adk_tool_call_{uuid.uuid4().hex}"
  call_index = candidate.get("index")
  if isinstance(call_index, int):
    index = call_index

  function = Function(
      name=name,
      arguments=arguments_payload,
  )
  # Some LiteLLM types carry an `index` field only in streaming contexts,
  # so guard the assignment to stay compatible with older versions.
  if hasattr(function, "index"):
    function.index = index  # type: ignore[attr-defined]

  tool_call = ChatCompletionMessageToolCall(
      type="function",
      id=str(call_id),
      function=function,
  )
  # Same reasoning as above: not every ChatCompletionMessageToolCall exposes it.
  if hasattr(tool_call, "index"):
    tool_call.index = index  # type: ignore[attr-defined]

  return tool_call


def _parse_tool_calls_from_text(
    text_block: str,
) -> tuple[list[ChatCompletionMessageToolCall], Optional[str]]:
  """Extracts inline JSON tool calls from LiteLLM text responses."""
  tool_calls = []
  if not text_block:
    return tool_calls, None

  _ensure_litellm_imported()

  remainder_segments = []
  cursor = 0
  text_length = len(text_block)

  while cursor < text_length:
    brace_index = text_block.find("{", cursor)
    if brace_index == -1:
      remainder_segments.append(text_block[cursor:])
      break

    remainder_segments.append(text_block[cursor:brace_index])
    try:
      candidate, end = _JSON_DECODER.raw_decode(text_block, brace_index)
    except json.JSONDecodeError:
      remainder_segments.append(text_block[brace_index])
      cursor = brace_index + 1
      continue

    tool_call = _build_tool_call_from_json_dict(
        candidate, index=len(tool_calls)
    )
    if tool_call:
      tool_calls.append(tool_call)
    else:
      remainder_segments.append(text_block[brace_index:end])
    cursor = end

  remainder = "".join(segment for segment in remainder_segments if segment)
  remainder = remainder.strip()

  return tool_calls, remainder or None


def _split_message_content_and_tool_calls(
    message: Message,
) -> tuple[Optional[OpenAIMessageContent], list[ChatCompletionMessageToolCall]]:
  """Returns message content and tool calls, parsing inline JSON when needed."""
  existing_tool_calls = message.get("tool_calls") or []
  normalized_tool_calls = (
      list(existing_tool_calls) if existing_tool_calls else []
  )
  content = message.get("content")

  # LiteLLM responses either provide structured tool_calls or inline JSON, not
  # both. When tool_calls are present we trust them and skip the fallback parser.
  if normalized_tool_calls or not isinstance(content, str):
    return content, normalized_tool_calls

  fallback_tool_calls, remainder = _parse_tool_calls_from_text(content)
  if fallback_tool_calls:
    return remainder, fallback_tool_calls

  return content, []


def _to_litellm_role(role: Optional[str]) -> Literal["user", "assistant"]:
  """Converts a types.Content role to a litellm role.

  Args:
    role: The types.Content role.

  Returns:
    The litellm role.
  """

  if role in ["model", "assistant"]:
    return "assistant"
  return "user"


TYPE_LABELS = {
    "STRING": "string",
    "NUMBER": "number",
    "BOOLEAN": "boolean",
    "OBJECT": "object",
    "ARRAY": "array",
    "INTEGER": "integer",
}


def _schema_to_dict(schema: types.Schema | dict[str, Any]) -> dict:
  """Recursively converts a schema object or dict to a pure-python dict.

  Args:
    schema: The schema to convert.

  Returns:
    The dictionary representation of the schema.
  """
  schema_dict = (
      schema.model_dump(exclude_none=True)
      if isinstance(schema, types.Schema)
      else dict(schema)
  )
  enum_values = schema_dict.get("enum")
  if isinstance(enum_values, (list, tuple)):
    schema_dict["enum"] = [value for value in enum_values if value is not None]

  if "type" in schema_dict and schema_dict["type"] is not None:
    t = schema_dict["type"]
    schema_dict["type"] = (
        t.value if isinstance(t, types.Type) else str(t)
    ).lower()

  if "items" in schema_dict:
    items = schema_dict["items"]
    schema_dict["items"] = (
        _schema_to_dict(items)
        if isinstance(items, (types.Schema, dict))
        else items
    )

  if "properties" in schema_dict:
    new_props = {}
    for key, value in schema_dict["properties"].items():
      if isinstance(value, (types.Schema, dict)):
        new_props[key] = _schema_to_dict(value)
      else:
        new_props[key] = value
    schema_dict["properties"] = new_props

  return schema_dict


def _function_declaration_to_tool_param(
    function_declaration: types.FunctionDeclaration,
) -> dict:
  """Converts a types.FunctionDeclaration to an openapi spec dictionary.

  Args:
    function_declaration: The function declaration to convert.

  Returns:
    The openapi spec dictionary representation of the function declaration.
  """

  assert function_declaration.name

  parameters = {
      "type": "object",
      "properties": {},
  }
  if (
      function_declaration.parameters
      and function_declaration.parameters.properties
  ):
    properties = {}
    for key, value in function_declaration.parameters.properties.items():
      properties[key] = _schema_to_dict(value)

    parameters = {
        "type": "object",
        "properties": properties,
    }
  elif function_declaration.parameters_json_schema:
    parameters = function_declaration.parameters_json_schema

  tool_params = {
      "type": "function",
      "function": {
          "name": function_declaration.name,
          "description": function_declaration.description or "",
          "parameters": parameters,
      },
  }

  required_fields = (
      getattr(function_declaration.parameters, "required", None)
      if function_declaration.parameters
      else None
  )
  if required_fields:
    tool_params["function"]["parameters"]["required"] = required_fields

  return tool_params


def _model_response_to_chunk(
    response: ModelResponse | ModelResponseStream,
) -> Generator[
    Tuple[
        Optional[
            Union[
                TextChunk,
                FunctionChunk,
                UsageMetadataChunk,
                ReasoningChunk,
            ]
        ],
        Optional[str],
    ],
    None,
    None,
]:
  """Converts a litellm message to text, function or usage metadata chunk.

  LiteLLM streaming chunks carry `delta`, while non-streaming chunks carry
  `message`.

  Args:
    response: The response from the model.

  Yields:
    A tuple of text or function or usage metadata chunk and finish reason.
  """
  _ensure_litellm_imported()

  def _has_meaningful_signal(message: Message | Delta | None) -> bool:
    if message is None:
      return False
    return bool(
        message.get("content")
        or message.get("tool_calls")
        or message.get("function_call")
        or message.get("reasoning_content")
        or message.get("reasoning")
    )

  if isinstance(response, ModelResponseStream):
    message_field = "delta"
  elif isinstance(response, ModelResponse):
    message_field = "message"
  else:
    raise TypeError(
        "Unexpected response type from LiteLLM: %r" % (type(response),)
    )

  choices = response.get("choices")
  if not choices:
    yield None, None
  else:
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if message_field == "delta":
      message = choice.get("delta")
    else:
      message = choice.get("message")

    if message is not None and not _has_meaningful_signal(message):
      message = None

    message_content: Optional[OpenAIMessageContent] = None
    tool_calls: list[ChatCompletionMessageToolCall] = []
    reasoning_parts: List[types.Part] = []

    if message is not None:
      # Both Delta and Message support dict-like .get() access
      (
          message_content,
          tool_calls,
      ) = _split_message_content_and_tool_calls(message)
      reasoning_value = _extract_reasoning_value(message)
      if reasoning_value:
        reasoning_parts = _convert_reasoning_value_to_parts(reasoning_value)

    if reasoning_parts:
      yield ReasoningChunk(parts=reasoning_parts), finish_reason

    if message_content:
      yield TextChunk(text=message_content), finish_reason

    if tool_calls:
      for idx, tool_call in enumerate(tool_calls):
        # LiteLLM tool call objects support dict-like .get() access
        if tool_call.get("type") == "function":
          function_obj = tool_call.get("function")
          if not function_obj:
            continue
          func_name = function_obj.get("name")
          func_args = function_obj.get("arguments")
          func_index = tool_call.get("index", idx)
          tool_call_id = tool_call.get("id")

          # Ignore empty chunks that don't carry any information.
          if not func_name and not func_args:
            continue

          yield FunctionChunk(
              id=tool_call_id,
              name=func_name,
              args=func_args,
              index=func_index,
          ), finish_reason

    if finish_reason and not (message_content or tool_calls or reasoning_parts):
      yield None, finish_reason

  # Ideally usage would be expected with the last ModelResponseStream with a
  # finish_reason set. But this is not the case we are observing from litellm.
  # So we are sending it as a separate chunk to be set on the llm_response.
  usage = response.get("usage")
  if usage:
    try:
      yield UsageMetadataChunk(
          prompt_tokens=usage.get("prompt_tokens", 0) or 0,
          completion_tokens=usage.get("completion_tokens", 0) or 0,
          total_tokens=usage.get("total_tokens", 0) or 0,
          cached_prompt_tokens=_extract_cached_prompt_tokens(usage),
          reasoning_tokens=_extract_reasoning_tokens(usage),
      ), None
    except AttributeError as e:
      raise TypeError(
          "Unexpected LiteLLM usage type: %r" % (type(usage),)
      ) from e


def _model_response_to_generate_content_response(
    response: ModelResponse,
) -> LlmResponse:
  """Converts a litellm response to LlmResponse. Also adds usage metadata.

  Args:
    response: The model response.

  Returns:
    The LlmResponse.
  """
  _ensure_litellm_imported()

  message = None
  finish_reason = None
  if (choices := response.get("choices")) and choices:
    first_choice = choices[0]
    message = first_choice.get("message", None)
    finish_reason = first_choice.get("finish_reason", None)

  if not message:
    raise ValueError("No message in response")

  thought_parts = _convert_reasoning_value_to_parts(
      _extract_reasoning_value(message)
  )
  llm_response = _message_to_generate_content_response(
      message,
      model_version=response.model,
      thought_parts=thought_parts or None,
  )
  if finish_reason:
    # If LiteLLM already provides a FinishReason enum (e.g., for Gemini), use
    # it directly. Otherwise, map the finish_reason string to the enum.
    if isinstance(finish_reason, types.FinishReason):
      llm_response.finish_reason = finish_reason
    else:
      finish_reason_str = str(finish_reason).lower()
      llm_response.finish_reason = _FINISH_REASON_MAPPING.get(
          finish_reason_str, types.FinishReason.OTHER
      )
  if response.get("usage", None):
    usage_dict = response["usage"]
    reasoning_tokens = _extract_reasoning_tokens(usage_dict)
    llm_response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=usage_dict.get("prompt_tokens", 0),
        candidates_token_count=usage_dict.get("completion_tokens", 0),
        total_token_count=usage_dict.get("total_tokens", 0),
        cached_content_token_count=_extract_cached_prompt_tokens(usage_dict),
        thoughts_token_count=reasoning_tokens if reasoning_tokens else None,
    )
  return llm_response


def _message_to_generate_content_response(
    message: Message,
    *,
    is_partial: bool = False,
    model_version: str = None,
    thought_parts: Optional[List[types.Part]] = None,
) -> LlmResponse:
  """Converts a litellm message to LlmResponse.

  Args:
    message: The message to convert.
    is_partial: Whether the message is partial.
    model_version: The model version used to generate the response.

  Returns:
    The LlmResponse.
  """
  _ensure_litellm_imported()

  parts: List[types.Part] = []
  if not thought_parts:
    thought_parts = _convert_reasoning_value_to_parts(
        _extract_reasoning_value(message)
    )
  if thought_parts:
    parts.extend(thought_parts)
  message_content, tool_calls = _split_message_content_and_tool_calls(message)
  if isinstance(message_content, str) and message_content:
    parts.append(types.Part.from_text(text=message_content))

  if tool_calls:
    for tool_call in tool_calls:
      if tool_call.type == "function":
        thought_signature = _extract_thought_signature_from_tool_call(tool_call)
        part = types.Part.from_function_call(
            name=tool_call.function.name,
            args=json.loads(tool_call.function.arguments or "{}"),
        )
        part.function_call.id = tool_call.id
        if thought_signature:
          part.thought_signature = thought_signature
        parts.append(part)

  return LlmResponse(
      content=types.Content(role="model", parts=parts),
      partial=is_partial,
      model_version=model_version,
  )


def _finish_reason_to_error_message(
    finish_reason: types.FinishReason,
) -> str:
  """Returns an error message for non-stop finish reasons."""
  if finish_reason == types.FinishReason.MAX_TOKENS:
    return "Maximum tokens reached"
  return f"Finished with {finish_reason}"


def _enforce_strict_openai_schema(schema: dict[str, Any]) -> None:
  """Recursively transforms a JSON schema for OpenAI strict structured outputs.

  OpenAI strict mode requires:
  1. additionalProperties: false on all object schemas (including nested/$defs).
  2. All properties listed in 'required' (no optional omissions).
  3. $ref nodes must have no sibling keywords (e.g., no 'description' next to
     '$ref').

  This function mutates the schema dict in place.

  Args:
    schema: A JSON schema dictionary to transform.
  """
  if not isinstance(schema, dict):
    return

  # Strip sibling keywords from $ref nodes (OpenAI rejects them).
  if "$ref" in schema:
    for key in list(schema.keys()):
      if key != "$ref":
        del schema[key]
    return

  # Ensure all object schemas have additionalProperties: false and list every
  # property as required.
  if schema.get("type") == "object" and "properties" in schema:
    schema["additionalProperties"] = False
    schema["required"] = sorted(schema["properties"].keys())

  # Recurse into $defs (Pydantic's nested model definitions).
  for defn in schema.get("$defs", {}).values():
    _enforce_strict_openai_schema(defn)

  # Recurse into property schemas.
  for prop in schema.get("properties", {}).values():
    _enforce_strict_openai_schema(prop)

  # Recurse into combinators.
  for key in ("anyOf", "oneOf", "allOf"):
    for item in schema.get(key, []):
      _enforce_strict_openai_schema(item)

  # Recurse into array item schemas.
  if "items" in schema and isinstance(schema["items"], dict):
    _enforce_strict_openai_schema(schema["items"])


def _to_litellm_response_format(
    response_schema: types.SchemaUnion,
    model: str,
) -> dict[str, Any] | None:
  """Converts ADK response schema objects into LiteLLM-compatible payloads.

  Args:
    response_schema: The response schema to convert.
    model: The model string to determine the appropriate format. Gemini models
      use 'response_schema' key, while OpenAI-compatible models use
      'json_schema' key.

  Returns:
    A dictionary with the appropriate response format for LiteLLM.
  """
  schema_name = "response"

  if isinstance(response_schema, dict):
    schema_type = response_schema.get("type")
    if (
        isinstance(schema_type, str)
        and schema_type.lower() in _LITELLM_STRUCTURED_TYPES
    ):
      return response_schema
    schema_dict = copy.deepcopy(response_schema)
    if "title" in schema_dict:
      schema_name = str(schema_dict["title"])
  elif isinstance(response_schema, type) and issubclass(
      response_schema, BaseModel
  ):
    schema_dict = response_schema.model_json_schema()
    schema_name = response_schema.__name__
  elif isinstance(response_schema, BaseModel):
    if isinstance(response_schema, types.Schema):
      # GenAI Schema instances already represent JSON schema definitions.
      schema_dict = copy.deepcopy(
          response_schema.model_dump(exclude_none=True, mode="json")
      )
      if "title" in schema_dict:
        schema_name = str(schema_dict["title"])
    else:
      schema_dict = response_schema.__class__.model_json_schema()
      schema_name = response_schema.__class__.__name__
  elif hasattr(response_schema, "model_dump"):
    schema_dict = copy.deepcopy(
        response_schema.model_dump(exclude_none=True, mode="json")
    )
    schema_name = response_schema.__class__.__name__
  else:
    logger.warning(
        "Unsupported response_schema type %s for LiteLLM structured outputs.",
        type(response_schema),
    )
    return None

  # Gemini models use a special response format with 'response_schema' key
  if _is_litellm_gemini_model(model):
    return {
        "type": "json_object",
        "response_schema": schema_dict,
    }

  # OpenAI-compatible format (default) per LiteLLM docs:
  # https://docs.litellm.ai/docs/completion/json_mode
  if isinstance(schema_dict, dict):
    _enforce_strict_openai_schema(schema_dict)

  return {
      "type": "json_schema",
      "json_schema": {
          "name": schema_name,
          "strict": True,
          "schema": schema_dict,
      },
  }


async def _get_completion_inputs(
    llm_request: LlmRequest,
    model: str,
    upload_params: Optional[Dict[str, Any]] = None,
    *,
    is_proxied: bool = False,
) -> Tuple[
    List[Message],
    Optional[List[Dict]],
    Optional[Dict[str, Any]],
    Optional[Dict],
]:
  """Converts an LlmRequest to litellm inputs and extracts generation params.

  Args:
    llm_request: The LlmRequest to convert.
    model: The model string to use for determining provider-specific behavior.
    upload_params: Endpoint overrides forwarded to file uploads.
    is_proxied: Whether the request is routed through a LiteLLM Proxy.

  Returns:
    The litellm inputs (message list, tool dictionary, response format and
    generation params).
  """
  _ensure_litellm_imported()

  # Determine provider for file handling
  provider = _get_provider_from_model(model)

  # 1. Construct messages
  messages: List[Message] = []
  for content in llm_request.contents or []:
    message_param_or_list = await _content_to_message_param(
        content,
        provider=provider,
        model=model,
        upload_params=upload_params,
        is_proxied=is_proxied,
    )
    if isinstance(message_param_or_list, list):
      messages.extend(message_param_or_list)
    elif message_param_or_list:  # Ensure it's not None before appending
      messages.append(message_param_or_list)

  if llm_request.config.system_instruction:
    messages.insert(
        0,
        ChatCompletionSystemMessage(
            role="system",
            content=llm_request.config.system_instruction,
        ),
    )
  messages = _ensure_tool_results(messages, model)

  # 2. Convert tool declarations
  tools: Optional[List[Dict]] = None
  if (
      llm_request.config
      and llm_request.config.tools
      and llm_request.config.tools[0].function_declarations
  ):
    tools = [
        _function_declaration_to_tool_param(tool)
        for tool in llm_request.config.tools[0].function_declarations
    ]

  # 3. Handle response format
  response_format: dict[str, Any] | None = None
  if llm_request.config and llm_request.config.response_schema:
    response_format = _to_litellm_response_format(
        llm_request.config.response_schema,
        model=model,
    )

  # 4. Extract generation parameters
  generation_params: dict | None = None
  if llm_request.config:
    config_dict = llm_request.config.model_dump(exclude_none=True)
    # Generate LiteLlm parameters here,
    # Following https://docs.litellm.ai/docs/completion/input.
    generation_params = {}
    param_mapping = {
        "max_output_tokens": "max_completion_tokens",
        "stop_sequences": "stop",
    }
    for key in (
        "temperature",
        "max_output_tokens",
        "top_p",
        "top_k",
        "stop_sequences",
        "presence_penalty",
        "frequency_penalty",
    ):
      if key in config_dict:
        mapped_key = param_mapping.get(key, key)
        generation_params[mapped_key] = config_dict[key]

    if not generation_params:
      generation_params = None

  return messages, tools, response_format, generation_params


def _build_function_declaration_log(
    func_decl: types.FunctionDeclaration,
) -> str:
  """Builds a function declaration log.

  Args:
    func_decl: The function declaration to convert.

  Returns:
    The function declaration log.
  """

  param_str = "{}"
  if func_decl.parameters and func_decl.parameters.properties:
    param_str = str({
        k: v.model_dump(exclude_none=True)
        for k, v in func_decl.parameters.properties.items()
    })
  return_str = "None"
  if func_decl.response:
    return_str = str(func_decl.response.model_dump(exclude_none=True))
  return f"{func_decl.name}: {param_str} -> {return_str}"


def _build_request_log(req: LlmRequest) -> str:
  """Builds a request log.

  Args:
    req: The request to convert.

  Returns:
    The request log.
  """

  function_decls: list[types.FunctionDeclaration] = cast(
      list[types.FunctionDeclaration],
      req.config.tools[0].function_declarations if req.config.tools else [],
  )
  function_logs = (
      [
          _build_function_declaration_log(func_decl)
          for func_decl in function_decls
      ]
      if function_decls
      else []
  )
  contents_logs = [
      content.model_dump_json(
          exclude_none=True,
          exclude={
              "parts": {
                  i: _EXCLUDED_PART_FIELD for i in range(len(content.parts))
              }
          },
      )
      for content in req.contents
  ]

  return f"""
LLM Request:
-----------------------------------------------------------
System Instruction:
{req.config.system_instruction}
-----------------------------------------------------------
Contents:
{_NEW_LINE.join(contents_logs)}
-----------------------------------------------------------
Functions:
{_NEW_LINE.join(function_logs)}
-----------------------------------------------------------
"""


def _is_anthropic_model(model_string: str) -> bool:
  """Check if the model is an Anthropic Claude model accessed via LiteLLM.

  Detects models using the anthropic/ provider prefix, bedrock/ models that
  contain 'anthropic' or 'claude', and vertex_ai/ models that contain 'claude'.

  Args:
    model_string: A LiteLLM model string (e.g., "anthropic/claude-4-sonnet",
      "bedrock/anthropic.claude-3-5-sonnet", "vertex_ai/claude-4-sonnet")

  Returns:
    True if it's an Anthropic Claude model, False otherwise.
  """
  lower = model_string.lower()
  if lower.startswith("anthropic/"):
    return True
  if lower.startswith("bedrock/"):
    model_part = lower.split("/", 1)[1]
    return "anthropic" in model_part or "claude" in model_part
  if lower.startswith("vertex_ai/"):
    model_part = lower.split("/", 1)[1]
    return "claude" in model_part
  return False


def _is_litellm_vertex_model(model_string: str) -> bool:
  """Check if the model is a Vertex AI model accessed via LiteLLM.

  Args:
    model_string: A LiteLLM model string (e.g., "vertex_ai/gemini-2.5-flash")

  Returns:
    True if it's a Vertex AI model accessed via LiteLLM, False otherwise
  """
  return model_string.startswith("vertex_ai/")


def _is_litellm_gemini_model(model_string: str) -> bool:
  """Check if the model is a Gemini model accessed via LiteLLM.

  Args:
    model_string: A LiteLLM model string (e.g., "gemini/gemini-2.5-pro" or
      "vertex_ai/gemini-2.5-flash")

  Returns:
    True if it's a Gemini model accessed via LiteLLM, False otherwise
  """
  return model_string.startswith(("gemini/gemini-", "vertex_ai/gemini-"))


def _extract_gemini_model_from_litellm(litellm_model: str) -> str:
  """Extract the pure Gemini model name from a LiteLLM model string.

  Args:
    litellm_model: LiteLLM model string like "gemini/gemini-2.5-pro"

  Returns:
    Pure Gemini model name like "gemini-2.5-pro"
  """
  # Remove LiteLLM provider prefix
  if "/" in litellm_model:
    return litellm_model.split("/", 1)[1]
  return litellm_model


def _warn_gemini_via_litellm(
    model_string: str, completion_args: Optional[Dict[str, Any]] = None
) -> None:
  """Warn if Gemini is being used via LiteLLM.

  This function logs a warning suggesting users use Gemini directly rather than
  through LiteLLM for better performance and features.

  Args:
    model_string: The LiteLLM model string to check.
    completion_args: Optional completion arguments to check for proxy settings.
  """
  if not _is_litellm_gemini_model(model_string):
    return

  # Do not warn if using a proxy, as native Gemini client might not support it.
  if _is_proxied_model(model_string, completion_args):
    return

  # Check if warning should be suppressed via environment variable
  if os.environ.get(
      "ADK_SUPPRESS_GEMINI_LITELLM_WARNINGS", ""
  ).strip().lower() in ("1", "true", "yes", "on"):
    return

  warnings.warn(
      f"[GEMINI_VIA_LITELLM] {model_string}: You are using Gemini via LiteLLM."
      " For better performance, reliability, and access to latest features,"
      " consider using Gemini directly through ADK's native Gemini"
      f" integration. Replace LiteLlm(model='{model_string}') with"
      f" Gemini(model='{_extract_gemini_model_from_litellm(model_string)}')."
      " Set ADK_SUPPRESS_GEMINI_LITELLM_WARNINGS=true to suppress this"
      " warning.",
      category=UserWarning,
      stacklevel=3,
  )


def _redirect_litellm_loggers_to_stdout() -> None:
  """Redirects LiteLLM loggers from stderr to stdout.

  LiteLLM creates StreamHandlers that output to stderr by default. In cloud
  environments like GCP, stderr output is treated as ERROR severity regardless
  of the actual log level. This function redirects LiteLLM loggers to stdout
  so that INFO-level logs are not incorrectly classified as errors.
  """
  litellm_logger_names = ["LiteLLM", "LiteLLM Proxy", "LiteLLM Router"]
  for logger_name in litellm_logger_names:
    litellm_logger = logging.getLogger(logger_name)
    for handler in litellm_logger.handlers:
      if (
          isinstance(handler, logging.StreamHandler)
          and handler.stream is sys.stderr
      ):
        handler.stream = sys.stdout


class LiteLlm(BaseLlm):
  """Wrapper around litellm.

  This wrapper can be used with any of the models supported by litellm. The
  environment variable(s) needed for authenticating with the model endpoint must
  be set prior to instantiating this class.

  Example usage:
  ```
  os.environ["VERTEXAI_PROJECT"] = "your-gcp-project-id"
  os.environ["VERTEXAI_LOCATION"] = "your-gcp-location"

  agent = Agent(
      model=LiteLlm(model="vertex_ai/claude-3-7-sonnet@20250219"),
      ...
  )
  ```

  Attributes:
    model: The name of the LiteLlm model.
    llm_client: The LLM client to use for the model.
  """

  llm_client: LiteLLMClient = Field(default_factory=LiteLLMClient)
  """The LLM client to use for the model."""

  _additional_args: Dict[str, Any] = None

  def __init__(self, model: str, **kwargs):
    """Initializes the LiteLlm class.

    Args:
      model: The name of the LiteLlm model.
      **kwargs: Additional arguments to pass to the litellm completion api.
    """
    drop_params = kwargs.pop("drop_params", None)
    super().__init__(model=model, **kwargs)
    # Warn if using Gemini via LiteLLM
    _warn_gemini_via_litellm(model, kwargs)
    self._additional_args = dict(kwargs)
    # preventing generation call with llm_client
    # and overriding messages, tools and stream which are managed internally
    self._additional_args.pop("llm_client", None)
    self._additional_args.pop("messages", None)
    self._additional_args.pop("tools", None)
    # public api called from runner determines to stream or not
    self._additional_args.pop("stream", None)
    if drop_params is not None:
      self._additional_args["drop_params"] = drop_params

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    """Generates content asynchronously.

    Args:
      llm_request: LlmRequest, the request to send to the LiteLlm model.
      stream: bool = False, whether to do streaming call.

    Yields:
      LlmResponse: The model response.
    """
    _ensure_litellm_imported()

    self._maybe_append_user_content(llm_request)
    _append_fallback_user_content_if_missing(llm_request)
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(_build_request_log(llm_request))

    effective_model = llm_request.model or self.model
    messages, tools, response_format, generation_params = (
        await _get_completion_inputs(
            llm_request,
            effective_model,
            upload_params=_get_upload_params(
                effective_model, self._additional_args
            ),
            is_proxied=_is_proxied_model(
                effective_model, self._additional_args
            ),
        )
    )
    normalized_messages = _normalize_ollama_chat_messages(
        messages,
        model=effective_model,
        custom_llm_provider=self._additional_args.get("custom_llm_provider"),
    )

    if "functions" in self._additional_args:
      # LiteLLM does not support both tools and functions together.
      tools = None

    completion_args = {
        "model": effective_model,
        "messages": normalized_messages,
        "tools": tools,
        "response_format": response_format,
    }
    completion_args.update(self._additional_args)

    # merge headers
    if _is_litellm_vertex_model(effective_model) or _is_litellm_gemini_model(
        effective_model
    ):
      completion_args["headers"] = merge_tracking_headers(
          completion_args.get("headers")
      )

    if generation_params:
      completion_args.update(generation_params)

    # Lets a LiteLLM Proxy group the calls of an ADK session without overriding
    # caller-supplied correlation headers/body fields or global litellm.headers.
    _maybe_set_proxy_session_id_header(
        completion_args,
        effective_model,
        llm_request._session_id,  # pylint: disable=protected-access
    )

    if stream:
      text = ""
      reasoning_parts: List[types.Part] = []
      # Track function calls by index
      function_calls = {}  # index -> {name, args, id}
      completion_args["stream"] = True
      completion_args["stream_options"] = {"include_usage": True}
      aggregated_llm_response = None
      aggregated_llm_response_with_tool_call = None
      usage_metadata = None
      fallback_index = 0

      def _finalize_tool_call_response(
          *, model_version: str, finish_reason: str
      ) -> LlmResponse:
        tool_calls = []
        has_incomplete_tool_call_args = False
        for index, func_data in function_calls.items():
          if func_data["id"]:
            if finish_reason == "length":
              try:
                json.loads(func_data["args"] or "{}")
              except json.JSONDecodeError:
                has_incomplete_tool_call_args = True
                continue
            tool_calls.append(
                ChatCompletionMessageToolCall(
                    type="function",
                    id=func_data["id"],
                    function=Function(
                        name=func_data["name"],
                        arguments=func_data["args"],
                        index=index,
                    ),
                )
            )

        if has_incomplete_tool_call_args:
          return LlmResponse(
              error_code=types.FinishReason.MAX_TOKENS,
              error_message=(
                  "Tool call arguments were truncated while streaming and"
                  " could not be parsed as valid JSON. Increase"
                  " `max_output_tokens` and retry."
              ),
              finish_reason=types.FinishReason.MAX_TOKENS,
              model_version=model_version,
          )

        llm_response = _message_to_generate_content_response(
            ChatCompletionAssistantMessage(
                role="assistant",
                content=text,
                tool_calls=tool_calls,
            ),
            model_version=model_version,
            thought_parts=list(reasoning_parts) if reasoning_parts else None,
        )
        mapped_finish_reason = _map_finish_reason(finish_reason)
        llm_response.finish_reason = mapped_finish_reason
        if mapped_finish_reason != types.FinishReason.STOP:
          llm_response.error_code = mapped_finish_reason
          llm_response.error_message = _finish_reason_to_error_message(
              mapped_finish_reason
          )
        return llm_response

      def _finalize_text_response(
          *, model_version: str, finish_reason: str
      ) -> LlmResponse:
        message_content = text if text else None
        llm_response = _message_to_generate_content_response(
            ChatCompletionAssistantMessage(
                role="assistant",
                content=message_content,
            ),
            model_version=model_version,
            thought_parts=list(reasoning_parts) if reasoning_parts else None,
        )
        mapped_finish_reason = _map_finish_reason(finish_reason)
        llm_response.finish_reason = mapped_finish_reason
        if mapped_finish_reason != types.FinishReason.STOP:
          llm_response.error_code = mapped_finish_reason
          llm_response.error_message = _finish_reason_to_error_message(
              mapped_finish_reason
          )
        return llm_response

      def _reset_stream_buffers() -> None:
        nonlocal text, reasoning_parts
        text = ""
        reasoning_parts = []
        function_calls.clear()

      async for part in await self.llm_client.acompletion(**completion_args):
        for chunk, finish_reason in _model_response_to_chunk(part):
          if isinstance(chunk, FunctionChunk):
            index = chunk.index or fallback_index
            if index not in function_calls:
              function_calls[index] = {"name": "", "args": "", "id": None}

            if chunk.name:
              function_calls[index]["name"] += chunk.name
            if chunk.args:
              function_calls[index]["args"] += chunk.args

              # check if args is completed (workaround for improper chunk
              # indexing)
              try:
                json.loads(function_calls[index]["args"])
                fallback_index += 1
              except json.JSONDecodeError:
                pass

            function_calls[index]["id"] = (
                chunk.id or function_calls[index]["id"] or str(index)
            )
          elif isinstance(chunk, TextChunk):
            text += chunk.text
            yield _message_to_generate_content_response(
                ChatCompletionAssistantMessage(
                    role="assistant",
                    content=chunk.text,
                ),
                is_partial=True,
                model_version=part.model,
            )
          elif isinstance(chunk, ReasoningChunk):
            if chunk.parts:
              reasoning_parts.extend(chunk.parts)
              yield LlmResponse(
                  content=types.Content(role="model", parts=list(chunk.parts)),
                  partial=True,
                  model_version=part.model,
              )
          elif isinstance(chunk, UsageMetadataChunk):
            usage_metadata = types.GenerateContentResponseUsageMetadata(
                prompt_token_count=chunk.prompt_tokens,
                candidates_token_count=chunk.completion_tokens,
                total_token_count=chunk.total_tokens,
                cached_content_token_count=chunk.cached_prompt_tokens,
                thoughts_token_count=chunk.reasoning_tokens
                if chunk.reasoning_tokens
                else None,
            )

          # LiteLLM 1.81+ can set finish_reason="stop" on partial chunks. Only
          # finalize tool calls on an explicit tool_calls/length finish_reason,
          # or on a stop-only chunk (no content/tool deltas).
          if function_calls and (
              finish_reason == "tool_calls"
              or finish_reason == "length"
              or (finish_reason == "stop" and chunk is None)
          ):
            aggregated_llm_response_with_tool_call = (
                _finalize_tool_call_response(
                    model_version=part.model,
                    finish_reason=finish_reason,
                )
            )
            _reset_stream_buffers()
          elif (text or reasoning_parts) and (
              finish_reason == "length"
              or (
                  finish_reason == "stop"
                  and chunk is None
                  and not function_calls
              )
          ):
            aggregated_llm_response = _finalize_text_response(
                model_version=part.model,
                finish_reason=finish_reason,
            )
            _reset_stream_buffers()

      if function_calls and not aggregated_llm_response_with_tool_call:
        aggregated_llm_response_with_tool_call = _finalize_tool_call_response(
            model_version=part.model,
            finish_reason="tool_calls",
        )
        _reset_stream_buffers()

      if (text or reasoning_parts) and not aggregated_llm_response:
        aggregated_llm_response = _finalize_text_response(
            model_version=part.model,
            finish_reason="stop",
        )
        _reset_stream_buffers()

      # waiting until streaming ends to yield the llm_response as litellm tends
      # to send chunk that contains usage_metadata after the chunk with
      # finish_reason set to tool_calls or stop.
      if aggregated_llm_response:
        if usage_metadata:
          aggregated_llm_response.usage_metadata = usage_metadata
          usage_metadata = None
        yield aggregated_llm_response

      if aggregated_llm_response_with_tool_call:
        if usage_metadata:
          aggregated_llm_response_with_tool_call.usage_metadata = usage_metadata
        yield aggregated_llm_response_with_tool_call

    else:
      response = await self.llm_client.acompletion(**completion_args)
      yield _model_response_to_generate_content_response(response)

  @classmethod
  @override
  def supported_models(cls) -> list[str]:
    """Provides the list of supported models.

    This registers common provider prefixes. LiteLlm can handle many more,
    but these patterns activate the integration for the most common use cases.
    See https://docs.litellm.ai/docs/providers for a full list.

    Returns:
      A list of supported models.
    """

    return [
        # For OpenAI models (e.g., "openai/gpt-4o")
        r"openai/.*",
        # For Azure OpenAI models (e.g., "azure/gpt-4o")
        r"azure/.*",
        # For Azure AI models (e.g., "azure_ai/command-r-plus")
        r"azure_ai/.*",
        # For Groq models via Groq API (e.g., "groq/llama3-70b-8192")
        r"groq/.*",
        # For Anthropic models (e.g., "anthropic/claude-3-opus-20240229")
        r"anthropic/.*",
        # For AWS Bedrock models (e.g., "bedrock/anthropic.claude-3-sonnet")
        r"bedrock/.*",
        # For Ollama models excluding Gemma3 (handled by Gemma3Ollama)
        r"ollama/(?!gemma3).*",
        # For Ollama chat models (e.g., "ollama_chat/llama3")
        r"ollama_chat/.*",
        # For Together AI models (e.g., "together_ai/meta-llama/Llama-3-70b")
        r"together_ai/.*",
        # For Vertex AI non-Gemini models (e.g., "vertex_ai/claude-3-sonnet")
        r"vertex_ai/.*",
        # For Mistral AI models (e.g., "mistral/mistral-large-latest")
        r"mistral/.*",
        # For DeepSeek models (e.g., "deepseek/deepseek-chat")
        r"deepseek/.*",
        # For Fireworks AI models (e.g., "fireworks_ai/llama-v3-70b")
        r"fireworks_ai/.*",
        # For Cohere models (e.g., "cohere/command-r-plus")
        r"cohere/.*",
        # For Databricks models (e.g., "databricks/dbrx-instruct")
        r"databricks/.*",
        # For AI21 models (e.g., "ai21/jamba-1.5-large")
        r"ai21/.*",
    ]
