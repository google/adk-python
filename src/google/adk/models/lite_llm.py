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

import ast
import base64
import binascii
import bisect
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
from typing import Generator
from typing import Iterable
from typing import Literal
from typing import Sequence
from typing import TYPE_CHECKING
from typing import TypeAlias
from typing import TypedDict
from typing import TypeGuard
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
from pydantic import PrivateAttr
from typing_extensions import NotRequired
from typing_extensions import override
from typing_extensions import Required

from . import _prompt_cache
from ..utils import streaming_utils
from ..utils._google_client_headers import merge_tracking_headers
from ..utils._schema_utils import enforce_strict_openai_schema
from ..utils._schema_utils import lowercase_schema_types
from ..utils.model_name_utils import _is_gemini_3_or_newer
from ..utils.model_name_utils import is_gemini_model
from ._capabilities import LlmCapabilities
from ._reasoning_details_envelope import decode_reasoning_details_envelope
from ._reasoning_details_envelope import drop_reasoning_details_carrier_turns
from ._reasoning_details_envelope import REASONING_DETAILS_ENVELOPE_KEY
from ._reasoning_details_envelope import REASONING_MODEL_ENVELOPE_KEY
from ._reasoning_details_envelope import REASONING_REQUEST_MODEL_ENVELOPE_KEY
from .base_llm import BaseLlm
from .interactions_utils import extract_system_instruction
from .llm_request import _is_transient_user_content
from .llm_request import LlmRequest
from .llm_response import LlmResponse

if TYPE_CHECKING:
  import litellm
  from litellm import acompletion
  from litellm import ChatCompletionAssistantMessage
  from litellm import ChatCompletionMessageToolCall
  from litellm import ChatCompletionSystemMessage
  from litellm import ChatCompletionToolCallFunctionChunk
  from litellm import ChatCompletionToolMessage
  from litellm import ChatCompletionUserMessage
  from litellm import completion
  from litellm import CustomStreamWrapper
  from litellm import Message
  from litellm import ModelResponse
  from litellm import ModelResponseStream
  from litellm import OpenAIMessageContent
  from litellm.types.utils import Delta

  from ..agents.context_cache_config import ContextCacheConfig
else:
  litellm = None
  acompletion = None
  ChatCompletionAssistantMessage = None
  ChatCompletionMessageToolCall = None
  ChatCompletionSystemMessage = None
  ChatCompletionToolMessage = None
  ChatCompletionUserMessage = None
  completion = None
  CustomStreamWrapper = None
  ChatCompletionToolCallFunctionChunk = None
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
_UNQUOTED_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Besides JSONDecodeError (a ValueError), the json decoder raises a plain
# ValueError for an integer over the int max str digits limit, and
# RecursionError for deep nesting.
_JSON_DECODE_ERRORS = (ValueError, RecursionError)
# What ast.literal_eval documents raising for malformed input, such as
# TypeError for an unhashable key like `{[]: 1}`.
_LITERAL_EVAL_ERRORS = (
    SyntaxError,
    ValueError,
    TypeError,
    MemoryError,
    RecursionError,
)

# Mapping of major MIME type prefixes to LiteLLM content types for URL blocks.
# Audio is handled separately as `input_audio` content blocks because LiteLLM
# (and OpenAI) do not accept an `audio_url` content type.
_MEDIA_URL_CONTENT_TYPE_BY_MAJOR_MIME_TYPE: dict[
    str, Literal["image_url", "video_url"]
] = {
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

# Unmapped on purpose: a text or reasoning stream that ended without a
# finish_reason chunk maps to FinishReason.OTHER and carries an error_code.
_STREAM_ENDED_WITHOUT_FINISH_REASON = "stream_ended_without_finish_reason"


def _quote_unquoted_json_object_keys(value: str) -> str:
  """Quotes simple unquoted object keys without touching string contents."""
  result = []
  i = 0
  in_string = False
  string_quote = ""
  escaped = False

  while i < len(value):
    char = value[i]
    if in_string:
      result.append(char)
      if escaped:
        escaped = False
      elif char == "\\":
        escaped = True
      elif char == string_quote:
        in_string = False
        string_quote = ""
      i += 1
      continue

    if char in {'"', "'"}:
      in_string = True
      string_quote = char
      result.append(char)
      i += 1
      continue

    if char in "{,":
      result.append(char)
      i += 1
      whitespace_start = i
      while i < len(value) and value[i].isspace():
        i += 1
      result.append(value[whitespace_start:i])

      key_match = _UNQUOTED_KEY_RE.match(value, i)
      if key_match:
        key_end = key_match.end()
        colon_index = key_end
        while colon_index < len(value) and value[colon_index].isspace():
          colon_index += 1
        if colon_index < len(value) and value[colon_index] == ":":
          result.append(f'"{key_match.group(0)}"')
          result.append(value[key_end:colon_index])
          i = colon_index
          continue
      continue

    result.append(char)
    i += 1

  return "".join(result)


def _log_repaired_arguments(
    description: str,
    arguments: Any,
    *,
    function_name: str | None = None,
    level: int = logging.WARNING,
) -> None:
  """Logs an argument repair, keeping the raw payload at debug level."""
  if not logger.isEnabledFor(level):
    return
  if logger.isEnabledFor(logging.DEBUG):
    if function_name:
      logger.log(
          level,
          "%s for function '%s': %s",
          description,
          function_name,
          arguments,
      )
    else:
      logger.log(level, "%s: %s", description, arguments)
  elif function_name:
    logger.log(level, "%s for function '%s'", description, function_name)
  else:
    logger.log(level, "%s", description)


def _parse_tool_call_arguments(
    arguments: Any,
    *,
    function_name: str | None = None,
) -> Any:
  """Parses LiteLLM tool call arguments.

  LiteLLM normally returns OpenAI-compatible tool call arguments as JSON
  strings, but some providers can stream a complete tool call whose finalized
  argument payload is a Python dict literal or has unquoted object keys. Keep
  strict JSON as the primary path, then repair only those complete
  object-literal shapes so ADK can still surface the intended function call.

  Args:
    arguments: The tool call arguments to parse.
    function_name: Optional name of the function being called, for logging.

  Returns:
    The parsed arguments (typically a dict).

  Raises:
    json.JSONDecodeError: When the arguments cannot be parsed, or parse to
      something JSON cannot carry: a non-string key, a set or bytes from a
      Python literal, or nesting too deep to encode. The function call is
      serialized back to JSON later, so such a value cannot become one.
  """
  result = _decode_tool_call_arguments(arguments, function_name=function_name)
  doc = arguments if isinstance(arguments, str) else ""
  try:
    json.dumps(result)
  except (TypeError, ValueError, RecursionError):
    raise json.JSONDecodeError(
        "Tool call arguments cannot be encoded as JSON", doc, 0
    ) from None
  # After the encoding check, which has ruled out cycles and deep nesting.
  if not _has_only_string_keys(result):
    raise json.JSONDecodeError(
        "Tool call argument keys must be strings", doc, 0
    )
  return result


def _has_only_string_keys(value: Any) -> bool:
  """Whether every dict in `value`, at any depth, has only string keys.

  A Python literal repair can give `{1: 2}` at any level, and json.dumps
  would quietly turn the key into "1". Expects a value json.dumps has
  already accepted, so it has no cycles.
  """
  stack = [value]
  while stack:
    item = stack.pop()
    if isinstance(item, dict):
      if not all(isinstance(key, str) for key in item):
        return False
      stack.extend(item.values())
    elif isinstance(item, (list, tuple)):
      stack.extend(item)
  return True


def _decode_tool_call_arguments(
    arguments: Any,
    *,
    function_name: str | None = None,
) -> Any:
  """Decodes tool call arguments; see `_parse_tool_call_arguments`."""
  if not arguments:
    return {}
  if not isinstance(arguments, str):
    return arguments

  try:
    return json.loads(arguments)
  except json.JSONDecodeError as exc:
    json_error = exc
  except _JSON_DECODE_ERRORS:
    # Too large an integer or too deep a nesting; the repairs below would
    # only reach the same limit.
    raise json.JSONDecodeError(
        "Tool call arguments exceed the decoder's limits", arguments, 0
    ) from None

  # Retry with Python literal eval (handles single-quoted keys, etc.).
  try:
    result = ast.literal_eval(arguments)
    _log_repaired_arguments(
        "Repaired non-strict JSON tool call arguments using literal_eval",
        arguments,
        function_name=function_name,
        level=logging.DEBUG,
    )
    return result
  except _LITERAL_EVAL_ERRORS:
    pass

  # Retry after quoting unquoted JSON object keys.
  repaired_arguments = _quote_unquoted_json_object_keys(arguments)
  if repaired_arguments != arguments:
    try:
      result = json.loads(repaired_arguments)
      _log_repaired_arguments(
          "Repaired unquoted JSON object keys in tool call arguments",
          arguments,
          function_name=function_name,
      )
      return result
    except _JSON_DECODE_ERRORS:
      try:
        result = ast.literal_eval(repaired_arguments)
        _log_repaired_arguments(
            "Repaired unquoted JSON object keys in tool call arguments using"
            " literal_eval",
            arguments,
            function_name=function_name,
        )
        return result
      except _LITERAL_EVAL_ERRORS:
        pass

  # Retry after stripping Markdown code fences (```json ... ```).
  stripped = arguments.strip()
  if (
      stripped.startswith("```")
      and stripped.endswith("```")
      and len(stripped) >= 6
  ):
    candidate = stripped[3:-3].strip()
    if candidate.lower().startswith("json"):
      candidate = candidate[4:].strip()
    if candidate and candidate != arguments:
      candidates = [candidate]
      repaired_candidate = _quote_unquoted_json_object_keys(candidate)
      if repaired_candidate != candidate:
        candidates.append(repaired_candidate)
      for text in candidates:
        try:
          result = json.loads(text)
          _log_repaired_arguments(
              "Repaired Markdown-fenced tool call arguments",
              arguments,
              function_name=function_name,
          )
          return result
        except _JSON_DECODE_ERRORS:
          pass
        try:
          result = ast.literal_eval(text)
          _log_repaired_arguments(
              "Repaired Markdown-fenced tool call arguments using literal_eval",
              arguments,
              function_name=function_name,
          )
          return result
        except _LITERAL_EVAL_ERRORS:
          pass

  raise json_error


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

# Routing-only prefix: requests go through a LiteLLM Proxy deployment, but the
# payload must still be shaped for the provider named in the next segment.
_PROXY_PROVIDER = "litellm_proxy"

_MIME_TYPE_TO_EXTENSION = {
    "application/pdf": ".pdf",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": (
        ".docx"
    ),
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": (
        ".pptx"
    ),
    "application/json": ".json",
    "application/x-sh": ".sh",
}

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
    "ChatCompletionMessageToolCall",
    "ChatCompletionSystemMessage",
    "ChatCompletionToolMessage",
    "ChatCompletionUserMessage",
    "CustomStreamWrapper",
    "ChatCompletionToolCallFunctionChunk",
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


def _malformed_args_outrank_provider(
    *,
    response_finish_reason: types.FinishReason | None,
    provider_finish_reason: types.FinishReason | None,
) -> bool:
  """Whether unparseable arguments explain a response better than the provider.

  A provider does not parse the arguments it forwards, so it reports a
  malformed tool call as an ordinary completion, and that clean reason must not
  replace the one derived from the arguments. A word this adapter does not
  recognize becomes ``OTHER``, which says nothing about the response either.
  Only a reason saying the provider cut the response short explains arguments
  that do not parse.
  """
  return (
      response_finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
      and provider_finish_reason
      in (None, types.FinishReason.STOP, types.FinishReason.OTHER)
  )


def _strip_proxy_prefix(model: str) -> str:
  """Removes a leading ``litellm_proxy/`` routing prefix from a model string.

  ``litellm_proxy`` selects the transport (a LiteLLM Proxy deployment), not the
  model family, so the segment after it identifies the provider that actually
  serves the request (e.g. ``litellm_proxy/azure/my-deployment`` is served by
  Azure). Provider-specific request shaping must follow that underlying
  provider, otherwise proxied requests get generic payloads the backend
  rejects.

  A bare ``litellm_proxy/<deployment>`` has no nested provider, so the
  prefix is not stripped and it is treated as the ``litellm_proxy`` provider.

  Args:
    model: The model string (e.g., "litellm_proxy/azure/gpt-4").

  Returns:
    The model string without the ``litellm_proxy/`` prefix if nested.
  """
  if not model:
    return model
  prefix = _PROXY_PROVIDER + "/"
  if model.lower().startswith(prefix):
    remaining = model[len(prefix) :]
    if "/" in remaining:
      return remaining
  return model


_UPLOAD_ENDPOINT_KEYS = ("api_base", "api_key", "api_version")

# LiteLLM reads these when the completion call carries no explicit endpoint,
# so a proxy configured only through the environment still has to be honored
# by the upload.
_PROXY_ENV_FALLBACKS = {
    "api_base": "LITELLM_PROXY_API_BASE",
    "api_key": "LITELLM_PROXY_API_KEY",
}


def _normalize_endpoint_value(key: str, value: Any) -> Any:
  """Strips whitespace and trailing api_base slashes from endpoint values."""
  if isinstance(value, str):
    value = value.strip()
    if key == "api_base":
      value = value.rstrip("/")
  return value


def _get_upload_params(
    model: str, completion_args: dict[str, Any]
) -> dict[str, Any] | None:
  """Endpoint overrides to forward to `litellm.acreate_file`.

  File uploads resolve their endpoint independently of the completion call, so
  without these they fall back to the underlying provider's own credentials.
  For a proxied model that splits the request in two: the completion goes to
  the proxy while the upload goes straight to the provider. That fails when the
  caller holds only proxy credentials, and when the provider resolves to
  ``openai`` it is worse than a failure -- `get_openai_credentials` defaults to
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
  upload_params: dict[str, Any] = {}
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
    model: str, completion_args: dict[str, Any] | None = None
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
  # `litellm_proxy` is a transport prefix; the provider that actually serves
  # the request is the next segment.
  model = _strip_proxy_prefix(model)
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


# Providers that natively support response schemas (e.g. Azure OpenAI, OpenAI).
_NATIVE_SCHEMA_PROVIDERS = frozenset({"azure", "openai"})

# Providers that accept tool->user and user->user turns and benefit from caching.
# Strict templates (e.g. Mistral, Perplexity, DeepSeek reasoner, Llama/Ollama)
# reject those sequences with HTTP 400 and stay on system_instruction.
_DYNAMIC_INSTRUCTION_ROUTING_PROVIDERS = frozenset(
    {"anthropic", "azure", "openai"}
)
_ROUTING_BEDROCK_PROVIDERS = frozenset({"bedrock", "bedrock_converse"})
_ROUTING_VERTEX_PROVIDERS = frozenset({"vertex_ai", "vertex_ai_beta"})

# Providers that can route to Anthropic. bedrock and vertex_ai are multi-model
# platforms, so _is_anthropic_route also checks the model name for them.
_ANTHROPIC_PROVIDERS = frozenset({"anthropic", "bedrock", "vertex_ai"})


def _is_anthropic_provider(provider: str) -> bool:
  """Returns True if the provider can route to an Anthropic model endpoint."""
  return provider.lower() in _ANTHROPIC_PROVIDERS if provider else False


def _is_anthropic_route(provider: str, model: str) -> bool:
  """Returns True only when requests actually reach an Anthropic Claude model.

  bedrock and vertex_ai also host non-Anthropic models (Llama, Gemini), so for
  those platforms the model name must identify a Claude model too. Formatting
  thinking blocks for a non-Claude model triggers API validation (400) errors.
  Unprefixed model strings (e.g. when passed with custom_llm_provider) are
  synthesized with the provider prefix.
  """
  if not _is_anthropic_provider(provider):
    return False
  if provider.lower() in ("bedrock", "vertex_ai"):
    model_part = model or ""
    if model_part.lower().startswith(_PROXY_PROVIDER + "/"):
      model_part = model_part[len(_PROXY_PROVIDER) + 1 :]
    prefixed_model = (
        model_part if "/" in model_part else f"{provider.lower()}/{model_part}"
    )
    return _is_anthropic_model(prefixed_model)
  return True


def _litellm_supports_dynamic_instruction_routing(
    model: str, custom_llm_provider: str | None = None
) -> bool:
  custom = (
      custom_llm_provider.strip().lower()
      if isinstance(custom_llm_provider, str)
      else ""
  )
  provider = (
      custom
      if custom and custom != _PROXY_PROVIDER
      else _get_provider_from_model(model)
  )
  if provider in _DYNAMIC_INSTRUCTION_ROUTING_PROVIDERS:
    return True
  model_part = (model or "").strip().lower()
  if model_part.startswith(f"{_PROXY_PROVIDER}/"):
    model_part = model_part[len(_PROXY_PROVIDER) + 1 :]
  if provider and model_part.startswith(f"{provider}/"):
    model_part = model_part[len(provider) + 1 :]
  if provider in _ROUTING_BEDROCK_PROVIDERS:
    return "anthropic" in model_part or "claude" in model_part
  if provider in _ROUTING_VERTEX_PROVIDERS:
    return (
        "anthropic" in model_part
        or "claude" in model_part
        or is_gemini_model(model_part)
    )
  if provider == "gemini":
    return is_gemini_model(model_part)
  return False


def _infer_mime_type_from_uri(uri: str) -> str | None:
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
  return file_uri.startswith(("file-", "assistant-"))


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
  if file_uri.startswith("assistant-"):
    return "assistant-<redacted>"
  if _looks_like_openai_file_id(file_uri):
    prefix = file_uri.split("-", 1)[0]
    return f"{prefix}-<redacted>"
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


def _is_file_uri_supported(
    provider: str,
    model: str,
    file_uri: str,
    *,
    is_proxied: bool = False,
) -> bool:
  """Returns True when `file_uri` can be sent as a file content block."""
  # If the model is proxied, the proxy might accept arbitrary URIs.
  if is_proxied or _is_proxied_model(model):
    return True
  if provider in _FILE_ID_REQUIRED_PROVIDERS:
    return _looks_like_openai_file_id(file_uri)
  if provider == "anthropic":
    return False
  if provider == "vertex_ai" and not _is_litellm_gemini_model(model):
    return False
  return True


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


def _media_url_content_type(
    mime_type: str,
) -> Literal["image_url", "video_url"] | None:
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


def _convert_reasoning_value_to_parts(reasoning_value: Any) -> list[types.Part]:
  """Converts provider reasoning payloads into Gemini thought parts.

  Handles two formats:
  - Anthropic thinking_blocks with 'thinking' and optional 'signature' fields.
  - A plain string or nested structure (OpenAI/Azure/Ollama) via
    _iter_reasoning_texts.
  """
  if isinstance(reasoning_value, list):
    parts: list[types.Part] = []
    for block in reasoning_value:
      if isinstance(block, dict):
        block_type = block.get("type", "")
        if block_type == "redacted":
          continue
        if block_type == "thinking":
          thinking_text = block.get("thinking") or ""
          signature = block.get("signature")
          # Anthropic streams a signature in a final chunk with empty text.
          # Preserve signature-only blocks so the signature survives aggregation.
          if thinking_text or signature:
            part = types.Part(text=thinking_text, thought=True)
            if signature:
              decoded_signature = _decode_thought_signature(signature)
              part.thought_signature = decoded_signature or str(
                  signature
              ).encode("utf-8")
            parts.append(part)
          continue
      # Fall back to text extraction for non-thinking-block items.
      for text in _iter_reasoning_texts(block):
        if text:
          parts.append(types.Part(text=text, thought=True))
    return parts
  return [
      types.Part(text=text, thought=True)
      for text in _iter_reasoning_texts(reasoning_value)
      if text
  ]


def _aggregate_streaming_thought_parts(
    thought_parts: Iterable[types.Part],
) -> list[types.Part]:
  """Aggregates fragmented streaming thought parts into clean individual parts.

  During streaming, Anthropic splits a thinking block across many deltas:
  text-only chunks followed by a signature-only chunk at block_stop. This helper
  joins the text chunks and attaches the signature, producing clean individual
  thought parts for session history and outbound requests.
  """
  parts_list = list(thought_parts)
  if not parts_list:
    return []
  aggregated: list[types.Part] = []
  current_texts: list[str] = []
  for part in parts_list:
    if part.text:
      current_texts.append(part.text)
    if part.thought_signature:
      aggregated.append(
          types.Part(
              text=(
                  "".join(current_texts)
                  if current_texts or part.text is not None
                  else None
              ),
              thought=True,
              thought_signature=part.thought_signature,
          )
      )
      current_texts = []
  if current_texts:
    aggregated.append(
        types.Part(
            text="".join(current_texts),
            thought=True,
        )
    )
  return aggregated


def _extract_reasoning_value(message: Message | Delta | None) -> Any:
  """Fetches the reasoning payload from a LiteLLM message.

  Checks for 'thinking_blocks' (Anthropic thinking with signatures),
  'reasoning_content' (LiteLLM standard, used by Azure/Foundry,
  Ollama via LiteLLM), and 'reasoning' (used by LM Studio, vLLM).
  Prioritizes 'thinking_blocks' when the key is present, as they contain
  the signature required for Anthropic's extended thinking API.
  """
  if message is None:
    return None
  # Prefer thinking_blocks (Anthropic) — they carry per-block signatures
  # needed for multi-turn conversations with extended thinking.
  thinking_blocks = message.get("thinking_blocks")
  if thinking_blocks is not None:
    return thinking_blocks
  reasoning_content = message.get("reasoning_content")
  if reasoning_content is not None:
    return reasoning_content
  return message.get("reasoning")


# OpenRouter-style providers return the model's reasoning as an opaque
# `reasoning_details` array (encrypted entries and signed texts included) that
# clients must replay unchanged on the next turn. LiteLLM surfaces it on the
# message under `provider_specific_fields["reasoning_details"]`. types.Part has
# no dedicated field for it, so it is serialized into a thought part's
# `thought_signature`, the same slot that keeps Anthropic thinking signatures.
# The producing model is stored with the array, and it is replayed only while
# the outgoing request still targets the same OpenRouter model; other providers
# reject the field.
_REASONING_DETAILS_ENVELOPE_KEY = REASONING_DETAILS_ENVELOPE_KEY
_REASONING_MODEL_ENVELOPE_KEY = REASONING_MODEL_ENVELOPE_KEY
_REASONING_REQUEST_MODEL_ENVELOPE_KEY = REASONING_REQUEST_MODEL_ENVELOPE_KEY


def _is_reasoning_details(value: Any) -> TypeGuard[list[dict[str, Any]]]:
  """Returns True if value is a non-empty reasoning_details entry list."""
  return (
      isinstance(value, list)
      and bool(value)
      and all(isinstance(entry, dict) for entry in value)
  )


def _extract_reasoning_details(
    message: Message | Delta | None,
) -> list[dict[str, Any]] | None:
  """Reads the opaque reasoning_details array from a LiteLLM message.

  OpenRouter-style providers return encrypted and signed reasoning entries
  that must be sent back unchanged. LiteLLM keeps them on the message under
  `provider_specific_fields["reasoning_details"]`; streamed deltas may carry
  the key directly.

  Args:
    message: The LiteLLM message or streamed delta to read from.

  Returns:
    The reasoning_details entry list, or None when the message has none.
  """
  if message is None:
    return None
  provider_fields = message.get("provider_specific_fields")
  if isinstance(provider_fields, dict):
    details = provider_fields.get("reasoning_details")
    if _is_reasoning_details(details):
      return details
  details = message.get("reasoning_details")
  if _is_reasoning_details(details):
    return details
  return None


def _encode_reasoning_details_envelope(
    details: list[dict[str, Any]],
    model: str | None = None,
    request_model: str | None = None,
) -> bytes:
  """Serializes a reasoning_details array into a thought_signature payload.

  Args:
    details: The raw reasoning_details entry list from the provider.
    model: The model that produced the details, stored so the replay can be
      scoped to requests for the same model. Stored only when non-empty.
    request_model: The model string the request was sent under. OpenRouter
      aliases resolve to another name in the response, so the request string
      is stored beside `model` when the two differ.

  Returns:
    The envelope bytes for a thought part's thought_signature.
  """
  envelope: dict[str, Any] = {_REASONING_DETAILS_ENVELOPE_KEY: details}
  if model:
    envelope[_REASONING_MODEL_ENVELOPE_KEY] = model
  if request_model and _models_differ_after_routing_normalization(
      request_model, model
  ):
    envelope[_REASONING_REQUEST_MODEL_ENVELOPE_KEY] = request_model
  return json.dumps(envelope, separators=(",", ":")).encode("utf-8")


def _decode_reasoning_details_envelope(
    value: Any,
) -> list[dict[str, Any]] | None:
  """Decodes a reasoning_details envelope stored on a thought part.

  Args:
    value: The thought_signature bytes (or str) to decode.

  Returns:
    The stored reasoning_details entry list, or None when the value is some
    other kind of signature (Anthropic or Gemini), which must stay untouched.
  """
  return decode_reasoning_details_envelope(value)


def _decode_reasoning_envelope_model(value: Any) -> str | None:
  """Decodes the producing model stored in a reasoning_details envelope.

  Args:
    value: The thought_signature bytes (or str) to decode.

  Returns:
    The stored model string, or None when the value carries no envelope or the
    envelope records no model.
  """
  if not isinstance(value, (bytes, str)) or not value:
    return None
  try:
    parsed = json.loads(value)
  except (ValueError, TypeError):
    return None
  if not isinstance(parsed, dict):
    return None
  model = parsed.get(_REASONING_MODEL_ENVELOPE_KEY)
  return model if isinstance(model, str) and model else None


def _decode_reasoning_envelope_request_model(value: Any) -> str | None:
  """Decodes the request model stored in a reasoning_details envelope.

  Args:
    value: The thought_signature bytes (or str) to decode.

  Returns:
    The model string the producing request was sent under, or None when the
    value carries no envelope or the envelope records no request model.
  """
  if not isinstance(value, (bytes, str)) or not value:
    return None
  try:
    parsed = json.loads(value)
  except (ValueError, TypeError):
    return None
  if not isinstance(parsed, dict):
    return None
  request_model = parsed.get(_REASONING_REQUEST_MODEL_ENVELOPE_KEY)
  return (
      request_model
      if isinstance(request_model, str) and request_model
      else None
  )


def _attach_reasoning_details_envelope(
    thought_parts: list[types.Part],
    details: list[dict[str, Any]],
    model: str | None = None,
    request_model: str | None = None,
) -> list[types.Part]:
  """Attaches the raw reasoning_details array to the thought parts.

  The array rides on one thought part's `thought_signature` so it survives the
  session round trip, the way Anthropic thinking signatures are preserved.
  When the reasoning had no displayable text (encrypted-only reasoning), a
  textless carrier thought part is added.

  Args:
    thought_parts: The thought parts built from the reasoning text.
    details: The raw reasoning_details entry list from the provider.
    model: The model that produced the details, stored with the envelope so a
      later turn only replays it to the same model.
    request_model: The model string the request was sent under, stored beside
      `model` when an alias resolved to another name.

  Returns:
    The thought parts carrying the envelope.
  """
  envelope = _encode_reasoning_details_envelope(
      details, model=model, request_model=request_model
  )
  if thought_parts and not thought_parts[-1].thought_signature:
    thought_parts[-1].thought_signature = envelope
    return thought_parts
  return [
      *thought_parts,
      types.Part(text="", thought=True, thought_signature=envelope),
  ]


def _extract_replayable_reasoning_details(
    reasoning_parts: Iterable[types.Part],
    model: str,
    custom_llm_provider: str | None = None,
) -> list[dict[str, Any]] | None:
  """Collects the reasoning_details entries a request may replay.

  Each envelope is checked on its own, against the model that produced it:
  one assistant turn can hold reasoning from several models (an agent whose
  model changed mid-session), and OpenRouter only accepts the entries the
  destination model produced.

  Args:
    reasoning_parts: The thought parts of an assistant turn.
    model: The LiteLLM model string of the outgoing request.
    custom_llm_provider: The `custom_llm_provider` argument, when set.

  Returns:
    The entries eligible for this request, or None when no envelope is
    eligible (plain-text reasoning keeps its current replay behavior).
  """
  details: list[dict[str, Any]] = []
  for part in reasoning_parts:
    decoded = _decode_reasoning_details_envelope(part.thought_signature)
    if not decoded:
      continue
    envelope_model = _decode_reasoning_envelope_model(part.thought_signature)
    if _should_replay_reasoning_details(
        model,
        envelope_model,
        custom_llm_provider,
        envelope_request_model=_decode_reasoning_envelope_request_model(
            part.thought_signature
        ),
    ):
      details.extend(decoded)
  return details or None


class _StreamedReasoningDetails:
  """Folds the reasoning_details arrays delivered across one streamed response.

  A client can deliver the array inside the stream deltas. The array then
  arrives split: one entry's text comes in several deltas that share the
  entry's `index`, and only a later delta carries the entry's signature. The
  next request needs the entry as the model produced it, so same-type text or
  summary fragments sharing an `index` are joined when their known identities
  agree (in arrival order, with metadata from the delta that carries it).
  OpenAI `openai-responses-v1` can reuse `index: 0` across types, so different
  types never share one entry. Encrypted entries are opaque, discrete blobs
  and are never merged. Exact repeats of complete entries are kept once;
  unsigned text or summary fragments always append in order, with or without
  an index, and a signed entry never absorbs a later unsigned fragment. Only
  the received deltas are inspected.
  """

  def __init__(self) -> None:
    self._slots: list[dict[str, Any]] = []
    self._slot_of_type_index: dict[tuple[str, int], int] = {}
    self._slot_of_id: dict[tuple[str, int, str], int] = {}
    self._text_fragments: dict[int, dict[str, list[str]]] = {}
    self._seen_complete: set[str] = set()
    self.model: str | None = None
    self.request_model: str | None = None

  def fold(
      self,
      details: list[dict[str, Any]],
      model: str | None,
      request_model: str | None = None,
  ) -> None:
    """Adds one delivered array to the folded entries."""
    if model and not self.model:
      self.model = model
    if request_model and not self.request_model:
      self.request_model = request_model

    def append_once(entry: dict[str, Any]) -> None:
      key = json.dumps(entry, sort_keys=True, default=str)
      if key not in self._seen_complete:
        self._seen_complete.add(key)
        self._slots.append(dict(entry))

    for entry in details:
      index = entry.get("index")
      entry_type = entry.get("type")
      if not isinstance(index, int) or isinstance(index, bool):
        # The index is optional on the wire. Without it an unsigned text or
        # summary entry is not known to be complete, so an exact repeat can be
        # another real token rather than a retransmission. Keep both.
        if entry_type in ("reasoning.text", "reasoning.summary") and not (
            entry.get("signature")
        ):
          self._slots.append(dict(entry))
        else:
          append_once(entry)
        continue

      # Encrypted entries are opaque, discrete blobs: the same index may be
      # reused for summary, text and encrypted entries, so they must not be
      # merged by index (nor deduplicated by index alone).
      if entry_type == "reasoning.encrypted":
        append_once(entry)
        continue

      if entry_type not in ("reasoning.text", "reasoning.summary"):
        append_once(entry)
        continue

      field = "text" if entry_type == "reasoning.text" else "summary"
      index_key = (entry_type, index)
      entry_id = entry.get("id")
      id_key = (
          (*index_key, entry_id)
          if isinstance(entry_id, str) and entry_id
          else None
      )
      # IDs can appear on unsigned fragments and do not prove completion.
      # Deduplicate only independently of the containing delta's other entries.
      signature = entry.get("signature")
      if signature:
        key = json.dumps(entry, sort_keys=True, default=str)
        if key in self._seen_complete:
          continue
        self._seen_complete.add(key)

      slot_index = self._slot_of_id.get(id_key) if id_key else None
      if slot_index is None:
        slot_index = self._slot_of_type_index.get(index_key)
      if slot_index is not None:
        previous = self._slots[slot_index]
        if (id_key and previous.get("id") and previous["id"] != entry_id) or (
            previous.get("signature")
            and signature
            and previous["signature"] != signature
        ):
          slot_index = None
        elif (
            previous.get("signature")
            and not signature
            and isinstance(entry.get(field), str)
        ):
          # The previous entry is complete. Later unsigned text is another
          # entry, not more content for the signed one; merging would drop it.
          slot_index = None
      if slot_index is not None:
        if id_key:
          self._slot_of_id[id_key] = slot_index
        slot = self._slots[slot_index]
        # Signed text is complete. An unsigned fragment, however, can
        # legitimately repeat a preceding token; equality is not evidence of
        # retransmission. Buffer the fragments rather than copying the prefix.
        fragment = entry.get(field)
        if not slot.get("signature") and isinstance(fragment, str):
          fragments = self._text_fragments.setdefault(
              slot_index, {}
          ).setdefault(field, [])
          if not fragments and isinstance(slot.get(field), str):
            fragments.append(slot[field])
          fragments.append(fragment)
        for key, value in entry.items():
          if key != field and slot.get(key) is None and value is not None:
            slot[key] = value
        continue
      self._slots.append(dict(entry))
      slot_index = len(self._slots) - 1
      self._slot_of_type_index[index_key] = slot_index
      if id_key:
        self._slot_of_id[id_key] = slot_index

  def entries(self) -> list[dict[str, Any]] | None:
    """Returns the folded entries, or None when none was delivered."""
    if not self._slots:
      return None
    entries = list(self._slots)
    for slot_index, fields in self._text_fragments.items():
      for field, fragments in fields.items():
        entries[slot_index] = {
            **entries[slot_index],
            field: "".join(fragments),
        }
    return entries


def _take_streamed_reasoning_parts(
    new_parts: list[types.Part], folded: _StreamedReasoningDetails
) -> list[types.Part]:
  """Keeps a delta's reasoning parts and files its envelopes away for folding.

  Every envelope of the delta is folded into `folded`; the final response
  carries the folded array once, so no envelope stays on a streamed part.

  Args:
      new_parts: The thought parts of the delta just received.
      folded: The folding state of this response.

  Returns:
      The new parts without their envelopes. A part left without text is
      left out.
  """
  kept: list[types.Part] = []
  for part in new_parts:
    decoded = _decode_reasoning_details_envelope(part.thought_signature)
    if not decoded:
      kept.append(part)
      continue
    folded.fold(
        decoded,
        _decode_reasoning_envelope_model(part.thought_signature),
        _decode_reasoning_envelope_request_model(part.thought_signature),
    )
    if part.text:
      kept.append(part.model_copy(update={"thought_signature": None}))
  return kept


def _is_openrouter_route(
    model: str, custom_llm_provider: str | None = None
) -> bool:
  """Returns True when the request is routed to OpenRouter through LiteLLM.

  Args:
    model: The LiteLLM model string of the outgoing request.
    custom_llm_provider: The `custom_llm_provider` argument, when set, which
      routes a bare model string through a named provider.

  Returns:
    True when the effective provider is OpenRouter.
  """
  custom_provider = (custom_llm_provider or "").strip().lower()
  # An explicit provider overrides the prefix; a proxy only selects transport.
  if custom_provider and custom_provider != _PROXY_PROVIDER:
    return custom_provider == "openrouter"
  return _strip_proxy_prefix(model).lower().startswith("openrouter/")


def _normalize_openrouter_model(model: str) -> str:
  """Strips LiteLLM routing prefixes from a model string.

  LiteLLM response messages report the model without the routing prefix while
  requests carry it, and `litellm_proxy/` selects the transport rather than
  the model, so replay comparisons must ignore both prefixes.

  Args:
    model: The model string, with or without routing prefixes.

  Returns:
    The model string without `litellm_proxy/` and `openrouter/` prefixes.
  """
  if not model:
    return model
  unprefixed = _strip_proxy_prefix(model)
  prefix = "openrouter/"
  if unprefixed.lower().startswith(prefix):
    unprefixed = unprefixed[len(prefix) :]
  return unprefixed


def _models_differ_after_routing_normalization(
    left: str | None,
    right: str | None,
) -> bool:
  """Compares two model strings without LiteLLM routing prefixes or case."""
  if not left or not right:
    return False
  return _normalize_openrouter_model(left).strip().lower() != (
      _normalize_openrouter_model(right).strip().lower()
  )


def _should_replay_reasoning_details(
    model: str,
    envelope_model: str | None,
    custom_llm_provider: str | None = None,
    *,
    envelope_request_model: str | None = None,
) -> bool:
  """Decides whether stored reasoning_details may be replayed to a request.

  OpenRouter requires the blocks to match the model's own outputs, and other
  providers reject the field outright, so the array is only replayed when the
  outgoing request still targets an OpenRouter route and, when known, the same
  model that produced the details. An OpenRouter alias reports the model it
  resolved to, so a request sent under the same alias as the producing
  request is the same configured model.

  Args:
    model: The LiteLLM model string of the outgoing request.
    envelope_model: The model that produced the stored details, when recorded.
    custom_llm_provider: The `custom_llm_provider` argument, when set.
    envelope_request_model: The model string the producing request was sent
      under, when it differed from `envelope_model`.

  Returns:
    True when the stored reasoning_details may be replayed.
  """
  if not _is_openrouter_route(model, custom_llm_provider):
    return False
  if not envelope_model:
    return True
  if not _models_differ_after_routing_normalization(model, envelope_model):
    return True
  # The alias is kept for the same route only. Should the alias later resolve
  # to another model, the provider decides whether the replayed entries are
  # accepted, exactly as it does for a model that keeps its name.
  return bool(envelope_request_model) and (
      not _models_differ_after_routing_normalization(
          model, envelope_request_model
      )
  )


_GEMMA4_MODEL_PATTERN = re.compile(r"gemma-?4")
_STANDARD_TOOL_ROLE_PROVIDERS = frozenset(
    {"openai", "azure", "lm_studio", "vertex_ai"}
)


def _is_gemma4_model(
    model: str,
    *,
    provider: str = "",
    custom_llm_provider: str | None = None,
) -> bool:
  """Detects Gemma 4 models across naming conventions.

  Ollama uses "gemma4" (e.g. "ollama/gemma4:e2b"), while Hugging Face,
  vLLM, and llama.cpp use the hyphenated "gemma-4" (e.g.
  "google/gemma-4-26B-A4B"). Both need role='tool_responses' for tool
  results.

  OpenAI-compatible endpoints (e.g. "openai/google/gemma-4-e4b",
  "lm_studio/google/gemma-4-e4b", or Vertex AI Model Garden MaaS
  "vertex_ai/google/gemma-4-26b-a4b-it-maas") require the standard role='tool'
  and are excluded.

  Args:
    model: The model name to check.
    provider: The provider name if known.
    custom_llm_provider: The custom LLM provider if specified.

  Returns:
    True if the model is a Gemma 4 model requiring tool_responses, False
    otherwise.
  """
  effective_provider = next(
      (
          candidate
          for raw in (
              custom_llm_provider,
              provider,
              _get_provider_from_model(model),
          )
          # Skip 'litellm_proxy' because it only names the transport.
          if raw and (candidate := raw.strip().lower()) != _PROXY_PROVIDER
      ),
      "",
  )
  if effective_provider in _STANDARD_TOOL_ROLE_PROVIDERS:
    return False
  return bool(_GEMMA4_MODEL_PATTERN.search(model.lower()))


class ChatCompletionFileUrlObject(TypedDict, total=False):
  file_data: str
  file_id: str
  format: str


class _TextContentObject(TypedDict):
  type: Literal["text"]
  text: str


class _AudioData(TypedDict):
  data: str
  format: str


class _AudioContentObject(TypedDict):
  type: Literal["input_audio"]
  input_audio: _AudioData


class _UrlData(TypedDict):
  url: str


class _ImageContentObject(TypedDict):
  type: Literal["image_url"]
  image_url: _UrlData


class _VideoContentObject(TypedDict):
  type: Literal["video_url"]
  video_url: _UrlData


class _FileContentObject(TypedDict):
  type: Literal["file"]
  file: ChatCompletionFileUrlObject


_ContentObject: TypeAlias = (
    _TextContentObject
    | _AudioContentObject
    | _ImageContentObject
    | _VideoContentObject
    | _FileContentObject
)
_MessageContent: TypeAlias = str | list[_ContentObject]


class _ThinkingBlock(TypedDict):
  type: Required[Literal["thinking"]]
  thinking: Required[str]
  signature: NotRequired[str]


_AssistantContentObject: TypeAlias = _ContentObject | _ThinkingBlock
_AssistantContent: TypeAlias = str | Iterable[_AssistantContentObject] | None


class _OutboundToolCallFunction(TypedDict):
  name: str
  arguments: str


class _OutboundToolCall(TypedDict):
  type: Required[Literal["function"]]
  id: Required[str]
  function: Required[_OutboundToolCallFunction]
  provider_specific_fields: NotRequired[dict[str, str]]
  extra_content: NotRequired[dict[str, dict[str, str]]]


class _AssistantMessagePayload(TypedDict):
  role: Required[Literal["assistant"]]
  content: Required[_AssistantContent]
  tool_calls: NotRequired[list[_OutboundToolCall] | None]
  reasoning_content: NotRequired[str | None]
  thinking_blocks: NotRequired[list[_ThinkingBlock] | None]
  reasoning_details: NotRequired[list[dict[str, Any]] | None]


class _GemmaToolMessagePayload(TypedDict):
  role: Literal["tool_responses"]
  tool_call_id: str
  content: str


def _assistant_message(
    *,
    content: _AssistantContent,
    tool_calls: list[_OutboundToolCall] | None = None,
    reasoning_content: str | None = None,
    thinking_blocks: list[_ThinkingBlock] | None = None,
    reasoning_details: list[dict[str, Any]] | None = None,
) -> Message:
  """Build an assistant payload including LiteLLM provider extensions."""
  payload = _AssistantMessagePayload(
      role="assistant",
      content=content,
      tool_calls=tool_calls,
      reasoning_content=reasoning_content,
  )
  if thinking_blocks is not None:
    payload["thinking_blocks"] = thinking_blocks
  if reasoning_details is not None:
    payload["reasoning_details"] = reasoning_details
  # LiteLLM's Message union omits fields accepted by provider adapters.
  return cast(Message, payload)


def _tool_message(
    *,
    role: Literal["tool", "tool_responses"],
    tool_call_id: str,
    content: str,
) -> Message:
  """Build a standard tool result or Gemma's provider-specific variant."""
  if role == "tool":
    return ChatCompletionToolMessage(
        role="tool",
        tool_call_id=tool_call_id,
        content=content,
    )
  payload = _GemmaToolMessagePayload(
      role="tool_responses",
      tool_call_id=tool_call_id,
      content=content,
  )
  return cast(Message, payload)


class FunctionChunk(BaseModel):
  id: str | None
  name: str | None
  args: str | None
  index: int | None = 0
  # Gemini signs only some calls (the first of a parallel batch), so most
  # chunks carry none.
  thought_signature: bytes | None = None


class TextChunk(BaseModel):
  text: str


class ReasoningChunk(BaseModel):
  parts: list[types.Part]


class UsageMetadataChunk(BaseModel):
  prompt_tokens: int
  completion_tokens: int
  total_tokens: int
  cached_prompt_tokens: int = 0
  reasoning_tokens: int = 0
  cache_creation_tokens: int | None = None


class LiteLLMClient:
  """Provides acompletion method (for better testability)."""

  async def acompletion(
      self,
      model: Any,
      messages: Any,
      tools: Any,
      **kwargs: Any,
  ) -> ModelResponse | CustomStreamWrapper:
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
      self,
      model: Any,
      messages: Any,
      tools: Any,
      stream: bool = False,
      **kwargs: Any,
  ) -> ModelResponse | CustomStreamWrapper:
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


def _safe_json_serialize(obj: object) -> str:
  """Convert any Python object to a JSON-serializable type or string.

  Args:
    obj: The object to serialize.

  Returns:
    The JSON-serialized object string or string.
  """

  try:
    # Try direct JSON serialization first
    return json.dumps(obj, ensure_ascii=False)
  except (TypeError, ValueError, OverflowError, RecursionError):
    return str(obj)


def _part_has_payload(part: types.Part) -> bool:
  """Checks whether a Part contains usable payload for the model."""
  if part.text:
    return True
  if part.inline_data and part.inline_data.data:
    return True
  if part.file_data and part.file_data.file_uri:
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
      if _is_transient_user_content(llm_request, content):
        continue
      parts = content.parts or []
      if any(_part_has_payload(part) for part in parts):
        return
      parts.append(
          types.Part.from_text(
              text="Handle the requests as specified in the System Instruction."
          )
      )
      content.parts = parts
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
      total: int = sum(
          item.get("cached_tokens", 0)
          for item in details
          if isinstance(item, dict)
          and isinstance(item.get("cached_tokens"), int)
      )
      if total > 0:
        return total

    for key in (
        "cached_prompt_tokens",
        "cached_tokens",
        "cache_read_input_tokens",
    ):
      value = usage_dict.get(key)
      if isinstance(value, int):
        return value
  except (TypeError, AttributeError) as e:
    logger.debug("Error extracting cached prompt tokens: %s", e)

  return 0


def _extract_cache_creation_tokens(usage: Any) -> int | None:
  """Extracts cache creation (write) tokens from LiteLLM usage.

  Args:
    usage: Usage dictionary from LiteLLM response.

  Returns:
    Integer number of cache creation tokens if present; otherwise None.
  """
  try:
    usage_dict = usage
    if hasattr(usage, "model_dump"):
      usage_dict = usage.model_dump()
    elif isinstance(usage, str):
      try:
        usage_dict = json.loads(usage)
      except json.JSONDecodeError:
        return None

    if not isinstance(usage_dict, dict):
      return None

    for key in ("cache_creation_input_tokens", "cache_write_input_tokens"):
      if key in usage_dict:
        value = usage_dict.get(key)
        if isinstance(value, int):
          return value
  except (TypeError, AttributeError) as e:
    logger.debug("Error extracting cache creation tokens: %s", e)

  return None


_UNCACHEABLE_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


def _is_cacheable_message(message: Message) -> bool:
  role = message.get("role")
  if role == "system":
    return False
  content = message.get("content")
  if isinstance(content, str):
    return bool(content) or role != "assistant"
  if isinstance(content, list) and content:
    last_block = content[-1]
    return not (
        isinstance(last_block, dict)
        and last_block.get("type") in _UNCACHEABLE_BLOCK_TYPES
    )
  return False


def _cache_message_index(
    messages: Sequence[Message], first_transient: Message | None
) -> int | None:
  """Returns the last cacheable non-system message index before ``first_transient``."""
  if first_transient is None:
    return -1
  last_cacheable: int | None = None
  for idx, message in enumerate(messages):
    if message is first_transient:
      return last_cacheable
    if _is_cacheable_message(message):
      last_cacheable = idx
  return -1


def _cache_control_injection_points(
    cache_config: ContextCacheConfig,
    *,
    message_index: int | None = -1,
) -> list[dict[str, Any]]:
  """Describes the prefix LiteLLM should mark as cacheable.

  LiteLLM applies these itself and then lets each provider decide what to do
  with them, so the same two points are correct whatever the model turns out
  to be: a provider that caches by marked prefix, such as Claude, honors them,
  and a provider that caches automatically or not at all has them dropped
  before the request leaves.

  The system instruction is one point because it is the stable head of the
  prompt. The last stable conversation message (before any transient ADK
  instruction) is the other, so ephemeral content stays outside the cached
  prefix. Tool definitions get no point of their own, because LiteLLM's only
  tool-level location is specific to one provider.

  Args:
    cache_config: Cache configuration for the request.
    message_index: Index of the last stable non-system message to cache, or
      ``None`` when no non-system message precedes the first transient one.

  Returns:
    Injection points to hand to LiteLLM.
  """
  control: dict[str, Any] = {"type": "ephemeral"}
  if _prompt_cache.use_one_hour_ttl(cache_config):
    control["ttl"] = "1h"
  points: list[dict[str, Any]] = [
      {"location": "message", "role": "system", "control": control},
  ]
  if message_index is not None:
    points.append(
        {"location": "message", "index": message_index, "control": control}
    )
  return points


def _decode_thought_signature(value: Any) -> bytes | None:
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


def _decode_tool_call_id_signature(suffix: str) -> bytes | None:
  """Decodes a signature embedded in a tool call id, urlsafe or unpadded."""
  standard = suffix.replace("-", "+").replace("_", "/")
  return _decode_thought_signature(standard + "=" * (-len(standard) % 4))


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


def _merge_reasoning_texts(reasoning_parts: Iterable[types.Part]) -> str:
  """Merges reasoning text fragments into a single provider payload.

  Streaming providers such as vLLM emit reasoning as token-sized chunks, and
  Anthropic splits one thinking block across many deltas. Both are joined
  here without separators, because any separator would not be part of the
  model's own reasoning text.
  """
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

  return "".join(reasoning_texts)


def _extract_thought_signature_from_tool_call(
    tool_call: ChatCompletionMessageToolCall,
) -> bytes | None:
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
      return _decode_tool_call_id_signature(parts[1])

  return None


def _function_response_media_parts(
    function_response: types.FunctionResponse,
) -> list[types.Part]:
  """Converts media a tool attached to its response into content parts."""
  media_parts: list[types.Part] = []
  for response_part in function_response.parts or []:
    blob = response_part.inline_data
    if blob is None or blob.data is None or not blob.mime_type:
      continue
    media_parts.append(
        types.Part(
            inline_data=types.Blob(data=blob.data, mime_type=blob.mime_type)
        )
    )
  return media_parts


async def _content_to_message_param(
    content: types.Content,
    *,
    provider: str = "",
    model: str = "",
    upload_params: dict[str, Any] | None = None,
    is_proxied: bool = False,
    custom_llm_provider: str | None = None,
) -> Message | list[Message] | None:
  """Converts a types.Content to a litellm Message or list of Messages.

  Handles multipart function responses by returning a list of
  ChatCompletionToolMessage objects if multiple function_response parts exist.

  Args:
    content: The content to convert.
    provider: The LLM provider name (e.g., "openai", "azure").
    model: The LiteLLM model string, used for provider-specific behavior.
    upload_params: Endpoint overrides forwarded to file uploads.
    is_proxied: Whether the request is routed through a LiteLLM Proxy.
    custom_llm_provider: The custom LLM provider if specified.

  Returns:
    A litellm Message, a list of litellm Messages, or None if skipped.
  """
  _ensure_litellm_imported()

  # Skip content if there are no parts to avoid LiteLLM adapter errors.
  parts = content.parts or []
  if not parts:
    return None

  tool_messages: list[Message] = []
  non_tool_parts: list[types.Part] = []
  for part in parts:
    if part.function_response:
      function_response = part.function_response
      response = function_response.response
      response_content = (
          response
          if isinstance(response, str)
          else _safe_json_serialize(response)
      )
      # gemma4 requires role='tool_responses' for recognizing function_response
      # parts as responses from the tool call, except on OpenAI-compatible
      # endpoints (openai, azure, lm_studio, vertex_ai) which require the
      # standard 'tool' role. Earlier Gemma versions before version 4 do not
      # support tool use.
      tool_role: Literal["tool", "tool_responses"] = (
          "tool_responses"
          if _is_gemma4_model(
              model, provider=provider, custom_llm_provider=custom_llm_provider
          )
          else "tool"
      )
      tool_messages.append(
          _tool_message(
              role=tool_role,
              tool_call_id=function_response.id or "",
              content=response_content,
          )
      )
      # A tool can attach media alongside the serializable part of its
      # result. A tool-role message carries text only, so the media has to
      # follow the tool result as its own message.
      non_tool_parts.extend(_function_response_media_parts(function_response))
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
        custom_llm_provider=custom_llm_provider,
    )
    if follow_up is None:
      follow_up_messages = []
    elif isinstance(follow_up, list):
      follow_up_messages = follow_up
    else:
      follow_up_messages = [follow_up]
    return tool_messages + follow_up_messages

  # Handle user or assistant messages
  role = _to_litellm_role(content.role)

  if role == "user":
    user_parts = [part for part in parts if not part.thought]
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
    return ChatCompletionUserMessage(
        role="user",
        content=cast(OpenAIMessageContent, message_content),
    )
  else:  # assistant/model
    tool_calls: list[_OutboundToolCall] = []
    content_parts: list[types.Part] = []
    reasoning_parts: list[types.Part] = []
    for part in parts:
      if part.function_call:
        function_call = part.function_call
        if not function_call.name:
          raise ValueError("LiteLLM function calls require a name")
        tool_call_id = function_call.id or ""
        tool_call_dict = _OutboundToolCall(
            type="function",
            id=tool_call_id,
            function={
                "name": function_call.name,
                "arguments": _safe_json_serialize(function_call.args),
            },
        )
        # Preserve thought_signature for Gemini thinking models.
        # LiteLLM's Gemini prompt conversion reads provider_specific_fields,
        # while the OpenAI-compatible Gemini endpoint path expects the
        # extra_content.google.thought_signature payload to survive.
        # See https://ai.google.dev/gemini-api/docs/thought-signatures.
        if _decode_reasoning_details_envelope(part.thought_signature):
          reasoning_parts.append(
              types.Part(
                  text=part.text if part.thought else None,
                  thought=True,
                  thought_signature=part.thought_signature,
              )
          )
        elif part.thought_signature:
          sig: str | bytes = part.thought_signature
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
      # Send the text as a plain string: ollama_chat fails if content is a
      # list, and OpenAI-style APIs accept only text in assistant content.
      text_blocks = [
          block["text"] for block in final_content if block["type"] == "text"
      ]
      if text_blocks:
        final_content = _NEW_LINE.join(text_blocks)

    # For Anthropic models, rebuild thinking_blocks with signatures so that
    # thinking is preserved across tool call boundaries. Without this,
    # Anthropic silently drops thinking after the first turn.
    #
    # Streaming splits one Anthropic thinking block across many deltas:
    # text-only chunks followed by a signature-only chunk at block_stop.
    # Aggregate them back into one thinking block for outbound.
    aggregated_parts: list[types.Part] | None = None
    # An OpenRouter route reaches the same Claude model under either name
    # (`openrouter/anthropic/...`, or `anthropic/...` with
    # `custom_llm_provider="openrouter"`), and it takes the reasoning as the
    # reasoning_details array, never as thinking blocks. The route is checked
    # before the model name in both Anthropic branches below.
    openrouter_route = _is_openrouter_route(model, custom_llm_provider)
    if (
        not openrouter_route
        and model
        and _is_anthropic_model(model)
        and reasoning_parts
    ):
      aggregated_parts = _aggregate_streaming_thought_parts(reasoning_parts)
      thinking_blocks: list[_ThinkingBlock] = []
      for part in aggregated_parts:
        # A reasoning_details envelope riding on the thought_signature belongs
        # to an OpenRouter turn; it must not leak into an Anthropic thinking
        # signature when a session switches providers. Empty-text signed blocks
        # are kept (main); only the envelope check is ours.
        if (
            part.text is not None
            and part.thought_signature
            and not _decode_reasoning_details_envelope(part.thought_signature)
        ):
          signature: str | bytes = part.thought_signature
          if isinstance(signature, bytes):
            signature = base64.b64encode(signature).decode("utf-8")
          thinking_blocks.append(
              _ThinkingBlock(
                  type="thinking",
                  thinking=part.text,
                  signature=signature,
              )
          )
      if thinking_blocks:
        return _assistant_message(
            content=final_content,
            tool_calls=tool_calls or None,
            thinking_blocks=thinking_blocks,
        )

    # Anthropic routes require thinking blocks to be embedded directly in the
    # message content list. LiteLLM's prompt template for Anthropic drops the
    # top-level reasoning_content field, so thinking blocks disappear from
    # multi-turn histories and the model stops producing them after the first
    # turn. Signatures are required by the Anthropic API for thinking blocks in
    # multi-turn conversations. On multi-model platforms (bedrock, vertex_ai)
    # this must only apply to actual Claude models, not Gemini/Llama/etc.
    if (
        not openrouter_route
        and reasoning_parts
        and _is_anthropic_route(provider, model)
    ):
      if aggregated_parts is None:
        aggregated_parts = _aggregate_streaming_thought_parts(reasoning_parts)
      content_list: list[_AssistantContentObject] = []
      for part in aggregated_parts:
        # A reasoning_details envelope riding on the thought_signature
        # belongs to an OpenRouter turn: it must not leak into the Anthropic
        # thinking-block signature when a session switches providers, and a
        # textless carrier that held nothing but the envelope is not
        # Anthropic thinking at all, so nothing is sent for it.
        if part.text is not None and (
            part.text
            or (
                part.thought_signature
                and not _decode_reasoning_details_envelope(
                    part.thought_signature
                )
            )
        ):
          block = _ThinkingBlock(type="thinking", thinking=part.text)
          if part.thought_signature and not _decode_reasoning_details_envelope(
              part.thought_signature
          ):
            block_sig: str | bytes = part.thought_signature
            if isinstance(block_sig, bytes):
              block_sig = base64.b64encode(block_sig).decode("utf-8")
            block["signature"] = block_sig
          content_list.append(block)
      if isinstance(final_content, list):
        content_list.extend(final_content)
      elif final_content:
        content_list.append(_TextContentObject(type="text", text=final_content))
      # Dropping another provider's envelope can leave a whole turn empty.
      # Such a turn carried nothing before envelopes existed either, so keep
      # it out of the request instead of sending an empty assistant message.
      # Only the envelope check is ours; other empty turns are sent as before.
      if (
          not content_list
          and not tool_calls
          and any(
              _decode_reasoning_details_envelope(part.thought_signature)
              for part in aggregated_parts
          )
      ):
        return None
      return _assistant_message(
          content=content_list or None,
          tool_calls=tool_calls or None,
      )

    # OpenRouter-style providers require the opaque reasoning_details array to
    # be replayed unchanged on the assistant message; the docs say the blocks
    # must match the outputs the model produced during the original request, so
    # the stored envelope replaces the plain reasoning_content string. LiteLLM's
    # OpenRouter adapter forwards the field to the provider as-is. Other
    # providers reject the field, so it is only sent while the request still
    # targets the same OpenRouter model; otherwise the plain reasoning text is
    # replayed instead.
    reasoning_details = _extract_replayable_reasoning_details(
        reasoning_parts, model, custom_llm_provider
    )
    if reasoning_details is not None:
      return _assistant_message(
          content=final_content,
          tool_calls=tool_calls or None,
          reasoning_details=reasoning_details,
      )

    reasoning_content = _merge_reasoning_texts(reasoning_parts)
    if (
        not final_content
        and not tool_calls
        and not reasoning_content
        and any(
            _decode_reasoning_details_envelope(part.thought_signature)
            for part in reasoning_parts
        )
    ):
      # Only an ineligible envelope was carried on this turn. Without the
      # envelope there is no assistant message to send.
      return None
    return _assistant_message(
        content=final_content,
        tool_calls=tool_calls or None,
        reasoning_content=reasoning_content or None,
    )


def _ensure_tool_results(
    messages: list[Message],
    model: str,
    *,
    custom_llm_provider: str | None = None,
) -> list[Message]:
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

  healed_messages: list[Message] = []
  pending_tool_call_ids: list[str] = []
  expected_tool_role: Literal["tool", "tool_responses"] = (
      "tool_responses"
      if _is_gemma4_model(model, custom_llm_provider=custom_llm_provider)
      else "tool"
  )

  for message in messages:
    role = message.get("role")

    if pending_tool_call_ids and role != expected_tool_role:
      logger.warning(
          "Missing tool results for tool_call_id(s): %s",
          pending_tool_call_ids,
      )
      healed_messages.extend(
          _tool_message(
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
        _tool_message(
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
    upload_params: dict[str, Any] | None = None,
    is_proxied: bool = False,
) -> _MessageContent:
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

  content_objects: list[_ContentObject] = []
  for part in parts_list:
    if part.text:
      content_objects.append(_TextContentObject(type="text", text=part.text))
    elif (
        part.inline_data
        and part.inline_data.data
        and part.inline_data.mime_type
    ):
      mime_type = _normalize_mime_type(part.inline_data.mime_type)
      if mime_type.startswith("text/"):
        decoded_text = _decode_inline_text_data(part.inline_data.data)
        content_objects.append(
            _TextContentObject(type="text", text=decoded_text)
        )
        continue
      base64_string = base64.b64encode(part.inline_data.data).decode("utf-8")
      if mime_type.startswith("audio/"):
        content_objects.append(
            _AudioContentObject(
                type="input_audio",
                input_audio={
                    "data": base64_string,
                    "format": _audio_format_from_mime_type(mime_type),
                },
            )
        )
        continue
      data_uri = f"data:{mime_type};base64,{base64_string}"
      # LiteLLM providers extract the MIME type from the data URI; avoid
      # passing a separate `format` field that some backends reject.

      url_content_type = _media_url_content_type(mime_type)
      if url_content_type == "image_url":
        content_objects.append(
            _ImageContentObject(type="image_url", image_url={"url": data_uri})
        )
      elif url_content_type == "video_url":
        content_objects.append(
            _VideoContentObject(type="video_url", video_url={"url": data_uri})
        )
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
          ext = (
              mimetypes.guess_extension(mime_type)
              or _MIME_TYPE_TO_EXTENSION.get(mime_type)
              or ".bin"
          )
          filename = f"document{ext}"
          file_response = await litellm.acreate_file(
              file=(filename, part.inline_data.data, mime_type),
              purpose="assistants",
              custom_llm_provider=upload_provider,
              **(upload_params or {}),
          )
          content_objects.append(
              _FileContentObject(
                  type="file",
                  file={"file_id": file_response.id, "format": mime_type},
              )
          )
        else:
          content_objects.append(
              _FileContentObject(type="file", file={"file_data": data_uri})
          )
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
        content_objects.append(
            _FileContentObject(
                type="file", file={"file_id": part.file_data.file_uri}
            )
        )
        continue

      # Resolve MIME type early: needed before the media-URL shortcut below,
      # which must run before the generic text-fallback check. The raise is
      # deferred until after all early-continue paths so that providers which
      # always fall back to text (anthropic, non-Gemini Vertex AI) are never
      # asked for a MIME type they cannot supply.
      file_mime_type = part.file_data.mime_type
      if not file_mime_type:
        file_mime_type = _infer_mime_type_from_uri(part.file_data.file_uri)
      if not file_mime_type and part.file_data.display_name:
        guessed_mime_type, _ = mimetypes.guess_type(part.file_data.display_name)
        file_mime_type = guessed_mime_type
      if file_mime_type:
        file_mime_type = _normalize_mime_type(file_mime_type)

      # For OpenAI/Azure: HTTP media URLs (image, video, audio) are sent as
      # typed URL blocks and must be handled before the generic text fallback.
      if provider in _FILE_ID_REQUIRED_PROVIDERS and _is_http_url(
          part.file_data.file_uri
      ):
        if file_mime_type:
          url_content_type = _media_url_content_type(file_mime_type)
          if url_content_type == "image_url":
            content_objects.append(
                _ImageContentObject(
                    type="image_url",
                    image_url={"url": part.file_data.file_uri},
                )
            )
            continue
          if url_content_type == "video_url":
            content_objects.append(
                _VideoContentObject(
                    type="video_url",
                    video_url={"url": part.file_data.file_uri},
                )
            )
            continue

      if not _is_file_uri_supported(
          provider,
          model,
          part.file_data.file_uri,
          is_proxied=is_proxied or _is_proxied_model(model),
      ):
        redacted_file_uri = _redact_file_uri_for_log(
            part.file_data.file_uri,
            display_name=part.file_data.display_name,
        )
        raise ValueError(
            f"File URI `{redacted_file_uri}` not supported for provider:"
            f" {provider}."
        )

      # All remaining providers (e.g. Vertex AI + Gemini) require a specific
      # MIME type in the file object. Both a missing type and
      # 'application/octet-stream' cause a downstream ValueError from LiteLLM
      # regardless of whether the value was set explicitly by the caller or
      # arrived via a default fallback; raise early with an actionable message.
      if not file_mime_type or file_mime_type == "application/octet-stream":
        type_label = file_mime_type or "(unknown)"
        redacted_file_uri = _redact_file_uri_for_log(
            part.file_data.file_uri,
            display_name=part.file_data.display_name,
        )
        raise ValueError(
            f"Cannot process file_uri {redacted_file_uri!r}: MIME type"
            f" {type_label!r} is not supported. Please set a specific MIME"
            " type on `file_data.mime_type`."
        )

      file_object: ChatCompletionFileUrlObject = {
          "file_id": part.file_data.file_uri,
      }
      file_object["format"] = file_mime_type
      content_objects.append(_FileContentObject(type="file", file=file_object))

  return content_objects


def _is_ollama_chat_provider(
    model: str | None, custom_llm_provider: str | None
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


_MEDIA_BLOCK_TYPES = frozenset({"image_url", "video_url", "audio_url"})


def _flatten_ollama_content(
    content: OpenAIMessageContent | str | None,
) -> OpenAIMessageContent | str | None:
  """Flattens multipart content to text for ollama_chat compatibility.

  Ollama's chat endpoint rejects arrays for `content` when it is text-only, so
  text parts are joined with newlines and other non-media content falls back to
  a JSON string. Multipart content with media blocks (image_url, video_url,
  audio_url) is returned unchanged so LiteLLM's Ollama handler can convert it
  to the native `images` field instead of silently dropping the media.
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

  if any(
      isinstance(block, dict) and block.get("type") in _MEDIA_BLOCK_TYPES
      for block in blocks
  ):
    return blocks

  text_parts = []
  for block in blocks:
    if isinstance(block, dict) and block.get("type") == "text":
      text_value = block.get("text")
      if isinstance(text_value, str) and text_value:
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
    model: str | None = None,
    custom_llm_provider: str | None = None,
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
) -> ChatCompletionMessageToolCall | None:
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
    except RecursionError:
      # Too deep to encode, and the str() fallback would recurse as well.
      # Leave the text as text.
      return None
    except (TypeError, ValueError):
      arguments_payload = _safe_json_serialize(args)

  call_id = candidate.get("id") or f"adk_tool_call_{uuid.uuid4().hex}"
  call_index = candidate.get("index")
  if isinstance(call_index, int):
    index = call_index

  function = ChatCompletionToolCallFunctionChunk(
      name=name,
      arguments=arguments_payload,
  )

  tool_call = ChatCompletionMessageToolCall(
      type="function",
      id=str(call_id),
      function=function,
      index=index,
  )

  return tool_call


# DeepSeek models may emit tool calls as inline text using proprietary
# special tokens. See https://api-docs.deepseek.com/guides/function_calling
# for the full specification. LiteLLM usually translates these into
# structured `tool_calls` but when it doesn't (intermittent), the raw
# tokens land in the `content` field and must be parsed here.
_DS_TCALLS_BEGIN = "\u003c\uff5ctool\u2581calls\u2581begin\uff5c\u003e"
_DS_TCALLS_END = "\u003c\uff5ctool\u2581calls\u2581end\uff5c\u003e"
_DS_TCALL_BEGIN = "\u003c\uff5ctool\u2581call\u2581begin\uff5c\u003e"
_DS_TCALL_END = "\u003c\uff5ctool\u2581call\u2581end\uff5c\u003e"
_DS_TSEP = "\u003c\uff5ctool\u2581sep\uff5c\u003e"

# Pattern: <｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME \n ARGS <｜tool▁call▁end｜>
_DS_TOOL_CALL_RE = re.compile(
    re.escape(_DS_TCALL_BEGIN)
    + r"function"
    + re.escape(_DS_TSEP)
    + r"([^\n\r]+?)\s*?\n(.*?)"
    + re.escape(_DS_TCALL_END),
    re.DOTALL,
)


def _extract_json_from_deepseek_args(args_text: str) -> str | None:
  """Extracts a JSON string from DeepSeek arguments text.

  Args:
    args_text: Raw text containing the function arguments, possibly
      wrapped in Markdown-style code fences.

  Returns:
    The JSON string, or None if no valid JSON object could be found.
  """
  if not args_text:
    return None
  # Strip optional Markdown code fences (```json ... ``` or ``` ... ```).
  fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", args_text)
  if fence_match:
    candidate = fence_match.group(1).strip()
    try:
      json.loads(candidate)
      return candidate
    except _JSON_DECODE_ERRORS:
      pass
  # Fall back to the first balanced { … } block.
  open_brace = args_text.find("{")
  if open_brace == -1:
    return None
  try:
    candidate, _ = _JSON_DECODER.raw_decode(args_text, open_brace)
    return json.dumps(candidate, ensure_ascii=False)
  except _JSON_DECODE_ERRORS:
    return None


def _parse_deepseek_tool_calls_from_text(
    text_block: str, *, start_index: int = 0
) -> tuple[list[ChatCompletionMessageToolCall], str | None]:
  """Parses DeepSeek proprietary inline tool-call tokens from text.

  When LiteLLM does not translate DeepSeek's special tokens into
  structured ``tool_calls``, the raw tokens appear inside the ``content``
  field.  This function extracts them and returns standard
  ``ChatCompletionMessageToolCall`` objects.

  Token reference
    ``<｜tool▁calls▁begin｜>`` … ``<｜tool▁calls▁end｜>``  → outer wrapper
    ``<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME``  → single call start
    ``<｜tool▁call▁end｜>``                             → single call end

  Args:
    text_block: The raw text that may contain DeepSeek tokens.

  Returns:
    A tuple of ``(tool_calls, remainder)`` where ``remainder`` is the
    original text with all DeepSeek token regions removed.
  """
  _ensure_litellm_imported()

  tool_calls: list[ChatCompletionMessageToolCall] = []
  if not text_block:
    return tool_calls, None

  # Quick guard: only invoke the regex if the outer tokens are present.
  if _DS_TCALLS_BEGIN not in text_block and _DS_TCALL_BEGIN not in text_block:
    return tool_calls, None

  remainder_parts: list[str] = []
  cursor = 0

  # Outer loop — wrapped <｜tool▁calls▁begin｜> blocks and unwrapped
  # <｜tool▁call▁begin｜> tokens may interleave, so process whichever
  # token appears first.
  while True:
    calls_idx = text_block.find(_DS_TCALLS_BEGIN, cursor)
    call_idx = text_block.find(_DS_TCALL_BEGIN, cursor)
    if calls_idx == -1 and call_idx == -1:
      remainder_parts.append(text_block[cursor:])
      break

    if calls_idx != -1 and (call_idx == -1 or calls_idx < call_idx):
      begin_idx = calls_idx
      in_wrapped_block = True
    else:
      begin_idx = call_idx
      in_wrapped_block = False

    # Everything before the token becomes remainder.
    if begin_idx > cursor:
      remainder_parts.append(text_block[cursor:begin_idx])

    if in_wrapped_block:
      end_idx = text_block.find(
          _DS_TCALLS_END, begin_idx + len(_DS_TCALLS_BEGIN)
      )
      if end_idx == -1:
        remainder_parts.append(text_block[begin_idx:])
        break
      block = text_block[begin_idx + len(_DS_TCALLS_BEGIN) : end_idx]
      cursor = end_idx + len(_DS_TCALLS_END)
    else:
      # Unwrapped call token — scan for a matching end token.
      end_idx = text_block.find(_DS_TCALL_END, begin_idx + len(_DS_TCALL_BEGIN))
      if end_idx == -1:
        remainder_parts.append(text_block[begin_idx:])
        break
      block = text_block[begin_idx : end_idx + len(_DS_TCALL_END)]
      cursor = end_idx + len(_DS_TCALL_END)

    # Parse individual tool calls inside the block.
    for match in _DS_TOOL_CALL_RE.finditer(block):
      func_name = match.group(1).strip()
      args_raw = match.group(2).strip()
      args_json = _extract_json_from_deepseek_args(args_raw)
      if not func_name or not args_json:
        continue
      tool_call = _build_tool_call_from_json_dict(
          {"name": func_name, "arguments": args_json},
          index=start_index + len(tool_calls),
      )
      if tool_call:
        tool_calls.append(tool_call)

  remainder = "".join(p for p in remainder_parts if p).strip()
  return tool_calls, remainder or None


_TOOL_CALL_OPEN = "<tool_call>"
_TOOL_CALL_CLOSE = "</tool_call>"
# As in CommonMark, a fence opens and closes only at a line start, and a
# backtick fence's info string cannot contain a backtick.
_FENCE_OPEN_RE = re.compile(r" {0,3}(`{3,}(?=[^`\n]*$)|~{3,})", re.MULTILINE)
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*\r?$", re.MULTILINE)
_CALL_BLOCK_ENDS = {
    _TOOL_CALL_OPEN: _TOOL_CALL_CLOSE,
    _DS_TCALLS_BEGIN: _DS_TCALLS_END,
    _DS_TCALL_BEGIN: _DS_TCALL_END,
}
_CALL_BLOCK_PATTERN = "|".join(re.escape(token) for token in _CALL_BLOCK_ENDS)
_CALL_BLOCK_RE = re.compile(_CALL_BLOCK_PATTERN)
_CODE_SCAN_RE = re.compile(rf"{_CALL_BLOCK_PATTERN}|<think>|`+|~{{3,}}")
_INLINE_CODE_SCAN_RE = re.compile(rf"{_CALL_BLOCK_PATTERN}|`+")
# Inline code may wrap lines but ends with its paragraph: at a blank line or a
# fence.
_PARAGRAPH_END_RE = re.compile(r"\n(?=[ \t]*\r?(?:\n|$)| {0,3}(?:```|~~~))")
_CODE_INDENT_RE = re.compile(r" {4}| {0,3}\t")
_ATX_HEADING_RE = re.compile(r" {0,3}#{1,6}(?:[ \t]|\r?$)")
# An indented code block cannot interrupt a paragraph, so it starts at the text
# start or after a blank line, an ATX heading or a fence line, and runs over
# indented and blank lines.
_INDENTED_CODE_RE = re.compile(
    r"(?:\A|^(?:[ \t]*| {0,3}(?:#{1,6}(?:[ \t].*)?|`{3,}[ \t]*|~{3,}[ \t]*))"
    r"\r?\n)((?: {4}| {0,3}\t).*(?:\n(?:[ \t]*\r?$|(?: {4}| {0,3}\t).*))*)",
    re.MULTILINE,
)
_LEADING_CALL_PREFIX_RE = re.compile(r"(?:<\|python_tag\|>|\[TOOL_CALLS\])?\s*")
_THINK_TAG_RE = re.compile(r"</?think>")
_BACKTICK_RUN_RE = re.compile(r"`+")
# A model may fence the JSON inside a `<tool_call>` tag.
_TAG_PAYLOAD_FENCE_RE = re.compile(
    r"(`{3,}|~{3,})[ \t]*(?:json)?[ \t]*\r?\n", re.IGNORECASE
)


def _skip_whitespace(text: str, pos: int) -> int:
  while pos < len(text) and text[pos].isspace():
    pos += 1
  return pos


def _decode_tool_calls(
    text: str,
    pos: int,
    *,
    start_index: int = 0,
    indented_code: Sequence[tuple[int, int]] = (),
) -> tuple[list[ChatCompletionMessageToolCall], int]:
  """Decodes consecutive JSON tool calls, or arrays of them, from `pos`."""
  tool_calls: list[ChatCompletionMessageToolCall] = []
  while (
      text.startswith(("{", "["), pos)
      and _span_end_at(indented_code, pos) is None
  ):
    try:
      candidate, end = _JSON_DECODER.raw_decode(text, pos)
    except _JSON_DECODE_ERRORS:
      break
    candidates = candidate if isinstance(candidate, list) else [candidate]
    calls = [
        call
        for i, item in enumerate(candidates)
        if (
            call := _build_tool_call_from_json_dict(
                item, index=start_index + len(tool_calls) + i
            )
        )
    ]
    if not calls or len(calls) != len(candidates):
      break
    tool_calls.extend(calls)
    pos = _skip_whitespace(text, end)
  return tool_calls, pos


def _match_tool_call_tag(
    text: str, pos: int, *, start_index: int = 0
) -> tuple[list[ChatCompletionMessageToolCall], int] | None:
  """Returns the calls in the `<tool_call>` block at `pos` and its end."""
  start = _skip_whitespace(text, pos + len(_TOOL_CALL_OPEN))
  fence = _TAG_PAYLOAD_FENCE_RE.match(text, start)
  if fence:
    start = _skip_whitespace(text, fence.end())
  tool_calls, end = _decode_tool_calls(text, start, start_index=start_index)
  if fence:
    if not text.startswith(fence.group(1), end):
      return None
    end = _skip_whitespace(text, end + len(fence.group(1)))
  if not tool_calls or not text.startswith(_TOOL_CALL_CLOSE, end):
    return None
  return tool_calls, end + len(_TOOL_CALL_CLOSE)


def _call_block_end(text: str, start: int, token: str) -> int | None:
  """Returns the end of the complete call block `token` opens at `start`."""
  if token == _TOOL_CALL_OPEN:
    tag = _match_tool_call_tag(text, start)
    return tag[1] if tag else None
  end_token = _CALL_BLOCK_ENDS[token]
  end = text.find(end_token, start + len(token))
  if end == -1:
    return None
  # A begin token with another one before its end is a lone quoted token, not
  # the start of a block.
  inner = start + len(token)
  if text.find(token, inner, end) != -1 or (
      text.find(_DS_TCALLS_BEGIN, inner, end) != -1
  ):
    return None
  # As for `<tool_call>`, only a block that parses as a call is one.
  block_end = end + len(end_token)
  ds_calls, ds_remainder = _parse_deepseek_tool_calls_from_text(
      text[start:block_end]
  )
  return block_end if ds_calls and ds_remainder is None else None


def _find_think_close(text: str, pos: int) -> int | None:
  """Returns the end of the `</think>` closing a block at `pos`, if any.

  A `</think>` inside a call block's arguments does not close it.
  """
  scan_pos = pos
  while (close := text.find("</think>", scan_pos)) != -1:
    while call := _CALL_BLOCK_RE.search(text, scan_pos, close):
      block_end = _call_block_end(text, call.start(), call.group())
      scan_pos = block_end or call.end()
      if block_end is not None and block_end > close:
        break
    else:
      return close + len("</think>")
  return None


def _call_block_spans(text: str) -> list[tuple[int, int]]:
  """Returns the complete `<tool_call>` and DeepSeek call blocks in `text`."""
  spans: list[tuple[int, int]] = []
  pos = 0
  while call := _CALL_BLOCK_RE.search(text, pos):
    block_end = _call_block_end(text, call.start(), call.group())
    if block_end is not None:
      spans.append((call.start(), block_end))
    pos = block_end or call.end()
  return spans


def _indented_code_spans(
    text: str, opaque: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
  """Returns indented code blocks, reading each sorted `opaque` span as a word.

  A blank line, heading or indented line inside an opaque span then cannot
  start or extend an indented code block.
  """
  parts: list[str] = []
  prev = 0
  for start, end in opaque:
    if end <= prev:
      continue
    start = max(start, prev)
    parts.append(text[prev:start])
    # As in `_StreamTextTracker._close_think`, a multi-line span ends the line
    # it opens on and starts the line it closes on. A call block opening on an
    # indented line, or a `<think>` block opening and closing on indented
    # lines, stays one indented line, so it cannot end indented code.
    line_start = text.rfind("\n", 0, start) + 1
    close_line_start = text.rfind("\n", start, end) + 1
    if "\n" in text[start:end] and (
        not _CODE_INDENT_RE.match(text, line_start)
        or (
            text.startswith("<think>", start)
            and not _CODE_INDENT_RE.match(text, close_line_start)
        )
    ):
      parts.append("x\n" + "x" * (end - start - 2))
    else:
      parts.append("x" * (end - start))
    prev = end
  parts.append(text[prev:])
  return [m.span(1) for m in _INDENTED_CODE_RE.finditer("".join(parts))]


def _span_end_at(spans: Sequence[tuple[int, int]], pos: int) -> int | None:
  """Returns the end of the span holding `pos` in sorted, disjoint `spans`."""
  i = bisect.bisect_right(spans, pos, key=lambda span: span[0]) - 1
  if i >= 0 and pos < spans[i][1]:
    return spans[i][1]
  return None


def _open_inline_ticks(ticks: int, line: str) -> int:
  """Returns the backtick run length of inline code open after `line`."""
  for run in _BACKTICK_RUN_RE.finditer(line):
    if ticks:
      if len(run.group()) == ticks:
        ticks = 0
      continue
    escape_start = run.start()
    while escape_start and line[escape_start - 1] == "\\":
      escape_start -= 1
    ticks = len(run.group()) - (run.start() - escape_start) % 2
  return ticks


def _markdown_code_spans(
    text: str,
    *,
    start_pos: int = 0,
    opaque: Sequence[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
  """Returns the closed Markdown code fences and spans and indented code.

  A fence, backtick run or `<think>` tag that is never closed is plain text, so
  a tool call after it still parses. A `<tool_call>` or DeepSeek block is
  skipped whole, so a backtick inside its arguments cannot open or close code. A
  closed `<think>` block is reasoning, so it counts as code too. Complete call
  blocks and closed `<think>` blocks are also read as one word when finding
  indented code, so a heading or blank line inside one cannot start it.

  This is not a full CommonMark parser. Blocks start only at columns 0-3 with
  no container prefix, so these still read as text: indented code right after
  a setext heading underline or a thematic break, a fence or indented code
  inside a blockquote, and a fence indented four or more spaces in a list item.
  Scanning begins at `start_pos`, and the text before it is read as one word.
  `opaque` is for the recursive calls: the sorted spans already known to be
  read as one word.
  """
  if opaque is None:
    prefix = [(0, start_pos)] if start_pos else []
    call_blocks = sorted(prefix + _call_block_spans(text))
    first_pass = _markdown_code_spans(
        text, start_pos=start_pos, opaque=call_blocks
    )
    # Only now are the closed `<think>` blocks known, so scan again with them.
    think_blocks = [
        span for span in first_pass if text.startswith("<think>", span[0])
    ]
    if not think_blocks:
      return first_pass
    return _markdown_code_spans(
        text,
        start_pos=start_pos,
        opaque=sorted(call_blocks + think_blocks),
    )
  indented = [
      span for span in _indented_code_spans(text, opaque) if span[1] > start_pos
  ]
  spans: list[tuple[int, int]] = []
  pos = start_pos
  paragraph_end_pos = -1
  think_unclosed = False
  # Per fence character, the shortest opener already found to never close: no
  # later opener at least that long can close either.
  unclosed_fence_len: dict[str, int] = {}
  while match := _CODE_SCAN_RE.search(text, pos):
    start, run = match.start(), match.group()
    pos = match.end()
    end: int | None = None
    # A `<think>` tag opens reasoning even on an indented line.
    if run == "<think>":
      think_close = None if think_unclosed else _find_think_close(text, pos)
      if think_close is None:
        think_unclosed = True
        continue
      spans.append((start, think_close))
      pos = think_close
      continue
    block_end = _span_end_at(indented, start)
    if block_end is not None:
      spans.append((start, block_end))
      pos = block_end
      continue
    if run in _CALL_BLOCK_ENDS:
      pos = _call_block_end(text, start, run) or pos
      continue
    fence = _FENCE_OPEN_RE.match(text, text.rfind("\n", 0, start) + 1)
    if fence and fence.start(1) == start:
      if len(run) >= unclosed_fence_len.get(run[0], len(run) + 1):
        continue
      scan_pos = pos
      while close := _FENCE_CLOSE_RE.search(text, scan_pos):
        while call := _CALL_BLOCK_RE.search(text, scan_pos, close.start()):
          call_end = _call_block_end(text, call.start(), call.group())
          scan_pos = call_end or call.end()
          if call_end is not None and call_end > close.start():
            break
        else:
          if close.group(1)[0] == run[0] and len(close.group(1)) >= len(run):
            end = close.end()
            break
          scan_pos = close.end()
      if end is None:
        unclosed_fence_len[run[0]] = len(run)
    elif run[0] == "`":
      escape_start = start
      while escape_start and text[escape_start - 1] == "\\":
        escape_start -= 1
      if (start - escape_start) % 2:
        # A backslash-escaped backtick is literal, as in CommonMark.
        start, run = start + 1, run[1:]
        if not run:
          continue
      # Reuse the paragraph end while still inside that paragraph, so many
      # code spans in one paragraph do not each search to its end.
      if pos > paragraph_end_pos:
        paragraph_end = _PARAGRAPH_END_RE.search(text, pos)
        paragraph_end_pos = (
            paragraph_end.start() if paragraph_end else len(text)
        )
      scan_pos = pos
      while inner := _INLINE_CODE_SCAN_RE.search(
          text, scan_pos, paragraph_end_pos
      ):
        if inner.group() in _CALL_BLOCK_ENDS:
          scan_pos = (
              _call_block_end(text, inner.start(), inner.group()) or inner.end()
          )
          # A blank line or fence inside a call block does not end the
          # paragraph.
          if paragraph_end_pos < scan_pos:
            paragraph_end = _PARAGRAPH_END_RE.search(text, scan_pos)
            paragraph_end_pos = (
                paragraph_end.start() if paragraph_end else len(text)
            )
        elif inner.group() == run:
          end = inner.end()
          break
        else:
          scan_pos = inner.end()
    if end is not None:
      spans.append((start, end))
      pos = end
  return spans


def _next_fence(fence: str, line: str) -> str:
  """Returns the Markdown fence open after `line`, given the one open before."""
  if not fence:
    match = _FENCE_OPEN_RE.match(line)
    return match.group(1) if match else ""
  close = _FENCE_CLOSE_RE.fullmatch(line)
  if (
      close
      and close.group(1)[0] == fence[0]
      and len(close.group(1)) >= len(fence)
  ):
    return ""
  return fence


class _StreamTextTracker:
  """Tracks streamed text for prose, open Markdown code and `<think>` blocks.

  This only gates the `partial=True` chunks, whose calls never run; the final
  response re-parses the whole text. So unlike `_markdown_code_spans`, it does
  not skip call blocks: a fence or `<think>` tag inside a call's arguments or
  sharing a `<tool_call>` line can briefly hold back or show a partial call
  that the final response does not.
  """

  def __init__(self) -> None:
    self.reset()

  def reset(self) -> None:
    self.has_non_whitespace = False
    self._fence = ""
    self._line_parts: list[str] = []
    self._line_head = ""
    self._line_has_text = False
    self._line_start_ticks = 0
    self._paragraph_has_code_mark = False
    self._indented_code_may_follow = True
    self.in_think = False
    self._think_parts: list[str] = []
    self._think_tail = ""
    # Line offsets of `<think>` tags read as inline code before the code
    # span is known to close, and whether one may have opened a block.
    self._maybe_think_offsets: list[int] = []
    self._maybe_in_think = False

  @property
  def in_code(self) -> bool:
    # A backtick or tilde may open inline code that a later delta closes, so
    # the rest of its paragraph counts as code.
    if self._fence or self._paragraph_has_code_mark:
      return True
    return (
        self._indented_code_may_follow
        and bool(self._line_head)
        and (
            not self._line_head.strip()
            or bool(_CODE_INDENT_RE.match(self._line_head))
        )
    )

  def in_think_for(self, text: str) -> bool:
    """Returns whether `text`, fed next, may hold part of a `<think>` block."""
    return (
        self.in_think
        or self._maybe_in_think
        or bool(_THINK_TAG_RE.search(self._think_tail + text))
    )

  def completes_line(self, text: str) -> bool:
    """Returns whether `text` ends a begun line, which can decide its code."""
    return self._line_has_text and "\n" in text

  def feed(self, text: str) -> None:
    if text.strip():
      self.has_non_whitespace = True
    # Keep a tag's head so a tag split across deltas is still seen; a tag
    # wholly inside it was handled with the previous delta.
    window = self._think_tail + text
    offset = len(self._think_tail)
    pos = 0
    for tag in _THINK_TAG_RE.finditer(window):
      if tag.end() <= offset:
        continue
      tag_start = max(tag.start() - offset, pos)
      tag_end = tag.end() - offset
      if self.in_think:
        self._think_parts.append(text[pos:tag_start])
        if tag.group() == "</think>":
          self._close_think()
        if self.in_think:
          self._think_parts.append(text[tag_start:tag_end])
      else:
        self._feed_markdown(text[pos:tag_start])
        # As in `_markdown_code_spans`, a `<think>` tag in code is text, and
        # Markdown inside a `<think>` block neither opens nor closes code.
        line = "".join(self._line_parts)
        if tag.group() == "<think>" and not self._fence:
          if _open_inline_ticks(self._line_start_ticks, line):
            self._maybe_think_offsets.append(
                len(line) + min(0, tag.start() - offset)
            )
          else:
            self.in_think = True
            self._think_parts.clear()
            self._feed_markdown("<think>")
        if not self.in_think:
          self._feed_markdown(text[tag_start:tag_end])
      pos = tag_end
    if self.in_think:
      self._think_parts.append(text[pos:])
    else:
      self._feed_markdown(text[pos:])
    self._think_tail = window[-len("</think") :]

  def _close_think(self) -> None:
    """Closes the `<think>` block unless its `</think>` may be in a call."""
    body = "".join(self._think_parts)
    scan_pos = 0
    while call := _CALL_BLOCK_RE.search(body, scan_pos):
      block_end = _call_block_end(body, call.start(), call.group())
      if (
          block_end is None
          and body.find(_CALL_BLOCK_ENDS[call.group()], call.end()) == -1
      ):
        return
      scan_pos = block_end or call.end()
    self.in_think = False
    # The block's lines are opaque text: the line it opened on ends at its
    # first newline, and the line after its last newline starts with it. As in
    # `_indented_code_spans`, a block opening and closing on indented lines
    # keeps the closing line indented.
    if "\n" not in body:
      self._feed_markdown("</think>")
    elif _CODE_INDENT_RE.match(
        "".join(self._line_parts)
    ) and _CODE_INDENT_RE.match(body, body.rfind("\n") + 1):
      self._feed_markdown("\n    </think>")
    else:
      self._feed_markdown("\n</think>")

  def _feed_markdown(self, text: str) -> None:
    *lines, tail = text.split("\n")
    for line in lines:
      self._line_parts.append(line)
      line = "".join(self._line_parts)
      self._line_parts.clear()
      self._line_head = ""
      self._line_has_text = False
      if self._maybe_think_offsets:
        # Each such tag must sit in an inline code span that closes on its
        # own line; otherwise it may open a block, so later calls wait for
        # the end. Indentation is dropped, since the line may not be code.
        text_start = len(line) - len(line.lstrip())
        spans = _markdown_code_spans(line[text_start:])
        if not all(
            any(s < tag_pos - text_start < e for s, e in spans)
            for tag_pos in self._maybe_think_offsets
        ):
          self._maybe_in_think = True
        self._maybe_think_offsets.clear()
      fence = _next_fence(self._fence, line)
      if fence or self._fence or not line.strip():
        self._paragraph_has_code_mark = False
        self._line_start_ticks = 0
      else:
        if "`" in line or "~" in line:
          self._paragraph_has_code_mark = True
        self._line_start_ticks = _open_inline_ticks(
            self._line_start_ticks, line
        )
      if fence or self._fence:
        # Indented code may follow a closing fence line, not an opening one.
        self._indented_code_may_follow = not fence
      elif line.strip():
        self._indented_code_may_follow = bool(_ATX_HEADING_RE.match(line)) or (
            self._indented_code_may_follow and bool(_CODE_INDENT_RE.match(line))
        )
      else:
        self._indented_code_may_follow = True
      self._fence = fence
    self._line_parts.append(tail)
    self._line_head = (self._line_head + tail[:4])[:4]
    self._line_has_text = self._line_has_text or bool(tail.strip())
    if "`" in tail or "~" in tail:
      self._paragraph_has_code_mark = True


def _parse_tool_calls_from_text(
    text_block: str,
    *,
    allow_bare_json: bool = True,
) -> tuple[list[ChatCompletionMessageToolCall], str | None]:
  """Extracts inline JSON tool calls from LiteLLM text responses."""
  tool_calls: list[ChatCompletionMessageToolCall] = []
  if not text_block:
    return tool_calls, None

  _ensure_litellm_imported()

  # DeepSeek and `<tool_call>` blocks may mix, so find both in one pass over the
  # whole text: working out code spans again on text with blocks removed could
  # pair backticks the removed blocks kept apart. The spans are only needed
  # for a block after the opening run of calls, so they are found once, then.
  code_spans: list[tuple[int, int]] | None = None
  code_start = 0
  # Bare JSON only counts in the run of calls the text opens with, after
  # optional `<think>` blocks or a `<|python_tag|>`, `[TOOL_CALLS]` or unclosed
  # `<tool_call>` prefix; bare JSON after prose or inside Markdown code is
  # quoted text, not a tool call. Leading `<think>` blocks are reasoning, so no
  # call inside them runs; one that never closes is plain text, as an unclosed
  # fence is.
  pos = _skip_whitespace(text_block, 0)
  think_blocks: list[tuple[int, int]] = []
  while text_block.startswith("<think>", pos) and (
      think_close := _find_think_close(text_block, pos + len("<think>"))
  ):
    think_blocks.append((pos, think_close))
    pos = _skip_whitespace(text_block, think_close)
  prefix = _LEADING_CALL_PREFIX_RE.match(text_block, pos)
  run_pos = (prefix.end() if prefix else pos) if allow_bare_json else -1
  call_blocks = _call_block_spans(text_block) if allow_bare_json else []
  indented_code = (
      _indented_code_spans(text_block, sorted(think_blocks + call_blocks))
      if allow_bare_json
      else []
  )
  remainder_parts: list[str] = []
  cursor = 0
  while True:
    if pos == run_pos:
      json_calls, end = _decode_tool_calls(
          text_block,
          pos,
          start_index=len(tool_calls),
          indented_code=indented_code,
      )
      if json_calls:
        # A backtick, `<think>` tag, blank line or indented line in the
        # arguments is not Markdown, so work out code from after the calls,
        # reading all before them as one word. JSON holds no heading or fence
        # line, so its blank and indented lines only change the indented code
        # after it when that code already runs on past it.
        json_end = len(text_block[:end].rstrip())
        multi_line = "\n" in text_block[pos:json_end]
        if multi_line and _span_end_at(indented_code, end) is not None:
          indented_code = _indented_code_spans(
              text_block, sorted([(0, json_end)] + call_blocks)
          )
        if multi_line or _CODE_SCAN_RE.search(text_block, pos, json_end):
          code_start = json_end
        remainder_parts.append(text_block[cursor:pos])
        tool_calls.extend(json_calls)
        cursor = pos = run_pos = end
        continue
    match = _CALL_BLOCK_RE.search(
        text_block, pos, run_pos if pos < run_pos else len(text_block)
    )
    if not match:
      if pos >= run_pos:
        break
      pos = run_pos
      continue
    start, token = match.start(), match.group()
    # A block opening the run follows only whitespace after the calls before
    # it, so only indented code can hold it.
    if start == run_pos:
      span_end = _span_end_at(indented_code, start)
    else:
      if code_spans is None:
        code_spans = _markdown_code_spans(text_block, start_pos=code_start)
      span_end = _span_end_at(code_spans, start)
    if span_end is not None:
      pos = span_end
      continue
    found = None
    if token == _TOOL_CALL_OPEN:
      found = _match_tool_call_tag(
          text_block, start, start_index=len(tool_calls)
      )
    elif (block_end := _call_block_end(text_block, start, token)) is not None:
      ds_calls, _ = _parse_deepseek_tool_calls_from_text(
          text_block[start:block_end], start_index=len(tool_calls)
      )
      found = (ds_calls, block_end) if ds_calls else None
    if found is None:
      # A `<tool_call>` opening the run that never closes (a truncated
      # response) still opens it.
      if token == _TOOL_CALL_OPEN and start == run_pos:
        pos = run_pos = _skip_whitespace(text_block, match.end())
      else:
        pos = match.end()
      continue
    block_calls, end = found
    remainder_parts.append(text_block[cursor:start])
    tool_calls.extend(block_calls)
    cursor = pos = end
    if start == run_pos:
      pos = run_pos = _skip_whitespace(text_block, end)
  remainder_parts.append(text_block[cursor:])
  return tool_calls, "".join(remainder_parts).strip() or None


def _split_message_content_and_tool_calls(
    message: Message,
    *,
    parse_inline_tool_calls: bool = True,
    allow_bare_json: bool = True,
) -> tuple[OpenAIMessageContent | None, list[ChatCompletionMessageToolCall]]:
  """Returns message content and tool calls, parsing inline JSON when needed."""
  existing_tool_calls = message.get("tool_calls") or []
  normalized_tool_calls = (
      list(existing_tool_calls) if existing_tool_calls else []
  )
  content = message.get("content")

  # LiteLLM responses either provide structured tool_calls or inline JSON, not
  # both. When tool_calls are present we trust them and skip the fallback parser.
  if (
      normalized_tool_calls
      or not isinstance(content, str)
      or not parse_inline_tool_calls
  ):
    return content, normalized_tool_calls

  fallback_tool_calls, remainder = _parse_tool_calls_from_text(
      content, allow_bare_json=allow_bare_json
  )
  if fallback_tool_calls:
    return remainder, fallback_tool_calls

  return content, []


def _to_litellm_role(role: str | None) -> Literal["user", "assistant"]:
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


def _schema_to_dict(schema: types.Schema | dict[str, Any]) -> dict[str, Any]:
  """Recursively converts a schema object or dict to a pure-python dict.

  Args:
    schema: The schema to convert.

  Returns:
    The dictionary representation of the schema.
  """
  if isinstance(schema, types.Schema):
    schema_dict = schema.model_dump(by_alias=True, exclude_none=True)
  else:
    schema_dict = dict(schema)
  enum_values = schema_dict.get("enum")
  if isinstance(enum_values, (list, tuple)):
    schema_dict["enum"] = [value for value in enum_values if value is not None]

  if "type" in schema_dict and schema_dict["type"] is not None:
    t = schema_dict["type"]
    if isinstance(t, types.Type):
      schema_dict["type"] = (
          t.value.lower() if isinstance(t.value, str) else str(t.value).lower()
      )
    elif isinstance(t, str):
      schema_dict["type"] = t.lower()
    elif isinstance(t, (list, tuple)):
      schema_dict["type"] = [
          item.value.lower()
          if isinstance(item, types.Type)
          else (item.lower() if isinstance(item, str) else item)
          for item in t
      ]
    else:
      schema_dict["type"] = str(t).lower()

  if "items" in schema_dict:
    items = schema_dict["items"]
    schema_dict["items"] = (
        _schema_to_dict(items)
        if isinstance(items, (types.Schema, dict))
        else items
    )

  # `model_dump()` spells these with pydantic field names (`any_of`,
  # `min_items`, ...), but every downstream JSON Schema consumer reads the
  # camelCase alias, so an un-renamed union is silently dropped and the
  # argument reaches the model as a bare `{"type": "object"}`. `by_alias=True`
  # renames all nine; the recursion below also lowercases nested types.
  any_of = schema_dict.get("anyOf")
  if any_of is None:
    any_of = schema_dict.pop("any_of", None)
  else:
    schema_dict.pop("any_of", None)
  if any_of is not None:
    schema_dict["anyOf"] = [
        _schema_to_dict(item)
        if isinstance(item, (types.Schema, dict))
        else item
        for item in any_of
    ]

  if "properties" in schema_dict:
    new_props = {}
    for key, value in schema_dict["properties"].items():
      if isinstance(value, (types.Schema, dict)):
        new_props[key] = _schema_to_dict(value)
      else:
        new_props[key] = value
    schema_dict["properties"] = new_props

  # Reconcile pydantic field names (`ref`, `defs`, `additional_properties`) with
  # standard JSON Schema keywords (`$ref`, `$defs`, `additionalProperties`),
  # letting the standard JSON Schema keyword take precedence on collision.
  # `_schema_to_dict` also serves the `parameters` path, so this recursion
  # applies there too.
  ref = schema_dict.get("$ref")
  if ref is None:
    ref = schema_dict.pop("ref", None)
  else:
    schema_dict.pop("ref", None)
  if ref is not None:
    if isinstance(ref, str):
      if ref.startswith("#/defs/"):
        ref = f"#/$defs/{ref[len('#/defs/'):]}"
      elif ref == "#/defs":
        ref = "#/$defs"
    schema_dict["$ref"] = ref

  defs = schema_dict.pop("defs", None)
  if defs is not None:
    if "$defs" not in schema_dict or schema_dict["$defs"] is None:
      schema_dict["$defs"] = defs
    elif isinstance(schema_dict["$defs"], dict) and isinstance(defs, dict):
      schema_dict["$defs"] = {**defs, **schema_dict["$defs"]}

  for defs_key in ("$defs", "definitions"):
    if defs_key in schema_dict and isinstance(schema_dict[defs_key], dict):
      new_defs = {}
      for key, value in schema_dict[defs_key].items():
        if isinstance(value, (types.Schema, dict)):
          new_defs[key] = _schema_to_dict(value)
        else:
          new_defs[key] = value
      schema_dict[defs_key] = new_defs

  additional_properties = schema_dict.get("additionalProperties")
  if additional_properties is None:
    additional_properties = schema_dict.pop("additional_properties", None)
  else:
    schema_dict.pop("additional_properties", None)
  if additional_properties is not None:
    schema_dict["additionalProperties"] = (
        _schema_to_dict(additional_properties)
        if isinstance(additional_properties, (types.Schema, dict))
        else additional_properties
    )

  return schema_dict


# Maximum character length for tool description in OpenAI / Azure function
# calling schemas (OpenAI enforces a 1024-character ceiling on description).
_MAX_TOOL_DESCRIPTION_LENGTH = 1024

_SCHEMA_TYPE_TO_LABEL = {
    "object": "a JSON object",
    "array": "a JSON array",
    "string": "a string",
    "number": "a number",
    "integer": "an integer",
    "boolean": "a boolean",
    "null": "a null value",
}


def _append_response_schema_to_description(
    description: str,
    function_declaration: types.FunctionDeclaration,
) -> str:
  """Appends a rendering of the function's output schema to its description.

  OpenAI-compatible chat completions tool definitions have no standard field
  for declaring the schema of a tool's result, so the schema is rendered into
  the tool description, which is forwarded to the model. The description is
  returned unchanged when the function declaration has no output schema, when
  the schema carries no structure beyond its type, or when appending the schema
  would exceed the maximum description length (1024 characters).

  Args:
    description: The original tool description.
    function_declaration: The function declaration to read the output schema
      from. `response_json_schema` takes precedence over `response`.

  Returns:
    The description, with the rendered output schema appended when one exists
    and fits within length limits.
  """
  response_schema: dict[str, Any] | None = None
  if function_declaration.response_json_schema:
    if isinstance(function_declaration.response_json_schema, types.Schema):
      response_schema = _schema_to_dict(
          function_declaration.response_json_schema
      )
    else:
      response_schema = dict(function_declaration.response_json_schema)
  elif function_declaration.response:
    response_schema = _schema_to_dict(function_declaration.response)

  if not response_schema or set(response_schema) <= {"type"}:
    return description

  schema_type = response_schema.get("type")
  if isinstance(schema_type, str):
    schema_type_lower = schema_type.lower()
    if schema_type_lower in _SCHEMA_TYPE_TO_LABEL:
      type_label = _SCHEMA_TYPE_TO_LABEL[schema_type_lower]
    else:
      article = (
          "an" if schema_type_lower and schema_type_lower[0] in "aeiou" else "a"
      )
      type_label = f"{article} {schema_type}"
  else:
    type_label = "a value"

  rendered_schema = json.dumps(
      response_schema, sort_keys=True, separators=(",", ":")
  )
  suffix = f"Returns {type_label} conforming to this schema: {rendered_schema}"
  candidate = f"{description}\n{suffix}" if description else suffix
  if len(candidate) > _MAX_TOOL_DESCRIPTION_LENGTH:
    logger.debug(
        "Omitting output schema for tool %s: rendered description length %d"
        " exceeds limit %d",
        function_declaration.name,
        len(candidate),
        _MAX_TOOL_DESCRIPTION_LENGTH,
    )
    return description
  return candidate


def _function_declaration_to_tool_param(
    function_declaration: types.FunctionDeclaration,
) -> dict[str, Any]:
  """Converts a types.FunctionDeclaration to an openapi spec dictionary.

  Args:
    function_declaration: The function declaration to convert.

  Returns:
    The openapi spec dictionary representation of the function declaration.
  """

  assert function_declaration.name

  if function_declaration.parameters_json_schema:
    parameters = copy.deepcopy(function_declaration.parameters_json_schema)
    lowercase_schema_types(parameters)
  elif function_declaration.parameters:
    parameters = _schema_to_dict(function_declaration.parameters)
    if "type" not in parameters:
      parameters["type"] = "object"
    if "properties" not in parameters:
      parameters["properties"] = {}
  else:
    parameters = {
        "type": "object",
        "properties": {},
    }

  tool_params: dict[str, Any] = {
      "type": "function",
      "function": {
          "name": function_declaration.name,
          "description": _append_response_schema_to_description(
              function_declaration.description or "", function_declaration
          ),
          "parameters": parameters,
      },
  }

  required_fields = (
      function_declaration.parameters.required
      if not function_declaration.parameters_json_schema
      and function_declaration.parameters
      else None
  )
  if (
      required_fields
      and "required" not in tool_params["function"]["parameters"]
  ):
    tool_params["function"]["parameters"]["required"] = required_fields

  return tool_params


def _model_response_to_chunk(
    response: ModelResponse | ModelResponseStream,
    *,
    parse_inline_tool_calls: bool = True,
    allow_bare_json: bool = True,
    request_model: str | None = None,
) -> Generator[
    tuple[
        TextChunk | FunctionChunk | UsageMetadataChunk | ReasoningChunk | None,
        str | None,
    ],
    None,
    None,
]:
  """Converts a litellm message to text, function or usage metadata chunk.

  LiteLLM streaming chunks carry `delta`, while non-streaming chunks carry
  `message`.

  Args:
    response: The response from the model.
  request_model: The model string the request was sent under, stored beside
    the reported model when an alias resolved to another name.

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
        or message.get("thinking_blocks")
        or _extract_reasoning_details(message)
    )

  if isinstance(response, ModelResponseStream):
    message_field = "delta"
  elif isinstance(response, ModelResponse):
    message_field = "message"
  else:
    raise TypeError(
        "Unexpected response type from LiteLLM: %r" % (type(response),)
    )

  # Extra candidates arrive as extra choices, either in the same chunk or in
  # chunks carrying only a non-zero index; only the first candidate is used.
  choices = response.get("choices") or []
  choice = next((c for c in choices if not c.get("index")), None)
  if choice is None:
    yield None, None
  else:
    finish_reason = choice.get("finish_reason")
    if message_field == "delta":
      message = choice.get("delta")
    else:
      message = choice.get("message")

    if message is not None and not _has_meaningful_signal(message):
      message = None

    message_content: OpenAIMessageContent | None = None
    tool_calls: list[ChatCompletionMessageToolCall] = []
    reasoning_parts: list[types.Part] = []

    if message is not None:
      # Both Delta and Message support dict-like .get() access.
      (
          message_content,
          tool_calls,
      ) = _split_message_content_and_tool_calls(
          message,
          parse_inline_tool_calls=parse_inline_tool_calls,
          allow_bare_json=allow_bare_json,
      )
      reasoning_value = _extract_reasoning_value(message)
      if reasoning_value:
        reasoning_parts = _convert_reasoning_value_to_parts(reasoning_value)
      # Some transports forward reasoning_details on stream deltas. Hold
      # this delta's entries with its thought parts; the stream consumer
      # folds the delivered entries before attaching the final envelope.
      reasoning_details = _extract_reasoning_details(message)
      if reasoning_details:
        reasoning_parts = _attach_reasoning_details_envelope(
            reasoning_parts,
            reasoning_details,
            model=getattr(response, "model", None),
            request_model=request_model,
        )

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
          thought_signature = _extract_thought_signature_from_tool_call(
              tool_call
          )

          # Ignore empty chunks that don't carry any information. A chunk
          # with only a signature still counts: the signature belongs to the
          # call another chunk names.
          if not func_name and not func_args and not thought_signature:
            continue

          yield FunctionChunk(
              id=tool_call_id,
              name=func_name,
              args=func_args,
              index=func_index,
              thought_signature=thought_signature,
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
          cache_creation_tokens=_extract_cache_creation_tokens(usage),
      ), None
    except AttributeError as e:
      raise TypeError(
          "Unexpected LiteLLM usage type: %r" % (type(usage),)
      ) from e


def _extract_grounding_metadata(
    response: ModelResponse | ModelResponseStream,
) -> types.GroundingMetadata | None:
  """Pulls Gemini grounding metadata off a LiteLLM response or stream chunk.

  LiteLLM exposes Gemini's grounding metadata on the response/chunk object
  rather than inside the message, so the native Gemini path
  (`candidate.grounding_metadata`) misses it. Mirroring it here lets downstream
  consumers (event.grounding_metadata, after_model_callback, citation
  pipelines, ...) rely on it for both model paths.

  Returns the parsed metadata, or None when it is absent or malformed.
  """
  raw_grounding = getattr(response, "vertex_ai_grounding_metadata", None)
  if not raw_grounding:
    return None
  # LiteLLM may emit a list (one entry per candidate) or a single value.
  if isinstance(raw_grounding, list):
    raw_grounding = raw_grounding[0] if raw_grounding else None
  if isinstance(raw_grounding, types.GroundingMetadata):
    return raw_grounding
  if isinstance(raw_grounding, dict):
    try:
      return types.GroundingMetadata.model_validate(raw_grounding)
    except Exception:  # pragma: no cover
      logger.warning(
          "LiteLlm: vertex_ai_grounding_metadata did not match the"
          " GroundingMetadata schema and was dropped."
      )
  return None


def _model_response_to_generate_content_response(
    response: ModelResponse,
    *,
    request_model: str | None = None,
) -> LlmResponse:
  """Converts a litellm response to LlmResponse. Also adds usage metadata.

  Args:
    response: The model response.
    request_model: The model string the request was sent under, stored beside
      the reported model when an alias resolved to another name.

  Returns:
    The LlmResponse.
  """
  _ensure_litellm_imported()

  message = None
  finish_reason = None
  if (choices := response.get("choices")) and choices:
    if len(choices) > 1:
      logger.error(
          "Multiple choices found in response but only the first one will be"
          " used."
      )
    first_choice = choices[0]
    message = first_choice.get("message", None)
    finish_reason = first_choice.get("finish_reason", None)

  # Handle case where message is None or empty (e.g., when the response contains
  # no text content or tool calls). Create empty LlmResponse instead of raising error.
  if message:
    thought_parts = _convert_reasoning_value_to_parts(
        _extract_reasoning_value(message)
    )
    llm_response = _message_to_generate_content_response(
        message,
        model_version=response.model,
        thought_parts=thought_parts or None,
        request_model=request_model,
    )
  else:
    # Create empty LlmResponse when message is None or empty
    llm_response = LlmResponse(
        content=types.Content(role="model", parts=[]),
        model_version=response.model,
    )

  _stamp_finish_reason(llm_response, finish_reason)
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
    cache_creation = _extract_cache_creation_tokens(usage_dict)
    if cache_creation is not None:
      object.__setattr__(
          llm_response.usage_metadata,
          "cache_creation_input_tokens",
          cache_creation,
      )
    llm_response.cache_creation_token_count = cache_creation

  grounding_metadata = _extract_grounding_metadata(response)
  if grounding_metadata:
    llm_response.grounding_metadata = grounding_metadata

  return llm_response


def _message_to_generate_content_response(
    message: Message,
    *,
    is_partial: bool = False,
    model_version: str | None = None,
    thought_parts: list[types.Part] | None = None,
    request_model: str | None = None,
) -> LlmResponse:
  """Converts a litellm message to LlmResponse.

  Args:
    message: The message to convert.
    is_partial: Whether the message is partial.
    model_version: The model version used to generate the response.
    request_model: The model string the request was sent under, stored beside
      `model_version` when an alias resolved to another name.

  Returns:
    The LlmResponse. A tool call whose arguments are not a valid JSON object is
    left out of the content and reported as MALFORMED_FUNCTION_CALL.
  """
  _ensure_litellm_imported()

  parts: list[types.Part] = []
  if not thought_parts:
    thought_parts = _convert_reasoning_value_to_parts(
        _extract_reasoning_value(message)
    )
  reasoning_details = _extract_reasoning_details(message)
  if reasoning_details:
    thought_parts = _attach_reasoning_details_envelope(
        thought_parts,
        reasoning_details,
        model=model_version,
        request_model=request_model,
    )
  if thought_parts:
    parts.extend(thought_parts)
  message_content, tool_calls = _split_message_content_and_tool_calls(
      message, parse_inline_tool_calls=not is_partial
  )
  if isinstance(message_content, str) and message_content:
    parts.append(types.Part.from_text(text=message_content))

  malformed_tool_calls: list[tuple[str, int]] = []
  if tool_calls:
    for tool_call in tool_calls:
      if tool_call.type == "function":
        thought_signature = _extract_thought_signature_from_tool_call(tool_call)
        try:
          args = _parse_tool_call_arguments(
              tool_call.function.arguments,
              function_name=tool_call.function.name,
          )
        except json.JSONDecodeError:
          args = None
        # Report the condition the way Gemini reports it natively instead of
        # unwinding the invocation, so a retry policy can act on it and any
        # text the model did produce still reaches the caller. Arguments that
        # decode to something other than an object are just as unusable, and
        # would otherwise fail further in, during part validation.
        if not isinstance(args, dict):
          # A provider can hand back a name or a payload that is not the
          # string the OpenAI types promise, so only a string is reported as
          # a name, and only a string has a length to report.
          raw_name = tool_call.function.name
          raw_arguments = tool_call.function.arguments
          malformed_tool_calls.append((
              raw_name
              if isinstance(raw_name, str) and raw_name
              else "<unnamed>",
              len(raw_arguments) if isinstance(raw_arguments, str) else 0,
          ))
          continue
        part = types.Part.from_function_call(
            name=tool_call.function.name,
            args=args,
        )
        function_call = part.function_call
        if function_call is None:
          raise ValueError(
              "Function-call part factory returned no function call"
          )
        # The signature is carried on the part, so strip it back out of the id.
        # Leaving it there appends a few hundred characters of base64 to every
        # consumer of `function_call_id`, and `_content_to_message_param`
        # re-attaches it to the outgoing tool call from `thought_signature`
        # anyway. Only an id whose suffix decodes as a signature is LiteLLM's
        # own; every other id is the provider's and stays opaque.
        call_id, separator, suffix = (tool_call.id or "").partition(
            _THOUGHT_SIGNATURE_SEPARATOR
        )
        function_call.id = (
            call_id
            if separator and _decode_tool_call_id_signature(suffix)
            else tool_call.id
        )
        if thought_signature:
          part.thought_signature = thought_signature
        parts.append(part)

  llm_response = LlmResponse(
      content=types.Content(role="model", parts=parts),
      partial=is_partial,
      model_version=model_version,
  )
  # A partial holds one chunk of a stream, and the finalizer reports the same
  # call again once the whole message is assembled, so only the assembled
  # response is stamped. Stamping a partial too would show a retry policy two
  # failures for one bad tool call.
  if malformed_tool_calls and not is_partial:
    for name, argument_length in malformed_tool_calls:
      # The arguments themselves are never logged: they can be arbitrarily
      # large and may carry user data.
      logger.warning(
          "Discarding tool call %r with unparseable arguments (%d chars).",
          name,
          argument_length,
      )
    llm_response.finish_reason = types.FinishReason.MALFORMED_FUNCTION_CALL
    llm_response.error_code = types.FinishReason.MALFORMED_FUNCTION_CALL
    llm_response.error_message = (
        "Arguments for the following function calls were not a valid JSON"
        " object: "
        + ", ".join(name for name, _ in malformed_tool_calls)
    )
  return llm_response


def _finish_reason_to_error_message(
    finish_reason: types.FinishReason,
) -> str:
  """Returns an error message for non-stop finish reasons."""
  if finish_reason == types.FinishReason.MAX_TOKENS:
    return "Maximum tokens reached"
  return f"Finished with {finish_reason.name}"


def _apply_provider_finish_reason(
    llm_response: LlmResponse,
    provider_finish_reason: types.FinishReason | None,
) -> None:
  """Stamps the provider's finish reason onto an already built response.

  Whether the provider's reason should win at all is decided before this is
  called, with ``_malformed_args_outrank_provider``: a provider does not parse
  the arguments it forwards, so a clean reason from it explains nothing about
  arguments that do not parse.

  Once it does win, a reason of None or ``STOP`` is the whole verdict and
  clears the error outright, a malformed-arguments report included. Any other
  reason keeps that report, since only the message built from the arguments
  names the tool calls that could not be parsed, so that detail is appended
  rather than dropped.
  """
  malformed_args_message = (
      llm_response.error_message
      if llm_response.finish_reason
      == types.FinishReason.MALFORMED_FUNCTION_CALL
      else None
  )
  llm_response.finish_reason = provider_finish_reason
  if (
      provider_finish_reason is None
      or provider_finish_reason == types.FinishReason.STOP
  ):
    # The stamped reason is the whole verdict, so an error left over from the
    # reason it replaced would outlive what it described.
    llm_response.error_code = None
    llm_response.error_message = None
    return
  llm_response.error_code = provider_finish_reason
  llm_response.error_message = _finish_reason_to_error_message(
      provider_finish_reason
  )
  if malformed_args_message:
    llm_response.error_message += ". " + malformed_args_message


def _stamp_finish_reason(
    llm_response: LlmResponse, finish_reason: str | None
) -> None:
  """Stamps the provider's finish reason unless malformed args outrank it."""
  mapped_finish_reason = _map_finish_reason(finish_reason)
  if mapped_finish_reason is None or _malformed_args_outrank_provider(
      response_finish_reason=llm_response.finish_reason,
      provider_finish_reason=mapped_finish_reason,
  ):
    return
  _apply_provider_finish_reason(llm_response, mapped_finish_reason)
  if finish_reason == _STREAM_ENDED_WITHOUT_FINISH_REASON:
    llm_response.error_message = (
        "The stream ended without a finish reason; the response may be"
        " truncated."
    )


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
          response_schema.model_dump(
              by_alias=True, exclude_none=True, mode="json"
          )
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
    lowercase_schema_types(schema_dict)
    enforce_strict_openai_schema(schema_dict)

  return {
      "type": "json_schema",
      "json_schema": {
          "name": schema_name,
          "strict": True,
          "schema": schema_dict,
      },
  }


_ANTHROPIC_MIN_THINKING_BUDGET_TOKENS = 1024
_ANTHROPIC_EFFORT_BUDGETS: dict[str, int] = {
    "minimal": _ANTHROPIC_MIN_THINKING_BUDGET_TOKENS,
    "low": 1024,
    "medium": 2048,
    "high": 4096,
}
_CLAUDE_4_6_SUBSTRINGS = (
    "opus-4-6",
    "opus_4_6",
    "opus-4.6",
    "opus_4.6",
    "sonnet-4-6",
    "sonnet_4_6",
    "sonnet-4.6",
    "sonnet_4.6",
)
_CLAUDE_4_7_SUBSTRINGS = (
    "opus-4-7",
    "opus_4_7",
    "opus-4.7",
    "opus_4.7",
)
_GEMINI_MIN_THINKING_BUDGETS: dict[str, int] = {
    "gemini-2.5-pro": 128,
    "gemini-2.5-flash-lite": 512,
}


def _drop_params_rejected_by_anthropic_thinking(params: dict[str, Any]) -> None:
  """Drops sampling params Anthropic rejects while thinking is enabled."""
  thinking = params.get("thinking")
  if params.get("reasoning_effort") in (None, "none") and not (
      isinstance(thinking, dict)
      and thinking.get("type") in ("enabled", "adaptive")
  ):
    return
  if params.get("temperature") != 1:
    params.pop("temperature", None)
  params.pop("top_k", None)
  top_p = params.get("top_p")
  if top_p is not None and top_p < 0.95:
    params.pop("top_p")


async def _build_completion_inputs(
    llm_request: LlmRequest,
    model: str,
    upload_params: dict[str, Any] | None = None,
    *,
    is_proxied: bool = False,
    custom_llm_provider: str | None = None,
    max_tokens: int | None = None,
    has_constructor_reasoning: bool = False,
) -> tuple[
    list[Message],
    list[dict[str, Any]] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    str | None,
    int | None,
]:
  """Converts an LlmRequest to litellm inputs, generation params, and cache index.

  Args:
    llm_request: The LlmRequest to convert.
    model: The model string to use for determining provider-specific behavior.
    upload_params: Endpoint overrides forwarded to file uploads.
    is_proxied: Whether the request is routed through a LiteLLM Proxy.
    custom_llm_provider: The custom LLM provider if specified.
    max_tokens: Fallback token limit (e.g. from the LiteLlm constructor).
    has_constructor_reasoning: Whether the LiteLlm constructor set `thinking`
      or `reasoning_effort`, which an include_thoughts-only request keeps.

  Returns:
    The litellm inputs (message list, tool dictionary, response format,
    generation params, tool_choice, and message index to cache or ``None``).
  """
  _ensure_litellm_imported()

  # Determine provider for file handling
  provider = _get_provider_from_model(model)

  # 1. Construct messages
  messages: list[Message] = []
  first_transient_message: Message | None = None
  for content in llm_request.contents or []:
    message_param_or_list = await _content_to_message_param(
        content,
        provider=provider,
        model=model,
        upload_params=upload_params,
        is_proxied=is_proxied,
        custom_llm_provider=custom_llm_provider,
    )
    if isinstance(message_param_or_list, list):
      added = message_param_or_list
    elif message_param_or_list:
      added = [message_param_or_list]
    else:
      added = []
    if (
        first_transient_message is None
        and added
        and _is_transient_user_content(llm_request, content)
    ):
      first_transient_message = added[0]
    messages.extend(added)

  system_instruction = extract_system_instruction(llm_request.config)
  if system_instruction:
    messages.insert(
        0,
        ChatCompletionSystemMessage(
            role="system",
            content=system_instruction,
        ),
    )
  messages = _ensure_tool_results(
      messages,
      model,
      custom_llm_provider=custom_llm_provider,
  )
  cache_message_index = _cache_message_index(messages, first_transient_message)

  # 2. Convert tool declarations
  tools: list[dict[str, Any]] | None = None
  if llm_request.config and llm_request.config.tools:
    tools = []
    for tool in llm_request.config.tools:
      if not isinstance(tool, types.Tool):
        continue
      if tool.function_declarations:
        tools.extend(
            _function_declaration_to_tool_param(func_decl)
            for func_decl in tool.function_declarations
        )
      else:
        # Native/built-in tools (e.g. google_search) carry no
        # function_declarations; serialize them as-is so they reach the
        # provider or proxy instead of being silently dropped.
        dumped_tool = tool.model_dump(by_alias=True, exclude_none=True)
        if dumped_tool:
          tools.append(dumped_tool)
    tools = tools or None

  # 3. Handle response format
  response_format: dict[str, Any] | None = None
  if llm_request.config and llm_request.config.response_schema:
    response_format = _to_litellm_response_format(
        llm_request.config.response_schema,
        model=model,
    )

  # 4. Extract generation parameters
  generation_params: dict[str, Any] | None = None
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
        "seed",
        "stop_sequences",
        "presence_penalty",
        "frequency_penalty",
    ):
      if key in config_dict:
        mapped_key = param_mapping.get(key, key)
        generation_params[mapped_key] = config_dict[key]

    thinking_config = config_dict.get("thinking_config") or {}
    stripped_model = _strip_proxy_prefix(model)
    effective_custom_provider = (
        custom_llm_provider
        if custom_llm_provider
        and custom_llm_provider.strip().lower() != _PROXY_PROVIDER
        else None
    )
    if thinking_config and litellm.supports_reasoning(
        model=stripped_model,
        custom_llm_provider=effective_custom_provider,
    ):
      supported_params = (
          litellm.get_supported_openai_params(
              model=stripped_model,
              custom_llm_provider=effective_custom_provider,
          )
          or ()
      )
      try:
        model_info = litellm.get_model_info(
            model=stripped_model,
            custom_llm_provider=effective_custom_provider,
        )
      except Exception:
        model_info = None
      stripped_lower = stripped_model.lower()
      is_anthropic = (
          _is_anthropic_model(model)
          or "claude" in stripped_lower
          or bool(
              effective_custom_provider
              and _is_anthropic_route(effective_custom_provider, model)
          )
          or bool(
              model_info and model_info.get("litellm_provider") == "anthropic"
          )
      )
      is_claude_4_7 = is_anthropic and any(
          sub in stripped_lower for sub in _CLAUDE_4_7_SUBSTRINGS
      )
      is_adaptive_anthropic = is_anthropic and (
          is_claude_4_7
          or any(sub in stripped_lower for sub in _CLAUDE_4_6_SUBSTRINGS)
          or bool(model_info and model_info.get("supports_adaptive_thinking"))
      )
      is_gemini = is_gemini_model(stripped_lower)
      is_gemini_3_or_newer = _is_gemini_3_or_newer(stripped_lower)
      effective_max_tokens = generation_params.get("max_completion_tokens")
      if effective_max_tokens is None:
        effective_max_tokens = max_tokens
      thinking_level = thinking_config.get("thinking_level")
      thinking_budget = thinking_config.get("thinking_budget")
      include_thoughts = thinking_config.get("include_thoughts")
      if thinking_level and thinking_level != "THINKING_LEVEL_UNSPECIFIED":
        effort = str(getattr(thinking_level, "value", thinking_level)).lower()
        if is_anthropic and not is_adaptive_anthropic:
          effort_budget = _ANTHROPIC_EFFORT_BUDGETS.get(effort)
          if (
              effective_max_tokens is not None
              and effective_max_tokens <= _ANTHROPIC_MIN_THINKING_BUDGET_TOKENS
          ):
            pass
          elif effort == "minimal" or (
              effective_max_tokens is not None
              and effort_budget is not None
              and effective_max_tokens <= effort_budget
          ):
            if "thinking" in supported_params:
              budget = (
                  min(effort_budget, effective_max_tokens - 1)
                  if effective_max_tokens is not None
                  and effort_budget is not None
                  else _ANTHROPIC_MIN_THINKING_BUDGET_TOKENS
              )
              generation_params["thinking"] = {
                  "type": "enabled",
                  "budget_tokens": budget,
              }
          elif "reasoning_effort" in supported_params:
            generation_params["reasoning_effort"] = effort
        elif "reasoning_effort" in supported_params and (
            effort != "minimal"
            or "thinking" in supported_params
            or (
                model_info
                and model_info.get("supports_minimal_reasoning_effort")
            )
        ):
          generation_params["reasoning_effort"] = effort
      elif thinking_budget == 0:
        if "thinking" in supported_params and not is_gemini_3_or_newer:
          if is_gemini:
            if "gemini-2.5-pro" not in stripped_lower:
              generation_params["thinking"] = {
                  "type": "enabled",
                  "budget_tokens": 0,
              }
          else:
            generation_params["thinking"] = {"type": "disabled"}
        elif "reasoning_effort" in supported_params and (
            is_gemini_3_or_newer
            or (model_info and model_info.get("supports_none_reasoning_effort"))
        ):
          generation_params["reasoning_effort"] = "none"
      elif thinking_budget and thinking_budget > 0:
        if (
            "thinking" in supported_params
            and not is_gemini_3_or_newer
            and not is_claude_4_7
        ):
          min_budget = 0
          if is_anthropic:
            min_budget = _ANTHROPIC_MIN_THINKING_BUDGET_TOKENS
          elif is_gemini:
            min_budget = next(
                (
                    floor
                    for sub, floor in _GEMINI_MIN_THINKING_BUDGETS.items()
                    if sub in stripped_lower
                ),
                0,
            )
          raw_budget: int = max(min_budget, thinking_budget)
          budget_val: int | None = raw_budget
          if is_anthropic and effective_max_tokens is not None:
            budget_val = (
                min(raw_budget, effective_max_tokens - 1)
                if effective_max_tokens > _ANTHROPIC_MIN_THINKING_BUDGET_TOKENS
                else None
            )
          if budget_val is not None:
            generation_params["thinking"] = {
                "type": "enabled",
                "budget_tokens": budget_val,
            }
        elif "reasoning_effort" in supported_params:
          if thinking_budget <= 1024:
            generation_params["reasoning_effort"] = "low"
          elif thinking_budget <= 2048:
            generation_params["reasoning_effort"] = "medium"
          else:
            generation_params["reasoning_effort"] = "high"

      if (
          "thinking" not in generation_params
          and "reasoning_effort" not in generation_params
          and (
              not thinking_level
              or thinking_level == "THINKING_LEVEL_UNSPECIFIED"
          )
          and (thinking_budget is None or thinking_budget < 0)
          and not has_constructor_reasoning
      ):
        if include_thoughts is True:
          if "thinking" in supported_params and not is_gemini_3_or_newer:
            if is_anthropic:
              if is_claude_4_7:
                generation_params["thinking"] = {"type": "adaptive"}
              elif (
                  effective_max_tokens is None
                  or effective_max_tokens
                  > _ANTHROPIC_MIN_THINKING_BUDGET_TOKENS
              ):
                generation_params["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": _ANTHROPIC_MIN_THINKING_BUDGET_TOKENS,
                }
            else:
              generation_params["thinking"] = {"type": "enabled"}
        elif (
            include_thoughts is False
            and is_gemini
            and "thinking" in supported_params
        ):
          generation_params["thinking"] = {"type": "disabled"}

      if is_anthropic:
        _drop_params_rejected_by_anthropic_thinking(generation_params)

    if not generation_params:
      generation_params = None

  # 5. Extract tool_choice from tool_config
  tool_choice: str | None = None
  if (
      llm_request.config
      and llm_request.config.tool_config
      and llm_request.config.tool_config.function_calling_config
  ):
    mode = llm_request.config.tool_config.function_calling_config.mode
    if mode == types.FunctionCallingConfigMode.ANY:
      tool_choice = "required"
    elif mode == types.FunctionCallingConfigMode.NONE:
      tool_choice = "none"
    # AUTO → None (provider default)

  # Coerce tool_choice to None when there are no tools to choose from.
  # LiteLLM rejects tool_choice="required" (or "none") when tools is falsy.
  if not tools:
    tool_choice = None

  return (
      messages,
      tools,
      response_format,
      generation_params,
      tool_choice,
      cache_message_index,
  )


async def _get_completion_inputs(
    llm_request: LlmRequest,
    model: str,
    upload_params: dict[str, Any] | None = None,
    *,
    is_proxied: bool = False,
    custom_llm_provider: str | None = None,
    max_tokens: int | None = None,
    has_constructor_reasoning: bool = False,
) -> tuple[
    list[Message],
    list[dict[str, Any]] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    str | None,
]:
  """Converts an LlmRequest to litellm inputs and extracts generation params."""
  messages, tools, response_format, generation_params, tool_choice, _ = (
      await _build_completion_inputs(
          llm_request,
          model,
          upload_params=upload_params,
          is_proxied=is_proxied,
          custom_llm_provider=custom_llm_provider,
          max_tokens=max_tokens,
          has_constructor_reasoning=has_constructor_reasoning,
      )
  )
  return messages, tools, response_format, generation_params, tool_choice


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
  if func_decl.response_json_schema:
    return_str = str(func_decl.response_json_schema)
  elif func_decl.response:
    return_str = str(func_decl.response.model_dump(exclude_none=True))
  return f"{func_decl.name}: {param_str} -> {return_str}"


def _build_request_log(req: LlmRequest) -> str:
  """Builds a request log.

  Args:
    req: The request to convert.

  Returns:
    The request log.
  """

  function_decls: list[types.FunctionDeclaration] = [
      func_decl
      for tool in req.config.tools or []
      if isinstance(tool, types.Tool) and tool.function_declarations
      for func_decl in tool.function_declarations
  ]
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
                  i: _EXCLUDED_PART_FIELD
                  for i in range(len(content.parts or []))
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
  lower = _strip_proxy_prefix(model_string.lower())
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
  return _strip_proxy_prefix(model_string).startswith("vertex_ai/")


def _is_litellm_gemini_model(model_string: str) -> bool:
  """Check if the model is a Gemini model accessed via LiteLLM.

  Args:
    model_string: A LiteLLM model string (e.g., "gemini/gemini-2.5-pro" or
      "vertex_ai/gemini-2.5-flash")

  Returns:
    True if it's a Gemini model accessed via LiteLLM, False otherwise
  """
  return _strip_proxy_prefix(model_string).startswith(
      ("gemini/gemini-", "vertex_ai/gemini-")
  )


def _extract_gemini_model_from_litellm(litellm_model: str) -> str:
  """Extract the pure Gemini model name from a LiteLLM model string.

  Args:
    litellm_model: LiteLLM model string like "gemini/gemini-2.5-pro"

  Returns:
    Pure Gemini model name like "gemini-2.5-pro"
  """
  # Remove the proxy routing prefix first so the provider prefix below is the
  # one that actually names the model family.
  litellm_model = _strip_proxy_prefix(litellm_model)
  # Remove LiteLLM provider prefix
  if "/" in litellm_model:
    return litellm_model.split("/", 1)[1]
  return litellm_model


def _warn_gemini_via_litellm(
    model_string: str, completion_args: dict[str, Any] | None = None
) -> None:
  """Warn if Gemini is being used via LiteLLM.

  This function logs a warning suggesting users use Gemini directly rather than
  through LiteLLM for better performance and features.

  Args:
    model_string: The LiteLLM model string to check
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


class _BraceDepthTracker:
  """Streams JSON characters and reports when a top-level object closes.

  Only `{`/`}` are counted; `[`/`]` are ignored. Tool-call arguments per
  the OpenAI/LiteLLM spec are always top-level JSON objects, never arrays,
  so array depth is irrelevant for detecting when the top-level container
  closes. Arrays nested as values (e.g. `{"a": [{"b": 1}]}`) still balance
  correctly because chars inside the array don't change brace depth.
  """

  __slots__ = ("_depth", "_in_string", "_escaped", "_seen_open")

  def __init__(self) -> None:
    self._depth = 0
    self._in_string = False
    self._escaped = False
    self._seen_open = False

  def feed(self, fragment: str) -> bool:
    """Feeds new chars; returns True iff a top-level object just closed."""
    closed = False
    for ch in fragment:
      if self._in_string:
        if self._escaped:
          self._escaped = False
        elif ch == "\\":
          self._escaped = True
        elif ch == '"':
          self._in_string = False
        continue
      if ch == '"':
        self._in_string = True
      elif ch == "{":
        self._depth += 1
        self._seen_open = True
      elif ch == "}":
        if self._depth > 0:
          self._depth -= 1
          if self._depth == 0 and self._seen_open:
            closed = True
            self._seen_open = False
    return closed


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
  be set prior to instantiating this class. Users with custom routing requirements
  can subclass LiteLlm and override capabilities.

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

  # LiteLLMClient has no JSON serializer, so it is excluded from dumps to keep
  # model_dump(mode="json") from raising.
  llm_client: LiteLLMClient = Field(default_factory=LiteLLMClient, exclude=True)
  """The LLM client to use for the model."""

  _additional_args: dict[str, Any] = PrivateAttr(default_factory=dict)
  _cached_capabilities: tuple[tuple[str, Any], LlmCapabilities] | None = (
      PrivateAttr(default=None)
  )

  def __init__(self, model: str, **kwargs: Any) -> None:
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

  @property
  @override
  def capabilities(self) -> LlmCapabilities:
    cache_key = (self.model, self._additional_args.get("custom_llm_provider"))
    if (
        self._cached_capabilities is not None
        and self._cached_capabilities[0] == cache_key
    ):
      return self._cached_capabilities[1]

    resolved = self._resolve_capabilities()
    self._cached_capabilities = (cache_key, resolved)
    return resolved

  def _resolve_capabilities(self) -> LlmCapabilities:
    if not self.model:
      return LlmCapabilities(output_schema_and_tools=False)

    _ensure_litellm_imported()
    stripped_model = _strip_proxy_prefix(self.model)
    custom_llm_provider = self._additional_args.get("custom_llm_provider")
    provider = custom_llm_provider
    if not provider:
      try:
        provider_info = litellm.get_llm_provider(
            stripped_model, custom_llm_provider=custom_llm_provider
        )
        if isinstance(provider_info, (tuple, list)) and len(provider_info) > 1:
          provider = provider_info[1]
        elif isinstance(provider_info, str):
          provider = provider_info
        else:
          logger.debug(
              "Unexpected get_llm_provider return for %s: %r",
              stripped_model,
              provider_info,
          )
          provider = _get_provider_from_model(self.model)
      except Exception as e:
        logger.debug(
            "Failed to resolve LLM provider for %s via litellm: %s",
            stripped_model,
            e,
        )
        provider = _get_provider_from_model(self.model)

    if is_gemini_model(self.model) and (
        not provider or provider.lower() != "vertex_ai"
    ):
      return LlmCapabilities(output_schema_and_tools=False)

    is_native_provider = (
        bool(provider) and provider.lower() in _NATIVE_SCHEMA_PROVIDERS
    )
    if not is_native_provider and (
        (provider and _is_anthropic_route(provider, self.model))
        or ("claude" in stripped_model.lower())
    ):
      return LlmCapabilities(output_schema_and_tools=False)

    try:
      if bool(
          litellm.supports_response_schema(
              model=stripped_model, custom_llm_provider=provider
          )
      ):
        return LlmCapabilities(output_schema_and_tools=True)
    except Exception as e:
      logger.debug(
          "supports_response_schema failed for %s (provider=%s): %s",
          stripped_model,
          provider,
          e,
      )

    if is_native_provider:
      # Custom Azure/OpenAI deployments (e.g. azure/my-deployment) are absent
      # from litellm's static model pricing map and raise exceptions from
      # get_model_info, but should still be treated as supporting schema and
      # tools under native providers.
      try:
        litellm.get_model_info(
            model=stripped_model, custom_llm_provider=provider
        )
      except Exception as e:
        logger.debug(
            "get_model_info failed for native provider %s, model %s: %s",
            provider,
            stripped_model,
            e,
        )
        return LlmCapabilities(output_schema_and_tools=True)

    return LlmCapabilities(output_schema_and_tools=False)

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

    effective_model = llm_request.model or self.model
    custom_llm_provider = self._additional_args.get("custom_llm_provider")
    contents = drop_reasoning_details_carrier_turns(
        llm_request.contents,
        keep_for_replay=lambda turn: bool(
            _extract_replayable_reasoning_details(
                turn.parts or [], effective_model, custom_llm_provider
            )
        ),
    )
    if contents is not llm_request.contents:
      llm_request = llm_request.model_copy(update={"contents": contents})
    self._maybe_append_user_content(llm_request)
    _append_fallback_user_content_if_missing(llm_request)
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(_build_request_log(llm_request))

    constructor_max_tokens = self._additional_args.get("max_completion_tokens")
    if constructor_max_tokens is None:
      constructor_max_tokens = self._additional_args.get("max_tokens")
    (
        messages,
        tools,
        response_format,
        generation_params,
        tool_choice,
        cache_message_index,
    ) = await _build_completion_inputs(
        llm_request,
        effective_model,
        upload_params=_get_upload_params(
            effective_model, self._additional_args
        ),
        is_proxied=_is_proxied_model(effective_model, self._additional_args),
        custom_llm_provider=custom_llm_provider,
        max_tokens=constructor_max_tokens,
        has_constructor_reasoning=(
            self._additional_args.get("thinking") is not None
            or self._additional_args.get("reasoning_effort") is not None
        ),
    )
    normalized_messages = _normalize_ollama_chat_messages(
        messages,
        model=effective_model,
        custom_llm_provider=custom_llm_provider,
    )

    if "functions" in self._additional_args:
      # LiteLLM does not support both tools and functions together.
      tools = None
      # No tools -> a "required"/"none" tool_choice would be rejected.
      tool_choice = None

    completion_args: dict[str, Any] = {
        "model": effective_model,
        "messages": normalized_messages,
        "tools": tools,
        "response_format": response_format,
    }
    completion_args.update(self._additional_args)

    # A caller who named their own injection points at construction has said
    # more about their provider than the app-level config can, so leave those
    # alone.
    cache_config = _prompt_cache.resolve_cache_config(llm_request)
    if (
        cache_config is not None
        and "cache_control_injection_points" not in completion_args
    ):
      completion_args["cache_control_injection_points"] = (
          _cache_control_injection_points(
              cache_config, message_index=cache_message_index
          )
      )

    # merge headers
    if _is_litellm_vertex_model(effective_model) or _is_litellm_gemini_model(
        effective_model
    ):
      completion_args["headers"] = merge_tracking_headers(
          completion_args.get("headers")
      )

    if generation_params:
      if "max_completion_tokens" in generation_params:
        completion_args.pop("max_tokens", None)
      if "thinking" in generation_params:
        completion_args.pop("reasoning_effort", None)
      if "reasoning_effort" in generation_params:
        completion_args.pop("thinking", None)
      completion_args.update(generation_params)

    if (
        _is_anthropic_model(effective_model)
        or "claude" in _strip_proxy_prefix(effective_model).lower()
        or bool(
            custom_llm_provider
            and _is_anthropic_route(custom_llm_provider, effective_model)
        )
    ):
      _drop_params_rejected_by_anthropic_thinking(completion_args)

    if tool_choice is not None:
      completion_args["tool_choice"] = tool_choice

    if llm_request.config.http_options:
      http_opts = llm_request.config.http_options
      if http_opts.headers:
        extra_headers = completion_args.get("extra_headers", {})
        if isinstance(extra_headers, dict):
          extra_headers = extra_headers.copy()
        else:
          extra_headers = {}
        extra_headers.update(http_opts.headers)
        completion_args["extra_headers"] = extra_headers

      if http_opts.timeout is not None:
        # HttpOptions.timeout is milliseconds; LiteLLM's timeout is seconds.
        completion_args["timeout"] = http_opts.timeout / 1000

      if (
          http_opts.retry_options is not None
          and http_opts.retry_options.attempts is not None
      ):
        # LiteLLM accepts num_retries as a top-level parameter.
        completion_args["num_retries"] = http_opts.retry_options.attempts

      if http_opts.extra_body is not None:
        completion_args["extra_body"] = http_opts.extra_body

    include_thoughts = (
        llm_request.config.thinking_config.include_thoughts
        if llm_request.config and llm_request.config.thinking_config
        else None
    )

    if stream:
      # Accumulate into lists and join once: `+=` on a closure cell or a dict
      # item does not get CPython's in-place unicode concat, so it would copy
      # the whole buffer on every streamed chunk.
      text_parts: list[str] = []
      # Every delta's text, including text parsed into calls on arrival.
      raw_text_parts: list[str] = []
      text_tracker = _StreamTextTracker()
      saw_structured_tool_calls = False
      reasoning_parts: list[types.Part] = []
      # reasoning_details arrays delivered inside the deltas, folded as they
      # arrive so the final response carries each entry once.
      folded_details_state = _StreamedReasoningDetails()
      # Track function calls by index
      function_calls: dict[int, dict[str, Any]] = (
          {}
      )  # index -> {name, args_parts, id, thought_signature}
      # Signatures that arrived before any chunk naming their call.
      pending_signatures: dict[int, bytes] = {}
      tool_call_trackers: dict[int, _BraceDepthTracker] = {}
      completion_args["stream"] = True
      completion_args["stream_options"] = {"include_usage": True}
      aggregated_llm_response = None
      aggregated_llm_response_with_tool_call = None
      usage_metadata = None
      cache_creation_token_count = None
      grounding_metadata = None
      last_finish_reason: str | None = None
      last_model_version: str | None = None
      fallback_index = 0
      multiple_choices_logged = False

      def _finalized_thought_parts(
          *, has_tool_calls: bool
      ) -> list[types.Part] | None:
        thought_parts = _aggregate_streaming_thought_parts(reasoning_parts)
        if not thought_parts:
          return None
        if include_thoughts is False:
          # Anthropic rejects a tool_use turn replayed without its signed
          # thinking, so only tool-call turns keep it.
          thought_parts = [
              p for p in thought_parts if has_tool_calls and p.thought_signature
          ]
        return thought_parts or None

      def _finalize_tool_call_response(
          *, model_version: str, finish_reason: str
      ) -> LlmResponse:
        # The finish reason cannot reveal a truncated call: LiteLLM
        # substitutes "stop" when a provider ends a stream without sending
        # one. Whether the arguments parse is the only evidence left.
        tool_calls = []
        has_incomplete_tool_call_args = False
        # Calls parsed from text are rebuilt from the whole text below.
        streamed_calls = function_calls if saw_structured_tool_calls else {}
        for index, func_data in streamed_calls.items():
          if func_data["id"]:
            args = "".join(func_data["args_parts"])
            tool_call_arguments: Any = args
            try:
              tool_call_arguments = _parse_tool_call_arguments(
                  args,
                  function_name=func_data["name"],
              )
            except json.JSONDecodeError:
              has_incomplete_tool_call_args = True
              continue
            tool_call = ChatCompletionMessageToolCall(
                type="function",
                id=func_data["id"],
                function=ChatCompletionToolCallFunctionChunk(
                    name=func_data["name"],
                    # Serialise a repaired dict to strict JSON so the
                    # downstream parse finds valid JSON and logs no second
                    # repair. A non-dict must stay the original string.
                    arguments=(
                        json.dumps(tool_call_arguments)
                        if isinstance(tool_call_arguments, dict)
                        else args
                    ),
                ),
                index=index,
            )
            # Put the signature back where a non-streamed tool call carries
            # it, so the conversion below restores it onto the part. Gemini 3
            # rejects the next request when a call in the current turn has
            # lost its signature.
            signature = func_data["thought_signature"]
            if signature:
              tool_call["extra_content"] = {
                  "google": {"thought_signature": signature}
              }
            tool_calls.append(tool_call)

        if has_incomplete_tool_call_args:
          # Dropping complete calls when any call in the batch is incomplete
          # ensures the caller never acts on a partially understood batch.
          if finish_reason == "length":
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
          # Any other ending blames no token limit, so saying MAX_TOKENS here
          # would send the caller off to raise a limit that was not involved.
          return LlmResponse(
              error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
              error_message=(
                  "A tool call's arguments could not be parsed as valid JSON."
                  " The stream carrying them most likely ended early."
              ),
              finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
              model_version=model_version,
          )

        content: str | None = "".join(text_parts)
        if not saw_structured_tool_calls:
          # Every call came from text, and a delta parsed alone cannot see the
          # text around it, so parse the whole text as an unstreamed response
          # would be: calls keep their text order and quoted calls stay text.
          tool_calls, content = _parse_tool_calls_from_text(
              "".join(raw_text_parts)
          )
          # Keep the id each call already streamed with in a partial response.
          streamed = [
              (fd["name"], "".join(fd["args_parts"]), fd["id"])
              for fd in function_calls.values()
          ]
          for tc in tool_calls:
            key = (tc.function.name, tc.function.arguments)
            match = next((s for s in streamed if s[:2] == key), None)
            if match:
              streamed.remove(match)
              tc.id = match[2]
        llm_response = _message_to_generate_content_response(
            ChatCompletionAssistantMessage(
                role="assistant",
                content=content,
                tool_calls=tool_calls,
            ),
            model_version=model_version,
            thought_parts=_finalized_thought_parts(
                has_tool_calls=bool(tool_calls)
            ),
        )
        _stamp_finish_reason(llm_response, finish_reason)
        return llm_response

      def _finalize_text_response(
          *, model_version: str, finish_reason: str
      ) -> LlmResponse:
        message_content = "".join(text_parts) or None
        llm_response = _message_to_generate_content_response(
            ChatCompletionAssistantMessage(
                role="assistant",
                content=message_content,
            ),
            model_version=model_version,
            thought_parts=_finalized_thought_parts(has_tool_calls=False),
        )
        _stamp_finish_reason(llm_response, finish_reason)
        return llm_response

      def _reset_stream_buffers() -> None:
        nonlocal reasoning_parts, last_finish_reason, saw_structured_tool_calls
        text_parts.clear()
        raw_text_parts.clear()
        text_tracker.reset()
        saw_structured_tool_calls = False
        reasoning_parts = []
        function_calls.clear()
        pending_signatures.clear()
        tool_call_trackers.clear()
        # The reason belongs to the segment just finalized; carrying it into
        # the next one would stamp the wrong reason on the next response.
        last_finish_reason = None

      def _has_held_back_tool_calls() -> bool:
        # A call in a delta held back from parsing on arrival yields no
        # FunctionChunk, so only the whole text shows it.
        return (
            not function_calls
            and not saw_structured_tool_calls
            and bool(_parse_tool_calls_from_text("".join(raw_text_parts))[0])
        )

      async for part in await self.llm_client.acompletion(**completion_args):
        if getattr(part, "model", None):
          last_model_version = part.model
        part_choices = part.get("choices") or []
        if not multiple_choices_logged and (
            len(part_choices) > 1
            or any(choice.get("index") for choice in part_choices)
        ):
          multiple_choices_logged = True
          logger.error(
              "Multiple choices found in streaming response but only the first"
              " one will be used."
          )
        # Grounding metadata can arrive on the first chunk (search queries) or
        # the final chunk (supports); keep the latest non-empty one.
        part_grounding = _extract_grounding_metadata(part)
        if part_grounding:
          grounding_metadata = part_grounding
        # One delta can carry several complete tool calls, and
        # _model_response_to_chunk yields a FunctionChunk per call, each paired
        # with the same choice-level finish_reason. Record what this part asks
        # for and finalize once, after every chunk in it has been accumulated:
        # finalizing inside the loop rebuilds the response per call and keeps
        # only the last one.
        finalize_tool_calls = False
        finalize_text = False
        finalize_finish_reason: str = ""
        choice = next((c for c in part_choices if not c.get("index")), None)
        # As in _model_response_to_chunk, a ModelResponse chunk carries
        # `message` where a stream chunk carries `delta`.
        delta = (
            choice.get(
                "message" if isinstance(part, ModelResponse) else "delta"
            )
            if choice
            else None
        )
        delta_text = (delta.get("content") if delta else None) or ""
        if delta and (delta.get("tool_calls") or delta.get("function_call")):
          saw_structured_tool_calls = True
        # A backtick or tilde can open or close Markdown code, so whether a
        # tool call in such a delta is quoted waits for the whole text, as does
        # one inside a `<think>` block or in a delta with a `<think>` tag, and
        # one in a delta that ends a begun line (`#` then ` Usage\n    ...`).
        parse_inline_tool_calls = not (
            text_tracker.in_code
            or text_tracker.in_think
            or (
                isinstance(delta_text, str)
                and (
                    "`" in delta_text
                    or "~" in delta_text
                    or text_tracker.in_think_for(delta_text)
                    or text_tracker.completes_line(delta_text)
                )
            )
        )
        allow_bare_json = not text_tracker.has_non_whitespace
        # Feed the tracker every delta, including one parsed into calls, so a
        # later delta is judged against all the text before it.
        if isinstance(delta_text, str) and delta_text:
          raw_text_parts.append(delta_text)
          text_tracker.feed(delta_text)
        for chunk, finish_reason in _model_response_to_chunk(
            part,
            parse_inline_tool_calls=parse_inline_tool_calls,
            allow_bare_json=allow_bare_json,
            request_model=effective_model,
        ):
          if finish_reason:
            last_finish_reason = finish_reason
          if (
              isinstance(chunk, FunctionChunk)
              and not chunk.name
              and not chunk.args
              and chunk.thought_signature
          ):
            # Only a signature. Opening a call for it would send the model a
            # call with no name, so attach it to the call at its own index
            # (the fallback index may already point past that call), or hold
            # it for the call that starts there next.
            index = chunk.index if chunk.index is not None else fallback_index
            signed_call = function_calls.get(index)
            if signed_call is not None:
              signed_call["thought_signature"] = chunk.thought_signature
            else:
              pending_signatures[index] = chunk.thought_signature
          elif isinstance(chunk, FunctionChunk):
            if not saw_structured_tool_calls:
              # Each delta numbers the calls parsed from its text from 0, and
              # each such call is complete, so it takes the next free slot.
              index = len(function_calls)
            else:
              index = (
                  0
                  if chunk.index == 0
                  and not function_calls.get(0, {}).get("args_complete")
                  else (chunk.index or fallback_index)
              )
            if index not in function_calls:
              function_calls[index] = {
                  "name": "",
                  "args_parts": [],
                  "id": None,
                  "thought_signature": pending_signatures.pop(index, None),
              }

            if chunk.name:
              function_calls[index]["name"] += chunk.name
            if chunk.thought_signature:
              function_calls[index][
                  "thought_signature"
              ] = chunk.thought_signature
            if chunk.args:
              args_parts = function_calls[index]["args_parts"]
              args_parts.append(chunk.args)

              # Detect args completion to advance fallback_index (workaround
              # for improper chunk indexing) without O(N^2) re-parsing.
              tracker = tool_call_trackers.setdefault(
                  index, _BraceDepthTracker()
              )
              if tracker.feed(chunk.args):
                try:
                  json.loads("".join(args_parts))
                  function_calls[index]["args_complete"] = True
                  fallback_index += 1
                except _JSON_DECODE_ERRORS:
                  pass

            function_calls[index]["id"] = (
                chunk.id or function_calls[index]["id"] or str(index)
            )

            partial_args = None
            if chunk.args:
              path_tracker = function_calls[index].setdefault(
                  "path_tracker", streaming_utils._JsonPathTracker()
              )
              partial_args = path_tracker.handle_chunk(chunk.args)

            yield LlmResponse(
                partial=True,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=function_calls[index]["id"],
                                name=function_calls[index]["name"] or None,
                                partial_args=partial_args or None,
                                will_continue=True,
                            )
                        )
                    ],
                ),
                model_version=part.model,
            )
          elif isinstance(chunk, TextChunk):
            if chunk.text:
              text_parts.append(chunk.text)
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
              new_reasoning_parts = _take_streamed_reasoning_parts(
                  list(chunk.parts), folded_details_state
              )
              reasoning_parts.extend(new_reasoning_parts)
              if include_thoughts is not False and new_reasoning_parts:
                yield LlmResponse(
                    content=types.Content(
                        role="model", parts=list(new_reasoning_parts)
                    ),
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
            if chunk.cache_creation_tokens is not None:
              object.__setattr__(
                  usage_metadata,
                  "cache_creation_input_tokens",
                  chunk.cache_creation_tokens,
              )
            cache_creation_token_count = chunk.cache_creation_tokens

          # LiteLLM 1.81+ can set finish_reason="stop" on partial chunks. Only
          # finalize tool calls on an explicit tool_calls/length finish_reason,
          # or on a stop-only chunk (no content/tool deltas).
          if (
              finish_reason == "tool_calls"
              or finish_reason == "length"
              or (finish_reason == "stop" and chunk is None)
          ) and (function_calls or _has_held_back_tool_calls()):
            finalize_tool_calls = True
            finalize_finish_reason = finish_reason
          if (text_parts or reasoning_parts) and (
              finish_reason == "length"
              or (
                  finish_reason == "stop"
                  and chunk is None
                  and not function_calls
              )
          ):
            finalize_text = True
            finalize_finish_reason = finish_reason

        # Tool calls take precedence for a part that asks for both:
        # _finalize_tool_call_response carries the buffered text and reasoning
        # into the tool-call response, so nothing accumulated here is dropped.
        # But if tool-call finalization returns an error response with no
        # content, text finalization still runs so text and reasoning are kept
        # in their own response.
        if finalize_tool_calls:
          aggregated_llm_response_with_tool_call = _finalize_tool_call_response(
              model_version=part.model,
              finish_reason=finalize_finish_reason,
          )
          if (
              text_parts or reasoning_parts
          ) and aggregated_llm_response_with_tool_call.content is None:
            # Assign to the single text slot so the later stream segment wins.
            aggregated_llm_response = _finalize_text_response(
                model_version=part.model,
                finish_reason=finalize_finish_reason,
            )
          _reset_stream_buffers()
        elif finalize_text:
          aggregated_llm_response = _finalize_text_response(
              model_version=part.model,
              finish_reason=finalize_finish_reason,
          )
          _reset_stream_buffers()

      folded_details = folded_details_state.entries()

      # The in-loop finalizers only fire on the reasons known to end a stream,
      # so any other terminal reason ("content_filter" above all) reaches the
      # end of the stream with the buffers still full. Finalize with the reason
      # the provider actually sent rather than assuming a clean stop, so a
      # filtered stream reports the same finish_reason and error_code that the
      # non-streaming path reports.
      resolved_model_version = last_model_version or effective_model
      if (
          function_calls or _has_held_back_tool_calls()
      ) and not aggregated_llm_response_with_tool_call:
        # Parseable arguments mark a tool call complete, so a missing terminal
        # chunk alone does not make it truncated.
        aggregated_llm_response_with_tool_call = _finalize_tool_call_response(
            model_version=resolved_model_version,
            finish_reason=last_finish_reason or "tool_calls",
        )
        if (
            (text_parts or reasoning_parts)
            and not aggregated_llm_response
            and aggregated_llm_response_with_tool_call.content is None
        ):
          # Default to "stop" so error_code remains unset on the rescued
          # text response, avoiding two error-bearing responses for one
          # cut-off stream.
          aggregated_llm_response = _finalize_text_response(
              model_version=resolved_model_version,
              finish_reason=last_finish_reason or "stop",
          )
        _reset_stream_buffers()

      if (
          text_parts
          or reasoning_parts
          or (
              folded_details
              and include_thoughts is not False
              and not aggregated_llm_response_with_tool_call
          )
      ) and not aggregated_llm_response:
        aggregated_llm_response = _finalize_text_response(
            model_version=resolved_model_version,
            finish_reason=(
                last_finish_reason or _STREAM_ENDED_WITHOUT_FINISH_REASON
            ),
        )
        _reset_stream_buffers()
      elif (
          not aggregated_llm_response
          and not aggregated_llm_response_with_tool_call
      ):
        # The stream ended without ever producing content or tool calls (an
        # immediate content filter, truncation before the first token, or a
        # normal stop/tool_calls/function_call/EOF with empty deltas). Finalize
        # an empty response so the finish_reason, error, and usage are
        # preserved rather than ending the generator having yielded nothing.
        # With nothing buffered there is no partial answer, so "stop" stays.
        aggregated_llm_response = _finalize_text_response(
            model_version=resolved_model_version,
            finish_reason=last_finish_reason or "stop",
        )

      # Reasoning details belong to the whole provider response. In particular,
      # a transport can still deliver a signature after we have finalized the
      # tool-call arguments. Attach the array once, just before emission.
      if folded_details:
        tool_response = aggregated_llm_response_with_tool_call
        if tool_response and tool_response.get_function_calls():
          target = tool_response
        elif include_thoughts is not False:
          target = aggregated_llm_response
        else:
          target = None
        if target is not None and target.content is not None:
          target.content.parts = [
              *_attach_reasoning_details_envelope(
                  [],
                  folded_details,
                  model=folded_details_state.model,
                  request_model=folded_details_state.request_model,
              ),
              *(target.content.parts or []),
          ]

      # waiting until streaming ends to yield the llm_response as litellm tends
      # to send chunk that contains usage_metadata after the chunk with
      # finish_reason set to tool_calls or stop.
      if aggregated_llm_response:
        if usage_metadata:
          aggregated_llm_response.usage_metadata = usage_metadata
          aggregated_llm_response.cache_creation_token_count = (
              cache_creation_token_count
          )
          # Clear usage so tokens are not counted twice across yielded
          # responses.
          usage_metadata = None
        if grounding_metadata:
          aggregated_llm_response.grounding_metadata = grounding_metadata
        yield aggregated_llm_response

      if aggregated_llm_response_with_tool_call:
        if usage_metadata:
          aggregated_llm_response_with_tool_call.usage_metadata = usage_metadata
          aggregated_llm_response_with_tool_call.cache_creation_token_count = (
              cache_creation_token_count
          )
        if grounding_metadata:
          aggregated_llm_response_with_tool_call.grounding_metadata = (
              grounding_metadata
          )
        yield aggregated_llm_response_with_tool_call

    else:
      response = await self.llm_client.acompletion(**completion_args)
      llm_response = _model_response_to_generate_content_response(
          response, request_model=effective_model
      )
      if (
          include_thoughts is False
          and llm_response.content
          and llm_response.content.parts
      ):
        has_tool_calls = any(
            p.function_call for p in llm_response.content.parts
        )
        llm_response.content.parts = [
            (
                p.model_copy(update={"text": None})
                if p.thought
                and has_tool_calls
                and _decode_reasoning_details_envelope(p.thought_signature)
                else p
            )
            for p in llm_response.content.parts
            if not p.thought or (has_tool_calls and p.thought_signature)
        ]
      yield llm_response

  @classmethod
  @override
  def _supports_dynamic_instruction_routing_for_model(
      cls, model: str
  ) -> bool | None:
    if (
        cls._supports_dynamic_instruction_routing
        is LiteLlm._supports_dynamic_instruction_routing
    ):
      return _litellm_supports_dynamic_instruction_routing(model)
    return None

  @override
  def _supports_dynamic_instruction_routing(self) -> bool:
    return _litellm_supports_dynamic_instruction_routing(
        self.model,
        self._additional_args.get("custom_llm_provider"),
    )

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
