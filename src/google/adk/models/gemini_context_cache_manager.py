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

"""Manages context cache lifecycle for Gemini models."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import logging
import re
import time
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

from google.genai import types
from google.genai.errors import ClientError

from ..agents.context_cache_config import ContextCacheConfig
from ..utils._genai_api_version import default_gemini_api_version as _default_gemini_api_version
from ..utils._genai_api_version import with_default_api_version as _with_default_api_version
from .cache_metadata import CacheMetadata
from .llm_request import LlmRequest
from .llm_response import LlmResponse

logger = logging.getLogger("google_adk." + __name__)

# Named Gemini model families have documented explicit-cache floors. For
# opaque tuned-model and endpoint IDs, the server remains authoritative.
_GEMINI_2_5_MIN_CACHE_TOKENS = 2048
_GEMINI_3_MIN_CACHE_TOKENS = 4096
_EXPLICIT_CACHING_UNSUPPORTED_SUBSTRINGS = (
    "does not support explicit context caching",
    "explicit caching is not supported for ",
    "is not supported for context caching",
)
_models_without_explicit_caching: set[tuple[str, str]] = set()

# How the backends report that the cache a request names is gone:
#   Gemini API: 403 "CachedContent not found (or permission denied)"
#   Vertex AI: 400 "Cache content 123 is expired.",
#              400 "Invalid resource state for cache content 123.",
#              404 "Cached content 123 is not found."
_MISSING_CACHE_CODES = (400, 403, 404)
_MISSING_CACHE_SUBJECT = re.compile(r"cached? ?content")
_MISSING_CACHE_STATES = ("not found", "expired", "invalid resource state")

if TYPE_CHECKING:
  from google.genai import Client


def _minimum_cache_tokens(model: str | None) -> int | None:
  """Return the explicit-cache token floor for a named Gemini model."""
  model_name = (model or "").rsplit("/", maxsplit=1)[-1]
  if model_name.startswith("gemini-2.5-"):
    return _GEMINI_2_5_MIN_CACHE_TOKENS
  if model_name.startswith("gemini-3"):
    return _GEMINI_3_MIN_CACHE_TOKENS
  return None


def _is_explicit_caching_unsupported(error: Exception) -> bool:
  """Return whether an API error reports no explicit caching for the model."""
  message = str(error).lower()
  return any(
      phrase in message for phrase in _EXPLICIT_CACHING_UNSUPPORTED_SUBSTRINGS
  )


def is_missing_cache_error(error: ClientError) -> bool:
  """Return whether an API error reports that the request's cache is gone."""
  if error.code not in _MISSING_CACHE_CODES:
    return False
  message = (error.message or "").lower()
  return bool(_MISSING_CACHE_SUBJECT.search(message)) and any(
      state in message for state in _MISSING_CACHE_STATES
  )


def _require_cache_config(llm_request: LlmRequest) -> ContextCacheConfig:
  cache_config = llm_request.cache_config
  if cache_config is None:
    raise ValueError("Context caching requires a cache configuration.")
  return cache_config


def _require_model(llm_request: LlmRequest) -> str:
  model = llm_request.model
  if model is None:
    raise ValueError("Context caching requires a model name.")
  return model


def _content_union_character_count(value: types.ContentUnion) -> int:
  """Returns a stable rough size for a system-instruction value."""
  if isinstance(value, str):
    return len(value)
  if isinstance(value, list):
    return sum(
        len(item) if isinstance(item, str) else len(str(item)) for item in value
    )
  return len(str(value))


def _json_character_count(value: object) -> int:
  """Returns the length of a value's JSON (else str) encoding, 0 for None."""
  if value is None:
    return 0
  try:
    return len(json.dumps(value, ensure_ascii=False, default=str))
  except (TypeError, ValueError):
    # Non-str keys and circular references are not JSON-encodable.
    return len(str(value))


# Gemini bills a small image, or one PDF page, at 258 tokens. Character counts
# below assume 4 characters per token.
_MEDIA_PART_CHARACTER_COUNT = 258 * 4


def _part_character_count(part: types.Part) -> int:
  """Returns a rough size for the part's payload, in text characters.

  Function calls and responses are sent as structured data, but the model
  tokenizes their names and JSON payloads much like text. In an agent loop they
  are often most of the prompt, so leaving them out skews any share computed
  from these counts.

  Media has no character-based size; its token cost depends on resolution or
  duration, not on byte length. Each media item, including one a tool returned
  in `FunctionResponse.parts`, counts as one small image. That undercounts
  larger media but keeps a prefix that holds media from looking empty.
  """
  count = len(part.text) if part.text else 0
  if part.inline_data or part.file_data:
    count += _MEDIA_PART_CHARACTER_COUNT
  if part.function_call:
    count += len(part.function_call.name or "")
    count += _json_character_count(part.function_call.args)
  if part.function_response:
    count += len(part.function_response.name or "")
    count += _json_character_count(part.function_response.response)
    for response_part in part.function_response.parts or []:
      if response_part.inline_data or response_part.file_data:
        count += _MEDIA_PART_CHARACTER_COUNT
  if part.executable_code and part.executable_code.code:
    count += len(part.executable_code.code)
  if part.code_execution_result and part.code_execution_result.output:
    count += len(part.code_execution_result.output)
  return count


class GeminiContextCacheManager:
  """Manages context cache lifecycle for Gemini models.

  This manager handles cache creation, validation, cleanup, and metadata
  population for Gemini context caching. It uses content hashing to determine
  cache compatibility and implements efficient caching strategies.
  """

  def __init__(
      self,
      genai_client: Client,
      *,
      api_version: str | None = None,
  ):
    """Initialize cache manager with shared client.

    Args:
        genai_client: The GenAI client to use for cache operations.
        api_version: Optional per-request API version for cache operations.
            When omitted, default Gemini Developer API clients fall back to
            ``v1beta``.
    """
    self.genai_client = genai_client
    self._api_version = (
        api_version
        if api_version is not None
        else _default_gemini_api_version(genai_client)
    )

  async def handle_context_caching(
      self, llm_request: LlmRequest
  ) -> CacheMetadata | None:
    """Handle context caching for Gemini models.

    Validates existing cache or creates a new one if needed. Applies
    the cache to the request by setting cached_content and removing cached
    contents from the request.

    Args:
        llm_request: Request that may contain cache config and metadata.
                    Modified in-place to use the cache.

    Returns:
        Cache metadata to be included in response, or None if caching failed
    """
    _require_model(llm_request)
    _require_cache_config(llm_request)

    # Check if we have existing cache metadata and if it's valid
    if llm_request.cache_metadata:
      logger.debug(
          "Found existing cache metadata: %s",
          llm_request.cache_metadata,
      )
      if await self._is_cache_valid(llm_request):
        # Valid cache found - use it
        logger.debug(
            "Cache is valid, reusing cache: %s",
            llm_request.cache_metadata.cache_name,
        )
        cache_name = llm_request.cache_metadata.cache_name
        if cache_name is None:
          raise RuntimeError("A valid cache must have active metadata.")
        cache_contents_count = llm_request.cache_metadata.contents_count
        self._apply_cache_to_request(
            llm_request, cache_name, cache_contents_count
        )
        return llm_request.cache_metadata.model_copy()
      else:
        # Invalid cache - clean it up and check if we should create new one
        old_cache_metadata = llm_request.cache_metadata

        # Only cleanup an active cache that this manager created
        if (
            old_cache_metadata.cache_name is not None
            and old_cache_metadata.created_at is not None
        ):
          logger.debug(
              "Cache is invalid, cleaning up: %s",
              old_cache_metadata.cache_name,
          )
          await self.cleanup_cache(old_cache_metadata.cache_name)

        # Validate the previously fingerprinted prefix before growing it.
        previous_cache_contents_count = old_cache_metadata.contents_count
        current_fingerprint = self._generate_cache_fingerprint(
            llm_request, previous_cache_contents_count
        )

        # If fingerprints match, create new cache (expired but same content)
        if current_fingerprint == old_cache_metadata.fingerprint:
          logger.debug(
              "Fingerprints match after invalidation, creating new cache"
          )
          current_cacheable_contents_count = (
              self._find_count_of_contents_to_cache(llm_request.contents)
          )
          cache_contents_count = max(
              previous_cache_contents_count,
              current_cacheable_contents_count,
          )
          current_fingerprint = self._generate_cache_fingerprint(
              llm_request, cache_contents_count
          )
          cache_metadata = await self._create_new_cache_with_contents(
              llm_request, cache_contents_count
          )
          if cache_metadata:
            cache_name = cache_metadata.cache_name
            if cache_name is None:
              raise RuntimeError("A newly created cache must be active.")
            self._apply_cache_to_request(
                llm_request, cache_name, cache_contents_count
            )
            return cache_metadata

          # Cache creation failed (for example, below the model's minimum).
          # Preserve the largest stable prefix for the next attempt.
          logger.debug(
              "Cache creation failed, preserving prefix fingerprint "
              "(contents_count=%d)",
              cache_contents_count,
          )
          if llm_request.config:
            llm_request.config.cached_content = None
          return CacheMetadata(
              fingerprint=current_fingerprint,
              contents_count=cache_contents_count,
          )

        # Fingerprints don't match - recalculate with the current cacheable
        # prefix. Request-scoped user contents, such as dynamic instructions,
        # should not become part of the fingerprint-only chain.
        logger.debug(
            "Fingerprints don't match, returning fingerprint-only metadata"
        )
        cache_contents_count = self._find_count_of_contents_to_cache(
            llm_request.contents
        )
        fingerprint = self._generate_cache_fingerprint(
            llm_request, cache_contents_count
        )
        if llm_request.config:
          llm_request.config.cached_content = None
        return CacheMetadata(
            fingerprint=fingerprint,
            contents_count=cache_contents_count,
        )

    # No existing cache metadata - check for a pre-created cached_content seed
    if llm_request.config and llm_request.config.cached_content:
      cache_name = llm_request.config.cached_content
      logger.info(
          "Attaching pre-created context cache on initial request: %s",
          cache_name,
      )
      cache_config = _require_cache_config(llm_request)
      # Seed cache covers static instructions/tools (0 dynamic contents)
      fingerprint = self._generate_cache_fingerprint(llm_request, 0)
      self._apply_cache_to_request(llm_request, cache_name, 0)
      return CacheMetadata(
          cache_name=cache_name,
          expire_time=time.time() + cache_config.ttl_seconds,
          fingerprint=fingerprint,
          invocations_used=1,
          contents_count=0,
          # This manager did not create the cache, so it never deletes it.
          created_at=None,
      )

    # We don't create a dynamic session cache without a previous fingerprint
    logger.debug(
        "No existing cache metadata, creating fingerprint-only metadata"
    )
    cache_contents_count = self._find_count_of_contents_to_cache(
        llm_request.contents
    )
    fingerprint = self._generate_cache_fingerprint(
        llm_request, cache_contents_count
    )
    return CacheMetadata(
        fingerprint=fingerprint,
        contents_count=cache_contents_count,
    )

  def _find_count_of_contents_to_cache(
      self, contents: list[types.Content]
  ) -> int:
    """Find the number of contents to cache based on user content strategy.

    Strategy: Find the last continuous batch of user contents and cache
    all contents before them.

    Args:
        contents: List of contents from the LLM request

    Returns:
        Number of contents to cache (can be 0 if all contents are user contents)
    """
    if not contents:
      return 0

    # Find the last continuous batch of user contents
    last_user_batch_start = len(contents)

    # Scan backwards to find the start of the last user content batch
    for i in range(len(contents) - 1, -1, -1):
      if contents[i].role == "user":
        last_user_batch_start = i
      else:
        # Found non-user content, stop the batch
        break

    # Cache all contents before the last user batch. There is no such batch
    # when the last content is not a user content, so this can be every content.
    return last_user_batch_start

  async def _is_cache_valid(self, llm_request: LlmRequest) -> bool:
    """Check if the cache from request metadata is still valid.

    Validates that it's an active cache (not fingerprint-only), checks expiry,
    cache intervals, and fingerprint compatibility.

    Args:
        llm_request: Request containing cache metadata to validate

    Returns:
        True if cache is valid, False otherwise
    """
    cache_metadata = llm_request.cache_metadata
    if not cache_metadata:
      return False

    # Fingerprint-only metadata is not a valid active cache.
    cache_name = cache_metadata.cache_name
    expire_time = cache_metadata.expire_time
    invocations_used = cache_metadata.invocations_used
    if cache_name is None or expire_time is None or invocations_used is None:
      return False
    cache_config = _require_cache_config(llm_request)

    # Check if an externally created seed cache was changed or unset
    current_seed = (
        llm_request.config.cached_content if llm_request.config else None
    )
    if cache_metadata.created_at is None and current_seed != cache_name:
      logger.debug(
          "Seed cache changed or unset (was %s, now %s)",
          cache_name,
          current_seed,
      )
      return False

    # Check if cache has expired
    if time.time() >= expire_time:
      logger.info("Cache expired: %s", cache_name)
      return False

    # Check if cache has been used for too many invocations
    if invocations_used > cache_config.cache_intervals:
      logger.info(
          "Cache exceeded cache intervals: %s (%d > %d intervals)",
          cache_name,
          invocations_used,
          cache_config.cache_intervals,
      )
      return False

    # Check if fingerprint matches using cached contents count
    current_fingerprint = self._generate_cache_fingerprint(
        llm_request, cache_metadata.contents_count
    )
    if current_fingerprint != cache_metadata.fingerprint:
      logger.debug("Cache content fingerprint mismatch")
      return False

    return True

  def _generate_cache_fingerprint(
      self, llm_request: LlmRequest, cache_contents_count: int
  ) -> str:
    """Generate a fingerprint for cache validation.

    Includes system instruction, tools, tool_config, and first N contents.

    Args:
        llm_request: Request to generate fingerprint for
        cache_contents_count: Number of contents to include in fingerprint

    Returns:
        16-character hexadecimal fingerprint representing the cached state
    """
    # Explicit caches are model-specific, so the model is part of their
    # compatibility boundary along with the cached request fields.
    fingerprint_data: dict[str, Any] = {
        "model": llm_request.model,
        "cache_scope": self._cache_scope(),
    }

    if llm_request.config and llm_request.config.system_instruction:
      try:
        fingerprint_data["system_instruction"] = llm_request.config.model_dump(
            mode="json", include={"system_instruction"}, exclude_none=True
        )["system_instruction"]
      except Exception:  # pylint: disable=broad-except
        # Preserve support for SDK-accepted objects without a JSON serializer
        # (for example PIL images). Their string form is the best available
        # compatibility boundary.
        fingerprint_data["system_instruction"] = str(
            llm_request.config.system_instruction
        )

    if llm_request.config and llm_request.config.tools:
      # Canonicalize tools so a reordered tool list (or reordered function
      # declarations within a tool) produces the same fingerprint.
      tools_data = []
      for tool in llm_request.config.tools:
        if isinstance(tool, types.Tool):
          tool_data = tool.model_dump(mode="json", exclude_none=True)
          function_declarations = tool_data.get("function_declarations")
          if function_declarations:
            function_declarations.sort(key=lambda fd: fd.get("name") or "")
          tools_data.append(tool_data)
      tools_data.sort(key=lambda t: json.dumps(t, sort_keys=True))
      fingerprint_data["tools"] = tools_data

    if llm_request.config and llm_request.config.tool_config:
      fingerprint_data["tool_config"] = (
          llm_request.config.tool_config.model_dump(
              mode="json", exclude_none=True
          )
      )

    # Include first N contents in fingerprint
    if cache_contents_count > 0 and llm_request.contents:
      contents_data = []
      for i in range(min(cache_contents_count, len(llm_request.contents))):
        content = llm_request.contents[i]
        contents_data.append(content.model_dump(mode="json", exclude_none=True))
      fingerprint_data["cached_contents"] = contents_data

    # Canonical JSON makes semantically identical mappings produce the same
    # cache identity regardless of their insertion order. SDK model dumps in
    # JSON mode also encode binary parts deterministically; default=str is a
    # fallback for any value json cannot serialize natively.
    fingerprint_str = json.dumps(
        fingerprint_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(fingerprint_str.encode()).hexdigest()[:16]

  async def _create_new_cache_with_contents(
      self, llm_request: LlmRequest, cache_contents_count: int
  ) -> CacheMetadata | None:
    """Create a new cache with specified number of contents.

    Args:
        llm_request: Request to create cache for
        cache_contents_count: Number of contents to include in cache

    Returns:
        Cache metadata if successful, None otherwise
    """
    cache_config = _require_cache_config(llm_request)
    model = _require_model(llm_request)
    refusal_key = (
        json.dumps(self._cache_scope(), sort_keys=True, default=str),
        model,
    )
    if refusal_key in _models_without_explicit_caching:
      return None

    # Check if we have token count from previous response for cache size validation
    if llm_request.cacheable_contents_token_count is None:
      logger.info(
          "No previous token count available, skipping cache creation for"
          " initial request"
      )
      return None

    if llm_request.cacheable_contents_token_count < cache_config.min_tokens:
      logger.info(
          "Previous request too small for caching (%d < %d tokens)",
          llm_request.cacheable_contents_token_count,
          cache_config.min_tokens,
      )
      return None

    # `cacheable_contents_token_count` is the token count of the whole previous
    # prompt (system instruction + tools + every content). The cache, however,
    # only stores the prefix `contents[:cache_contents_count]` plus the system
    # instruction and tools (see `_create_gemini_cache`). On a long conversation
    # the full-prompt count can clear Gemini's minimum while the cached prefix
    # is far smaller, which makes `caches.create` fail with 400
    # INVALID_ARGUMENT.
    # Gate on the estimated prefix size so we never send a sub-minimum payload.
    cacheable_prefix_tokens = self._estimate_cacheable_prefix_tokens(
        llm_request, cache_contents_count
    )
    minimum_cache_tokens = _minimum_cache_tokens(model)
    if (
        minimum_cache_tokens is not None
        and cacheable_prefix_tokens < minimum_cache_tokens
    ):
      logger.info(
          "Cacheable prefix below Gemini minimum cache size (%d < %d tokens)",
          cacheable_prefix_tokens,
          minimum_cache_tokens,
      )
      return None

    try:
      # Create cache using Gemini API directly
      return await self._create_gemini_cache(llm_request, cache_contents_count)
    except Exception as e:
      if _is_explicit_caching_unsupported(e):
        if refusal_key not in _models_without_explicit_caching:
          _models_without_explicit_caching.add(refusal_key)
          logger.warning(
              "Model %s does not support explicit context caching; "
              "ContextCacheConfig has no effect for this model and requests "
              "will be sent without an explicit cache.",
              model,
          )
        return None
      logger.warning("Failed to create cache: %s", e)
      return None

  def _cache_scope(self) -> dict[str, Any]:
    """Return the backend namespace that owns explicit cache resources."""
    is_vertex = bool(self.genai_client.vertexai)
    scope: dict[str, Any] = {
        "backend": "vertex" if is_vertex else "gemini",
    }
    api_client = getattr(self.genai_client, "_api_client", None)
    if is_vertex and api_client is not None:
      scope["project"] = getattr(api_client, "project", None)
      scope["location"] = getattr(api_client, "location", None)

    http_options = getattr(api_client, "_http_options", None)
    base_url = getattr(http_options, "base_url", None)
    if base_url:
      scope["base_url"] = base_url
    if self._api_version is not None:
      scope["api_version"] = self._api_version
    return scope

  def _estimate_request_tokens(
      self,
      llm_request: LlmRequest,
      cache_contents_count: int | None = None,
  ) -> int:
    """Estimate token count for the request (or its cacheable prefix).

    This is a rough estimation based on the length of the text, function
    calls, function responses and code each content carries, plus a fixed
    size for each media item.

    Args:
        llm_request: Request to estimate tokens for
        cache_contents_count: When provided, only the first
            ``cache_contents_count`` contents are counted (the prefix that gets
            cached); the system instruction and tools are always included.

    Returns:
        Estimated token count
    """
    total_chars = 0

    # System instruction
    if llm_request.config and llm_request.config.system_instruction:
      total_chars += _content_union_character_count(
          llm_request.config.system_instruction
      )

    # Tools
    if llm_request.config and llm_request.config.tools:
      for tool in llm_request.config.tools:
        if isinstance(tool, types.Tool):
          tool_str = json.dumps(tool.model_dump())
          total_chars += len(tool_str)

    # Contents (optionally limited to the cacheable prefix)
    contents = llm_request.contents
    if cache_contents_count is not None:
      contents = contents[:cache_contents_count]
    for content in contents:
      for part in content.parts or []:
        total_chars += _part_character_count(part)

    # Rough estimate: 4 characters per token
    return total_chars // 4

  def _estimate_cacheable_prefix_tokens(
      self, llm_request: LlmRequest, cache_contents_count: int
  ) -> int:
    """Estimate the token count of the prefix that will actually be cached.

    The only accurate token count available is
    ``cacheable_contents_token_count``, which covers the entire previous prompt.
    Since the cache stores just the prefix ``contents[:cache_contents_count]``
    (plus system instruction and tools), we scale that accurate count by the
    prefix's estimated share of the request. When the prefix already spans the
    whole request the scale factor is 1 and the accurate count is returned
    unchanged.

    Args:
        llm_request: Request to estimate the cacheable prefix tokens for
        cache_contents_count: Number of leading contents that get cached

    Returns:
        Estimated token count of the cacheable prefix
    """
    full_tokens = llm_request.cacheable_contents_token_count
    if not full_tokens:
      return 0

    full_estimate = self._estimate_request_tokens(llm_request)
    if full_estimate <= 0:
      # Nothing countable to estimate from; fall back to the accurate full
      # count rather than incorrectly skipping the cache.
      return full_tokens

    prefix_estimate = self._estimate_request_tokens(
        llm_request, cache_contents_count
    )
    ratio = min(1.0, prefix_estimate / full_estimate)
    return int(full_tokens * ratio)

  async def _create_gemini_cache(
      self, llm_request: LlmRequest, cache_contents_count: int
  ) -> CacheMetadata:
    """Create cache using Gemini API.

    Args:
        llm_request: Request to create cache for
        cache_contents_count: Number of contents to cache

    Returns:
        Cache metadata with precise creation timestamp
    """
    from ..telemetry.tracing import tracer

    with tracer.start_as_current_span("create_cache") as span:
      cache_request_config = _require_cache_config(llm_request)
      model = _require_model(llm_request)

      # Prepare cache contents (first N contents + system instruction + tools)
      cache_contents = llm_request.contents[:cache_contents_count] or None

      cache_config = types.CreateCachedContentConfig(
          contents=cache_contents,
          ttl=cache_request_config.ttl_string,
          display_name=(
              f"adk-cache-{int(time.time())}-{cache_contents_count}contents"
          ),
      )

      # Add system instruction if present
      if llm_request.config and llm_request.config.system_instruction:
        cache_config.system_instruction = llm_request.config.system_instruction
        logger.debug(
            "Added system instruction to cache config (length=%d)",
            _content_union_character_count(
                llm_request.config.system_instruction
            ),
        )

      # Add tools if present
      if llm_request.config and llm_request.config.tools:
        cache_config.tools = cast(list[types.Tool], llm_request.config.tools)

      # Add tool config if present
      if llm_request.config and llm_request.config.tool_config:
        cache_config.tool_config = llm_request.config.tool_config

      # Pass through HTTP options (e.g. timeout) from cache config
      cache_http_options = _with_default_api_version(
          cache_request_config.create_http_options,
          self._api_version,
      )
      if cache_http_options is not None:
        cache_config.http_options = cache_http_options

      span.set_attribute("cache_contents_count", cache_contents_count)
      span.set_attribute("model", model)
      span.set_attribute("ttl_seconds", cache_request_config.ttl_seconds)

      # Credentials can live in per-request headers, so they stay out of logs.
      logger.debug(
          "Creating cache with model %s and config: %s",
          model,
          cache_config.model_copy(update={"http_options": None}),
      )
      cached_content = await self.genai_client.aio.caches.create(
          model=model,
          config=cache_config,
      )
      # Set precise creation timestamp right after cache creation
      created_at = time.time()
      server_expire_time = getattr(cached_content, "expire_time", None)
      expire_time = (
          server_expire_time.timestamp()
          if isinstance(server_expire_time, datetime)
          else created_at + cache_request_config.ttl_seconds
      )
      cache_name = cached_content.name
      if not cache_name:
        raise RuntimeError("The cache service returned no cache name.")
      logger.info("Cache created successfully: %s", cache_name)

      span.set_attribute("cache_name", cache_name)

      # Return complete cache metadata with precise timing
      return CacheMetadata(
          cache_name=cache_name,
          expire_time=expire_time,
          fingerprint=self._generate_cache_fingerprint(
              llm_request, cache_contents_count
          ),
          invocations_used=1,
          contents_count=cache_contents_count,
          created_at=created_at,
      )

  async def cleanup_cache(self, cache_name: str) -> None:
    """Clean up cache by deleting it.

    Args:
        cache_name: Name of cache to delete
    """
    logger.debug("Attempting to delete cache: %s", cache_name)
    try:
      if self._api_version is not None:
        await self.genai_client.aio.caches.delete(
            name=cache_name,
            config=types.DeleteCachedContentConfig(
                http_options=types.HttpOptions(api_version=self._api_version)
            ),
        )
      else:
        await self.genai_client.aio.caches.delete(name=cache_name)
      logger.info("Cache cleaned up: %s", cache_name)
    except Exception as e:
      logger.warning("Failed to cleanup cache %s: %s", cache_name, e)

  def _apply_cache_to_request(
      self,
      llm_request: LlmRequest,
      cache_name: str,
      cache_contents_count: int,
  ) -> None:
    """Apply cache to the request by modifying it to use cached content.

    Args:
        llm_request: Request to modify
        cache_name: Name of cache to use
        cache_contents_count: Number of contents that are cached
    """
    # Remove system instruction, tools, and tool config from request config since they're in cache
    if llm_request.config:
      llm_request.config.system_instruction = None
      llm_request.config.tools = None
      llm_request.config.tool_config = None

    # Set cached content reference
    llm_request.config.cached_content = cache_name

    # Remove cached contents from the request (keep only uncached contents).
    # The API rejects a request with no contents, so the final content is
    # always sent, even when the cache already covers it.
    removable_count = min(
        cache_contents_count, max(len(llm_request.contents) - 1, 0)
    )
    llm_request.contents = llm_request.contents[removable_count:]

  def populate_cache_metadata_in_response(
      self, llm_response: LlmResponse, cache_metadata: CacheMetadata
  ) -> None:
    """Populate cache metadata in LLM response.

    Args:
        llm_response: Response to populate metadata in
        cache_metadata: Cache metadata to copy into response
    """
    # Create a copy of cache metadata for the response
    llm_response.cache_metadata = cache_metadata.model_copy()
