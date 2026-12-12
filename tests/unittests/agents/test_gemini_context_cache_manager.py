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

"""Tests for GeminiContextCacheManager."""

import asyncio
from datetime import datetime
from datetime import timezone
import logging
import time
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.models import gemini_context_cache_manager
from google.adk.models.cache_metadata import CacheMetadata
from google.adk.models.gemini_context_cache_manager import GeminiContextCacheManager
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.workflow import Workflow
from google.genai import Client
from google.genai import types
from google.genai.errors import ClientError
import pytest

from .. import testing_utils


def _caching_error(message: str) -> ClientError:
  return ClientError(
      400,
      {
          "error": {
              "code": 400,
              "message": message,
              "status": "INVALID_ARGUMENT",
          }
      },
  )


class TestGeminiContextCacheManager:
  """Test suite for GeminiContextCacheManager."""

  @pytest.fixture(autouse=True)
  def fresh_refusal_memory(self):
    with patch.object(
        gemini_context_cache_manager, "_models_without_explicit_caching", set()
    ):
      yield

  def setup_method(self):
    """Set up test fixtures."""
    mock_client = AsyncMock(spec=Client)
    mock_client.vertexai = False
    self.manager = GeminiContextCacheManager(mock_client)
    self.cache_config = ContextCacheConfig(
        cache_intervals=10,
        ttl_seconds=1800,
        min_tokens=0,  # Allow caching for tests
    )

  def create_llm_request(self, cache_metadata=None, contents_count=3):
    """Helper to create test LlmRequest."""
    contents = []
    for i in range(contents_count):
      contents.append(
          types.Content(
              role="user", parts=[types.Part(text=f"Test message {i}")]
          )
      )

    # Create tools for testing fingerprinting
    tools = [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="test_tool",
                    description="A test tool",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "param": types.Schema(type=types.Type.STRING)
                        },
                    ),
                )
            ]
        )
    ]

    tool_config = types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode="AUTO")
    )

    return LlmRequest(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="Test instruction",
            tools=tools,
            tool_config=tool_config,
        ),
        cache_config=self.cache_config,
        cache_metadata=cache_metadata,
    )

  def create_cache_metadata(
      self, invocations_used=0, expired=False, contents_count=3
  ):
    """Helper to create test CacheMetadata."""
    current_time = time.time()
    expire_time = current_time - 300 if expired else current_time + 1800

    return CacheMetadata(
        cache_name="projects/test/locations/us-central1/cachedContents/test123",
        expire_time=expire_time,
        fingerprint="test_fingerprint",
        invocations_used=invocations_used,
        contents_count=contents_count,
        created_at=current_time - 600,
    )

  def test_init(self):
    """Test manager initialization."""
    mock_client = MagicMock(spec=Client)
    manager = GeminiContextCacheManager(mock_client)
    assert manager is not None
    assert manager.genai_client == mock_client

  async def test_handle_context_caching_static_cache_on_initial_request(
      self,
  ) -> None:
    """Test attaching a pre-created cached_content seed on turn 1."""
    seed_cache_name = (
        "projects/test/locations/us-central1/cachedContents/static789"
    )
    static_config = ContextCacheConfig(
        cache_intervals=10,
        ttl_seconds=3600,
    )
    llm_request = self.create_llm_request(contents_count=3)
    llm_request.cache_config = static_config
    llm_request.config.cached_content = seed_cache_name
    expected_fingerprint = self.manager._generate_cache_fingerprint(  # pylint: disable=protected-access
        llm_request, 0
    )

    before = time.time()
    result = await self.manager.handle_context_caching(llm_request)
    after = time.time()

    assert result is not None
    assert result.cache_name == seed_cache_name
    assert result.fingerprint == expected_fingerprint
    assert result.invocations_used == 1
    assert result.contents_count == 0
    assert result.created_at is None
    assert before + 3600 <= result.expire_time <= after + 3600
    # Request config should be stripped and cached_content attached
    assert llm_request.config.cached_content == seed_cache_name
    assert llm_request.config.system_instruction is None
    assert llm_request.config.tools is None
    assert llm_request.config.tool_config is None
    # No new cache creation API call should be made
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_handle_context_caching_static_cache_on_subsequent_requests(
      self,
  ) -> None:
    """Test seed cache reuse and rollover without deleting shared cache."""
    seed_cache_name = (
        "projects/test/locations/us-central1/cachedContents/static789"
    )
    static_config = ContextCacheConfig(
        cache_intervals=2,  # Low interval to trigger rollover quickly
        ttl_seconds=3600,
    )

    # Turn 1: Initial request attaches seed cache
    llm_request_1 = self.create_llm_request(contents_count=3)
    llm_request_1.cache_config = static_config
    llm_request_1.config.cached_content = seed_cache_name
    result_1 = await self.manager.handle_context_caching(llm_request_1)

    # Turn 2: Subsequent request within cache_intervals and TTL reuses it
    llm_request_2 = self.create_llm_request(
        cache_metadata=result_1, contents_count=4
    )
    llm_request_2.cache_config = static_config
    llm_request_2.config.cached_content = seed_cache_name
    result_2 = await self.manager.handle_context_caching(llm_request_2)

    assert result_2 is not None
    assert result_2.cache_name == seed_cache_name

    # Turn 3: Exceeding cache_intervals rolls over to a new session cache
    # covering the growing history without deleting the shared seed cache
    mock_session_cache = AsyncMock()
    mock_session_cache.name = (
        "projects/test/locations/us-central1/cachedContents/session123"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_session_cache
    )
    self.manager.genai_client.aio.caches.delete = AsyncMock()

    result_interval_exceeded = result_2.model_copy(
        update={"invocations_used": 3}
    )
    llm_request_3 = self.create_llm_request(
        cache_metadata=result_interval_exceeded, contents_count=0
    )
    llm_request_3.contents = [
        types.Content(role="user", parts=[types.Part(text="Turn 1 user")]),
        types.Content(role="model", parts=[types.Part(text="Turn 1 model")]),
        types.Content(role="user", parts=[types.Part(text="Turn 2 user")]),
    ]
    llm_request_3.cache_config = static_config
    llm_request_3.config.cached_content = seed_cache_name
    llm_request_3.cacheable_contents_token_count = 5000
    result_3 = await self.manager.handle_context_caching(llm_request_3)

    assert result_3 is not None
    assert result_3.cache_name == mock_session_cache.name
    assert result_3.contents_count == 2
    assert llm_request_3.config.cached_content == mock_session_cache.name
    self.manager.genai_client.aio.caches.delete.assert_not_called()
    self.manager.genai_client.aio.caches.create.assert_awaited_once()

    # Turn 4: Expired seed cache is cleared from the request and not deleted
    self.manager.genai_client.aio.caches.create.reset_mock()
    result_expired = result_2.model_copy(
        update={"invocations_used": 1, "expire_time": time.time() - 1000}
    )
    llm_request_4 = self.create_llm_request(
        cache_metadata=result_expired, contents_count=4
    )
    llm_request_4.cache_config = static_config
    llm_request_4.config.cached_content = seed_cache_name
    result_4 = await self.manager.handle_context_caching(llm_request_4)

    assert result_4 is not None
    assert result_4.cache_name is None
    assert llm_request_4.config.cached_content is None
    self.manager.genai_client.aio.caches.delete.assert_not_called()

    # Turn 5: Even when invalidated by a fingerprint mismatch (e.g. model
    # change), the shared seed cache is cleared from the request and not deleted
    llm_request_5 = self.create_llm_request(
        cache_metadata=result_2, contents_count=6
    )
    llm_request_5.model = "gemini-2.5-pro"
    llm_request_5.cache_config = static_config
    llm_request_5.config.cached_content = seed_cache_name
    result_5 = await self.manager.handle_context_caching(llm_request_5)
    assert result_5 is not None
    assert result_5.cache_name is None
    assert llm_request_5.config.cached_content is None
    self.manager.genai_client.aio.caches.delete.assert_not_called()

    # Turn 6: The session cache created on rollover is still deleted when it
    # is invalidated
    llm_request_6 = self.create_llm_request(
        cache_metadata=result_3.model_copy(update={"invocations_used": 3}),
        contents_count=4,
    )
    llm_request_6.cache_config = static_config
    llm_request_6.config.cached_content = seed_cache_name
    await self.manager.handle_context_caching(llm_request_6)
    self.manager.genai_client.aio.caches.delete.assert_awaited_once_with(
        name=mock_session_cache.name
    )

    # Turn 7: A session that started on the seed cache stops using it and does
    # not delete it after generate_content_config.cached_content is changed or
    # unset, even within cache_intervals and ttl_seconds
    self.manager.genai_client.aio.caches.delete.reset_mock()
    llm_request_7_renamed = self.create_llm_request(
        cache_metadata=result_2, contents_count=4
    )
    llm_request_7_renamed.cache_config = static_config
    llm_request_7_renamed.config.cached_content = (
        "projects/test/locations/us-central1/cachedContents/static999"
    )
    result_7_renamed = await self.manager.handle_context_caching(
        llm_request_7_renamed
    )
    assert result_7_renamed is not None
    assert result_7_renamed.cache_name is None
    assert llm_request_7_renamed.config.cached_content is None
    self.manager.genai_client.aio.caches.delete.assert_not_called()

    llm_request_7_unset = self.create_llm_request(
        cache_metadata=result_2, contents_count=4
    )
    llm_request_7_unset.cache_config = static_config
    llm_request_7_unset.config.cached_content = None
    result_7_unset = await self.manager.handle_context_caching(
        llm_request_7_unset
    )
    assert result_7_unset is not None
    assert result_7_unset.cache_name is None
    assert llm_request_7_unset.config.cached_content is None
    self.manager.genai_client.aio.caches.delete.assert_not_called()

  async def test_handle_context_caching_no_existing_cache(self):
    """Test handling context caching with no existing cache returns fingerprint-only metadata."""
    llm_request = self.create_llm_request(contents_count=5)

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    # Should return fingerprint-only metadata (no active cache)
    assert result.cache_name is None
    assert result.expire_time is None
    assert result.invocations_used is None
    assert result.created_at is None
    assert result.fingerprint == "test_fp"
    assert result.contents_count == 0

    # No cache should be created
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_handle_context_caching_valid_existing_cache(self):
    """Test handling context caching with valid existing cache."""

    # Create request with existing valid cache
    existing_cache = self.create_cache_metadata(invocations_used=5)
    llm_request = self.create_llm_request(cache_metadata=existing_cache)

    with patch.object(self.manager, "_is_cache_valid", return_value=True):
      result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    # Verify that existing cache metadata is preserved (copied)
    assert result.cache_name == existing_cache.cache_name
    assert (
        result.invocations_used == existing_cache.invocations_used
    )  # Should preserve original invocations_used
    assert (
        result.expire_time == existing_cache.expire_time
    )  # Should preserve original expire_time
    assert (
        result.fingerprint == existing_cache.fingerprint
    )  # Should preserve original fingerprint
    assert (
        result.created_at == existing_cache.created_at
    )  # Should preserve original created_at

    # Verify it's a copy, not the same object
    assert result is not existing_cache

    # Should not create new cache
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_handle_context_caching_invalid_cache_fingerprint_match(self):
    """Test invalid cache with matching fingerprint creates new cache."""
    # Setup mocks
    mock_cached_content = AsyncMock()
    mock_cached_content.name = (
        "projects/test/locations/us-central1/cachedContents/new456"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )

    # Create request with invalid existing cache
    existing_cache = self.create_cache_metadata(
        invocations_used=15
    )  # Exceeds cache_intervals
    llm_request = self.create_llm_request(cache_metadata=existing_cache)
    llm_request.cacheable_contents_token_count = (
        5000  # Above Gemini's 4096 minimum for cache creation
    )

    with (
        patch.object(self.manager, "_is_cache_valid", return_value=False),
        patch.object(self.manager, "cleanup_cache") as mock_cleanup,
        patch.object(
            self.manager,
            "_generate_cache_fingerprint",
            return_value="test_fingerprint",  # Match old fingerprint
        ),
    ):

      result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    # Should create new cache when fingerprints match
    assert (
        result.cache_name
        == "projects/test/locations/us-central1/cachedContents/new456"
    )
    mock_cleanup.assert_called_once_with(existing_cache.cache_name)
    self.manager.genai_client.aio.caches.create.assert_called_once()

  async def test_model_change_invalidates_active_cache(self):
    """A cache created for one model is not reused by another model."""
    flash_request = self.create_llm_request(contents_count=0)
    flash_metadata = await self.manager.handle_context_caching(flash_request)
    assert flash_metadata is not None
    active_metadata = CacheMetadata(
        cache_name="cachedContents/flash-cache",
        expire_time=time.time() + 1_800,
        fingerprint=flash_metadata.fingerprint,
        invocations_used=1,
        contents_count=flash_metadata.contents_count,
        created_at=time.time(),
    )
    pro_request = self.create_llm_request(
        cache_metadata=active_metadata, contents_count=0
    )
    pro_request.model = "gemini-2.5-pro"
    self.manager.genai_client.aio.caches.delete = AsyncMock()

    pro_metadata = await self.manager.handle_context_caching(pro_request)

    assert pro_metadata is not None
    assert pro_metadata.cache_name is None
    assert pro_metadata.fingerprint != active_metadata.fingerprint
    self.manager.genai_client.aio.caches.delete.assert_awaited_once_with(
        name="cachedContents/flash-cache"
    )

  async def test_backend_change_invalidates_active_cache(self):
    """A Developer API cache is not reused by a Vertex client."""
    developer_request = self.create_llm_request(contents_count=0)
    developer_metadata = await self.manager.handle_context_caching(
        developer_request
    )
    assert developer_metadata is not None
    active_metadata = CacheMetadata(
        cache_name="cachedContents/developer-cache",
        expire_time=time.time() + 1_800,
        fingerprint=developer_metadata.fingerprint,
        invocations_used=1,
        contents_count=developer_metadata.contents_count,
        created_at=time.time(),
    )
    vertex_client = AsyncMock(spec=Client)
    vertex_client.vertexai = True
    vertex_client.aio.caches.delete = AsyncMock()
    vertex_manager = GeminiContextCacheManager(vertex_client)
    vertex_request = self.create_llm_request(
        cache_metadata=active_metadata, contents_count=0
    )

    vertex_metadata = await vertex_manager.handle_context_caching(
        vertex_request
    )

    assert vertex_metadata is not None
    assert vertex_metadata.cache_name is None
    assert vertex_metadata.fingerprint != active_metadata.fingerprint
    vertex_client.aio.caches.delete.assert_awaited_once_with(
        name="cachedContents/developer-cache"
    )

  async def test_create_cache_gates_on_prefix_not_full_prompt(self):
    """Cache creation is gated on the cacheable prefix, not the full prompt.

    On a long conversation the previous-prompt token count
    (``cacheable_contents_token_count``) can be well above Gemini's 4096-token
    minimum while the cached prefix ``contents[:cache_contents_count]`` is far
    below it. Creating a cache in that case makes ``caches.create`` fail with a
    400 INVALID_ARGUMENT. The manager must skip cache creation instead.
    """
    self.manager.genai_client.aio.caches.create = AsyncMock()

    # A tiny cacheable prefix followed by a huge trailing user turn.
    contents = [
        types.Content(role="user", parts=[types.Part(text="Short prefix.")]),
        types.Content(role="user", parts=[types.Part(text="word " * 100_000)]),
    ]
    llm_request = LlmRequest(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful assistant.",
        ),
        cache_config=self.cache_config,
    )
    # Full previous prompt is large (clears the old, buggy gate)...
    llm_request.cacheable_contents_token_count = 75000

    # ...but only the tiny first content is cacheable.
    result = await self.manager._create_new_cache_with_contents(
        llm_request, cache_contents_count=1
    )

    assert result is None
    self.manager.genai_client.aio.caches.create.assert_not_called()

  @pytest.mark.parametrize(
      "trailing_parts",
      [
          pytest.param(
              [
                  types.Part(
                      function_response=types.FunctionResponse(
                          name="fetch_doc",
                          response={"result": "lorem ipsum " * 10_000},
                      )
                  )
              ],
              id="function_response",
          ),
          pytest.param(
              [
                  types.Part(
                      executable_code=types.ExecutableCode(
                          code="total += 1\n" * 10_000,
                          language=types.Language.PYTHON,
                      )
                  )
              ],
              id="executable_code",
          ),
          pytest.param(
              [
                  types.Part(
                      code_execution_result=types.CodeExecutionResult(
                          outcome=types.Outcome.OUTCOME_OK,
                          output="row\n" * 30_000,
                      )
                  )
              ],
              id="code_execution_result",
          ),
          pytest.param(
              [
                  types.Part(
                      inline_data=types.Blob(
                          mime_type="image/png", data=b"\x89PNG"
                      )
                  )
                  for _ in range(20)
              ],
              id="media",
          ),
          pytest.param(
              [
                  types.Part(
                      function_response=types.FunctionResponse(
                          name="fetch_doc",
                          response={},
                          parts=[
                              types.FunctionResponsePart(
                                  inline_data=types.FunctionResponseBlob(
                                      mime_type="image/png", data=b"\x89PNG"
                                  )
                              )
                              for _ in range(20)
                          ],
                      )
                  )
              ],
              id="tool_result_media",
          ),
      ],
  )
  async def test_large_trailing_tool_result_does_not_pass_cache_size_gate(
      self, trailing_parts: list[types.Part]
  ):
    """A large uncached payload does not make a tiny prefix cacheable.

    Setup: a user message and a function call, followed by a large payload
      that has no text: a tool result, code, code output or media. It is the
      last user batch, so only the first two contents are cacheable, and they
      are far below Gemini's minimum.
    Act: handle caching with fingerprint metadata from the previous turn and
      a previous-prompt token count that the large payload dominates.
    Assert: no cache is created.
    """
    self.manager.genai_client.aio.caches.create = AsyncMock()
    contents = [
        types.Content(role="user", parts=[types.Part(text="Summarize doc x")]),
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="fetch_doc", args={"doc": "x"}
                    )
                )
            ],
        ),
        types.Content(role="user", parts=trailing_parts),
    ]
    llm_request = LlmRequest(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful assistant.",
        ),
        cache_config=self.cache_config,
    )
    llm_request.cacheable_contents_token_count = 30_000
    llm_request.cache_metadata = CacheMetadata(
        fingerprint=self.manager._generate_cache_fingerprint(llm_request, 2),
        contents_count=2,
    )

    result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    assert result.cache_name is None
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_large_cached_tool_result_passes_cache_size_gate(self):
    """A large tool result inside the cacheable prefix lets the cache be made.

    Setup: a function call and its large response, a model answer, then a
      long user follow-up. Everything before the follow-up is cacheable, and
      the tool result makes that prefix far larger than Gemini's minimum.
    Act: handle caching with fingerprint metadata from the previous turn and
      a previous-prompt token count that the large response dominates.
    Assert: a cache holding the prefix is created.
    """
    cached_content = AsyncMock()
    cached_content.name = "cachedContents/tool-prefix"
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=cached_content
    )
    contents = [
        types.Content(role="user", parts=[types.Part(text="Summarize doc x")]),
        types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="fetch_doc", args={"doc": "x"}
                    )
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name="fetch_doc",
                        response={"result": "lorem ipsum " * 10_000},
                    )
                )
            ],
        ),
        types.Content(role="model", parts=[types.Part(text="Here it is.")]),
        types.Content(
            role="user", parts=[types.Part(text="Now explain it. " * 125)]
        ),
    ]
    llm_request = LlmRequest(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="You are a helpful assistant.",
        ),
        cache_config=self.cache_config,
    )
    llm_request.cacheable_contents_token_count = 30_500
    llm_request.cache_metadata = CacheMetadata(
        fingerprint=self.manager._generate_cache_fingerprint(llm_request, 4),
        contents_count=4,
    )

    result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    assert result.cache_name == "cachedContents/tool-prefix"
    assert result.contents_count == 4
    self.manager.genai_client.aio.caches.create.assert_awaited_once()

  async def test_completed_turn_grows_cacheable_prefix(self):
    """A completed turn becomes part of the next explicit cache."""
    first_user = types.Content(
        role="user", parts=[types.Part(text="First question")]
    )
    first_model = types.Content(
        role="model", parts=[types.Part(text="First answer")]
    )
    next_user = types.Content(
        role="user", parts=[types.Part(text="Next question")]
    )
    first_request = self.create_llm_request(contents_count=0)
    first_request.contents = [first_user]

    first_metadata = await self.manager.handle_context_caching(first_request)

    assert first_metadata is not None
    assert first_metadata.contents_count == 0

    next_request = self.create_llm_request(
        cache_metadata=first_metadata, contents_count=0
    )
    next_request.contents = [first_user, first_model, next_user]
    next_request.cacheable_contents_token_count = 30_000
    cached_content = AsyncMock()
    cached_content.name = "cachedContents/grown-prefix"
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=cached_content
    )

    next_metadata = await self.manager.handle_context_caching(next_request)

    assert next_metadata is not None
    assert next_metadata.cache_name == "cachedContents/grown-prefix"
    assert next_metadata.contents_count == 2
    create_config = (
        self.manager.genai_client.aio.caches.create.call_args.kwargs["config"]
    )
    assert create_config.contents == [first_user, first_model]
    assert next_request.contents == [next_user]

  async def test_cache_reuse_keeps_final_content_in_request(self):
    """A cache covering the whole request still leaves a content to send."""
    only_user = types.Content(
        role="user", parts=[types.Part(text="Plan the next step")]
    )
    existing_cache = self.create_cache_metadata(
        invocations_used=1, contents_count=1
    )
    llm_request = self.create_llm_request(
        cache_metadata=existing_cache, contents_count=0
    )
    llm_request.contents = [only_user]

    with patch.object(self.manager, "_is_cache_valid", return_value=True):
      await self.manager.handle_context_caching(llm_request)

    assert llm_request.contents == [only_user]
    assert llm_request.config.cached_content == existing_cache.cache_name

  async def test_cache_creation_keeps_final_content_in_request(self):
    """A prefix covering the whole request still leaves a content to send."""
    user_msg = types.Content(
        role="user", parts=[types.Part(text="First question")]
    )
    model_msg = types.Content(
        role="model", parts=[types.Part(text="First answer")]
    )
    first_request = self.create_llm_request(contents_count=0)
    first_request.contents = [user_msg]

    first_metadata = await self.manager.handle_context_caching(first_request)

    next_request = self.create_llm_request(
        cache_metadata=first_metadata, contents_count=0
    )
    next_request.contents = [user_msg, model_msg]
    next_request.cacheable_contents_token_count = 30_000
    cached_content = AsyncMock()
    cached_content.name = "cachedContents/full-prefix"
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=cached_content
    )

    next_metadata = await self.manager.handle_context_caching(next_request)

    assert next_metadata is not None
    assert next_metadata.contents_count == 2
    assert next_request.contents == [model_msg]

  async def test_gemini_25_creates_cache_above_2048_token_minimum(self):
    """Gemini 2.5 creates an explicit cache above its 2,048-token floor."""
    llm_request = self.create_llm_request(contents_count=0)
    llm_request.config.system_instruction = "x" * 12_000
    llm_request.cacheable_contents_token_count = 3_000
    llm_request.cache_metadata = CacheMetadata(
        fingerprint=self.manager._generate_cache_fingerprint(llm_request, 0),
        contents_count=0,
    )
    cached_content = AsyncMock()
    cached_content.name = "cachedContents/gemini-25"
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=cached_content
    )

    result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    assert result.cache_name == "cachedContents/gemini-25"
    self.manager.genai_client.aio.caches.create.assert_awaited_once()

  async def test_gemini_3_skips_cache_below_4096_token_minimum(self):
    """Gemini 3 skips an explicit cache below its 4,096-token floor."""
    llm_request = self.create_llm_request(contents_count=0)
    llm_request.model = "gemini-3.1-pro-preview"
    llm_request.config.system_instruction = "x" * 12_000
    llm_request.cacheable_contents_token_count = 3_000
    llm_request.cache_metadata = CacheMetadata(
        fingerprint=self.manager._generate_cache_fingerprint(llm_request, 0),
        contents_count=0,
    )

    result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    assert result.cache_name is None
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_opaque_model_does_not_apply_guessed_token_minimum(self):
    """Opaque tuned-model IDs let the server enforce the cache floor."""
    llm_request = self.create_llm_request(contents_count=0)
    llm_request.model = (
        "projects/test/locations/us-central1/endpoints/tuned-model"
    )
    llm_request.config.system_instruction = "x" * 12_000
    llm_request.cacheable_contents_token_count = 3_000
    llm_request.cache_metadata = CacheMetadata(
        fingerprint=self.manager._generate_cache_fingerprint(llm_request, 0),
        contents_count=0,
    )
    cached_content = AsyncMock()
    cached_content.name = "cachedContents/tuned-model"
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=cached_content
    )

    result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    assert result.cache_name == "cachedContents/tuned-model"
    self.manager.genai_client.aio.caches.create.assert_awaited_once()

  async def test_handle_context_caching_invalid_cache_fingerprint_mismatch(
      self,
  ):
    """Test invalid cache with mismatched fingerprint returns fingerprint-only metadata."""
    # Create request with invalid existing cache
    existing_cache = self.create_cache_metadata(
        invocations_used=15, contents_count=3
    )  # Exceeds cache_intervals
    llm_request = self.create_llm_request(
        cache_metadata=existing_cache, contents_count=5
    )

    with (
        patch.object(self.manager, "_is_cache_valid", return_value=False),
        patch.object(self.manager, "cleanup_cache") as mock_cleanup,
        patch.object(
            self.manager,
            "_generate_cache_fingerprint",
            side_effect=["old_fp", "new_fp"],  # Different fingerprints
        ),
    ):

      result = await self.manager.handle_context_caching(llm_request)

    assert result is not None
    # Should return fingerprint-only metadata
    assert result.cache_name is None
    assert result.expire_time is None
    assert result.invocations_used is None
    assert result.created_at is None
    assert result.fingerprint == "new_fp"
    assert result.contents_count == 0
    mock_cleanup.assert_called_once_with(existing_cache.cache_name)
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_is_cache_valid_fingerprint_mismatch(self):
    """Test cache validation with fingerprint mismatch."""
    cache_metadata = self.create_cache_metadata()
    llm_request = self.create_llm_request(cache_metadata=cache_metadata)

    with patch.object(
        self.manager,
        "_generate_cache_fingerprint",
        return_value="different_fingerprint",
    ):
      result = await self.manager._is_cache_valid(llm_request)

    assert result is False

  async def test_is_cache_valid_expired_cache(self):
    """Test cache validation with expired cache."""
    cache_metadata = self.create_cache_metadata(expired=True)
    llm_request = self.create_llm_request(cache_metadata=cache_metadata)

    with patch.object(
        self.manager,
        "_generate_cache_fingerprint",
        return_value="test_fingerprint",
    ):
      result = await self.manager._is_cache_valid(llm_request)

    assert result is False

  async def test_is_cache_valid_fingerprint_only_metadata(self):
    """Test cache validation with fingerprint-only metadata (no active cache)."""
    # Create fingerprint-only metadata (cache_name is None)
    cache_metadata = CacheMetadata(
        fingerprint="test_fingerprint",
        contents_count=5,
    )
    llm_request = self.create_llm_request(cache_metadata=cache_metadata)

    result = await self.manager._is_cache_valid(llm_request)

    assert (
        result is False
    )  # Fingerprint-only metadata is not a valid active cache

  async def test_is_cache_valid_cache_intervals_exceeded(self):
    """Test cache validation with max invocations exceeded."""
    cache_metadata = self.create_cache_metadata(
        invocations_used=15
    )  # Exceeds cache_intervals=10
    llm_request = self.create_llm_request(cache_metadata=cache_metadata)

    with patch.object(
        self.manager,
        "_generate_cache_fingerprint",
        return_value="test_fingerprint",
    ):
      result = await self.manager._is_cache_valid(llm_request)

    assert result is False

  async def test_is_cache_valid_all_checks_pass(self):
    """Test cache validation when all checks pass."""
    cache_metadata = self.create_cache_metadata(
        invocations_used=5
    )  # Within cache_intervals=10
    llm_request = self.create_llm_request(cache_metadata=cache_metadata)

    with patch.object(
        self.manager,
        "_generate_cache_fingerprint",
        return_value="test_fingerprint",
    ):
      result = await self.manager._is_cache_valid(llm_request)

    assert result is True

  async def test_cleanup_cache(self):
    """Test cache cleanup functionality."""
    cache_name = "projects/test/locations/us-central1/cachedContents/test123"

    await self.manager.cleanup_cache(cache_name)

    self.manager.genai_client.aio.caches.delete.assert_called_once_with(
        name=cache_name
    )

  def test_generate_cache_fingerprint(self):
    """Test cache fingerprint generation includes tools and tool_config."""
    llm_request = self.create_llm_request()
    cache_contents_count = 2  # Cache all but last content

    fingerprint1 = self.manager._generate_cache_fingerprint(
        llm_request, cache_contents_count
    )
    fingerprint2 = self.manager._generate_cache_fingerprint(
        llm_request, cache_contents_count
    )

    # Same request should generate same fingerprint
    assert fingerprint1 == fingerprint2
    assert isinstance(fingerprint1, str)
    assert len(fingerprint1) > 0

    # Test that tool_config and tools are included in fingerprint
    # Create request without tools/tool_config
    llm_request_no_tools = LlmRequest(
        model="gemini-2.5-flash",
        contents=[types.Content(role="user", parts=[types.Part(text="Test")])],
        config=types.GenerateContentConfig(
            system_instruction="Test instruction"
        ),
        cache_config=self.cache_config,
    )

    fingerprint_no_tools = self.manager._generate_cache_fingerprint(
        llm_request_no_tools, cache_contents_count
    )

    # Should be different from request with tools
    assert fingerprint1 != fingerprint_no_tools

  def test_generate_cache_fingerprint_different_requests(self):
    """Test that different requests generate different fingerprints."""
    llm_request1 = self.create_llm_request()

    llm_request2 = LlmRequest(
        model="gemini-2.5-flash",
        contents=[
            types.Content(
                role="user", parts=[types.Part(text="Different message")]
            )
        ],
        config=types.GenerateContentConfig(
            system_instruction="Different instruction"
        ),
        cache_config=self.cache_config,
    )

    cache_contents_count = 2
    fingerprint1 = self.manager._generate_cache_fingerprint(
        llm_request1, cache_contents_count
    )
    fingerprint2 = self.manager._generate_cache_fingerprint(
        llm_request2, cache_contents_count
    )

    assert fingerprint1 != fingerprint2

  def test_generate_cache_fingerprint_canonicalizes_mapping_order(self):
    """Equivalent argument mappings do not cause an avoidable cache miss."""
    first_request = self.create_llm_request(contents_count=0)
    second_request = self.create_llm_request(contents_count=0)
    first_request.contents = [
        types.ModelContent(
            types.Part(
                function_call=types.FunctionCall(
                    name="lookup", args={"first": 1, "second": 2}
                )
            )
        )
    ]
    second_request.contents = [
        types.ModelContent(
            types.Part(
                function_call=types.FunctionCall(
                    name="lookup", args={"second": 2, "first": 1}
                )
            )
        )
    ]

    first_fingerprint = self.manager._generate_cache_fingerprint(
        first_request, 1
    )
    second_fingerprint = self.manager._generate_cache_fingerprint(
        second_request, 1
    )

    assert first_fingerprint == second_fingerprint

  def test_generate_cache_fingerprint_tool_config_variations(self):
    """Test that different tool configs generate different fingerprints."""
    # Request with AUTO mode
    llm_request_auto = self.create_llm_request()

    # Request with NONE mode
    tool_config_none = types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode="NONE")
    )

    llm_request_none = LlmRequest(
        model="gemini-2.5-flash",
        contents=[types.Content(role="user", parts=[types.Part(text="Test")])],
        config=types.GenerateContentConfig(
            system_instruction="Test instruction",
            tools=llm_request_auto.config.tools,
            tool_config=tool_config_none,
        ),
        cache_config=self.cache_config,
    )

    cache_contents_count = 2
    fingerprint_auto = self.manager._generate_cache_fingerprint(
        llm_request_auto, cache_contents_count
    )
    fingerprint_none = self.manager._generate_cache_fingerprint(
        llm_request_none, cache_contents_count
    )

    assert fingerprint_auto != fingerprint_none

  def test_generate_cache_fingerprint_tool_order_independent(self):
    """Reordered tools and function declarations hash identically."""
    decl_alpha = types.FunctionDeclaration(name="alpha", description="a")
    decl_beta = types.FunctionDeclaration(name="beta", description="b")
    content = types.Content(role="user", parts=[types.Part(text="Test")])
    cache_contents_count = 1

    # Two tools (one declaration each) in opposite order.
    request_ab = LlmRequest(
        model="gemini-2.5-flash",
        contents=[content],
        config=types.GenerateContentConfig(
            system_instruction="Test instruction",
            tools=[
                types.Tool(function_declarations=[decl_alpha]),
                types.Tool(function_declarations=[decl_beta]),
            ],
        ),
        cache_config=self.cache_config,
    )
    request_ba = LlmRequest(
        model="gemini-2.5-flash",
        contents=[content],
        config=types.GenerateContentConfig(
            system_instruction="Test instruction",
            tools=[
                types.Tool(function_declarations=[decl_beta]),
                types.Tool(function_declarations=[decl_alpha]),
            ],
        ),
        cache_config=self.cache_config,
    )
    assert self.manager._generate_cache_fingerprint(
        request_ab, cache_contents_count
    ) == self.manager._generate_cache_fingerprint(
        request_ba, cache_contents_count
    )

    # One tool with two declarations in opposite order.
    request_decls_ab = LlmRequest(
        model="gemini-2.5-flash",
        contents=[content],
        config=types.GenerateContentConfig(
            system_instruction="Test instruction",
            tools=[types.Tool(function_declarations=[decl_alpha, decl_beta])],
        ),
        cache_config=self.cache_config,
    )
    request_decls_ba = LlmRequest(
        model="gemini-2.5-flash",
        contents=[content],
        config=types.GenerateContentConfig(
            system_instruction="Test instruction",
            tools=[types.Tool(function_declarations=[decl_beta, decl_alpha])],
        ),
        cache_config=self.cache_config,
    )
    assert self.manager._generate_cache_fingerprint(
        request_decls_ab, cache_contents_count
    ) == self.manager._generate_cache_fingerprint(
        request_decls_ba, cache_contents_count
    )

  def test_generate_cache_fingerprint_trailing_content_ignored(self):
    """Appending a trailing content leaves a fixed-prefix fingerprint stable."""
    llm_request = self.create_llm_request(contents_count=3)
    prefix_count = 2

    fingerprint_before = self.manager._generate_cache_fingerprint(
        llm_request, prefix_count
    )

    # A new turn arrives; the cached prefix is unchanged.
    llm_request.contents.append(
        types.Content(role="user", parts=[types.Part(text="A new turn")])
    )
    fingerprint_after = self.manager._generate_cache_fingerprint(
        llm_request, prefix_count
    )

    assert fingerprint_before == fingerprint_after

  def test_generate_cache_fingerprint_system_instruction_change(self):
    """Changing system_instruction changes the fingerprint."""
    llm_request = self.create_llm_request()
    cache_contents_count = 2

    fingerprint_original = self.manager._generate_cache_fingerprint(
        llm_request, cache_contents_count
    )

    llm_request.config.system_instruction = "A different instruction"
    fingerprint_changed = self.manager._generate_cache_fingerprint(
        llm_request, cache_contents_count
    )

    assert fingerprint_original != fingerprint_changed

  async def test_populate_cache_metadata_in_response_no_invocations_increment(
      self,
  ):
    """Test that populate_cache_metadata_in_response doesn't increment invocations_used."""
    # Create mock response with usage metadata
    usage_metadata = MagicMock()
    usage_metadata.cached_content_token_count = 800
    usage_metadata.prompt_token_count = 1000

    llm_response = MagicMock(spec=LlmResponse)
    llm_response.usage_metadata = usage_metadata

    cache_metadata = self.create_cache_metadata(invocations_used=3)

    self.manager.populate_cache_metadata_in_response(
        llm_response, cache_metadata
    )

    # Verify response metadata preserves the original invocations_used (no increment)
    updated_metadata = llm_response.cache_metadata
    assert (
        updated_metadata.invocations_used == 3
    )  # Should preserve original value
    assert updated_metadata.cache_name == cache_metadata.cache_name
    assert updated_metadata.fingerprint == cache_metadata.fingerprint
    assert updated_metadata.expire_time == cache_metadata.expire_time
    assert updated_metadata.created_at == cache_metadata.created_at

  async def test_populate_cache_metadata_no_usage_metadata(self):
    """Test populating cache metadata when no usage metadata."""
    llm_response = MagicMock(spec=LlmResponse)
    llm_response.usage_metadata = None

    cache_metadata = self.create_cache_metadata(invocations_used=3)

    self.manager.populate_cache_metadata_in_response(
        llm_response, cache_metadata
    )

    # Should still create metadata even without usage info
    updated_metadata = llm_response.cache_metadata
    assert (
        updated_metadata.invocations_used == 3
    )  # Should preserve original value
    assert updated_metadata.cache_name == cache_metadata.cache_name

  async def test_create_new_cache_with_proper_ttl(self):
    """Test that new cache is created with proper TTL."""
    mock_cached_content = AsyncMock()
    mock_cached_content.name = (
        "projects/test/locations/us-central1/cachedContents/test123"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )

    llm_request = self.create_llm_request()

    cache_contents_count = max(0, len(llm_request.contents) - 1)

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      await self.manager._create_gemini_cache(llm_request, cache_contents_count)

    # Verify cache creation call includes TTL
    create_call = self.manager.genai_client.aio.caches.create.call_args
    assert create_call is not None
    cache_config = create_call[1]["config"]
    assert cache_config.ttl == "1800s"  # From cache_config

  def test_all_but_last_content_caching(self):
    """Test that cache content counting works correctly."""
    # Test with multiple contents
    llm_request_multi = self.create_llm_request(contents_count=5)

    # Test cache contents count calculation
    cache_contents_count = max(0, len(llm_request_multi.contents) - 1)

    assert cache_contents_count == 4  # 5 contents, so cache 4 contents

    # Test with single content
    llm_request_single = self.create_llm_request(contents_count=1)
    single_cache_contents_count = max(0, len(llm_request_single.contents) - 1)

    assert single_cache_contents_count == 0  # Single content, cache 0 contents

  def test_edge_cases(self):
    """Test various edge cases."""
    # Test with None cache_config
    llm_request_no_config = LlmRequest(
        model="gemini-2.5-flash",
        contents=[types.Content(role="user", parts=[types.Part(text="Test")])],
        config=types.GenerateContentConfig(system_instruction="Test"),
        cache_config=None,
    )

    # Should handle gracefully
    cache_contents_count = 2
    fingerprint = self.manager._generate_cache_fingerprint(
        llm_request_no_config, cache_contents_count
    )
    assert isinstance(fingerprint, str)

    # Test with empty contents
    llm_request_empty = LlmRequest(
        model="gemini-2.5-flash",
        contents=[],
        config=types.GenerateContentConfig(system_instruction="Test"),
        cache_config=self.cache_config,
    )

    empty_cache_contents_count = 0
    fingerprint = self.manager._generate_cache_fingerprint(
        llm_request_empty, empty_cache_contents_count
    )
    assert isinstance(fingerprint, str)

  async def test_handle_context_caching_requires_configuration(self):
    llm_request = self.create_llm_request()
    llm_request.cache_config = None

    with pytest.raises(ValueError, match="cache configuration"):
      await self.manager.handle_context_caching(llm_request)

  async def test_handle_context_caching_requires_model(self):
    llm_request = self.create_llm_request()
    llm_request.model = None

    with pytest.raises(ValueError, match="model name"):
      await self.manager.handle_context_caching(llm_request)

  def test_parameter_types_enforcement(self):
    """Test that method calls with correct parameter types work properly."""
    # Create proper objects
    usage_metadata = MagicMock()
    usage_metadata.cached_content_token_count = 500
    usage_metadata.prompt_token_count = 1000

    llm_response = MagicMock(spec=LlmResponse)
    llm_response.usage_metadata = usage_metadata

    cache_metadata = self.create_cache_metadata(invocations_used=3)

    # This should work fine (correct types and order)
    self.manager.populate_cache_metadata_in_response(
        llm_response, cache_metadata
    )
    updated_metadata = llm_response.cache_metadata
    assert updated_metadata.invocations_used == 3  # No increment in this method

    # Document expected types for integration tests
    assert isinstance(cache_metadata, CacheMetadata)
    assert hasattr(
        llm_response, "usage_metadata"
    )  # LlmResponse should have this
    assert not hasattr(
        cache_metadata, "usage_metadata"
    )  # CacheMetadata should NOT have this

  def create_llm_request_with_token_count(
      self, token_count=None, cache_metadata=None
  ):
    """Helper to create LlmRequest with cacheable_contents_token_count."""
    llm_request = self.create_llm_request(cache_metadata=cache_metadata)
    llm_request.cacheable_contents_token_count = token_count
    return llm_request

  async def test_cache_creation_with_sufficient_token_count(self):
    """Test that fingerprint-only metadata is returned even with sufficient tokens."""
    # With new prefix matching logic, no cache is created without existing metadata
    # Create request with sufficient token count
    llm_request = self.create_llm_request_with_token_count(token_count=2048)

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      result = await self.manager.handle_context_caching(llm_request)

    # Should return fingerprint-only metadata (no cache creation)
    assert result is not None
    assert result.cache_name is None  # Fingerprint-only state
    assert result.fingerprint == "test_fp"
    assert result.contents_count == 0
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_cache_creation_with_insufficient_token_count(self):
    """Test that fingerprint-only metadata is returned even with insufficient tokens."""
    # Set higher minimum token requirement
    self.manager.cache_config = ContextCacheConfig(
        cache_intervals=10,
        ttl_seconds=1800,
        min_tokens=2048,
    )

    # Create request with insufficient token count
    llm_request = self.create_llm_request_with_token_count(token_count=1024)
    llm_request.cache_config = self.manager.cache_config

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      result = await self.manager.handle_context_caching(llm_request)

    # Should return fingerprint-only metadata
    assert result is not None
    assert result.cache_name is None
    assert result.fingerprint == "test_fp"
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_cache_creation_without_token_count(self):
    """Test that fingerprint-only metadata is returned even without token count."""
    # Create request without token count (initial request)
    llm_request = self.create_llm_request_with_token_count(token_count=None)

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      result = await self.manager.handle_context_caching(llm_request)

    # Should return fingerprint-only metadata
    assert result is not None
    assert result.cache_name is None
    assert result.fingerprint == "test_fp"
    self.manager.genai_client.aio.caches.create.assert_not_called()

  async def test_fingerprint_stability_across_growing_contents_within_invocation(
      self,
  ):
    """Fingerprint over a prefix stays stable as contents grow.

    Within a single invocation, contents grow as tool calls happen:
    [user_msg] -> [user_msg, model_tool_call, tool_response].
    A fingerprint computed over contents[:1] should be the same
    regardless of how many entries follow.
    """
    user_msg = types.Content(
        role="user", parts=[types.Part(text="What is the weather?")]
    )
    model_tool_call = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    name="get_weather", args={"city": "NYC"}
                )
            )
        ],
    )
    tool_response = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name="get_weather", response={"temp": "72F"}
                )
            )
        ],
    )

    # First LLM call: contents = [user_msg]
    request_short = LlmRequest(
        model="gemini-2.5-flash",
        contents=[user_msg],
        config=types.GenerateContentConfig(
            system_instruction="You are a weather bot",
        ),
        cache_config=self.cache_config,
    )
    fp_short = self.manager._generate_cache_fingerprint(request_short, 1)

    # Second LLM call: contents grew to [user_msg, model, tool_resp]
    request_long = LlmRequest(
        model="gemini-2.5-flash",
        contents=[user_msg, model_tool_call, tool_response],
        config=types.GenerateContentConfig(
            system_instruction="You are a weather bot",
        ),
        cache_config=self.cache_config,
    )
    fp_long = self.manager._generate_cache_fingerprint(
        request_long, 1  # Still fingerprint over first 1 content
    )

    # Fingerprints over the same prefix must be identical
    assert fp_short == fp_long

  async def test_fingerprint_preserved_on_cache_creation_failure(self):
    """When cache creation fails, contents_count is preserved.

    When _create_new_cache_with_contents returns None (e.g., no token
    count or below Gemini's 4096 minimum), the code preserves the
    original contents_count so the fingerprint stays stable for
    subsequent calls.
    """
    # Simulate first call returning fingerprint-only metadata
    # with contents_count=3 (the original prefix size)
    first_metadata = CacheMetadata(
        fingerprint="fp_for_3",
        contents_count=3,
    )

    # Second call: contents grew to 5 entries but we carry forward
    # old metadata with contents_count=3
    llm_request = self.create_llm_request(
        cache_metadata=first_metadata, contents_count=5
    )
    llm_request.cacheable_contents_token_count = None  # No token count

    with patch.object(
        self.manager,
        "_generate_cache_fingerprint",
        side_effect=lambda _req, count: f"fp_for_{count}",
    ):
      result = await self.manager.handle_context_caching(llm_request)

    # Fix: contents_count and fingerprint are preserved from the
    # original prefix, not reset to total array length.
    assert result.cache_name is None
    assert result.contents_count == 3
    assert result.fingerprint == "fp_for_3"

  async def test_multi_turn_fingerprint_stable_when_below_token_threshold(
      self,
  ):
    """Fingerprint stays stable across turns when cache creation fails.

    Simulates 3 invocations where cache creation always fails because
    there is no token count. After the fix, contents_count is preserved
    so the fingerprint remains stable across calls.
    """
    fingerprints_seen = []
    contents_counts_seen = []
    metadata = None

    for turn in range(3):
      contents_count = 1 + turn * 2  # 1, 3, 5
      llm_request = self.create_llm_request(
          cache_metadata=metadata,
          contents_count=contents_count,
      )
      llm_request.cacheable_contents_token_count = None

      result = await self.manager.handle_context_caching(llm_request)

      assert result is not None
      assert result.cache_name is None
      fingerprints_seen.append(result.fingerprint)
      contents_counts_seen.append(result.contents_count)
      metadata = result

    # All contents in this helper are user-role messages, so there is no
    # cacheable content prefix before the final user batch.
    assert len(set(fingerprints_seen)) == 1
    assert contents_counts_seen == [0, 0, 0]

  async def test_contents_count_should_remain_stable_after_cache_creation_failure(
      self,
  ):
    """Preserved contents_count keeps fingerprint stable on failure.

    When cache creation fails, the returned metadata preserves the
    original contents_count from the prefix, not reset to the total
    number of contents. This keeps the fingerprint stable across
    LLM calls within the same invocation.
    """
    # First call: fingerprint-only metadata with contents_count=2
    first_metadata = CacheMetadata(
        fingerprint="original_fp",
        contents_count=2,
    )

    # Second call: contents grew to 5 but old metadata says 2
    llm_request = self.create_llm_request(
        cache_metadata=first_metadata, contents_count=5
    )
    llm_request.cacheable_contents_token_count = None

    # Use real fingerprint generation so the prefix fingerprint
    # matches the old metadata's fingerprint
    original_fp = self.manager._generate_cache_fingerprint(llm_request, 2)
    first_metadata = CacheMetadata(
        fingerprint=original_fp,
        contents_count=2,
    )
    llm_request.cache_metadata = first_metadata

    result = await self.manager.handle_context_caching(llm_request)

    # EXPECTED: contents_count should stay at 2 (the prefix size)
    assert result.contents_count == 2
    # EXPECTED: fingerprint should match the original
    assert result.fingerprint == original_fp

  def test_multi_tool_call_single_invocation_contents_growth(self):
    """Test _find_count_of_contents_to_cache with tool call pattern.

    Simulates realistic contents growth within a single invocation:
    user_msg -> model_tool_call -> tool_response -> model_tool_call
    -> tool_response -> final_model_response.
    """
    user_msg = types.Content(
        role="user",
        parts=[types.Part(text="Find weather and news")],
    )
    model_tool_call_1 = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    name="get_weather", args={"city": "NYC"}
                )
            )
        ],
    )
    tool_response_1 = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name="get_weather", response={"temp": "72F"}
                )
            )
        ],
    )
    model_tool_call_2 = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    name="get_news", args={"topic": "tech"}
                )
            )
        ],
    )
    tool_response_2 = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name="get_news", response={"headline": "AI advances"}
                )
            )
        ],
    )
    final_model_response = types.Content(
        role="model",
        parts=[types.Part(text="Weather is 72F, news: AI advances")],
    )

    # Stage 1: Just user message
    contents_1 = [user_msg]
    count_1 = self.manager._find_count_of_contents_to_cache(contents_1)
    assert count_1 == 0  # Only user content, nothing to cache before

    # Stage 2: After first tool call cycle
    contents_2 = [user_msg, model_tool_call_1, tool_response_1]
    count_2 = self.manager._find_count_of_contents_to_cache(contents_2)
    # Last user batch is tool_response_1 at index 2
    # model_tool_call_1 at index 1 breaks the batch
    # So cache everything before index 2 = 2 items
    assert count_2 == 2

    # Stage 3: After second tool call cycle
    contents_3 = [
        user_msg,
        model_tool_call_1,
        tool_response_1,
        model_tool_call_2,
        tool_response_2,
    ]
    count_3 = self.manager._find_count_of_contents_to_cache(contents_3)
    # Last user batch is tool_response_2 at index 4
    # model_tool_call_2 at index 3 breaks the batch
    # So cache everything before index 4 = 4 items
    assert count_3 == 4

    # Stage 4: After final model response
    contents_4 = [
        user_msg,
        model_tool_call_1,
        tool_response_1,
        model_tool_call_2,
        tool_response_2,
        final_model_response,
    ]
    count_4 = self.manager._find_count_of_contents_to_cache(contents_4)
    # Last entry is model content, no trailing user batch
    # All contents are before the (empty) last user batch
    assert count_4 == 6

  async def test_fingerprint_only_metadata_transitions_to_active_cache(
      self,
  ):
    """Happy path: fingerprint-only transitions to active cache.

    Simulates the full lifecycle across two LLM calls within the
    same invocation using real fingerprint generation:
    1. First call: no metadata -> returns fingerprint-only metadata
    2. Second call: fingerprint matches, cache created successfully
    """
    # --- First LLM call: no existing metadata ---
    llm_request_1 = self.create_llm_request(contents_count=3)

    result_1 = await self.manager.handle_context_caching(llm_request_1)

    assert result_1 is not None
    assert result_1.cache_name is None
    assert result_1.contents_count == 0

    # --- Second LLM call: carry forward fingerprint-only metadata ---
    # Contents grew but we still have same prefix
    llm_request_2 = self.create_llm_request(
        cache_metadata=result_1, contents_count=5
    )
    # contents_count is 0 (all-user conversation), so the cached prefix is the
    # system instruction + tools; use a large previous-prompt count so the
    # estimated prefix clears Gemini's 4096-token minimum.
    llm_request_2.cacheable_contents_token_count = 30000

    # Verify prefix fingerprint matches (real implementation).
    # The fingerprint-only metadata is "invalid" (no cache_name),
    # so _is_cache_valid returns False. Then the code checks if
    # the prefix fingerprint matches before attempting cache creation.
    prefix_fp = self.manager._generate_cache_fingerprint(
        llm_request_2, result_1.contents_count
    )
    assert prefix_fp == result_1.fingerprint, (
        f"Prefix fingerprint mismatch: {prefix_fp!r} != "
        f"{result_1.fingerprint!r}. "
        "This indicates the contents_count was not preserved."
    )

    # Fingerprints match - cache creation should be attempted
    mock_cached_content = AsyncMock()
    mock_cached_content.name = (
        "projects/test/locations/us-central1/cachedContents/new789"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )

    result_2 = await self.manager.handle_context_caching(llm_request_2)

    assert result_2 is not None
    assert result_2.cache_name == (
        "projects/test/locations/us-central1/cachedContents/new789"
    )
    assert result_2.contents_count == 0  # Preserved from prefix
    assert result_2.invocations_used == 1
    self.manager.genai_client.aio.caches.create.assert_called_once()
    create_call = self.manager.genai_client.aio.caches.create.call_args
    assert create_call.kwargs["config"].contents is None

  async def test_dynamic_instruction_does_not_break_initial_cache_fingerprint(
      self,
  ):
    """Request-scoped dynamic instructions stay out of the cache prefix."""
    dynamic_instruction = types.Content(
        role="user", parts=[types.Part(text="Turn context: locale=en-US")]
    )
    user_msg = types.Content(
        role="user", parts=[types.Part(text="what time is it?")]
    )
    model_tool_call = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(name="get_time", args={})
            )
        ],
    )
    tool_response = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name="get_time", response={"time": "12:00"}
                )
            )
        ],
    )

    request_1 = self.create_llm_request(contents_count=0)
    request_1.contents = [dynamic_instruction, user_msg]

    result_1 = await self.manager.handle_context_caching(request_1)

    assert result_1 is not None
    assert result_1.cache_name is None
    assert result_1.contents_count == 0

    request_2 = self.create_llm_request(
        cache_metadata=result_1, contents_count=0
    )
    request_2.contents = [
        user_msg,
        model_tool_call,
        dynamic_instruction,
        tool_response,
    ]
    # contents_count is 0, so the cached prefix is the system instruction +
    # tools; use a large previous-prompt count so the estimated prefix clears
    # Gemini's 4096-token minimum.
    request_2.cacheable_contents_token_count = 30000

    mock_cached_content = AsyncMock()
    mock_cached_content.name = (
        "projects/test/locations/us-central1/cachedContents/new789"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )

    result_2 = await self.manager.handle_context_caching(request_2)

    assert result_2 is not None
    assert result_2.cache_name == (
        "projects/test/locations/us-central1/cachedContents/new789"
    )
    assert result_2.contents_count == 2
    assert result_2.invocations_used == 1
    create_config = (
        self.manager.genai_client.aio.caches.create.call_args.kwargs["config"]
    )
    assert create_config.contents == [user_msg, model_tool_call]

  async def test_create_cache_uses_server_expire_time(self):
    """The server-reported expiry is authoritative when it is available."""
    server_expire_time = datetime.fromtimestamp(2_000_000_000, tz=timezone.utc)
    mock_cached_content = types.CachedContent(
        name="projects/test/locations/us-central1/cachedContents/test123",
        expire_time=server_expire_time,
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )
    llm_request = self.create_llm_request()

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      cache_metadata = await self.manager._create_gemini_cache(llm_request, 2)

    assert cache_metadata.expire_time == server_expire_time.timestamp()

  async def test_create_http_options_passthrough(self):
    """Test that create_http_options is passed through to cache creation config."""
    mock_cached_content = AsyncMock()
    mock_cached_content.name = (
        "projects/test/locations/us-central1/cachedContents/test123"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )

    # Create config with http_options (e.g. 10s timeout)
    http_options = types.HttpOptions(timeout=10000)
    cache_config_with_timeout = ContextCacheConfig(
        cache_intervals=10,
        ttl_seconds=1800,
        min_tokens=0,
        create_http_options=http_options,
    )

    llm_request = self.create_llm_request()
    llm_request.cache_config = cache_config_with_timeout

    cache_contents_count = max(0, len(llm_request.contents) - 1)

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      await self.manager._create_gemini_cache(llm_request, cache_contents_count)

    # Verify cache creation call includes http_options
    create_call = self.manager.genai_client.aio.caches.create.call_args
    assert create_call is not None
    cache_config = create_call[1]["config"]
    assert cache_config.http_options is not None
    assert cache_config.http_options.timeout == 10000

  async def test_create_cache_debug_log_omits_http_options(self, caplog):
    """The cache creation debug log leaves out the transport options."""
    mock_cached_content = AsyncMock()
    mock_cached_content.name = (
        "projects/test/locations/us-central1/cachedContents/test123"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )

    llm_request = self.create_llm_request()
    llm_request.cache_config = ContextCacheConfig(
        cache_intervals=10,
        ttl_seconds=1800,
        min_tokens=0,
        create_http_options=types.HttpOptions(
            headers={"Authorization": "Bearer super-secret-token"}
        ),
    )
    cache_contents_count = max(0, len(llm_request.contents) - 1)

    with caplog.at_level(
        logging.DEBUG, logger=gemini_context_cache_manager.logger.name
    ):
      with patch.object(
          self.manager, "_generate_cache_fingerprint", return_value="test_fp"
      ):
        await self.manager._create_gemini_cache(
            llm_request, cache_contents_count
        )

    assert "Creating cache with model" in caplog.text
    assert "super-secret-token" not in caplog.text
    assert "Authorization" not in caplog.text

    # The header still reaches the API call it was configured for.
    create_config = self.manager.genai_client.aio.caches.create.call_args[1][
        "config"
    ]
    assert create_config.http_options.headers == {
        "Authorization": "Bearer super-secret-token"
    }

  async def test_create_without_http_options(self):
    """Test that cache creation works without create_http_options."""
    mock_cached_content = AsyncMock()
    mock_cached_content.name = (
        "projects/test/locations/us-central1/cachedContents/test123"
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(
        return_value=mock_cached_content
    )

    llm_request = self.create_llm_request()
    cache_contents_count = max(0, len(llm_request.contents) - 1)

    with patch.object(
        self.manager, "_generate_cache_fingerprint", return_value="test_fp"
    ):
      await self.manager._create_gemini_cache(llm_request, cache_contents_count)

    # Verify cache creation call does not include http_options
    create_call = self.manager.genai_client.aio.caches.create.call_args
    assert create_call is not None
    cache_config = create_call[1]["config"]
    assert cache_config.http_options is None

  async def test_agent_cached_content_seed_is_scoped_per_agent(self) -> None:
    """Only the LlmAgent that sets cached_content uses the turn-1 seed."""
    seen_configs: list[types.GenerateContentConfig] = []

    async def fake_generate_content(**kwargs):
      seen_configs.append(kwargs["config"].model_copy(deep=True))
      return types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=types.Content(
                      role="model", parts=[types.Part(text="ok")]
                  )
              )
          ]
      )

    mock_client = AsyncMock(spec=Client)
    mock_client.vertexai = False
    mock_client.aio.models.generate_content = fake_generate_content

    agent_a = LlmAgent(
        name="agent_a",
        model=Gemini(model="gemini-2.5-flash"),
        instruction="Agent A instruction",
        generate_content_config=types.GenerateContentConfig(
            cached_content="cachedContents/seed-a"
        ),
    )
    agent_b = LlmAgent(
        name="agent_b",
        model=Gemini(model="gemini-2.5-flash"),
        instruction="Agent B instruction",
    )
    app = App(
        name="multi_agent_seed_app",
        root_agent=Workflow(
            name="wf_root", edges=[("START", agent_a, agent_b)]
        ),
        context_cache_config=ContextCacheConfig(
            cache_intervals=5, ttl_seconds=3600
        ),
    )
    runner = testing_utils.InMemoryRunner(app=app)

    with patch.object(
        Gemini,
        "api_client",
        new_callable=mock.PropertyMock,
        return_value=mock_client,
    ):
      await runner.run_async("hello")

    assert len(seen_configs) == 2
    assert seen_configs[0].cached_content == "cachedContents/seed-a"
    assert seen_configs[0].system_instruction is None
    assert seen_configs[1].cached_content is None
    assert "Agent B instruction" in (seen_configs[1].system_instruction or "")

  @pytest.mark.parametrize(
      "refusal_message",
      [
          (
              "Model `gemini-4-hydrogen` does not support explicit context"
              " caching."
          ),
          "Explicit caching is not supported for models/gemini-4-hydrogen.",
          (
              "Model `gemma-4` is not supported for context caching. Please"
              " use Gemini or OpenMaaS models that are enabled for context"
              " caching."
          ),
      ],
  )
  async def test_explicit_caching_refusal_is_remembered_and_logged_once(
      self,
      refusal_message: str,
      caplog: pytest.LogCaptureFixture,
  ) -> None:
    """Explicit caching refusal stops later create calls and warns once."""
    refusal = _caching_error(refusal_message)
    self.manager.genai_client.aio.caches.create = AsyncMock(side_effect=refusal)

    turn_1 = self.create_llm_request(contents_count=1)
    turn_1.model = "gemini-4-hydrogen"
    turn_1_metadata = await self.manager.handle_context_caching(turn_1)

    turn_2 = self.create_llm_request(
        cache_metadata=turn_1_metadata, contents_count=3
    )
    turn_2.model = "gemini-4-hydrogen"
    turn_2.cacheable_contents_token_count = 10_000

    with caplog.at_level(
        logging.WARNING, logger=gemini_context_cache_manager.logger.name
    ):
      turn_2_metadata = await self.manager.handle_context_caching(turn_2)

      turn_3 = self.create_llm_request(
          cache_metadata=turn_2_metadata, contents_count=5
      )
      turn_3.model = "gemini-4-hydrogen"
      turn_3.cacheable_contents_token_count = 15_000
      turn_3_metadata = await self.manager.handle_context_caching(turn_3)

    self.manager.genai_client.aio.caches.create.assert_awaited_once()
    for req, expected_len in ((turn_2, 3), (turn_3, 5)):
      assert req.config.cached_content is None
      assert req.config.system_instruction == "Test instruction"
      assert len(req.contents) == expected_len
    assert turn_2_metadata is not None and turn_2_metadata.cache_name is None
    assert turn_3_metadata is not None and turn_3_metadata.cache_name is None

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "gemini-4-hydrogen" in warnings[0].getMessage()
    assert "ContextCacheConfig has no effect" in warnings[0].getMessage()
    assert "Failed to create cache" not in caplog.text

  @pytest.mark.parametrize(
      "sub_minimum_message",
      [
          (
              "The cached content is of 507 tokens. The minimum token count to"
              " start explicit caching is 4096."
          ),
          (
              "Cached content is too small. total_token_count=509,"
              " min_total_token_count=1024"
          ),
      ],
  )
  async def test_sub_minimum_cache_error_is_retried_on_next_turn(
      self,
      sub_minimum_message: str,
  ) -> None:
    """A sub-minimum 400 error is not remembered across later, larger turns."""
    sub_min_error = _caching_error(sub_minimum_message)
    created_cache = AsyncMock()
    created_cache.name = "cachedContents/created-after-growth"
    self.manager.genai_client.aio.caches.create = AsyncMock(
        side_effect=[sub_min_error, created_cache]
    )

    endpoint_model = "projects/test/locations/us-central1/endpoints/tuned-model"
    turn_1 = self.create_llm_request(contents_count=1)
    turn_1.model = endpoint_model
    turn_1_metadata = await self.manager.handle_context_caching(turn_1)

    turn_2 = self.create_llm_request(
        cache_metadata=turn_1_metadata, contents_count=1
    )
    turn_2.model = endpoint_model
    turn_2.cacheable_contents_token_count = 600
    turn_2_metadata = await self.manager.handle_context_caching(turn_2)

    assert turn_2_metadata is not None
    assert turn_2_metadata.cache_name is None

    turn_3 = self.create_llm_request(
        cache_metadata=turn_2_metadata, contents_count=3
    )
    turn_3.model = endpoint_model
    turn_3.cacheable_contents_token_count = 8_000
    turn_3_metadata = await self.manager.handle_context_caching(turn_3)

    assert self.manager.genai_client.aio.caches.create.await_count == 2
    assert turn_3_metadata is not None
    assert turn_3_metadata.cache_name == "cachedContents/created-after-growth"

  async def test_explicit_caching_refusal_does_not_affect_supported_models(
      self,
  ) -> None:
    """Remembering a refusal for one model leaves supported models unchanged."""
    refusal = _caching_error(
        "Model `gemini-4-hydrogen` does not support explicit context caching."
    )
    supported_cache = AsyncMock()
    supported_cache.name = "cachedContents/gemini-25"
    self.manager.genai_client.aio.caches.create = AsyncMock(
        side_effect=[refusal, supported_cache]
    )

    g4_turn_1 = self.create_llm_request(contents_count=1)
    g4_turn_1.model = "gemini-4-hydrogen"
    g4_meta_1 = await self.manager.handle_context_caching(g4_turn_1)

    g4_turn_2 = self.create_llm_request(
        cache_metadata=g4_meta_1, contents_count=2
    )
    g4_turn_2.model = "gemini-4-hydrogen"
    g4_turn_2.cacheable_contents_token_count = 10_000
    g4_meta_2 = await self.manager.handle_context_caching(g4_turn_2)

    g4_turn_3 = self.create_llm_request(
        cache_metadata=g4_meta_2, contents_count=3
    )
    g4_turn_3.model = "gemini-4-hydrogen"
    g4_turn_3.cacheable_contents_token_count = 12_000
    await self.manager.handle_context_caching(g4_turn_3)

    supported_turn_1 = self.create_llm_request(contents_count=0)
    supported_turn_1.model = "gemini-2.5-flash"
    supported_turn_1.config.system_instruction = "x" * 12_000
    supported_meta_1 = await self.manager.handle_context_caching(
        supported_turn_1
    )

    supported_turn_2 = self.create_llm_request(
        cache_metadata=supported_meta_1, contents_count=0
    )
    supported_turn_2.model = "gemini-2.5-flash"
    supported_turn_2.config.system_instruction = "x" * 12_000
    supported_turn_2.cacheable_contents_token_count = 4_000
    supported_meta_2 = await self.manager.handle_context_caching(
        supported_turn_2
    )

    assert self.manager.genai_client.aio.caches.create.await_count == 2
    assert supported_meta_2 is not None
    assert supported_meta_2.cache_name == "cachedContents/gemini-25"

  async def test_switching_from_active_cache_to_refusing_model_cleans_up_once(
      self,
  ) -> None:
    """Switching a cached session to a refusing model cleans up the old cache."""
    refusal = _caching_error(
        "Model `gemini-4-hydrogen` does not support explicit context caching."
    )
    self.manager.genai_client.aio.caches.create = AsyncMock(side_effect=refusal)
    self.manager.genai_client.aio.caches.delete = AsyncMock()

    flash_request = self.create_llm_request(contents_count=0)
    flash_fp = await self.manager.handle_context_caching(flash_request)
    assert flash_fp is not None
    active_flash_cache = CacheMetadata(
        cache_name="cachedContents/flash-cache",
        expire_time=time.time() + 1_800,
        fingerprint=flash_fp.fingerprint,
        invocations_used=1,
        contents_count=flash_fp.contents_count,
        created_at=time.time(),
    )

    g4_turn_1 = self.create_llm_request(
        cache_metadata=active_flash_cache, contents_count=1
    )
    g4_turn_1.model = "gemini-4-hydrogen"
    g4_turn_1.cacheable_contents_token_count = 10_000
    g4_meta_1 = await self.manager.handle_context_caching(g4_turn_1)

    assert g4_meta_1 is not None and g4_meta_1.cache_name is None
    assert g4_turn_1.config.cached_content is None
    self.manager.genai_client.aio.caches.delete.assert_awaited_once_with(
        name="cachedContents/flash-cache"
    )
    self.manager.genai_client.aio.caches.create.assert_not_awaited()

    g4_turn_2 = self.create_llm_request(
        cache_metadata=g4_meta_1, contents_count=2
    )
    g4_turn_2.model = "gemini-4-hydrogen"
    g4_turn_2.cacheable_contents_token_count = 12_000
    g4_meta_2 = await self.manager.handle_context_caching(g4_turn_2)

    g4_turn_3 = self.create_llm_request(
        cache_metadata=g4_meta_2, contents_count=3
    )
    g4_turn_3.model = "gemini-4-hydrogen"
    g4_turn_3.cacheable_contents_token_count = 14_000
    await self.manager.handle_context_caching(g4_turn_3)

    self.manager.genai_client.aio.caches.delete.assert_awaited_once()
    self.manager.genai_client.aio.caches.create.assert_awaited_once()

  async def test_explicit_caching_refusal_is_shared_by_later_managers(
      self,
  ) -> None:
    """A manager built after the refusal makes no create call for that model."""
    self.manager.genai_client.aio.caches.create = AsyncMock(
        side_effect=_caching_error(
            "Model `gemini-4-hydrogen` does not support explicit context"
            " caching."
        )
    )
    turn_1 = self.create_llm_request(contents_count=1)
    turn_1.model = "gemini-4-hydrogen"
    turn_1_metadata = await self.manager.handle_context_caching(turn_1)
    turn_2 = self.create_llm_request(
        cache_metadata=turn_1_metadata, contents_count=3
    )
    turn_2.model = "gemini-4-hydrogen"
    turn_2.cacheable_contents_token_count = 10_000
    turn_2_metadata = await self.manager.handle_context_caching(turn_2)

    later_manager = GeminiContextCacheManager(self.manager.genai_client)
    turn_3 = self.create_llm_request(
        cache_metadata=turn_2_metadata, contents_count=5
    )
    turn_3.model = "gemini-4-hydrogen"
    turn_3.cacheable_contents_token_count = 15_000
    await later_manager.handle_context_caching(turn_3)

    self.manager.genai_client.aio.caches.create.assert_awaited_once()
    assert turn_3.config.cached_content is None

  async def test_explicit_caching_refusal_is_scoped_to_backend(self) -> None:
    """A refusal on one backend still lets another backend create caches."""
    self.manager.genai_client.aio.caches.create = AsyncMock(
        side_effect=_caching_error(
            "Explicit caching is not supported for models/gemini-4-hydrogen."
        )
    )
    vertex_client = AsyncMock(spec=Client)
    vertex_client.vertexai = True
    vertex_cache = AsyncMock()
    vertex_cache.name = "cachedContents/vertex-cache"
    vertex_client.aio.caches.create = AsyncMock(return_value=vertex_cache)
    vertex_manager = GeminiContextCacheManager(vertex_client)

    for manager in (self.manager, vertex_manager):
      turn_1 = self.create_llm_request(contents_count=1)
      turn_1.model = "gemini-4-hydrogen"
      turn_1_metadata = await manager.handle_context_caching(turn_1)
      turn_2 = self.create_llm_request(
          cache_metadata=turn_1_metadata, contents_count=3
      )
      turn_2.model = "gemini-4-hydrogen"
      turn_2.cacheable_contents_token_count = 10_000
      turn_2_metadata = await manager.handle_context_caching(turn_2)

    vertex_client.aio.caches.create.assert_awaited_once()
    assert turn_2_metadata.cache_name == "cachedContents/vertex-cache"

  @pytest.mark.parametrize(
      ("create_http_options", "expected_version", "expected_timeout"),
      [
          (None, "v1beta", None),
          (types.HttpOptions(timeout=5000), "v1beta", 5000),
          (types.HttpOptions(api_version="v1alpha"), "v1alpha", None),
      ],
  )
  async def test_default_dev_client_sets_v1beta_on_cache_create_and_delete(
      self,
      create_http_options: types.HttpOptions | None,
      expected_version: str,
      expected_timeout: int | None,
  ) -> None:
    """Default Developer API clients send v1beta on cache create and delete."""
    client = AsyncMock(spec=Client)
    client.vertexai = False
    client.is_default_api_version = True
    created_cache = AsyncMock()
    created_cache.name = "cachedContents/default-dev-cache"
    client.aio.caches.create = AsyncMock(return_value=created_cache)
    client.aio.caches.delete = AsyncMock()
    manager = GeminiContextCacheManager(client)

    original_version = (
        create_http_options.api_version
        if create_http_options is not None
        else None
    )
    request = self.create_llm_request()
    request.cache_config = ContextCacheConfig(
        min_tokens=100, create_http_options=create_http_options
    )
    await manager._create_gemini_cache(request, cache_contents_count=1)
    await manager.cleanup_cache("cachedContents/default-dev-cache")

    create_config = client.aio.caches.create.call_args.kwargs["config"]
    assert create_config.http_options.api_version == expected_version
    assert create_config.http_options.timeout == expected_timeout
    if create_http_options is not None:
      assert create_http_options.api_version == original_version
    delete_config = client.aio.caches.delete.call_args.kwargs["config"]
    assert delete_config.http_options.api_version == "v1beta"
    assert manager._cache_scope()["api_version"] == "v1beta"

  def test_cache_scope_unchanged_without_api_version_override(self) -> None:
    """Clients without a per-request version override keep the existing scope keys."""
    client = Client(
        api_key="test-api-key",
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    manager = GeminiContextCacheManager(client)

    assert "api_version" not in manager._cache_scope()

  async def test_request_api_version_used_consistently_for_default_dev_client(
      self,
  ) -> None:
    """Explicit manager api_version applies to create, delete, and scope."""
    client = AsyncMock(spec=Client)
    client.vertexai = False
    client.is_default_api_version = True
    created_cache = AsyncMock()
    created_cache.name = "cachedContents/explicit-v1alpha"
    client.aio.caches.create = AsyncMock(return_value=created_cache)
    client.aio.caches.delete = AsyncMock()
    manager = GeminiContextCacheManager(client, api_version="v1alpha")

    assert manager._cache_scope()["api_version"] == "v1alpha"

    turn_1 = self.create_llm_request(contents_count=1)
    turn_1_metadata = await manager.handle_context_caching(turn_1)
    assert turn_1_metadata is not None
    assert manager._cache_scope()["api_version"] == "v1alpha"

    turn_2 = self.create_llm_request(
        cache_metadata=turn_1_metadata, contents_count=3
    )
    turn_2.cacheable_contents_token_count = 10_000
    turn_2_metadata = await manager.handle_context_caching(turn_2)
    assert turn_2_metadata is not None

    expired_metadata = turn_2_metadata.model_copy(
        update={"invocations_used": 999}
    )
    turn_3 = self.create_llm_request(
        cache_metadata=expired_metadata, contents_count=3
    )
    turn_3.cacheable_contents_token_count = 10_000
    await manager.handle_context_caching(turn_3)
    await manager.cleanup_cache("cachedContents/outside-call")

    create_config = client.aio.caches.create.call_args.kwargs["config"]
    assert create_config.http_options.api_version == "v1alpha"
    assert client.aio.caches.delete.await_count == 2
    for call in client.aio.caches.delete.call_args_list:
      assert call.kwargs["config"].http_options.api_version == "v1alpha"
    assert manager._cache_scope()["api_version"] == "v1alpha"

  async def test_concurrent_requests_isolate_request_api_version(self) -> None:
    """Concurrent requests with distinct managers isolate their api_version."""
    client = AsyncMock(spec=Client)
    client.vertexai = False
    client.is_default_api_version = True
    barrier = asyncio.Barrier(2)

    async def create_after_interleave(*, model: str, config: Any) -> Any:
      del model
      await barrier.wait()
      created_cache = AsyncMock()
      created_cache.name = f"cachedContents/{config.http_options.api_version}"
      return created_cache

    client.aio.caches.create = AsyncMock(side_effect=create_after_interleave)
    alpha_manager = GeminiContextCacheManager(client, api_version="v1alpha")
    default_manager = GeminiContextCacheManager(client)

    turn_1_alpha = self.create_llm_request(contents_count=1)
    alpha_seed = await alpha_manager.handle_context_caching(turn_1_alpha)

    turn_1_default = self.create_llm_request(contents_count=1)
    default_seed = await default_manager.handle_context_caching(turn_1_default)
    assert alpha_seed is not None
    assert default_seed is not None
    assert alpha_seed.fingerprint != default_seed.fingerprint

    turn_2_alpha = self.create_llm_request(
        cache_metadata=alpha_seed, contents_count=1
    )
    turn_2_alpha.cacheable_contents_token_count = 10_000

    turn_2_default = self.create_llm_request(
        cache_metadata=default_seed, contents_count=1
    )
    turn_2_default.cacheable_contents_token_count = 10_000

    alpha_result, default_result = await asyncio.gather(
        alpha_manager.handle_context_caching(turn_2_alpha),
        default_manager.handle_context_caching(turn_2_default),
    )

    assert alpha_result is not None
    assert default_result is not None
    assert alpha_result.cache_name == "cachedContents/v1alpha"
    assert default_result.cache_name == "cachedContents/v1beta"
    assert alpha_result.fingerprint == alpha_seed.fingerprint
    assert default_result.fingerprint == default_seed.fingerprint

  async def test_non_default_client_ignores_request_api_version_on_cache(
      self,
  ) -> None:
    """Clients with explicit API versions keep existing cache http_options behavior."""
    client = AsyncMock(spec=Client)
    client.vertexai = False
    client.is_default_api_version = False
    created_cache = AsyncMock()
    created_cache.name = "cachedContents/non-default"
    client.aio.caches.create = AsyncMock(return_value=created_cache)
    client.aio.caches.delete = AsyncMock()
    manager = GeminiContextCacheManager(client)

    turn_1 = self.create_llm_request(contents_count=1)
    turn_1.config.http_options = types.HttpOptions(api_version="v1alpha")
    turn_1_metadata = await manager.handle_context_caching(turn_1)
    turn_2 = self.create_llm_request(
        cache_metadata=turn_1_metadata, contents_count=3
    )
    turn_2.config.http_options = types.HttpOptions(api_version="v1alpha")
    turn_2.cacheable_contents_token_count = 10_000
    await manager.handle_context_caching(turn_2)

    create_config = client.aio.caches.create.call_args.kwargs["config"]
    assert create_config.http_options is None
    assert "api_version" not in manager._cache_scope()
