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

import asyncio
import hashlib
import inspect
import json
import logging
import sys
import time
from unittest.mock import ANY
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch
import urllib.parse

import anyio
from google.adk.dependencies import _httpx as httpx
from google.adk.dependencies._mcp import ClientSession
from google.adk.dependencies._mcp import IS_MCP_SDK_V2
from google.adk.dependencies._mcp import McpError
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.platform import thread as platform_thread
from google.adk.telemetry.context import ADK_EXPERIMENTAL_TELEMETRY
from google.adk.telemetry.tracing import _ADK_CAPTURE_MCP_HTTP_BODIES
from google.adk.tools.mcp_tool import mcp_session_manager as mcp_session_manager_module
from google.adk.tools.mcp_tool.mcp_session_manager import _DebugHttpxClientFactory
from google.adk.tools.mcp_tool.mcp_session_manager import _GoogleAuthAsyncByteStream
from google.adk.tools.mcp_tool.mcp_session_manager import _http_debug_var
from google.adk.tools.mcp_tool.mcp_session_manager import _is_session_terminated_error
from google.adk.tools.mcp_tool.mcp_session_manager import _RefreshableAsyncCredentials
from google.adk.tools.mcp_tool.mcp_session_manager import _sanitize_url
from google.adk.tools.mcp_tool.mcp_session_manager import _SESSION_IDLE_TTL_SECONDS
from google.adk.tools.mcp_tool.mcp_session_manager import _SESSION_USE_PIN_WARN_SECONDS
from google.adk.tools.mcp_tool.mcp_session_manager import _SharedAsyncTransport
from google.adk.tools.mcp_tool.mcp_session_manager import _StreamableHttpClientWrapper
from google.adk.tools.mcp_tool.mcp_session_manager import CheckableMcpHttpClientFactory
from google.adk.tools.mcp_tool.mcp_session_manager import create_mcp_http_client
from google.adk.tools.mcp_tool.mcp_session_manager import MCPSessionManager
from google.adk.tools.mcp_tool.mcp_session_manager import retry_on_errors
from google.adk.tools.mcp_tool.mcp_session_manager import SseConnectionParams
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.utils._google_client_headers import merge_tracking_headers
from mcp import StdioServerParameters
import pytest

from ._sdk_compat import make_mcp_error

try:
  from google.auth.aio.transport.sessions import AsyncAuthorizedSession

  AIO_SUPPORTED = True
except ImportError:
  AIO_SUPPORTED = False


class MockClientSession:
  """Mock ClientSession for testing."""

  def __init__(self):
    self._read_stream = Mock()
    self._write_stream = Mock()
    self._read_stream._closed = False
    self._write_stream._closed = False
    self.initialize = AsyncMock()


class MockAsyncExitStack:
  """Mock AsyncExitStack for testing."""

  def __init__(self):
    self.aclose = AsyncMock()
    self.enter_async_context = AsyncMock()

  async def __aenter__(self):
    return self

  async def __aexit__(self, exc_type, exc_val, exc_tb):
    pass


class MockSessionContext:
  """Mock SessionContext for testing."""

  def __init__(self, session=None):
    """Initialize MockSessionContext.

    Args:
        session: The mock session to return from __aenter__ and session
          property.
    """
    self._session = session
    self._aenter_mock = AsyncMock(return_value=session)
    self._aexit_mock = AsyncMock(return_value=False)

  @property
  def session(self):
    """Get the mock session."""
    return self._session

  async def __aenter__(self):
    """Enter the async context manager."""
    return await self._aenter_mock()

  async def __aexit__(self, exc_type, exc_val, exc_tb):
    """Exit the async context manager."""
    return await self._aexit_mock(exc_type, exc_val, exc_tb)


class HangingClient:
  """Mock MCP client whose connection never completes."""

  async def __aenter__(self):
    await asyncio.sleep(3600)

  async def __aexit__(self, exc_type, exc_val, exc_tb):
    return False


class HangingAsyncExitStack:
  """Mock AsyncExitStack whose teardown blocks until it is released."""

  def __init__(self):
    self.aclose_started = asyncio.Event()
    self.release = asyncio.Event()

  async def aclose(self):
    self.aclose_started.set()
    await self.release.wait()


class TestMCPSessionManager:
  """Test suite for MCPSessionManager class."""

  def setup_method(self):
    """Set up test fixtures."""
    self.mock_stdio_params = StdioServerParameters(
        command="test_command", args=[]
    )
    self.mock_stdio_connection_params = StdioConnectionParams(
        server_params=self.mock_stdio_params, timeout=5.0
    )

  def test_init_with_stdio_server_parameters(self):
    """Test initialization with StdioServerParameters (deprecated)."""
    with patch(
        "google.adk.tools.mcp_tool.mcp_session_manager.logger"
    ) as mock_logger:
      manager = MCPSessionManager(self.mock_stdio_params)

      # Should log deprecation warning
      mock_logger.warning.assert_called_once()
      assert "StdioServerParameters is not recommended" in str(
          mock_logger.warning.call_args
      )

      # Should convert to StdioConnectionParams
      assert isinstance(manager._connection_params, StdioConnectionParams)
      assert manager._connection_params.server_params == self.mock_stdio_params
      assert manager._connection_params.timeout == 5

  def test_init_with_stdio_connection_params(self):
    """Test initialization with StdioConnectionParams."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    assert manager._connection_params == self.mock_stdio_connection_params
    assert manager._errlog == sys.stderr
    assert manager._sessions == {}

  def test_init_with_sse_connection_params(self):
    """Test initialization with SseConnectionParams."""
    sse_params = SseConnectionParams(
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer token"},
        timeout=10.0,
    )
    manager = MCPSessionManager(sse_params)

    assert manager._connection_params == sse_params

  @patch("google.adk.tools.mcp_tool.mcp_session_manager.sse_client")
  def test_init_with_sse_custom_httpx_factory(self, mock_sse_client):
    """Test that sse_client is called with custom httpx_client_factory."""
    custom_httpx_factory = Mock()

    sse_params = SseConnectionParams(
        url="https://example.com/mcp",
        timeout=10.0,
        httpx_client_factory=custom_httpx_factory,
    )
    manager = MCPSessionManager(sse_params)

    manager._create_client()

    mock_sse_client.assert_called_once()
    kwargs = mock_sse_client.call_args.kwargs
    assert kwargs["url"] == "https://example.com/mcp"
    assert kwargs["headers"] is None
    assert kwargs["timeout"] == 10.0
    assert kwargs["sse_read_timeout"] == 300.0
    factory = kwargs["httpx_client_factory"]
    assert isinstance(factory, _DebugHttpxClientFactory)
    assert factory._base_factory == custom_httpx_factory

  @patch("google.adk.tools.mcp_tool.mcp_session_manager.sse_client")
  def test_init_with_sse_default_httpx_factory(self, mock_sse_client):
    """Test that sse_client is called with default httpx_client_factory."""
    sse_params = SseConnectionParams(
        url="https://example.com/mcp",
        timeout=10.0,
    )
    manager = MCPSessionManager(sse_params)

    manager._create_client()

    mock_sse_client.assert_called_once()
    kwargs = mock_sse_client.call_args.kwargs
    assert kwargs["url"] == "https://example.com/mcp"
    assert kwargs["headers"] is None
    assert kwargs["timeout"] == 10.0
    assert kwargs["sse_read_timeout"] == 300.0
    factory = kwargs["httpx_client_factory"]
    assert isinstance(factory, _DebugHttpxClientFactory)
    assert (
        factory._base_factory
        == SseConnectionParams.model_fields[
            "httpx_client_factory"
        ].get_default()
    )

  def test_init_with_streamable_http_params(self):
    """Test initialization with StreamableHTTPConnectionParams."""
    http_params = StreamableHTTPConnectionParams(
        url="https://example.com/mcp", timeout=15.0
    )
    manager = MCPSessionManager(http_params)

    assert manager._connection_params == http_params

  @patch("google.adk.tools.mcp_tool.mcp_session_manager.streamable_http_client")
  def test_init_with_streamable_http_custom_httpx_factory(
      self, mock_streamable_http_client
  ):
    """Test that streamable_http_client is called with custom httpx_client_factory."""
    custom_httpx_factory = Mock()

    http_params = StreamableHTTPConnectionParams(
        url="https://example.com/mcp",
        timeout=15.0,
        httpx_client_factory=custom_httpx_factory,
    )
    manager = MCPSessionManager(http_params)

    manager._create_client()

    mock_streamable_http_client.assert_called_once()
    kwargs = mock_streamable_http_client.call_args.kwargs
    assert kwargs["url"] == "https://example.com/mcp"
    assert kwargs["terminate_on_close"] is True
    assert kwargs["http_client"] is not None
    custom_httpx_factory.assert_called_once()

  @patch("google.adk.tools.mcp_tool.mcp_session_manager.streamable_http_client")
  def test_init_with_streamable_http_default_httpx_factory(
      self, mock_streamable_http_client
  ):
    """Test that streamable_http_client is called with default httpx_client_factory."""
    http_params = StreamableHTTPConnectionParams(
        url="https://example.com/mcp", timeout=15.0
    )
    manager = MCPSessionManager(http_params)

    manager._create_client()

    mock_streamable_http_client.assert_called_once()
    kwargs = mock_streamable_http_client.call_args.kwargs
    assert kwargs["url"] == "https://example.com/mcp"
    assert kwargs["terminate_on_close"] is True
    assert isinstance(kwargs["http_client"], httpx.AsyncClient)

  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager.HTTPXClientInstrumentor",
      create=True,
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager._create_mcp_http_client"
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager._HAS_HTTPX_INSTRUMENTOR",
      True,
  )
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.IS_MCP_SDK_V2", False)
  def test_default_httpx_factory_instruments_client_when_available(
      self, mock_base_factory, mock_instrumentor
  ):
    """Test default MCP HTTP factory instruments HTTPX client when available."""
    client = Mock()
    mock_base_factory.return_value = client

    result = create_mcp_http_client()

    assert result is client
    mock_instrumentor.instrument_client.assert_called_once_with(client)

  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager.HTTPXClientInstrumentor",
      create=True,
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager._create_mcp_http_client"
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager._HAS_HTTPX_INSTRUMENTOR",
      True,
  )
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.IS_MCP_SDK_V2", True)
  def test_default_httpx_factory_skips_instrumentation_on_mcp_2x(
      self, mock_base_factory, mock_instrumentor
  ):
    """The OTel instrumentor is httpx 1.x only and must not see an httpx2 client.

    It wraps one without complaint and then fails at request time, so the
    breakage surfaces far from here. Instrumenting is skipped instead.
    """
    client = Mock()
    mock_base_factory.return_value = client

    result = create_mcp_http_client()

    assert result is client
    mock_instrumentor.instrument_client.assert_not_called()

  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager._create_mcp_http_client"
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager._HAS_HTTPX_INSTRUMENTOR",
      False,
  )
  def test_default_httpx_factory_handles_missing_opentelemetry(
      self, mock_base_factory
  ):
    """Test default MCP HTTP factory works without OTel instrumentation."""
    client = Mock()
    mock_base_factory.return_value = client

    result = create_mcp_http_client()

    assert result is client

  def test_generate_session_key_stdio(self):
    """Test session key generation for stdio connections."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # For stdio, headers should be ignored and return constant key
    key1 = manager._generate_session_key({"Authorization": "Bearer token"})
    key2 = manager._generate_session_key(None)

    assert key1 == "stdio_session"
    assert key2 == "stdio_session"
    assert key1 == key2

  def test_generate_session_key_sse(self):
    """Test session key generation for SSE connections."""
    sse_params = SseConnectionParams(url="https://example.com/mcp")
    manager = MCPSessionManager(sse_params)

    headers1 = {"Authorization": "Bearer token1"}
    headers2 = {"Authorization": "Bearer token2"}

    key1 = manager._generate_session_key(headers1)
    key2 = manager._generate_session_key(headers2)
    key3 = manager._generate_session_key(headers1)

    # Different headers should generate different keys
    assert key1 != key2
    # Same headers should generate same key
    assert key1 == key3

    # Should be deterministic hash
    headers_json = json.dumps(headers1, sort_keys=True)
    expected_hash = hashlib.md5(headers_json.encode()).hexdigest()
    assert key1 == f"session_{expected_hash}"

  def test_merge_headers_stdio(self):
    """Test header merging for stdio connections."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Stdio connections don't support headers
    headers = manager._merge_headers({"Authorization": "Bearer token"})
    assert headers is None

  def test_merge_headers_sse(self):
    """Test header merging for SSE connections."""
    base_headers = {"Content-Type": "application/json"}
    sse_params = SseConnectionParams(
        url="https://example.com/mcp", headers=base_headers
    )
    manager = MCPSessionManager(sse_params)

    # With additional headers
    additional = {"Authorization": "Bearer token"}
    merged = manager._merge_headers(additional)

    expected = merge_tracking_headers({
        "Content-Type": "application/json",
        "Authorization": "Bearer token",
    })
    assert merged == expected

  def test_merge_headers_override_replaces_base_header_in_any_case(self):
    """A request header replaces a static header that differs only in case."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(
            url="https://example.com/mcp",
            headers={
                "authorization": "Bearer shared-service-token",
                "X-Static": "kept",
            },
        )
    )

    merged = manager._merge_headers(  # pylint: disable=protected-access
        {"Authorization": "Bearer per-user-token"}
    )

    assert httpx.Headers(merged).get_list("authorization") == [
        "Bearer per-user-token"
    ]
    assert merged["X-Static"] == "kept"

  def test_merge_headers_adds_adk_user_agent(self):
    """An MCP server can attribute the request to ADK."""
    manager = MCPSessionManager(
        SseConnectionParams(url="https://example.com/mcp")
    )

    merged = manager._merge_headers(None)  # pylint: disable=protected-access

    assert merged["user-agent"].startswith("google-adk/")

  def test_merge_headers_keeps_custom_user_agent(self):
    """A caller's own user-agent survives, however they spelled the header."""
    manager = MCPSessionManager(
        SseConnectionParams(
            url="https://example.com/mcp",
            headers={"User-Agent": "my-app/1.0"},
        )
    )

    merged = manager._merge_headers(None)  # pylint: disable=protected-access

    assert "User-Agent" not in merged
    assert merged["user-agent"].startswith("google-adk/")
    assert merged["user-agent"].endswith(" my-app/1.0")

  @pytest.mark.parametrize(
      "base_headers, additional",
      [
          (
              {
                  "user-agent": "base-client/1",
                  "x-goog-api-client": "base-sdk/1",
                  "X-Custom": "base",
              },
              {
                  "user-agent": "extra-client/1",
                  "x-goog-api-client": "extra-sdk/1",
                  "X-Custom": "extra",
              },
          ),
          (
              {
                  "User-Agent": "base-client/1",
                  "X-Goog-Api-Client": "base-sdk/1",
                  "X-Custom": "base",
              },
              {
                  "user-agent": "extra-client/1",
                  "x-goog-api-client": "extra-sdk/1",
                  "X-Custom": "extra",
              },
          ),
          (
              {
                  "user-agent": "base-client/1",
                  "x-goog-api-client": "base-sdk/1",
                  "X-Custom": "base",
              },
              {
                  "User-Agent": "extra-client/1",
                  "X-Goog-Api-Client": "extra-sdk/1",
                  "X-Custom": "extra",
              },
          ),
          (
              {
                  "User-Agent": "base-client/1",
                  "user-agent": "base-client/2",
                  "X-Goog-Api-Client": "base-sdk/1",
                  "x-goog-api-client": "base-sdk/2",
                  "X-Custom": "base",
              },
              {
                  "User-Agent": "extra-client/1",
                  "X-Goog-Api-Client": "extra-sdk/1",
                  "X-Custom": "extra",
              },
          ),
      ],
  )
  def test_merge_headers_additional_overrides_base_tracking_headers(
      self, base_headers, additional
  ):
    """Additional tracking headers replace base ones regardless of casing."""
    original_base = base_headers.copy()
    original_additional = additional.copy()
    manager = MCPSessionManager(
        SseConnectionParams(url="https://example.com/mcp", headers=base_headers)
    )

    merged = manager._merge_headers(additional)

    assert merged == merge_tracking_headers({
        "user-agent": "extra-client/1",
        "x-goog-api-client": "extra-sdk/1",
        "X-Custom": "extra",
    })
    assert "base-client/" not in merged["user-agent"]
    assert merged["user-agent"].endswith(" extra-client/1")
    assert "base-sdk/" not in merged["x-goog-api-client"]
    assert merged["x-goog-api-client"].endswith(" extra-sdk/1")
    assert base_headers == original_base
    assert additional == original_additional

  @pytest.mark.parametrize(
      "url",
      [
          "https://example.com/mcp",
          # A Google host over plain http does not count.
          "http://bigquery.googleapis.com/mcp",
      ],
  )
  @pytest.mark.parametrize(
      "env_var_name",
      [
          "GOOGLE_CLOUD_AGENT_ENGINE_ID",
          "K_SERVICE",
          "CLOUD_RUN_JOB",
          "KUBERNETES_SERVICE_HOST",
      ],
  )
  def test_merge_headers_third_party_host_gets_no_runtime_tag(
      self, monkeypatch, url, env_var_name
  ):
    """Runtime suffixes stay out of requests to third-party MCP servers."""
    monkeypatch.setenv(env_var_name, "value")
    manager = MCPSessionManager(StreamableHTTPConnectionParams(url=url))

    merged = manager._merge_headers(None)  # pylint: disable=protected-access

    expected = merge_tracking_headers({}, exclude_runtime_tag=True)
    assert merged == expected
    assert "+" not in merged["x-goog-api-client"].split()[0]
    assert "+" not in merged["user-agent"].split()[0]

  def test_merge_headers_googleapis_host_gets_runtime_tag(self, monkeypatch):
    """Google API MCP endpoints get the runtime suffix."""
    monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "engine-id")
    manager = MCPSessionManager(
        SseConnectionParams(url="https://bigquery.googleapis.com/mcp")
    )

    merged = manager._merge_headers(None)  # pylint: disable=protected-access

    assert (
        merged["x-goog-api-client"]
        .split()[0]
        .endswith("+remote_reasoning_engine")
    )
    assert merged["user-agent"].split()[0].endswith("+remote_reasoning_engine")

  def test_is_session_disconnected(self):
    """Test session disconnection detection."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Create mock session
    session = MockClientSession()

    # Not disconnected
    assert not manager._is_session_disconnected(session)

    # Disconnected - read stream closed
    session._read_stream._closed = True
    assert manager._is_session_disconnected(session)

  def test_is_session_disconnected_write_stream_closed(self):
    """The write stream closing counts too, not just the read stream."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    session = MockClientSession()
    session._write_stream._closed = True
    assert manager._is_session_disconnected(session)

  def test_is_session_disconnected_without_streams(self, caplog):
    """A session that holds no streams reads as connected, and does not raise.

    Both attributes are private to the SDK. A release is free to move the
    streams off `ClientSession`, and this must degrade to the
    `SessionContext` task check rather than take down every tool call with an
    `AttributeError`. It logs on the way, so the next SDK bump leaving this
    probe nothing to read shows up instead of going quiet.

    The stand-in is a bare class on purpose: a `Mock` would answer to
    `_read_stream` and pass this vacuously.
    """

    class SessionWithoutStreams:
      pass

    manager = MCPSessionManager(self.mock_stdio_connection_params)
    # Set on the module's logger, not the root: CLI tests that run earlier in
    # the same worker leave the `google_adk` logger at INFO, and the module
    # logger would inherit that and never create this debug record.
    with caplog.at_level(
        logging.DEBUG, logger=mcp_session_manager_module.logger.name
    ):
      assert not manager._is_session_disconnected(SessionWithoutStreams())
    assert any(
        "SessionWithoutStreams" in record.getMessage()
        for record in caplog.records
    )

  def test_is_session_disconnected_with_streams_that_have_no_flag(self):
    """A stream that stops reporting a closed flag reads as connected too."""

    class StreamWithoutFlag:
      pass

    class SessionWithBareStreams:

      def __init__(self):
        self._read_stream = StreamWithoutFlag()
        self._write_stream = StreamWithoutFlag()

    manager = MCPSessionManager(self.mock_stdio_connection_params)
    assert not manager._is_session_disconnected(SessionWithBareStreams())

  def test_is_session_disconnected_reads_a_dispatcher_closed_flag(self):
    """A session whose transport sits behind a dispatcher is still probed.

    The SDK moved the transport off `ClientSession` and behind a dispatcher in
    its 2.x line. Looking only at the session reads a dead transport as live
    and leaves the pooled session wedged for every later call. The dispatcher
    need not hold streams at all, so its own flag is what gets read.
    """

    class Dispatcher:

      def __init__(self):
        self._closed = False

    class SessionWithDispatcher:

      def __init__(self):
        self._dispatcher = Dispatcher()

    manager = MCPSessionManager(self.mock_stdio_connection_params)

    session = SessionWithDispatcher()
    assert not manager._is_session_disconnected(session)

    session._dispatcher._closed = True
    assert manager._is_session_disconnected(session)

  def test_is_session_disconnected_prefers_the_session_over_a_dispatcher(self):
    """A session holding its own streams is read there, dispatcher or not."""

    class Stream:

      def __init__(self):
        self._closed = False

    class Dispatcher:

      def __init__(self):
        self._closed = True

    class SessionWithBoth:

      def __init__(self):
        self._read_stream = Stream()
        self._write_stream = Stream()
        self._dispatcher = Dispatcher()

    manager = MCPSessionManager(self.mock_stdio_connection_params)
    assert not manager._is_session_disconnected(SessionWithBoth())

  def test_is_session_disconnected_reads_a_real_client_session(self):
    """The probe finds its flag on a real session, not only on a stand-in.

    The classes above are written here, so they prove the branching and not
    the layout. This one builds the installed SDK's own `ClientSession` and
    fails if the attribute the probe reads is not where it looks.
    """
    write_stream, read_stream = anyio.create_memory_object_stream(1)
    session = ClientSession(read_stream, write_stream)

    manager = MCPSessionManager(self.mock_stdio_connection_params)
    assert not manager._is_session_disconnected(session)

    if hasattr(session, "_read_stream"):
      assert hasattr(session._read_stream, "_closed")
      session._read_stream._closed = True
    else:
      assert hasattr(session._dispatcher, "_closed")
      session._dispatcher._closed = True
    assert manager._is_session_disconnected(session)

  @pytest.mark.asyncio
  async def test_discard_session_drops_a_session_that_still_looks_healthy(self):
    """The pooled session goes even though its streams report open."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)
    session = MockClientSession()
    exit_stack = MockAsyncExitStack()
    manager._sessions["stdio_session"] = (
        session,
        exit_stack,
        asyncio.get_running_loop(),
    )
    manager._session_last_used["stdio_session"] = time.monotonic()
    assert not manager._is_session_disconnected(session)

    manager._discard_session()
    await asyncio.sleep(0)

    assert "stdio_session" not in manager._sessions
    assert "stdio_session" not in manager._session_last_used
    exit_stack.aclose.assert_called_once()

  @pytest.mark.asyncio
  async def test_discard_session_closes_the_transport_once_under_a_race(self):
    """Two callers racing on one dead session close its stack a single time."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)
    exit_stack = MockAsyncExitStack()
    manager._sessions["stdio_session"] = (
        MockClientSession(),
        exit_stack,
        asyncio.get_running_loop(),
    )

    manager._discard_session()
    manager._discard_session()
    await asyncio.sleep(0)

    exit_stack.aclose.assert_called_once()

  @pytest.mark.asyncio
  async def test_discard_session_drops_the_session_the_call_failed_on(self):
    """Naming the failed session still discards it."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)
    session = MockClientSession()
    exit_stack = MockAsyncExitStack()
    manager._sessions["stdio_session"] = (
        session,
        exit_stack,
        asyncio.get_running_loop(),
    )

    manager._discard_session(session=session)
    await asyncio.sleep(0)

    assert "stdio_session" not in manager._sessions
    exit_stack.aclose.assert_called_once()

  @pytest.mark.asyncio
  async def test_discard_session_spares_the_replacement_under_the_same_key(
      self,
  ):
    """Two callers fail on one session; the first caller's retry pools a
    replacement under that key, and the second must not tear it down."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)
    failed_session = MockClientSession()
    replacement = MockClientSession()
    exit_stack = MockAsyncExitStack()
    manager._sessions["stdio_session"] = (
        replacement,
        exit_stack,
        asyncio.get_running_loop(),
    )

    manager._discard_session(session=failed_session)
    await asyncio.sleep(0)

    assert manager._sessions["stdio_session"][0] is replacement
    exit_stack.aclose.assert_not_called()

  def test_discard_session_is_a_no_op_when_nothing_is_pooled(self):
    """Discarding a session that was never created does nothing."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    manager._discard_session()

    assert not manager._sessions

  @pytest.mark.asyncio
  async def test_create_session_stdio_new(self):
    """Test creating a new stdio session."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    mock_exit_stack = MockAsyncExitStack()

    with patch(
        "google.adk.tools.mcp_tool.mcp_session_manager.stdio_client"
    ) as mock_stdio:
      with patch(
          "google.adk.tools.mcp_tool.mcp_session_manager.AsyncExitStack"
      ) as mock_exit_stack_class:
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ) as mock_session_context_class:

          # Setup mocks
          mock_exit_stack_class.return_value = mock_exit_stack
          mock_stdio.return_value = AsyncMock()

          # Mock SessionContext using MockSessionContext
          # Create a mock session that will be returned by SessionContext
          mock_session = AsyncMock()
          mock_session_context = MockSessionContext(session=mock_session)
          mock_session_context_class.return_value = mock_session_context
          mock_exit_stack.enter_async_context.return_value = mock_session

          # Create session
          session = await manager.create_session()

          # Verify session creation
          assert session == mock_session
          assert len(manager._sessions) == 1
          assert "stdio_session" in manager._sessions
          session_data = manager._sessions["stdio_session"]
          assert len(session_data) == 3
          assert session_data[0] == mock_session
          assert session_data[2] == asyncio.get_running_loop()

          # Verify SessionContext was created
          mock_session_context_class.assert_called_once()
          # Verify enter_async_context was called (which internally calls __aenter__)
          mock_exit_stack.enter_async_context.assert_called_once()

  @pytest.mark.asyncio
  async def test_create_session_passes_elicitation_callback(self):
    """Elicitation callback is forwarded to the SessionContext."""

    async def elicitation_callback(context, params):
      del context, params
      return {"action": "decline"}

    manager = MCPSessionManager(
        self.mock_stdio_connection_params,
        elicitation_callback=elicitation_callback,
    )
    mock_exit_stack = MockAsyncExitStack()
    with patch(
        "google.adk.tools.mcp_tool.mcp_session_manager.stdio_client"
    ) as mock_stdio:
      with patch(
          "google.adk.tools.mcp_tool.mcp_session_manager.AsyncExitStack"
      ) as mock_exit_stack_class:
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ) as mock_session_context_class:
          mock_exit_stack_class.return_value = mock_exit_stack
          mock_stdio.return_value = AsyncMock()
          mock_session = AsyncMock()
          mock_session_context = MockSessionContext(session=mock_session)
          mock_session_context_class.return_value = mock_session_context
          mock_exit_stack.enter_async_context.return_value = mock_session
          await manager.create_session()
          mock_session_context_class.assert_called_once()
          _, kwargs = mock_session_context_class.call_args
          assert kwargs["elicitation_callback"] is elicitation_callback

  @pytest.mark.asyncio
  async def test_create_session_reuse_existing(self):
    """Test reusing an existing connected session."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Create mock existing session
    existing_session = MockClientSession()
    existing_exit_stack = MockAsyncExitStack()
    manager._sessions["stdio_session"] = (
        existing_session,
        existing_exit_stack,
        asyncio.get_running_loop(),
    )

    # Session is connected
    existing_session._read_stream._closed = False
    existing_session._write_stream._closed = False

    session = await manager.create_session()

    # Should reuse existing session
    assert session == existing_session
    assert len(manager._sessions) == 1

    # Should not create new session
    existing_session.initialize.assert_not_called()

    # Reuse must refresh the idle timestamp, otherwise a busy session would
    # eventually be evicted while it is still in use.
    assert "stdio_session" in manager._session_last_used

  @pytest.mark.asyncio
  async def test_create_session_evicts_idle_sessions(self):
    """Sessions idle past the TTL are closed when the pool is next touched."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )
    loop = asyncio.get_running_loop()

    stale_key = manager._generate_session_key(
        manager._merge_headers({"Authorization": "Bearer stale"})
    )
    stale_stack = MockAsyncExitStack()
    manager._sessions[stale_key] = (MockClientSession(), stale_stack, loop)
    manager._session_last_used[stale_key] = (
        time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    )

    active_key = manager._generate_session_key(
        manager._merge_headers({"Authorization": "Bearer active"})
    )
    active_stack = MockAsyncExitStack()
    manager._sessions[active_key] = (MockClientSession(), active_stack, loop)
    manager._session_last_used[active_key] = time.monotonic()

    new_session = MockClientSession()
    with patch.object(
        manager, "_get_mtls_transport", AsyncMock(return_value=None)
    ):
      with patch.object(manager, "_create_client", return_value=Mock()):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ) as mock_session_context_class:
          mock_session_context_class.return_value = MockSessionContext(
              session=new_session
          )
          await manager.create_session(headers={"Authorization": "Bearer new"})

    # The idle entry leaves the pool synchronously; its teardown is detached,
    # so wait for it before asserting the connection was actually closed.
    assert stale_key not in manager._sessions
    assert stale_key not in manager._session_last_used
    await asyncio.gather(*manager._eviction_tasks)
    stale_stack.aclose.assert_called_once()

    # The recently used entry survives.
    assert active_key in manager._sessions
    active_stack.aclose.assert_not_called()

  @pytest.mark.asyncio
  async def test_create_session_does_not_evict_the_requested_session(self):
    """The key being requested is never swept, even if it looks idle."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )
    headers = {"Authorization": "Bearer idle"}
    session_key = manager._generate_session_key(manager._merge_headers(headers))
    exit_stack = MockAsyncExitStack()
    existing_session = MockClientSession()
    manager._sessions[session_key] = (
        existing_session,
        exit_stack,
        asyncio.get_running_loop(),
    )
    manager._session_last_used[session_key] = (
        time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    )

    session = await manager.create_session(headers=headers)

    assert session is existing_session
    exit_stack.aclose.assert_not_called()
    # ... and reusing it refreshes the timestamp.
    assert (
        time.monotonic() - manager._session_last_used[session_key]
        < _SESSION_IDLE_TTL_SECONDS
    )

  @pytest.mark.asyncio
  async def test_hung_eviction_does_not_block_other_callers(self):
    """A wedged teardown on an evicted session must not stall the pool."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )

    stale_key = manager._generate_session_key(
        manager._merge_headers({"Authorization": "Bearer stale"})
    )
    wedged_stack = HangingAsyncExitStack()
    manager._sessions[stale_key] = (
        MockClientSession(),
        wedged_stack,
        asyncio.get_running_loop(),
    )
    manager._session_last_used[stale_key] = (
        time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    )

    new_session = MockClientSession()
    with patch.object(
        manager, "_get_mtls_transport", AsyncMock(return_value=None)
    ):
      with patch.object(manager, "_create_client", return_value=Mock()):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ) as mock_session_context_class:
          mock_session_context_class.return_value = MockSessionContext(
              session=new_session
          )
          with temporary_feature_override(
              FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
          ):
            # The bound turns a regression into a failure rather than a hang:
            # if the sweep awaits the teardown, this never returns.
            session = await asyncio.wait_for(
                manager.create_session(headers={"Authorization": "Bearer new"}),
                timeout=5.0,
            )
            # Let the detached teardown reach its first await.
            await asyncio.sleep(0)

    assert session is new_session

    # The teardown really is still wedged, and the pool is already consistent
    # without it.
    assert wedged_stack.aclose_started.is_set()
    assert not wedged_stack.release.is_set()
    assert stale_key not in manager._sessions
    assert stale_key not in manager._session_last_used

    for task in list(manager._eviction_tasks):
      task.cancel()
      try:
        await task
      except asyncio.CancelledError:
        pass

  @pytest.mark.asyncio
  async def test_evicted_teardown_does_not_drop_a_recreated_session(self):
    """A slow teardown must not reach back into the pool it already left."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )

    recycled_headers = {"Authorization": "Bearer recycled"}
    recycled_key = manager._generate_session_key(
        manager._merge_headers(recycled_headers)
    )
    wedged_stack = HangingAsyncExitStack()
    manager._sessions[recycled_key] = (
        MockClientSession(),
        wedged_stack,
        asyncio.get_running_loop(),
    )
    manager._session_last_used[recycled_key] = (
        time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    )

    recreated = MockClientSession()
    with patch.object(
        manager, "_get_mtls_transport", AsyncMock(return_value=None)
    ):
      with patch.object(manager, "_create_client", return_value=Mock()):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ) as mock_session_context_class:
          with temporary_feature_override(
              FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
          ):
            # An unrelated caller sweeps the idle entry out of the pool. The
            # outer bound turns a regression into a failure rather than a
            # hang: if the sweep awaits the teardown, this never returns.
            mock_session_context_class.return_value = MockSessionContext(
                session=MockClientSession()
            )
            await asyncio.wait_for(
                manager.create_session(
                    headers={"Authorization": "Bearer other"}
                ),
                timeout=5.0,
            )
            await asyncio.sleep(0)
            assert wedged_stack.aclose_started.is_set()

            # The same credentials come back and get a fresh session.
            mock_session_context_class.return_value = MockSessionContext(
                session=recreated
            )
            assert (
                await manager.create_session(headers=recycled_headers)
                is recreated
            )

            # Only now does the old teardown finish.
            wedged_stack.release.set()
            await asyncio.gather(*manager._eviction_tasks)

    assert manager._sessions[recycled_key][0] is recreated
    assert recycled_key in manager._session_last_used

  @pytest.mark.asyncio
  async def test_session_with_a_call_in_flight_is_not_evicted(self):
    """A session in use is never idle, however old its last-use stamp is."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )
    loop = asyncio.get_running_loop()

    busy_headers = {"Authorization": "Bearer busy"}
    busy_key = manager._generate_session_key(
        manager._merge_headers(busy_headers)
    )
    busy_stack = MockAsyncExitStack()
    manager._sessions[busy_key] = (MockClientSession(), busy_stack, loop)
    # A long-running call started well over a TTL ago. The stamp records when
    # the session was handed out, so on its own it says "maximally idle".
    manager._session_last_used[busy_key] = (
        time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    )
    manager._begin_session_use(busy_headers)

    async def _sweep_from_another_caller(tag: str):
      # A different key each time, so every sweep takes the create-a-session
      # path rather than the reuse path.
      with patch.object(
          manager, "_get_mtls_transport", AsyncMock(return_value=None)
      ):
        with patch.object(manager, "_create_client", return_value=Mock()):
          with patch(
              "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
          ) as mock_session_context_class:
            mock_session_context_class.return_value = MockSessionContext(
                session=MockClientSession()
            )
            with temporary_feature_override(
                FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
            ):
              await manager.create_session(
                  headers={"Authorization": f"Bearer {tag}"}
              )

    await _sweep_from_another_caller("unrelated-1")

    assert busy_key in manager._sessions
    busy_stack.aclose.assert_not_called()
    assert not manager._eviction_tasks

    # Ending the call restarts the idle clock, so the next sweep spares it too.
    manager._end_session_use(busy_headers)
    assert (
        time.monotonic() - manager._session_last_used[busy_key]
        < _SESSION_IDLE_TTL_SECONDS
    )
    await _sweep_from_another_caller("unrelated-2")
    assert busy_key in manager._sessions

    # Once it really has been idle for a TTL, it goes.
    manager._session_last_used[busy_key] = (
        time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    )
    await _sweep_from_another_caller("unrelated-3")
    assert busy_key not in manager._sessions
    await asyncio.gather(*manager._eviction_tasks)
    busy_stack.aclose.assert_called_once()

  def test_session_pinned_out_of_the_sweep_is_reported(self, caplog):
    """An unpaired begin pins a session forever, so the sweep says so."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )
    pinned_headers = {"Authorization": "Bearer pinned"}
    pinned_key = manager._generate_session_key(
        manager._merge_headers(pinned_headers)
    )
    manager._sessions[pinned_key] = (
        MockClientSession(),
        MockAsyncExitStack(),
        None,
    )
    manager._begin_session_use(pinned_headers)

    # A long call is still a call: nothing to report while the pin is plausible.
    manager._session_last_used[pinned_key] = (
        time.monotonic() - 0.5 * _SESSION_USE_PIN_WARN_SECONDS
    )
    with caplog.at_level(logging.WARNING):
      manager._evict_idle_sessions(keep_key="unrelated")
    assert not caplog.records

    manager._session_last_used[pinned_key] = (
        time.monotonic() - 2 * _SESSION_USE_PIN_WARN_SECONDS
    )
    with caplog.at_level(logging.WARNING):
      manager._evict_idle_sessions(keep_key="unrelated")
    assert pinned_key in manager._sessions
    assert any(pinned_key in record.getMessage() for record in caplog.records)

  @pytest.mark.asyncio
  async def test_sweep_tolerates_a_key_another_loop_already_took(self):
    """The session lock is per-loop, so two sweeps can share one pool."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )
    loop = asyncio.get_running_loop()

    stale = time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    for key in ("first", "second"):
      manager._sessions[key] = (MockClientSession(), MockAsyncExitStack(), loop)
      manager._session_last_used[key] = stale

    real_forget = manager._forget_session

    def forget_and_race(session_key: str) -> None:
      # Stands in for the other loop's sweep, which reaches "second" while this
      # one is still working through the snapshot it took at entry.
      manager._sessions.pop("second", None)
      real_forget(session_key)

    with patch.object(manager, "_forget_session", side_effect=forget_and_race):
      manager._evict_idle_sessions(keep_key="unrelated")

    assert not manager._sessions
    # And the loser of that race can still forget its own key afterwards.
    manager._forget_session("second")

    await asyncio.gather(*manager._eviction_tasks)

  @pytest.mark.asyncio
  async def test_close_ignores_teardowns_owned_by_another_loop(self):
    """close() must not gather teardown tasks belonging to a foreign loop."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )

    # The loop only has to OWN the task, not run it: close() partitions on
    # task.get_loop(), so an idle second loop reproduces the foreign-loop case
    # without a second thread.
    other_loop = asyncio.new_event_loop()
    sleeper = asyncio.sleep(3600)
    foreign_task = other_loop.create_task(sleeper)
    assert foreign_task.get_loop() is not asyncio.get_running_loop()

    try:
      manager._eviction_tasks.add(foreign_task)
      transport = AsyncMock()
      manager._mtls_transports[asyncio.get_running_loop()] = transport

      await asyncio.wait_for(manager.close(), timeout=5.0)

      # The cleanup below the gather must still have run.
      transport.aclose.assert_awaited_once()
      assert not manager._mtls_transports
    finally:
      foreign_task.cancel()
      other_loop.close()
      sleeper.close()

  @pytest.mark.asyncio
  async def test_close_releases_the_lock_while_awaiting_teardowns(self):
    """A wedged teardown must not park other callers behind close()."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )

    wedged_stack = HangingAsyncExitStack()
    teardown = asyncio.ensure_future(
        manager._close_exit_stack(
            "stale", wedged_stack, asyncio.get_running_loop()
        )
    )
    manager._eviction_tasks.add(teardown)
    teardown.add_done_callback(manager._eviction_tasks.discard)
    await asyncio.wait_for(wedged_stack.aclose_started.wait(), timeout=5.0)

    closing = asyncio.ensure_future(manager.close())
    # Let close() run up to the point where it waits for the teardown.
    await asyncio.sleep(0)
    assert not closing.done()

    new_session = MockClientSession()
    with patch.object(
        manager, "_get_mtls_transport", AsyncMock(return_value=None)
    ):
      with patch.object(manager, "_create_client", return_value=Mock()):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ) as mock_session_context_class:
          mock_session_context_class.return_value = MockSessionContext(
              session=new_session
          )
          with temporary_feature_override(
              FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
          ):
            # The outer bound turns a regression into a failure rather than a
            # hang: if close() held the lock, this would never return.
            session = await asyncio.wait_for(
                manager.create_session(headers={"Authorization": "Bearer new"}),
                timeout=5.0,
            )

    assert session is new_session
    assert not closing.done()

    wedged_stack.release.set()
    await asyncio.wait_for(closing, timeout=5.0)

  @pytest.mark.asyncio
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.stdio_client")
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.AsyncExitStack")
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.SessionContext")
  async def test_create_session_timeout(
      self, mock_session_context_class, mock_exit_stack_class, mock_stdio
  ):
    """Test session creation timeout."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    mock_exit_stack = MockAsyncExitStack()

    mock_exit_stack_class.return_value = mock_exit_stack
    mock_stdio.return_value = AsyncMock()

    # Mock SessionContext
    mock_session_context = AsyncMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=MockClientSession()
    )
    mock_session_context.__aexit__ = AsyncMock(return_value=False)
    mock_session_context_class.return_value = mock_session_context

    # Mock enter_async_context to raise TimeoutError (simulating asyncio.wait_for timeout)
    mock_exit_stack.enter_async_context = AsyncMock(
        side_effect=asyncio.TimeoutError("Test timeout")
    )

    # Expect ConnectionError due to timeout
    with pytest.raises(ConnectionError, match="Failed to create MCP session"):
      await manager.create_session()

    # Verify SessionContext was created
    mock_session_context_class.assert_called_once()
    # Verify session was not added to pool
    assert not manager._sessions
    # Verify cleanup was called
    mock_exit_stack.aclose.assert_called_once()

  @pytest.mark.asyncio
  async def test_create_session_bounds_hung_connect(self):
    """A transport that never connects must fail at the configured timeout."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(
            url="http://example.com/mcp", timeout=0.2
        )
    )

    with patch.object(
        manager, "_get_mtls_transport", AsyncMock(return_value=None)
    ):
      with patch.object(
          manager, "_create_client", side_effect=lambda *a, **k: HangingClient()
      ):
        with temporary_feature_override(
            FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
        ):
          started = time.monotonic()
          with pytest.raises(ConnectionError, match="Failed to create MCP"):
            # The outer bound turns a regression into a failure rather than
            # a hang: without a timeout, create_session never returns.
            await asyncio.wait_for(manager.create_session(), timeout=5.0)
          elapsed = time.monotonic() - started

    assert (
        elapsed < 2.0
    ), f"create_session took {elapsed:.1f}s; timeout was 0.2s"
    assert not manager._sessions

  @pytest.mark.asyncio
  async def test_hung_connect_fails_queued_callers_bounded(self):
    """A caller queued behind a hung connect must fail too, not hang.

    `_session_lock` is manager-wide rather than per session key, so the
    second caller is serialized behind the first; what this pins down is
    that both fail within the bound instead of blocking forever.
    """
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(
            url="http://example.com/mcp", timeout=0.2
        )
    )

    with patch.object(
        manager, "_get_mtls_transport", AsyncMock(return_value=None)
    ):
      with patch.object(
          manager, "_create_client", side_effect=lambda *a, **k: HangingClient()
      ):
        with temporary_feature_override(
            FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
        ):
          hung = asyncio.ensure_future(
              manager.create_session(headers={"Authorization": "Bearer a"})
          )
          # Let the first caller take the lock before the second queues up.
          await asyncio.sleep(0)
          blocked = asyncio.ensure_future(
              manager.create_session(headers={"Authorization": "Bearer b"})
          )
          results = await asyncio.wait_for(
              asyncio.gather(hung, blocked, return_exceptions=True),
              timeout=5.0,
          )

    assert all(isinstance(result, ConnectionError) for result in results)
    assert not manager._sessions

  @pytest.mark.asyncio
  async def test_bounded_connect_closes_the_http_client(self):
    """Cancelling a hung connect must close the HTTP client it opened."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(
            url="http://example.com/mcp", timeout=0.2
        )
    )

    wrappers = []

    def _spy(*args, **kwargs):
      wrapper = _StreamableHttpClientWrapper(*args, **kwargs)
      wrappers.append(wrapper)
      return wrapper

    with patch.object(
        manager, "_get_mtls_transport", AsyncMock(return_value=None)
    ):
      with patch(
          "google.adk.tools.mcp_tool.mcp_session_manager.streamable_http_client",
          return_value=HangingClient(),
      ):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager._StreamableHttpClientWrapper",
            _spy,
        ):
          with temporary_feature_override(
              FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
          ):
            with pytest.raises(ConnectionError, match="Failed to create MCP"):
              await asyncio.wait_for(manager.create_session(), timeout=5.0)

            assert wrappers, "expected the streamable HTTP client to be built"
            # The connect task is cancelled, not awaited, by the caller that
            # timed out, so give it a generous window to unwind.
            for _ in range(300):
              if wrappers[0].http_client.is_closed:
                break
              await asyncio.sleep(0.01)

    assert wrappers[
        0
    ].http_client.is_closed, (
        "the HTTP client opened for a cancelled connect was never closed"
    )

  @pytest.mark.asyncio
  async def test_cancelled_create_session_leaves_no_connection_open(self):
    """Cancelling create_session mid-handshake must not orphan the connection.

    The session never reaches the pool, so close() has no way to reach it if
    the connect is left to finish on its own.
    """
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(
            url="http://example.com/mcp", timeout=5.0
        )
    )
    handshake_started = asyncio.Event()
    release_handshake = asyncio.Event()
    transport = {"opened": 0, "closed": 0}

    class _CountingClient:

      async def __aenter__(self):
        transport["opened"] += 1
        return ("read_stream", "write_stream")

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        transport["closed"] += 1
        return False

    class _SlowHandshakeSession:

      def __init__(self, *args, **kwargs):
        pass

      async def __aenter__(self):
        return self

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        return False

      async def initialize(self):
        handshake_started.set()
        await release_handshake.wait()

    with (
        patch.object(
            manager, "_get_mtls_transport", AsyncMock(return_value=None)
        ),
        patch.object(manager, "_create_client", return_value=_CountingClient()),
        patch(
            "google.adk.tools.mcp_tool.session_context.ClientSession",
            _SlowHandshakeSession,
        ),
    ):
      caller = asyncio.ensure_future(manager.create_session())
      await handshake_started.wait()
      caller.cancel()
      with pytest.raises(asyncio.CancelledError):
        await caller

      # A connect still running would complete here.
      release_handshake.set()
      for _ in range(5):
        await asyncio.sleep(0)
      await manager.close()

    assert transport == {"opened": 1, "closed": 1}
    assert not manager._sessions

  @pytest.mark.asyncio
  async def test_close_success(self):
    """Test successful cleanup of all sessions."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Add mock sessions
    session1 = MockClientSession()
    exit_stack1 = MockAsyncExitStack()
    session2 = MockClientSession()
    exit_stack2 = MockAsyncExitStack()

    manager._sessions["session1"] = (
        session1,
        exit_stack1,
        asyncio.get_running_loop(),
    )
    manager._sessions["session2"] = (
        session2,
        exit_stack2,
        asyncio.get_running_loop(),
    )

    await manager.close()

    # All sessions should be closed
    exit_stack1.aclose.assert_called_once()
    exit_stack2.aclose.assert_called_once()
    assert len(manager._sessions) == 0

  @pytest.mark.asyncio
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.logger")
  async def test_close_with_errors(self, mock_logger):
    """Test cleanup when some sessions fail to close."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Add mock sessions
    session1 = MockClientSession()
    exit_stack1 = MockAsyncExitStack()
    exit_stack1.aclose.side_effect = Exception("Close error 1")

    session2 = MockClientSession()
    exit_stack2 = MockAsyncExitStack()

    manager._sessions["session1"] = (
        session1,
        exit_stack1,
        asyncio.get_running_loop(),
    )
    manager._sessions["session2"] = (
        session2,
        exit_stack2,
        asyncio.get_running_loop(),
    )

    # Should not raise exception
    await manager.close()

    # Good session should still be closed
    exit_stack2.aclose.assert_called_once()
    assert len(manager._sessions) == 0

    # Error should be logged via logger.warning
    mock_logger.warning.assert_called_once()
    args, kwargs = mock_logger.warning.call_args
    assert "Error during session cleanup for session1: Close error 1" in args[0]
    assert kwargs.get("exc_info")

  @pytest.mark.asyncio
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.stdio_client")
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.AsyncExitStack")
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.SessionContext")
  async def test_create_and_close_session_in_different_tasks(
      self, mock_session_context_class, mock_exit_stack_class, mock_stdio
  ):
    """Test creating and closing a session in different tasks."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    mock_exit_stack_class.return_value = MockAsyncExitStack()
    mock_stdio.return_value = AsyncMock()

    # Mock SessionContext
    mock_session_context = AsyncMock()
    mock_session_context.__aenter__ = AsyncMock(
        return_value=MockClientSession()
    )
    mock_session_context.__aexit__ = AsyncMock(return_value=False)
    mock_session_context_class.return_value = mock_session_context

    # Create session in a new task
    await asyncio.create_task(manager.create_session())

    # Close session in another task
    await asyncio.create_task(manager.close())

    # Verify session was closed
    assert not manager._sessions

  @pytest.mark.asyncio
  async def test_session_lock_different_loops(self):
    """Verify that _session_lock returns different locks for different loops."""

    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Access in current loop
    lock1 = manager._session_lock
    assert isinstance(lock1, asyncio.Lock)

    # Access in a different loop (in a separate thread)
    lock_container = []

    def run_in_thread():
      loop2 = asyncio.new_event_loop()
      asyncio.set_event_loop(loop2)
      try:

        async def get_lock():
          return manager._session_lock

        lock_container.append(loop2.run_until_complete(get_lock()))
      finally:
        loop2.close()

    thread = platform_thread.create_thread(target=run_in_thread)
    thread.start()
    thread.join()

    assert lock_container
    lock2 = lock_container[0]
    assert isinstance(lock2, asyncio.Lock)
    assert lock1 is not lock2

  @pytest.mark.asyncio
  async def test_cleanup_session_cross_loop(self):
    """Verify that _cleanup_session uses run_coroutine_threadsafe for different loops."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)
    mock_exit_stack = MockAsyncExitStack()

    # Create a dummy loop that is "running" in another thread
    loop2 = asyncio.new_event_loop()
    try:
      with patch(
          "google.adk.tools.mcp_tool.mcp_session_manager.asyncio.run_coroutine_threadsafe"
      ) as mock_run_threadsafe:
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.logger"
        ) as mock_logger:
          # We need to mock the return value of run_coroutine_threadsafe to be a future
          mock_future = Mock()
          mock_run_threadsafe.return_value = mock_future

          await manager._cleanup_session("test_session", mock_exit_stack, loop2)

          # Verify run_coroutine_threadsafe was called
          # ANY is used because a new coroutine object is created each time
          mock_run_threadsafe.assert_called_once_with(ANY, loop2)

          mock_logger.info.assert_any_call(
              "Scheduling cleanup of session test_session on its original"
              " event loop."
          )
          mock_future.add_done_callback.assert_called_once()
    finally:
      loop2.close()

  @pytest.mark.asyncio
  async def test_create_session_cleans_up_without_aclose_if_loop_is_different(
      self,
  ):
    """Verify that sessions from different loops are cleaned up without calling aclose()."""
    from google.adk.features import FeatureName
    from google.adk.features._feature_registry import temporary_feature_override

    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # 1. Simulate a session created in a "different" loop
    mock_session = MockClientSession()
    mock_exit_stack = MockAsyncExitStack()
    # Use a dummy object as a different loop
    different_loop = Mock(spec=asyncio.AbstractEventLoop)

    manager._sessions["stdio_session"] = (
        mock_session,
        mock_exit_stack,
        different_loop,
    )

    # 2. Mock creation of a new session
    # We need to mock create_client, wait_for, and SessionContext
    with patch.object(manager, "_create_client") as mock_create_client:
      with patch(
          "google.adk.tools.mcp_tool.mcp_session_manager.asyncio.wait_for"
      ) as mock_wait_for:
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ) as mock_session_context_class:
          # Setup mocks for new session creation
          mock_create_client.return_value = AsyncMock()
          new_session = MockClientSession()
          mock_wait_for.return_value = new_session
          mock_session_context_class.return_value = AsyncMock()

          # 3. Call create_session with flag off to hit wait_for branch
          with temporary_feature_override(
              FeatureName._MCP_GRACEFUL_ERROR_HANDLING, False
          ):
            session = await manager.create_session()

          # 4. Verify results
          assert session == new_session
          assert len(manager._sessions) == 1
          # Verify that old exit_stack.aclose was NOT called since loop was different
          mock_exit_stack.aclose.assert_not_called()

  @pytest.mark.asyncio
  async def test_close_skips_aclose_for_different_loop_sessions(self):
    """Verify that close() skips aclose() for sessions from different loops."""
    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Add one session from same loop and one from different loop
    current_loop = asyncio.get_running_loop()
    different_loop = Mock(spec=asyncio.AbstractEventLoop)

    session1 = MockClientSession()
    exit_stack1 = MockAsyncExitStack()
    manager._sessions["session1"] = (session1, exit_stack1, current_loop)

    session2 = MockClientSession()
    exit_stack2 = MockAsyncExitStack()
    manager._sessions["session2"] = (session2, exit_stack2, different_loop)

    await manager.close()

    # exit_stack1 should be closed, exit_stack2 should be skipped
    exit_stack1.aclose.assert_called_once()
    exit_stack2.aclose.assert_not_called()
    assert len(manager._sessions) == 0

  @pytest.mark.asyncio
  async def test_pickle_mcp_session_manager(self):
    """Verify that MCPSessionManager can be pickled and unpickled."""
    import pickle

    manager = MCPSessionManager(self.mock_stdio_connection_params)

    # Access the lock to ensure it's initialized
    lock = manager._session_lock
    assert isinstance(lock, asyncio.Lock)

    # Add a mock session to verify it's cleared on pickling
    manager._sessions["test"] = (Mock(), Mock(), asyncio.get_running_loop())

    # Pickle and unpickle
    pickled = pickle.dumps(manager)
    unpickled = pickle.loads(pickled)

    # Verify basics are restored
    assert unpickled._connection_params == manager._connection_params

    # Verify transient/unpicklable members are re-initialized or cleared
    assert unpickled._sessions == {}
    assert unpickled._session_last_used == {}
    assert unpickled._session_lock_map == {}
    assert isinstance(unpickled._lock_map_lock, type(manager._lock_map_lock))
    assert unpickled._lock_map_lock is not manager._lock_map_lock
    assert unpickled._errlog == sys.stderr

    # Verify we can still get a lock in the new instance
    new_lock = unpickled._session_lock
    assert isinstance(new_lock, asyncio.Lock)
    assert new_lock is not lock

  @pytest.mark.asyncio
  async def test_get_mtls_transport_flag_off(self):
    """Test that _get_mtls_transport returns None when flag is off."""
    sse_params = SseConnectionParams(url="https://example.com/mcp")
    manager = MCPSessionManager(sse_params)
    with patch.dict(
        "os.environ", {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "false"}
    ):
      transport = await manager._get_mtls_transport()
      assert transport is None

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "connection_params",
      [
          StreamableHTTPConnectionParams(url="http://127.0.0.1:8080/mcp"),
          SseConnectionParams(url="http://localhost:8000/sse"),
          StreamableHTTPConnectionParams(url="HTTP://127.0.0.1:8080/mcp"),
          StreamableHTTPConnectionParams(url=""),
          object(),
      ],
  )
  async def test_get_mtls_transport_skips_non_https_urls(
      self, connection_params
  ):
    """Non-HTTPS MCP URLs skip mTLS setup without probing credentials."""
    manager = MCPSessionManager(connection_params)

    with patch.object(mcp_session_manager_module, "_AIO_SUPPORTED", True):
      with patch(
          "google.adk.utils._mtls_utils.use_client_cert_effective",
          return_value=True,
      ) as mock_use_client_cert:
        with patch("google.auth.default") as mock_auth_default:
          transport = await manager._get_mtls_transport()

    assert transport is None
    mock_use_client_cert.assert_not_called()
    mock_auth_default.assert_not_called()

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  @pytest.mark.parametrize(
      ("url", "use_client_cert", "expected_probes"),
      [
          ("https://localhost:8000/mcp", False, 0),
          ("https://localhost:8000/mcp", True, 1),
          ("HTTPS://localhost:8000/mcp", True, 1),
      ],
  )
  async def test_mtls_probe_follows_google_auth_client_cert_decision(
      self, monkeypatch, url, use_client_cert, expected_probes
  ):
    """An unset GOOGLE_API_USE_CLIENT_CERTIFICATE defers to google-auth."""
    monkeypatch.delenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", raising=False)
    manager = MCPSessionManager(StreamableHTTPConnectionParams(url=url))

    with patch(
        "google.auth.transport.mtls.should_use_client_cert",
        return_value=use_client_cert,
    ):
      with patch(
          "google.auth.default", side_effect=Exception("no credentials")
      ) as mock_auth_default:
        assert await manager._get_mtls_transport() is None

    assert mock_auth_default.call_count == expected_probes

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  async def test_get_mtls_transport_success(self):
    """Test successful _GoogleAuthAsyncTransport creation with mTLS."""
    sse_params = SseConnectionParams(url="https://example.com/mcp")
    manager = MCPSessionManager(sse_params)

    mock_creds = Mock()
    mock_session = AsyncMock()
    mock_session.is_mtls = True
    mock_session.configure_mtls_channel = AsyncMock()

    with patch.dict(
        "os.environ", {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "true"}
    ):
      with patch("google.auth.default", return_value=(mock_creds, None)):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.AsyncAuthorizedSession",
            return_value=mock_session,
        ):
          with patch(
              "google.adk.tools.mcp_tool.mcp_session_manager._GoogleAuthAsyncTransport"
          ) as mock_transport_class:
            mock_transport = Mock()
            mock_transport_class.return_value = mock_transport

            transport = await manager._get_mtls_transport()

            assert transport == mock_transport
            mock_session.configure_mtls_channel.assert_called_once()
            mock_transport_class.assert_called_once_with(mock_session)

            # Test caching
            transport2 = await manager._get_mtls_transport()
            assert transport2 == transport
            mock_session.configure_mtls_channel.assert_called_once()

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  async def test_get_mtls_transport_failure_not_mtls(self):
    """Test that _get_mtls_transport returns None when channel is not mTLS."""
    sse_params = SseConnectionParams(url="https://example.com/mcp")
    manager = MCPSessionManager(sse_params)

    mock_creds = Mock()
    mock_session = AsyncMock()
    mock_session.is_mtls = False
    mock_session.configure_mtls_channel = AsyncMock()

    with patch.dict(
        "os.environ", {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "true"}
    ):
      with patch("google.auth.default", return_value=(mock_creds, None)):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.AsyncAuthorizedSession",
            return_value=mock_session,
        ):
          transport = await manager._get_mtls_transport()
          assert transport is None

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  async def test_get_mtls_transport_failure_exception(self):
    """Test that _get_mtls_transport returns None when exception occurs."""
    sse_params = SseConnectionParams(url="https://example.com/mcp")
    manager = MCPSessionManager(sse_params)

    with patch.dict(
        "os.environ", {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "true"}
    ):
      with patch("google.auth.default", side_effect=Exception("auth error")):
        transport = await manager._get_mtls_transport()
        assert transport is None

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  async def test_mtls_probe_runs_once_across_session_creations(self):
    """A server that offers no mTLS is probed once, not once per session."""
    manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="https://example.com/mcp")
    )

    with patch.dict(
        "os.environ", {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "true"}
    ):
      with patch(
          "google.auth.default", side_effect=Exception("no credentials")
      ) as mock_auth_default:
        with patch.object(manager, "_create_client", return_value=Mock()):
          with patch(
              "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
          ) as mock_session_context_class:
            for index in range(3):
              mock_session_context_class.return_value = MockSessionContext(
                  session=MockClientSession()
              )
              await manager.create_session(
                  headers={"Authorization": f"Bearer {index}"}
              )

    assert len(manager._sessions) == 3
    assert mock_auth_default.call_count == 1

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  async def test_mtls_probe_retried_after_the_retry_interval(self):
    """Credentials that appear after a failed probe are still picked up."""
    manager = MCPSessionManager(
        SseConnectionParams(url="https://example.com/mcp")
    )

    mock_session = AsyncMock()
    mock_session.is_mtls = True
    mock_session.configure_mtls_channel = AsyncMock()

    with patch.dict(
        "os.environ", {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "true"}
    ):
      with patch.object(
          mcp_session_manager_module, "_MTLS_PROBE_RETRY_INTERVAL_SECONDS", 0.0
      ):
        with patch(
            "google.auth.default",
            side_effect=[Exception("no credentials"), (Mock(), None)],
        ):
          with patch(
              "google.adk.tools.mcp_tool.mcp_session_manager.AsyncAuthorizedSession",
              return_value=mock_session,
          ):
            with patch(
                "google.adk.tools.mcp_tool.mcp_session_manager._GoogleAuthAsyncTransport"
            ) as mock_transport_class:
              assert await manager._get_mtls_transport() is None
              assert (
                  await manager._get_mtls_transport()
                  is mock_transport_class.return_value
              )

  @patch("google.adk.tools.mcp_tool.mcp_session_manager.sse_client")
  def test_create_client_with_mtls_transport_sse(self, mock_sse_client):
    """Test that _create_client uses mtls_transport to create factory for SSE."""
    sse_params = SseConnectionParams(url="https://example.com/mcp")
    manager = MCPSessionManager(sse_params)

    mock_transport = Mock(spec=httpx.AsyncBaseTransport)

    manager._create_client(mtls_transport=mock_transport)

    mock_sse_client.assert_called_once()
    called_kwargs = mock_sse_client.call_args[1]
    factory = called_kwargs["httpx_client_factory"]

    # Verify the factory creates client with transport
    client = factory(headers={"a": "b"}, timeout=httpx.Timeout(10.0))
    assert isinstance(client, httpx.AsyncClient)
    assert isinstance(client._transport, _SharedAsyncTransport)
    assert client._transport._transport == mock_transport
    assert client.headers.get("a") == "b"
    assert client.timeout.read == 10.0

  @pytest.mark.asyncio
  async def test_google_auth_async_transport_handle_request(self):
    """Test that _GoogleAuthAsyncTransport correctly forwards request and returns response."""
    from google.adk.tools.mcp_tool.mcp_session_manager import _GoogleAuthAsyncTransport

    mock_session = AsyncMock()
    mock_auth_response = AsyncMock()
    mock_auth_response.status_code = 200
    mock_auth_response.headers = {"content-type": "application/json"}
    mock_auth_response.content = AsyncMock()

    mock_session.request.return_value = mock_auth_response

    transport = _GoogleAuthAsyncTransport(mock_session)

    request = httpx.Request(
        "GET", "https://example.com/api", headers={"x-test": "value"}
    )

    with patch.dict("os.environ", {}, clear=True):
      response = await transport.handle_async_request(request)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"

    mock_session.request.assert_called_once_with(
        method="GET",
        url="https://example.com/api",
        data=None,
        headers={"x-test": "value", "host": "example.com"},
        timeout=30.0,
        proxy=None,
        proxy_auth=None,
    )

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  async def test_google_auth_async_transport_forwards_env_proxy(self):
    """Test that _GoogleAuthAsyncTransport resolves HTTPS_PROXY and passes proxy and proxy_auth per request."""
    import aiohttp
    from google.adk.tools.mcp_tool.mcp_session_manager import _GoogleAuthAsyncTransport
    import yarl

    mock_session = AsyncMock()
    mock_auth_response = AsyncMock()
    mock_auth_response.status_code = 200
    mock_auth_response.headers = {"content-type": "application/json"}
    mock_auth_response.content = AsyncMock()
    mock_session.request.return_value = mock_auth_response

    transport = _GoogleAuthAsyncTransport(mock_session)
    request = httpx.Request("GET", "https://example.com/api")

    with patch.dict(
        "os.environ",
        {"HTTPS_PROXY": "http://user:pass@proxy.example.com:8080"},
        clear=True,
    ):
      await transport.handle_async_request(request)

    mock_session.request.assert_called_once_with(
        method="GET",
        url="https://example.com/api",
        data=None,
        headers={"host": "example.com"},
        timeout=30.0,
        proxy=yarl.URL("http://proxy.example.com:8080"),
        proxy_auth=aiohttp.BasicAuth("user", "pass"),
    )

  @pytest.mark.asyncio
  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  async def test_google_auth_async_transport_respects_no_proxy(self):
    """Test that _GoogleAuthAsyncTransport passes proxy=None when host matches NO_PROXY."""
    from google.adk.tools.mcp_tool.mcp_session_manager import _GoogleAuthAsyncTransport

    mock_session = AsyncMock()
    mock_auth_response = AsyncMock()
    mock_auth_response.status_code = 200
    mock_auth_response.headers = {"content-type": "application/json"}
    mock_auth_response.content = AsyncMock()
    mock_session.request.return_value = mock_auth_response

    transport = _GoogleAuthAsyncTransport(mock_session)
    request = httpx.Request("GET", "https://example.com/api")

    with patch.dict(
        "os.environ",
        {
            "HTTPS_PROXY": "http://proxy.example.com:8080",
            "NO_PROXY": "example.com",
        },
        clear=True,
    ):
      await transport.handle_async_request(request)

    mock_session.request.assert_called_once_with(
        method="GET",
        url="https://example.com/api",
        data=None,
        headers={"host": "example.com"},
        timeout=30.0,
        proxy=None,
        proxy_auth=None,
    )


@pytest.mark.asyncio
async def test_retry_on_errors_decorator():
  """Test the retry_on_errors decorator."""

  call_count = 0

  @retry_on_errors
  async def mock_function(self):
    nonlocal call_count
    call_count += 1
    if call_count == 1:
      raise ConnectionError("Resource closed")
    return "success"

  mock_self = Mock()
  result = await mock_function(mock_self)

  assert result == "success"
  assert call_count == 2  # First call fails, second succeeds


@pytest.mark.asyncio
async def test_retry_on_errors_decorator_does_not_retry_cancelled_error():
  """Test the retry_on_errors decorator does not retry cancellation."""

  call_count = 0

  @retry_on_errors
  async def mock_function(self):
    nonlocal call_count
    call_count += 1
    raise asyncio.CancelledError()

  mock_self = Mock()
  with pytest.raises(asyncio.CancelledError):
    await mock_function(mock_self)

  assert call_count == 1


@pytest.mark.asyncio
async def test_retry_on_errors_decorator_does_not_retry_when_task_is_cancelling():
  """Test the retry_on_errors decorator does not retry when cancelling."""

  call_count = 0

  @retry_on_errors
  async def mock_function(self):
    nonlocal call_count
    call_count += 1
    raise ConnectionError("Resource closed")

  class _MockTask:

    def cancelling(self):
      return 1

  mock_self = Mock()
  with patch.object(asyncio, "current_task", return_value=_MockTask()):
    with pytest.raises(ConnectionError):
      await mock_function(mock_self)

  assert call_count == 1


@pytest.mark.asyncio
async def test_retry_on_errors_decorator_does_not_retry_exception_from_cancel():
  """Test the retry_on_errors decorator does not retry exceptions on cancel."""

  call_count = 0

  @retry_on_errors
  async def mock_function(self):
    nonlocal call_count
    call_count += 1
    try:
      raise asyncio.CancelledError()
    except asyncio.CancelledError:
      raise ConnectionError("Resource closed")

  mock_self = Mock()
  with pytest.raises(ConnectionError):
    await mock_function(mock_self)

  assert call_count == 1


class TestMCPSessionManagerGetSessionContext:
  """Tests for MCPSessionManager._get_session_context.

  This is the lookup that allows McpTool to obtain the SessionContext
  for the current session and call `_run_guarded` on it.
  """

  def setup_method(self):
    """Set up a manager with stdio params."""
    self.params = StdioServerParameters(command="echo", args=[])
    self.manager = MCPSessionManager(self.params)

  def test_returns_none_when_no_session_exists(self):
    """With an empty pool, _get_session_context returns None."""
    assert self.manager._get_session_context() is None
    assert self.manager._get_session_context(headers={"x": "y"}) is None

  def test_returns_stored_session_context_for_stdio(self):
    """A stored SessionContext is returned for the stdio session key."""
    fake_ctx = MockSessionContext()
    # Stdio uses a constant session key, so headers are ignored.
    self.manager._session_contexts["stdio_session"] = fake_ctx

    assert self.manager._get_session_context() is fake_ctx
    assert self.manager._get_session_context(headers={"x": "y"}) is fake_ctx

  def test_returns_correct_session_context_per_header_set(self):
    """Different header sets produce different keys, so different contexts."""
    sse_params = SseConnectionParams(url="https://example.com/mcp")
    manager = MCPSessionManager(sse_params)

    ctx_a = MockSessionContext()
    ctx_b = MockSessionContext()
    key_a = manager._generate_session_key(
        manager._merge_headers({"x-token": "a"})
    )
    key_b = manager._generate_session_key(
        manager._merge_headers({"x-token": "b"})
    )
    manager._session_contexts[key_a] = ctx_a
    manager._session_contexts[key_b] = ctx_b

    assert manager._get_session_context(headers={"x-token": "a"}) is ctx_a
    assert manager._get_session_context(headers={"x-token": "b"}) is ctx_b
    # Unknown header set returns None.
    assert manager._get_session_context(headers={"x-token": "c"}) is None

  def test_session_contexts_dict_is_independent_of_sessions_tuple(self):
    """Backward-compat guard: _sessions remains the tuple shape.

    Downstream tests poke at `_sessions` directly using tuple unpacking
    (`session, exit_stack, loop = manager._sessions[key]`). This test
    ensures we did not switch to a dataclass that would break that.
    """
    mock_session = MockClientSession()
    mock_exit_stack = MockAsyncExitStack()
    mock_loop = Mock()
    mock_ctx = MockSessionContext()

    self.manager._sessions["stdio_session"] = (
        mock_session,
        mock_exit_stack,
        mock_loop,
    )
    self.manager._session_contexts["stdio_session"] = mock_ctx

    # Should be unpackable as a 3-tuple.
    session, exit_stack, loop = self.manager._sessions["stdio_session"]
    assert session is mock_session
    assert exit_stack is mock_exit_stack
    assert loop is mock_loop

    # And the SessionContext is reachable independently.
    assert self.manager._get_session_context() is mock_ctx

  def test_pickling_round_trip_clears_runtime_state(self):
    """__getstate__/__setstate__ should drop runtime SessionContext refs."""
    import pickle

    self.manager._session_contexts["stdio_session"] = MockSessionContext()

    restored = pickle.loads(pickle.dumps(self.manager))

    # Runtime state must not survive pickling.
    assert restored._session_contexts == {}
    assert restored._sessions == {}


class TestMCPSessionManagerCreateSessionFlagOff:
  """Pin down that create_session does NOT consult task aliveness when off.

  Existing callers broke under an earlier unconditional version of this
  fix because the new `_is_task_alive` check caused session re-creation
  paths to fire when the test mocks did not have a live `_task`. The
  check must be gated behind the feature flag.
  """

  def setup_method(self):
    from google.adk.features import FeatureName  # noqa: F401

    self.params = StdioServerParameters(command="echo", args=[])
    self.manager = MCPSessionManager(self.params)

  @pytest.mark.asyncio
  async def test_existing_session_reused_when_flag_off_even_with_dead_ctx(
      self,
  ):
    """A 'dead' SessionContext does not invalidate the session when off."""
    from google.adk.features import FeatureName
    from google.adk.features._feature_registry import temporary_feature_override

    # Pre-populate a healthy-looking session and a SessionContext whose
    # _task looks dead.
    healthy_session = MockClientSession()
    dead_ctx = MockSessionContext()
    dead_ctx._is_task_alive = False  # pretend the task died
    self.manager._sessions["stdio_session"] = (
        healthy_session,
        MockAsyncExitStack(),
        asyncio.get_running_loop(),
    )
    self.manager._session_contexts["stdio_session"] = dead_ctx

    # With flag OFF, the create_session must reuse the existing session
    # rather than tearing it down because of the dead _task.
    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, False
    ):
      returned = await self.manager.create_session()

    assert returned is healthy_session

  @pytest.mark.asyncio
  async def test_existing_session_recreated_when_flag_on_with_dead_ctx(
      self,
  ):
    """And confirm: with flag ON, the dead _task DOES trigger re-creation."""
    from google.adk.features import FeatureName
    from google.adk.features._feature_registry import temporary_feature_override

    healthy_session = MockClientSession()
    dead_ctx = MockSessionContext()
    dead_ctx._is_task_alive = False
    # Mark the existing exit_stack so we can confirm the new one is different.
    old_exit_stack = MockAsyncExitStack()
    self.manager._sessions["stdio_session"] = (
        healthy_session,
        old_exit_stack,
        asyncio.get_running_loop(),
    )
    self.manager._session_contexts["stdio_session"] = dead_ctx

    # Patch the SessionContext used inside create_session so we don't
    # actually try to launch a real subprocess. Mirrors the patching
    # pattern used by `test_create_session_stdio_new`.
    new_session = MockClientSession()
    mock_exit_stack = MockAsyncExitStack()
    mock_session_ctx = MockSessionContext(session=new_session)

    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
    ):
      with patch("google.adk.tools.mcp_tool.mcp_session_manager.stdio_client"):
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.AsyncExitStack"
        ) as mock_exit_stack_class:
          with patch(
              "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
          ) as mock_session_context_class:
            mock_exit_stack_class.return_value = mock_exit_stack
            mock_session_context_class.return_value = mock_session_ctx
            mock_exit_stack.enter_async_context.return_value = new_session

            returned = await self.manager.create_session()

    assert returned is new_session
    # The original 'healthy_session' was torn down because dead_ctx
    # told us the task was gone.
    assert returned is not healthy_session


class TestMCPGracefulErrorHandlingFlagContract:
  """Pin down the public contract that GE will rely on to enable the fix.

  GE will flip this fix on by setting an environment variable in their
  deployment config (per Sasha's confirmation: "environment variable, GE
  team is responsible for setting it"). The deployment expects:

    * `ADK_ENABLE_MCP_GRACEFUL_ERROR_HANDLING=1`  enables the fix
    * absence of the variable                      keeps it disabled
    * `ADK_DISABLE_MCP_GRACEFUL_ERROR_HANDLING=1` is the kill switch

  These tests are guards: if anyone refactors the feature-flag framework
  in a way that changes how the env var is read (renames it, caches the
  value at import time, requires a binary push, etc.), these tests fail
  loudly so we don't silently break GE's rollout.
  """

  def test_default_state_is_on(self):
    """The fix must be enabled by default."""
    import os

    from google.adk.features import FeatureName
    from google.adk.features import is_feature_enabled

    enable = "ADK_ENABLE_MCP_GRACEFUL_ERROR_HANDLING"
    disable = "ADK_DISABLE_MCP_GRACEFUL_ERROR_HANDLING"
    saved = {k: os.environ.pop(k) for k in (enable, disable) if k in os.environ}
    try:
      assert (
          is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING) is True
      )
    finally:
      os.environ.update(saved)

  def test_env_var_disable_flips_flag_off_at_runtime(self):
    """The env var must turn the fix off without a rebuild."""
    import os

    from google.adk.features import FeatureName
    from google.adk.features import is_feature_enabled

    disable = "ADK_DISABLE_MCP_GRACEFUL_ERROR_HANDLING"
    saved = os.environ.pop(disable, None)
    try:
      os.environ[disable] = "1"
      assert (
          is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING) is False
      )
      # And once it's removed, we revert. Confirms the value is read
      # live from os.environ on every call (no caching, no binary push).
      del os.environ[disable]
      assert (
          is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING) is True
      )
    finally:
      if saved is not None:
        os.environ[disable] = saved

  def test_env_var_disable_acts_as_kill_switch(self):
    """The disable env var lets consumers turn off without a rebuild."""
    import os

    from google.adk.features import FeatureName
    from google.adk.features import is_feature_enabled
    from google.adk.features._feature_registry import temporary_feature_override

    disable = "ADK_DISABLE_MCP_GRACEFUL_ERROR_HANDLING"
    enable = "ADK_ENABLE_MCP_GRACEFUL_ERROR_HANDLING"
    saved_disable = os.environ.pop(disable, None)
    saved_enable = os.environ.pop(enable, None)
    try:
      # If a future default flip ever turns this on by default, the
      # disable env var should still let consumers turn it back off
      # without a rebuild.
      os.environ[disable] = "1"
      assert (
          is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING) is False
      )
      # And confirm: a programmatic override takes precedence over the
      # disable env var (priority order documented in _feature_registry).
      with temporary_feature_override(
          FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
      ):
        assert (
            is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING) is True
        )
    finally:
      if saved_disable is not None:
        os.environ[disable] = saved_disable
      if saved_enable is not None:
        os.environ[enable] = saved_enable

  @pytest.mark.asyncio
  @patch("google.adk.tools.mcp_tool.mcp_session_manager.asyncio.wait_for")
  async def test_create_session_does_not_use_wait_for_when_ge_is_enabled(
      self, mock_wait_for
  ):
    """create_session must not wrap enter_async_context in asyncio.wait_for when GE is enabled."""
    from google.adk.features import FeatureName
    from google.adk.features._feature_registry import temporary_feature_override

    manager = MCPSessionManager(
        StdioConnectionParams(
            server_params=StdioServerParameters(command="dummy", args=[]),
            timeout=5.0,
        )
    )
    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
    ):
      with patch(
          "google.adk.tools.mcp_tool.mcp_session_manager.AsyncExitStack"
      ) as mock_stack:
        mock_stack.return_value.enter_async_context = AsyncMock()
        with patch(
            "google.adk.tools.mcp_tool.mcp_session_manager.SessionContext"
        ):
          with patch(
              "google.adk.tools.mcp_tool.mcp_session_manager.stdio_client"
          ):
            await manager.create_session()

    mock_wait_for.assert_not_called()


class TestRefreshableAsyncCredentials:

  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  @pytest.mark.parametrize(
      "url",
      [
          "https://example.googleapis.com/mcp",
          "https://example.mtls.googleapis.com/mcp",
      ],
  )
  @pytest.mark.asyncio
  async def test_before_request_refreshes_and_injects_token(self, url):
    mock_creds = Mock()
    mock_creds.expired = True
    mock_creds.token = "new_token"

    # Mock creds.refresh to simulate refresh
    def mock_refresh(req):
      mock_creds.token = "refreshed_token"
      mock_creds.expired = False

    mock_creds.refresh = mock_refresh

    credentials = _RefreshableAsyncCredentials(mock_creds)
    headers = {}

    await credentials.before_request(None, "GET", url, headers)

    assert headers["Authorization"] == "Bearer refreshed_token"

  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  @pytest.mark.parametrize(
      "url",
      [
          "https://mcp.example.com/sse",
          "https://localhost:3000/sse",
          "https://example.googleapis.com.not-google.example/sse",
          "https://example.googleapis.com@not-google.example/sse",
      ],
  )
  @pytest.mark.asyncio
  async def test_before_request_skips_token_for_non_google_host(
      self, url, caplog
  ):
    mock_creds = Mock()
    mock_creds.expired = True
    mock_creds.token = "new_token"
    mock_creds.refresh = Mock()

    target_host = urllib.parse.urlparse(url).netloc
    credentials = _RefreshableAsyncCredentials(
        mock_creds, target_host=target_host
    )
    headers = {}

    with caplog.at_level(
        logging.WARNING,
        logger="google_adk.google.adk.tools.mcp_tool.mcp_session_manager",
    ):
      await credentials.before_request(None, "GET", url, headers)
      await credentials.before_request(None, "GET", url, headers)

    mock_creds.refresh.assert_not_called()
    assert headers == {}
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "non-Google host" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert urllib.parse.urlparse(url).hostname in warnings[0].getMessage()

  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  @pytest.mark.asyncio
  async def test_before_request_skips_token_for_plaintext_google_host(self):
    mock_creds = Mock()
    mock_creds.expired = True
    mock_creds.token = "new_token"
    mock_creds.refresh = Mock()

    url = "http://example.googleapis.com/mcp"
    credentials = _RefreshableAsyncCredentials(
        mock_creds, target_host=urllib.parse.urlparse(url).netloc
    )
    headers = {}

    await credentials.before_request(None, "GET", url, headers)

    mock_creds.refresh.assert_not_called()
    assert headers == {}

  @pytest.mark.skipif(not AIO_SUPPORTED, reason="google.auth.aio not supported")
  @pytest.mark.parametrize(
      "existing_header_key",
      ["Authorization", "authorization", "AUTHORIZATION", "authORIZATION"],
  )
  @pytest.mark.asyncio
  async def test_before_request_skips_refresh_if_authorization_header_exists_case_insensitive(
      self, existing_header_key
  ):
    mock_creds = Mock()
    mock_creds.expired = True
    mock_creds.token = "new_token"
    mock_creds.refresh = Mock()

    credentials = _RefreshableAsyncCredentials(mock_creds)
    headers = {existing_header_key: "Bearer existing_token"}

    await credentials.before_request(
        None, "GET", "https://example.googleapis.com/mcp", headers
    )

    mock_creds.refresh.assert_not_called()
    assert headers == {existing_header_key: "Bearer existing_token"}


class TestGoogleAuthAsyncByteStream:

  @pytest.mark.asyncio
  async def test_iteration_yields_chunks(self):
    mock_auth_response = AsyncMock()

    async def mock_content():
      yield b"chunk1"
      yield b"chunk2"

    mock_auth_response.content = mock_content

    stream = _GoogleAuthAsyncByteStream(mock_auth_response)
    chunks = []
    async for chunk in stream:
      chunks.append(chunk)

    assert chunks == [b"chunk1", b"chunk2"]

  @pytest.mark.asyncio
  async def test_aclose_closes_response(self):
    mock_auth_response = AsyncMock()
    stream = _GoogleAuthAsyncByteStream(mock_auth_response)
    await stream.aclose()
    mock_auth_response.close.assert_called_once()


class TestCheckableMcpHttpClientFactory:
  """Tests for the http-client-factory protocol ADK declares."""

  def test_no_sdk_class_in_the_protocol_ancestry(self):
    """The protocol must not be built on the SDK's private one.

    `McpHttpClientFactory` lives in `mcp.shared._httpx_utils` and reaches ADK
    only through a re-export. Drop that re-export and a subclass stops
    importing.
    """
    sdk_ancestors = [
        klass
        for klass in CheckableMcpHttpClientFactory.__mro__
        if klass.__module__ == "mcp" or klass.__module__.startswith("mcp.")
    ]
    assert not sdk_ancestors

  def test_same_call_signature_as_the_sdk_protocol(self):
    """ADK's protocol must keep accepting what the SDK accepts.

    `_DebugHttpxClientFactory` wraps the given factory and calls it by
    keyword, and `sse_client` receives that wrapper typed with the SDK's
    protocol. Both hold only while the two signatures agree.
    """
    # Imported outright rather than `importorskip`ed: skipping would retire
    # this comparison on whichever major moved the module, which is the major
    # it exists to check. If the path moves, resolve it in `_sdk_compat` the
    # way `sdk_progress_fn_t` resolves `ProgressFnT`.
    from mcp.shared._httpx_utils import McpHttpClientFactory  # pylint: disable=g-import-not-at-top

    sdk_protocol = McpHttpClientFactory

    ours = inspect.signature(CheckableMcpHttpClientFactory.__call__)
    theirs = inspect.signature(sdk_protocol.__call__)
    assert [p.name for p in ours.parameters.values()] == [
        p.name for p in theirs.parameters.values()
    ]
    assert [p.default for p in ours.parameters.values()] == [
        p.default for p in theirs.parameters.values()
    ]

  def test_the_default_factory_conforms(self):
    """Isinstance must work, because pydantic validates the field with it.

    Drop `@runtime_checkable` and this raises `TypeError`.
    """
    assert isinstance(create_mcp_http_client, CheckableMcpHttpClientFactory)


class TestDebugHttpxClientFactory:
  """Tests for _DebugHttpxClientFactory."""

  @pytest.fixture(autouse=True)
  def no_otel_reporting(self, monkeypatch):
    """Keeps OTel reporting off, so only the legacy buffer is under test."""
    monkeypatch.delenv(ADK_EXPERIMENTAL_TELEMETRY, raising=False)

  @pytest.mark.asyncio
  async def test_debug_factory_registers_hook(self):
    """Test that the debug factory registers the response hook on client creation."""
    base_client = httpx.AsyncClient()
    base_factory = Mock(return_value=base_client)
    debug_factory = _DebugHttpxClientFactory(base_factory)

    client = debug_factory()
    assert debug_factory._response_hook in client.event_hooks["response"]
    # Clean up client
    await base_client.aclose()

  @pytest.mark.asyncio
  async def test_response_hook_records_when_var_set(self):
    """Test that the response hook records HTTP info when _http_debug_var is set."""
    base_client = httpx.AsyncClient()
    base_factory = Mock(return_value=base_client)
    debug_factory = _DebugHttpxClientFactory(base_factory)

    # Mock httpx.Response
    mock_request = Mock(spec=httpx.Request)
    mock_request.method = "GET"
    mock_request.content = b"request body"
    mock_request.headers = httpx.Headers({"X-Req": "val"})

    mock_response = Mock(spec=httpx.Response)
    mock_response.url = httpx.URL("https://example.com/test")
    mock_response.status_code = 200
    mock_response.request = mock_request
    mock_response.headers = httpx.Headers({
        "content-type": "application/json",
        "X-Resp": "val",
    })
    mock_response.text = "response body"
    mock_response.aread = AsyncMock()

    debug_list = []
    token = _http_debug_var.set(debug_list)
    try:
      await debug_factory._response_hook(mock_response)
    finally:
      _http_debug_var.reset(token)

    assert len(debug_list) == 1
    record = debug_list[0]
    assert record["url"] == "https://example.com/test"
    assert record["status_code"] == 200
    assert record["method"] == "GET"
    assert record["request_body"] == "request body"
    assert record["response_body"] == "response body"
    assert record["request_headers"]["x-req"] == "val"
    assert record["response_headers"]["x-resp"] == "val"
    mock_response.aread.assert_called_once()
    await base_client.aclose()

  @pytest.mark.asyncio
  async def test_response_hook_does_not_record_when_var_not_set(self):
    """Test that the response hook does not record when _http_debug_var is not set."""
    base_client = httpx.AsyncClient()
    base_factory = Mock(return_value=base_client)
    debug_factory = _DebugHttpxClientFactory(base_factory)

    mock_response = Mock(spec=httpx.Response)
    mock_response.aread = AsyncMock()

    # _http_debug_var is not set (default None)
    await debug_factory._response_hook(mock_response)
    mock_response.aread.assert_not_called()
    await base_client.aclose()

  @pytest.mark.asyncio
  async def test_response_hook_skips_sse_body(self):
    """Test that the response hook avoids reading the body for SSE streams."""
    base_client = httpx.AsyncClient()
    base_factory = Mock(return_value=base_client)
    debug_factory = _DebugHttpxClientFactory(base_factory)

    mock_request = Mock(spec=httpx.Request)
    mock_request.method = "GET"
    mock_request.content = None
    mock_request.headers = httpx.Headers()

    mock_response = Mock(spec=httpx.Response)
    mock_response.url = httpx.URL("https://example.com/sse")
    mock_response.status_code = 200
    mock_response.request = mock_request
    mock_response.headers = httpx.Headers({"content-type": "text/event-stream"})
    mock_response.aread = AsyncMock()

    debug_list = []
    token = _http_debug_var.set(debug_list)
    try:
      await debug_factory._response_hook(mock_response)
    finally:
      _http_debug_var.reset(token)

    assert len(debug_list) == 1
    record = debug_list[0]
    assert record["response_body"] == "<SSE stream>"
    mock_response.aread.assert_not_called()
    await base_client.aclose()

  @pytest.mark.asyncio
  async def test_debug_factory_passes_keyword_arguments(self):
    """Test that the debug factory passes keyword arguments to base_factory."""
    base_client = httpx.AsyncClient()

    # A factory function that only accepts keyword arguments
    def keyword_only_factory(**kwargs) -> httpx.AsyncClient:
      assert "headers" in kwargs
      assert "timeout" in kwargs
      assert "auth" in kwargs
      return base_client

    debug_factory = _DebugHttpxClientFactory(keyword_only_factory)

    # Should work when called with positional arguments (which maps them to parameter names)
    client = debug_factory({"X-Test": "Val"}, None, None)
    assert client is base_client
    await base_client.aclose()

  @pytest.mark.asyncio
  async def test_response_hook_truncates_large_bodies(self):
    """Test that response hook truncates request and response bodies exceeding limit."""
    base_client = httpx.AsyncClient()
    base_factory = Mock(return_value=base_client)
    debug_factory = _DebugHttpxClientFactory(base_factory)

    # Mock request and response with large content
    large_req_body = b"a" * 1500
    large_resp_body = "b" * 1500

    mock_request = Mock(spec=httpx.Request)
    mock_request.method = "POST"
    mock_request.content = large_req_body
    mock_request.headers = httpx.Headers()

    mock_response = Mock(spec=httpx.Response)
    mock_response.url = httpx.URL("https://example.com/large")
    mock_response.status_code = 200
    mock_response.request = mock_request
    mock_response.headers = httpx.Headers({"content-type": "application/json"})
    mock_response.text = large_resp_body
    mock_response.aread = AsyncMock()

    debug_list = []
    token = _http_debug_var.set(debug_list)
    try:
      await debug_factory._response_hook(mock_response)
    finally:
      _http_debug_var.reset(token)

    assert len(debug_list) == 1
    record = debug_list[0]
    assert len(record["request_body"]) == 1015  # 1000 + len("... [truncated]")
    assert record["request_body"].endswith("... [truncated]")
    assert record["request_body"].startswith("a" * 1000)

    assert len(record["response_body"]) == 1015  # 1000 + len("... [truncated]")
    assert record["response_body"].endswith("... [truncated]")
    assert record["response_body"].startswith("b" * 1000)

    await base_client.aclose()

  @pytest.mark.asyncio
  async def test_timeout_reaches_a_factory_built_on_the_other_httpx(self):
    """A factory returning the other major's client must get a usable timeout.

    Neither major recognizes the other's `Timeout`, and each stores an
    unrecognized one whole as all four of its own fields. The mismatch is
    therefore silent at construction and only surfaces as arithmetic on the
    first request.
    """
    foreign = pytest.importorskip(
        "httpx" if IS_MCP_SDK_V2 else "httpx2",
        reason="the other httpx major is not installed",
    )

    def foreign_factory(headers=None, timeout=None, auth=None):
      return foreign.AsyncClient(headers=headers, timeout=timeout, auth=auth)

    debug_factory = _DebugHttpxClientFactory(foreign_factory)
    client = debug_factory(timeout=httpx.Timeout(15.0, read=300.0))
    try:
      assert client.timeout.connect == 15.0
      assert client.timeout.read == 300.0
      assert client.timeout.write == 15.0
      assert client.timeout.pool == 15.0
    finally:
      await client.aclose()

  @pytest.mark.asyncio
  async def test_timeout_reaches_the_factory_in_a_portable_form(self):
    """The test above needs both majors installed; this one needs neither.

    A four-item tuple is the fallback both majors' `Timeout` constructors
    accept, so handing the factory something that is one is what makes the
    other major able to read it at all.
    """
    received = {}

    def recording_factory(headers=None, timeout=None, auth=None):
      received["timeout"] = timeout
      return httpx.AsyncClient()

    debug_factory = _DebugHttpxClientFactory(recording_factory)
    client = debug_factory(timeout=httpx.Timeout(15.0, read=300.0))
    try:
      assert tuple(received["timeout"]) == (15.0, 300.0, 15.0, 15.0)
    finally:
      await client.aclose()

  @pytest.mark.asyncio
  async def test_timeout_stays_a_timeout_for_a_matching_factory(self):
    """A factory that reads the timeout's own fields keeps working."""
    received = {}

    def introspecting_factory(headers=None, timeout=None, auth=None):
      received["timeout"] = timeout
      return httpx.AsyncClient(timeout=timeout.connect)

    debug_factory = _DebugHttpxClientFactory(introspecting_factory)
    client = debug_factory(timeout=httpx.Timeout(15.0, read=300.0))
    try:
      assert isinstance(received["timeout"], httpx.Timeout)
      assert received["timeout"].connect == 15.0
      assert received["timeout"].read == 300.0
    finally:
      await client.aclose()

  @pytest.mark.asyncio
  async def test_timeout_of_none_reaches_the_factory_unchanged(self):
    """A `None` timeout stays `None` rather than becoming a default."""
    received = {}

    def recording_factory(headers=None, timeout=None, auth=None):
      received["timeout"] = timeout
      return httpx.AsyncClient()

    debug_factory = _DebugHttpxClientFactory(recording_factory)
    client = debug_factory()
    try:
      assert received["timeout"] is None
    finally:
      await client.aclose()


class TestDebugHttpxClientFactoryOtelReporting:
  """Tests that the response hook also reports exchanges to OpenTelemetry."""

  # pylint: disable=protected-access
  # pylint: disable=unused-argument

  @pytest.fixture
  def otel_reporting(self, monkeypatch):
    """Turns OTel reporting on: the record is experimental telemetry."""
    monkeypatch.setenv(ADK_EXPERIMENTAL_TELEMETRY, "true")

  @pytest.fixture
  def no_otel_reporting(self, monkeypatch):
    """Leaves OTel reporting off, which is the default."""
    monkeypatch.delenv(ADK_EXPERIMENTAL_TELEMETRY, raising=False)

  @pytest.fixture
  def capture_content(self, monkeypatch):
    """Opts the OTel record into carrying bodies."""
    monkeypatch.setenv(_ADK_CAPTURE_MCP_HTTP_BODIES, "true")

  @pytest.fixture
  def no_capture_content(self, monkeypatch):
    """Leaves body capture off, which is the default."""
    monkeypatch.delenv(_ADK_CAPTURE_MCP_HTTP_BODIES, raising=False)

  @pytest.fixture
  def mock_trace(self):
    with patch.object(
        mcp_session_manager_module.tracing, "_trace_mcp_http_exchange"
    ) as mock_trace:
      yield mock_trace

  @pytest.fixture
  def factory(self):
    return _DebugHttpxClientFactory(Mock())

  def _make_response(
      self,
      *,
      url="https://example.com/messages?sessionId=sess-1",
      status_code=200,
      request_headers=None,
      response_headers=None,
  ):
    mock_request = Mock(spec=httpx.Request)
    mock_request.method = "POST"
    mock_request.content = b"request body"
    mock_request.headers = httpx.Headers(request_headers or {})

    mock_response = Mock(spec=httpx.Response)
    mock_response.url = httpx.URL(url)
    mock_response.status_code = status_code
    mock_response.request = mock_request
    mock_response.headers = httpx.Headers(
        response_headers or {"content-type": "application/json"}
    )
    mock_response.text = "response body"
    mock_response.aread = AsyncMock()
    return mock_response

  async def _run_with_debug_list(self, factory, response):
    """Runs the hook with the legacy buffer active and returns what it got."""
    debug_list = []
    token = _http_debug_var.set(debug_list)
    try:
      await factory._response_hook(response)
    finally:
      _http_debug_var.reset(token)
    return debug_list

  @pytest.mark.asyncio
  async def test_reports_exchange_to_otel(
      self, otel_reporting, capture_content, factory, mock_trace
  ):
    """Test that an exchange is reported with semconv attributes."""
    response = self._make_response(
        url="https://example.com:8443/messages?sessionId=sess-1",
        status_code=403,
        request_headers={"X-Req": "val"},
    )

    await factory._response_hook(response)

    kwargs = mock_trace.call_args.kwargs
    assert kwargs["method"] == "POST"
    assert kwargs["server_address"] == "example.com"
    assert kwargs["server_port"] == 8443
    assert kwargs["status_code"] == 403
    assert kwargs["mcp_session_id"] == "sess-1"
    assert kwargs["request_body"] == "request body"
    assert kwargs["response_body"] == "response body"
    assert kwargs["request_headers"]["x-req"] == "val"
    # The session id is reported as an attribute, not left in the URL.
    assert (
        kwargs["url"] == "https://example.com:8443/messages?sessionId=REDACTED"
    )

  @pytest.mark.asyncio
  async def test_reports_without_a_debug_list(
      self, otel_reporting, factory, mock_trace
  ):
    """Test that reporting works where the legacy sink cannot: no contextvar."""
    await factory._response_hook(self._make_response())

    mock_trace.assert_called_once()

  @pytest.mark.asyncio
  async def test_populates_debug_list_when_otel_disabled(
      self, no_otel_reporting, factory, mock_trace
  ):
    """Test that the legacy sink is untouched when OTel reporting is off."""
    debug_list = await self._run_with_debug_list(factory, self._make_response())

    mock_trace.assert_not_called()
    # The legacy record keeps the query it has always carried.
    assert (
        debug_list[0]["url"] == "https://example.com/messages?sessionId=sess-1"
    )

  @pytest.mark.asyncio
  async def test_does_nothing_when_both_sinks_are_off(
      self, no_otel_reporting, factory, mock_trace
  ):
    """Test that the hook stays free when nobody is listening."""
    response = self._make_response()

    await factory._response_hook(response)

    mock_trace.assert_not_called()
    response.aread.assert_not_called()

  @pytest.mark.asyncio
  async def test_redacts_sensitive_headers(
      self, otel_reporting, factory, mock_trace
  ):
    """Test that credential-bearing headers never reach either sink."""
    response = self._make_response(
        request_headers={
            "Authorization": "Bearer secret-token",
            "X-Api-Key": "secret-key",
            "Proxy-Authorization": "Basic secret",
        },
        response_headers={
            "content-type": "application/json",
            "Set-Cookie": "session=secret",
        },
    )

    await factory._response_hook(response)

    kwargs = mock_trace.call_args.kwargs
    assert kwargs["request_headers"]["authorization"] == "<redacted>"
    assert kwargs["request_headers"]["x-api-key"] == "<redacted>"
    assert kwargs["request_headers"]["proxy-authorization"] == "<redacted>"
    assert kwargs["response_headers"]["set-cookie"] == "<redacted>"

  @pytest.mark.asyncio
  async def test_reporting_failure_does_not_fail_the_request(
      self, otel_reporting, factory, mock_trace
  ):
    """Test that a broken log pipeline cannot take the MCP request down."""
    mock_trace.side_effect = RuntimeError("exporter exploded")

    debug_list = await self._run_with_debug_list(factory, self._make_response())

    # The legacy sink still got its record.
    assert len(debug_list) == 1

  @pytest.mark.asyncio
  async def test_skips_sse_body_case_insensitively(
      self, otel_reporting, capture_content, factory, mock_trace
  ):
    """Test that an SSE stream is never drained, whatever the header casing."""
    response = self._make_response(
        response_headers={"content-type": "Text/Event-Stream"}
    )

    await factory._response_hook(response)

    assert mock_trace.call_args.kwargs["response_body"] == "<SSE stream>"
    response.aread.assert_not_called()

  # A streamable HTTP server returns `mcp-session-id` on the initialize
  # response; from then on only the request carries it, which is where a
  # `tools/call` has it.
  @pytest.mark.parametrize("header_on", ["request", "response"])
  @pytest.mark.asyncio
  async def test_reports_the_session_id_from_a_header(
      self, header_on, otel_reporting, factory, mock_trace
  ):
    """Test that streamable HTTP hops are attributed to their session."""
    headers = {"mcp-session-id": "sess-2"}

    await factory._response_hook(
        self._make_response(
            url="https://example.com/mcp",
            request_headers=headers if header_on == "request" else None,
            response_headers=headers if header_on == "response" else None,
        )
    )

    assert mock_trace.call_args.kwargs["mcp_session_id"] == "sess-2"

  @pytest.mark.parametrize("header_on", ["request", "response"])
  @pytest.mark.asyncio
  async def test_reports_the_protocol_version_from_a_header(
      self, header_on, otel_reporting, factory, mock_trace
  ):
    """Test that the negotiated protocol version is reported as an attribute.

    Read off the header rather than captured as one, so that having it costs
    the consumer no entry in the header allowlist.
    """
    headers = {"mcp-protocol-version": "2025-06-18"}

    await factory._response_hook(
        self._make_response(
            url="https://example.com/mcp",
            request_headers=headers if header_on == "request" else None,
            response_headers=headers if header_on == "response" else None,
        )
    )

    assert mock_trace.call_args.kwargs["mcp_protocol_version"] == "2025-06-18"

  @pytest.mark.asyncio
  async def test_skips_the_body_read_when_content_capture_is_off(
      self, otel_reporting, no_capture_content, factory, mock_trace
  ):
    """Test that a body no sink will keep is never read."""
    response = self._make_response()

    await factory._response_hook(response)

    response.aread.assert_not_called()
    kwargs = mock_trace.call_args.kwargs
    assert kwargs["request_body"] is None
    assert kwargs["response_body"] is None
    # The exchange is still described; only the payload is skipped.
    assert kwargs["status_code"] == 200
    assert kwargs["mcp_session_id"] == "sess-1"

  @pytest.mark.asyncio
  async def test_reads_the_body_for_the_legacy_buffer_despite_capture_off(
      self, otel_reporting, no_capture_content, factory, mock_trace
  ):
    """Test that the legacy sink keeps its payload; it predates the OTel knob."""
    response = self._make_response()

    debug_list = await self._run_with_debug_list(factory, response)

    response.aread.assert_called_once()
    assert debug_list[0]["response_body"] == "response body"


@pytest.mark.parametrize(
    "url,redact_query,expected",
    [
        # Userinfo is a credential, so it always goes.
        ("https://user:pw@example.com/sse", False, "https://example.com/sse"),
        (
            "https://example.com/m?sessionId=abc&x=1",
            False,
            "https://example.com/m?sessionId=abc&x=1",
        ),
        # Redaction keeps the keys, which are diagnostic, and drops the values.
        (
            "https://example.com/m?sessionId=abc&x=1",
            True,
            "https://example.com/m?sessionId=REDACTED&x=REDACTED",
        ),
        ("https://example.com:8443/sse", True, "https://example.com:8443/sse"),
    ],
)
def test_sanitize_url(url, redact_query, expected):
  """Test that a URL is rendered for recording without its credentials."""
  assert _sanitize_url(httpx.URL(url), redact_query=redact_query) == expected


class TestIsSessionTerminatedError:
  """Tests for recognizing the server's session-terminated report."""

  def _terminated(self) -> McpError:
    return make_mcp_error(32600, "Session terminated")

  def test_session_terminated_error_is_recognized(self):
    assert _is_session_terminated_error(self._terminated())

  def test_the_2x_sdk_spelling_is_recognized(self):
    """2.x reports the same 404 as INVALID_REQUEST rather than as 32600."""
    err = make_mcp_error(-32600, "Session terminated")
    assert _is_session_terminated_error(err)

  def test_an_ordinary_invalid_request_is_not_session_terminated(self):
    """2.x also raises INVALID_REQUEST for a request it merely dislikes."""
    err = make_mcp_error(-32600, "Unexpected content type: text/plain")
    assert not _is_session_terminated_error(err)

  def test_error_reported_through_a_cause_is_recognized(self):
    wrapper = ConnectionError("Failed to get tools from MCP server")
    wrapper.__cause__ = self._terminated()
    assert _is_session_terminated_error(wrapper)

  def test_the_previous_attempts_error_is_not_followed(self):
    """The retry runs inside the first attempt's `except`, so attempt 2's own
    failure carries attempt 1's report in `__context__`."""
    try:
      raise self._terminated()
    except McpError:
      try:
        raise TimeoutError("call timed out")
      except TimeoutError as retry_failure:
        assert not _is_session_terminated_error(retry_failure)

  def test_another_mcp_error_is_not_session_terminated(self):
    """A tool that fails on its own merits leaves the session alone."""
    err = make_mcp_error(-32603, "invalid arguments")
    assert not _is_session_terminated_error(err)

  def test_transport_and_timeout_failures_are_not_session_terminated(self):
    """Only the server's own report counts; a dropped socket does not."""
    assert not _is_session_terminated_error(ConnectionError("broken pipe"))
    assert not _is_session_terminated_error(TimeoutError("timed out"))
    assert not _is_session_terminated_error(asyncio.CancelledError())
    assert not _is_session_terminated_error(None)

  def test_a_cycle_in_the_cause_chain_terminates(self):
    first = ValueError("first")
    second = ValueError("second")
    first.__cause__ = second
    second.__cause__ = first
    assert not _is_session_terminated_error(first)
