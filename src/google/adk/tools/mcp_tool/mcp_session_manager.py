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

import asyncio
from collections import deque
import concurrent.futures
import contextlib
from contextlib import AbstractAsyncContextManager
from contextlib import AsyncExitStack
import contextvars
import functools
import hashlib
import inspect
import json
import logging
import re
import sys
import threading
import time
from types import TracebackType
from typing import Any
from typing import AsyncIterator
from typing import Callable
from typing import cast
from typing import Coroutine
from typing import Protocol
from typing import runtime_checkable
from typing import TextIO
from typing import TYPE_CHECKING
import urllib.parse

import google.auth
import google.auth.credentials
from google.auth.transport.requests import Request

if TYPE_CHECKING:
  from google.auth.aio.credentials import Credentials as AsyncCredentials
  from google.auth.aio.transport.sessions import AsyncAuthorizedSession

  from ...dependencies._mcp import McpHttpClient as _McpHttpClient
  from ...dependencies._mcp import McpHttpClientFactory as _McpHttpClientFactory

  _AIO_SUPPORTED: bool
else:
  try:
    from google.auth.aio.credentials import Credentials as AsyncCredentials
    from google.auth.aio.transport.sessions import AsyncAuthorizedSession

    _AIO_SUPPORTED = True
  except ImportError:

    class AsyncCredentials:  # pylint: disable=g-bad-classes
      pass

    class AsyncAuthorizedSession:  # pylint: disable=g-bad-classes
      pass

    _AIO_SUPPORTED = False

try:
  import aiohttp.helpers
  import yarl
except ImportError:
  aiohttp = None  # type: ignore[assignment]
  yarl = None  # type: ignore[assignment]

from pydantic import BaseModel
from pydantic import ConfigDict

from ...dependencies import _httpx as httpx
from ...dependencies._mcp import ClientSession
from ...dependencies._mcp import create_mcp_http_client as _create_mcp_http_client
from ...dependencies._mcp import ElicitationFnT
from ...dependencies._mcp import IS_MCP_SDK_V2
from ...dependencies._mcp import McpError
from ...dependencies._mcp import MessageHandlerFnT
from ...dependencies._mcp import SamplingCapability
from ...dependencies._mcp import SamplingFnT
from ...dependencies._mcp import sse_client
from ...dependencies._mcp import stdio_client
from ...dependencies._mcp import StdioServerParameters
from ...dependencies._mcp import streamable_http_client

try:
  from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

  _HAS_HTTPX_INSTRUMENTOR = True
except (ImportError, AttributeError):
  _HAS_HTTPX_INSTRUMENTOR = False

from ...features import FeatureName
from ...features import is_feature_enabled
from ...telemetry import tracing
from ...utils import _mtls_utils
from ...utils._google_client_headers import merge_tracking_headers
from ._session_key_utils import loop_scoped_key as _loop_scoped_key
from .session_context import SessionContext

logger = logging.getLogger('google_adk.' + __name__)

# Matches session_context._CLOSE_CANCEL_DRAIN_TIMEOUT so a wedged unwinding
# SessionContext._task cannot block transport closure or a later close().
_CLOSE_CANCEL_DRAIN_TIMEOUT = 2.0


def _log_transport_cleanup_done(
    f: concurrent.futures.Future[None],
) -> None:
  """Logs exceptions from a cross-loop mTLS transport cleanup future."""
  if f.cancelled():
    return
  exc = f.exception()
  if exc is not None:
    logger.warning(
        'Error cleaning up MCP mTLS transport on original loop: %s', exc
    )


_MAX_LOG_BODY_LENGTH = 1000

# Pooled sessions unused for this long are closed the next time the pool is
# touched. The value is a heuristic with no principled derivation: long enough
# that a session survives the gaps between turns of one conversation, short
# enough that a credential that has rotated away does not pin a connection for
# the life of the process. It is not what keeps an in-flight call safe -- a
# session with a call outstanding is held out of the sweep entirely, however
# long that call runs.
_SESSION_IDLE_TTL_SECONDS = 900.0

# A session pinned out of the sweep for longer than this is reported. Nothing
# is closed on the strength of it: a genuinely long call is allowed to run,
# this only makes an unpaired `_begin_session_use` visible in the logs instead
# of silently keeping the session alive forever.
_SESSION_USE_PIN_WARN_SECONDS = 4 * _SESSION_IDLE_TTL_SECONDS

# A failed mTLS probe is not retried for this long. Not cached for the life of
# the manager, so credentials granted while the process runs are picked up.
_MTLS_PROBE_RETRY_INTERVAL_SECONDS = 300.0

# The headers `merge_tracking_headers` writes, spelled the way it spells them.
# HTTP header names are case-insensitive and a caller may have used any casing,
# but a dict is not: leaving their spelling alongside ours would put the header
# on the wire twice, so theirs is folded onto ours before merging.
_TRACKING_HEADER_NAMES = frozenset(('user-agent', 'x-goog-api-client'))


def create_mcp_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
  """Creates MCP HTTP client and instruments it when OTel is available."""
  # `_httpx` binds the httpx major the installed SDK takes; mypy sees `httpx`.
  sdk_factory = cast(CheckableMcpHttpClientFactory, _create_mcp_http_client)  # type: ignore[redundant-cast]  # redundant on mcp 1.x, which takes httpx
  client = sdk_factory(
      headers=headers,
      timeout=timeout,
      auth=auth,
  )
  # The instrumentor is built against httpx 1.x: handed an `httpx2` client it
  # wraps without complaint, then fails on the first request. Until an httpx2
  # instrumentor exists, 2.x goes untraced rather than broken.
  if _HAS_HTTPX_INSTRUMENTOR and not IS_MCP_SDK_V2:
    HTTPXClientInstrumentor.instrument_client(client)
  elif _HAS_HTTPX_INSTRUMENTOR:
    # Otherwise the MCP spans just vanish, with nothing pointing back here.
    logger.debug(
        'MCP HTTP calls are not traced: the OpenTelemetry httpx instrumentor is'
        ' built against httpx, and MCP SDK 2.x pairs with httpx2. Tracing'
        ' returns when an httpx2 instrumentor exists.'
    )
  return client


_http_debug_var: contextvars.ContextVar[list[dict[str, Any]] | None] = (
    contextvars.ContextVar('_http_debug_var', default=None)
)


def _redact_headers(headers: dict[str, str]) -> dict[str, str]:
  sensitive_keys = {
      'api-key',
      'authorization',
      'cookie',
      'proxy-authorization',
      'set-cookie',
      'x-api-key',
      'x-goog-api-key',
  }
  return {
      k: '<redacted>' if k.lower() in sensitive_keys else v
      for k, v in headers.items()
  }


def _sanitize_url(url: httpx.URL, *, redact_query: bool = False) -> str:
  """Renders `url` for recording, with any userinfo credential dropped."""
  sanitized = url.copy_with(userinfo=b'')
  # The `url.full` convention wants query values redacted. The session id, the
  # one value worth keeping, is recorded separately as `mcp.session.id`.
  if redact_query and url.query:
    redacted = '&'.join(
        f'{key}=REDACTED'
        for key in urllib.parse.parse_qs(url.query.decode(errors='replace'))
    )
    sanitized = sanitized.copy_with(query=redacted.encode())
  return str(sanitized)


class _StreamableHttpClientWrapper:
  """Wrapper to manage the lifecycle of a pre-created HTTP client with streamable_http_client."""

  def __init__(
      self,
      url: str,
      http_client: httpx.AsyncClient,
      terminate_on_close: bool = True,
  ) -> None:
    self.url = url
    self.http_client = http_client
    self.terminate_on_close = terminate_on_close
    self.ctx_mgr = streamable_http_client(
        url=url,
        # `_httpx` binds the httpx major the installed SDK takes.
        http_client=cast('_McpHttpClient', http_client),
        terminate_on_close=terminate_on_close,
    )

  async def __aenter__(self) -> Any:
    # If http_client is a Mock, it might not have __aenter__ but mock async methods can be used
    if hasattr(self.http_client, '__aenter__'):
      await self.http_client.__aenter__()
    try:
      return await self.ctx_mgr.__aenter__()
    except BaseException as e:
      # BaseException, not Exception: a caller that bounds session creation
      # cancels this task while the connect is still in flight, and
      # `CancelledError` is not an `Exception`. Nothing else closes the client
      # on that path -- an exit stack only registers a context manager once
      # its `__aenter__` has returned -- so it would stay open forever.
      if hasattr(self.http_client, '__aexit__'):
        await self.http_client.__aexit__(type(e), e, e.__traceback__)
      raise

  async def __aexit__(
      self,
      exc_type: type[BaseException] | None,
      exc_val: BaseException | None,
      exc_tb: TracebackType | None,
  ) -> None:
    try:
      await self.ctx_mgr.__aexit__(exc_type, exc_val, exc_tb)
    finally:
      if hasattr(self.http_client, '__aexit__'):
        await self.http_client.__aexit__(exc_type, exc_val, exc_tb)


def _has_cancelled_error_context(exc: BaseException) -> bool:
  """Returns True if `exc` is/was caused by `asyncio.CancelledError`.

  Cancellation can be translated into other exceptions during teardown (e.g.
  connection errors) while still retaining the original cancellation in an
  exception's context chain.
  """

  seen: set[int] = set()
  queue = deque([exc])
  while queue:
    current = queue.popleft()
    if id(current) in seen:
      continue
    seen.add(id(current))
    if isinstance(current, asyncio.CancelledError):
      return True
    if current.__cause__ is not None:
      queue.append(current.__cause__)
    if current.__context__ is not None:
      queue.append(current.__context__)
  return False


# The Streamable HTTP spec has a server answer any request carrying a session
# id it no longer holds with HTTP 404, and the SDK turns that answer into a
# JSON-RPC error rather than surfacing the status code. It is the one signal
# that separates "the server forgot this session" from an ordinary tool
# failure, and it arrives while the transport underneath is still healthy.
# The 1.x SDK spells the code 32600, the 2.x SDK INVALID_REQUEST (-32600).
_SESSION_TERMINATED_ERROR_CODE = 32600
_INVALID_REQUEST_ERROR_CODE = -32600
# 2.x raises INVALID_REQUEST for ordinary bad requests too, so that spelling
# counts only alongside the message the SDK pairs with the 404.
_SESSION_TERMINATED_MESSAGE = 'Session terminated'
# When the 404 carries a JSON-RPC error body, the 2.x SDK surfaces the
# server's own error instead of the message above: python-sdk servers answer
# INVALID_REQUEST ("Session not found", or "Not Found: Invalid or expired
# session ID" in older releases) and TypeScript SDK servers answer -32001
# ("Session not found").
_SESSION_NOT_FOUND_ERROR_CODE = -32001
# Matched whole: a tool's own INVALID_REQUEST about some other session (a
# browser or chat session, say) must not pass for a lost MCP session, since that
# triggers a retry that assumes the tool never ran.
_SESSION_LOST_MESSAGE = re.compile(
    r'session not found'
    r'|not found: invalid or expired session id'
    r'|not found: session has been terminated',
    re.IGNORECASE,
)


def _reports_session_terminated(exc: McpError) -> bool:
  """Whether this MCP error is the server's own session-terminated report."""
  if exc.error.code == _SESSION_TERMINATED_ERROR_CODE:
    return True
  if exc.error.code == _INVALID_REQUEST_ERROR_CODE and (
      exc.error.message == _SESSION_TERMINATED_MESSAGE
  ):
    return True
  return bool(
      exc.error.code
      in (_INVALID_REQUEST_ERROR_CODE, _SESSION_NOT_FOUND_ERROR_CODE)
      and _SESSION_LOST_MESSAGE.fullmatch((exc.error.message or '').strip())
  )


def _is_session_terminated_error(exc: BaseException | None) -> bool:
  """Whether exc is the server reporting it no longer holds our session.

  Only ``__cause__`` is followed. ``retry_on_errors`` re-runs the call from
  inside its own ``except``, so on the second attempt every exception carries
  the first attempt's in ``__context__``, and walking that would read a fresh
  session as dead because the session before it was.

  Args:
      exc: The exception raised by a call made on a pooled session.

  Returns:
      True if the server reported the session terminated, False otherwise.
  """
  seen: set[int] = set()
  while exc is not None and id(exc) not in seen:
    seen.add(id(exc))
    if isinstance(exc, McpError) and _reports_session_terminated(exc):
      return True
    exc = exc.__cause__
  return False


class StdioConnectionParams(BaseModel):
  """Parameters for the MCP Stdio connection.

  Attributes:
      server_params: Parameters for the MCP Stdio server.
      timeout: Timeout in seconds for establishing the connection to the MCP
        stdio server.
  """

  server_params: StdioServerParameters
  timeout: float = 5.0


class SseConnectionParams(BaseModel):
  """Parameters for the MCP SSE connection.

  See MCP SSE Client documentation for more details.
  https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/sse.py

  Attributes:
      url: URL for the MCP SSE server.
      headers: Headers for the MCP SSE connection.
      timeout: Timeout in seconds for establishing the connection to the MCP SSE
        server.
      sse_read_timeout: Timeout in seconds for reading data from the MCP SSE
        server.
      httpx_client_factory: Factory function to create a custom HTTPX client. If
        not provided, a default factory will be used.
  """

  model_config = ConfigDict(arbitrary_types_allowed=True)

  url: str
  headers: dict[str, Any] | None = None
  timeout: float = 5.0
  sse_read_timeout: float = 60 * 5.0
  httpx_client_factory: CheckableMcpHttpClientFactory = create_mcp_http_client


@runtime_checkable
class CheckableMcpHttpClientFactory(Protocol):
  """The call signature the `httpx_client_factory` fields accept.

  `@runtime_checkable` is required, not decorative. Pydantic compiles a
  Protocol-annotated field into an `is-instance` validator, and that validator
  cannot be built against a protocol without the decorator.

  This mirrors the SDK's `McpHttpClientFactory` with the types from `_httpx`.
  A type checker always sees those as `httpx`, while SDK 2.x types its protocol
  against `httpx2`, so to a checker the two only match on 1.x. At runtime
  `_httpx` binds whichever library the installed SDK takes.

  The parameter names and defaults stay identical to the SDK's because
  `_DebugHttpxClientFactory` wraps the given factory, calls it by keyword, and
  is itself what `sse_client` receives.
  """

  def __call__(
      self,
      headers: dict[str, str] | None = None,
      timeout: httpx.Timeout | None = None,
      auth: httpx.Auth | None = None,
  ) -> httpx.AsyncClient:
    ...


class _DebugHttpxClientFactory:
  """A factory wrapper that hooks into the httpx.AsyncClient responses to capture debug info.

  Each exchange goes to two independently gated sinks:

    - `custom_metadata['http_debug_info']`, whenever a caller has stashed a list
      in `_http_debug_var` (which `McpTool` / `McpToolset` do at DEBUG);
    - an `adk.experimental.mcp.http.client.response.end` OTel log record,
      whenever `ADK_EXPERIMENTAL_TELEMETRY` opts in to experimental telemetry.
  """

  def __init__(
      self,
      base_factory: CheckableMcpHttpClientFactory,
      session_manager: MCPSessionManager | None = None,
  ) -> None:
    self._base_factory = base_factory
    self._session_manager = session_manager

  def __call__(
      self,
      headers: dict[str, str] | None = None,
      timeout: httpx.Timeout | None = None,
      auth: httpx.Auth | None = None,
  ) -> httpx.AsyncClient:
    client = self._base_factory(
        headers=headers,
        timeout=None if timeout is None else httpx.PortableTimeout(timeout),
        auth=auth,
    )
    if hasattr(client, 'event_hooks') and isinstance(client.event_hooks, dict):
      client.event_hooks.setdefault('response', []).append(self._response_hook)
    return client

  def _extract_session_id(self, response: httpx.Response) -> str | None:
    query_params = urllib.parse.parse_qs(
        urllib.parse.urlparse(str(response.url)).query
    )
    return (
        query_params.get('sessionId', [None])[0]
        or query_params.get('session_id', [None])[0]
    )

  async def _response_hook(self, response: httpx.Response) -> None:
    session_id = self._extract_session_id(response)

    debug_list = None
    if self._session_manager is not None and session_id:
      debug_list = self._session_manager._get_active_debug_list_by_session_id(
          session_id
      )

    if debug_list is None:
      debug_list = _http_debug_var.get(None)

    report_to_otel = tracing._should_report_mcp_http_exchanges()  # pylint: disable=protected-access
    if debug_list is None and not report_to_otel:
      return

    # The legacy buffer always keeps the payload; the OTel record only does when
    # body capture is on. A body no sink will keep is not worth decoding.
    capture_bodies = debug_list is not None or (
        report_to_otel and tracing._should_capture_mcp_http_bodies()  # pylint: disable=protected-access
    )

    content_type = response.headers.get('content-type', '').lower()
    is_sse = 'text/event-stream' in content_type

    request_body = None
    if capture_bodies and response.request.content:
      try:
        request_body = response.request.content.decode(
            'utf-8', errors='replace'
        )
        if len(request_body) > _MAX_LOG_BODY_LENGTH:
          request_body = request_body[:_MAX_LOG_BODY_LENGTH] + '... [truncated]'
      except Exception:  # pylint: disable=broad-exception-caught
        request_body = '<binary>'

    response_body = None
    if is_sse:
      # Reading an SSE body would starve the transport of its events.
      response_body = '<SSE stream>'
    elif capture_bodies:
      try:
        await response.aread()
        response_body = response.text
        if len(response_body) > _MAX_LOG_BODY_LENGTH:
          response_body = (
              response_body[:_MAX_LOG_BODY_LENGTH] + '... [truncated]'
          )
      except Exception as e:  # pylint: disable=broad-exception-caught
        response_body = f'<failed to read body: {e}>'

    request_headers = _redact_headers(dict(response.request.headers))
    response_headers = _redact_headers(dict(response.headers))

    if debug_list is not None:
      debug_list.append({
          'url': _sanitize_url(response.url),
          'status_code': response.status_code,
          'method': response.request.method,
          'request_headers': request_headers,
          'request_body': request_body,
          'response_headers': response_headers,
          'response_body': response_body,
      })

    if report_to_otel:
      try:
        tracing._trace_mcp_http_exchange(  # pylint: disable=protected-access
            method=response.request.method,
            url=_sanitize_url(response.url, redact_query=True),
            server_address=response.url.host,
            server_port=response.url.port,
            status_code=response.status_code,
            # Three transports put the id in three places: the legacy
            # `?sessionId=` query, the initialize response, and every later
            # request the client echoes it on.
            mcp_session_id=(
                session_id
                or response.headers.get('mcp-session-id')
                or response.request.headers.get('mcp-session-id')
            ),
            mcp_protocol_version=(
                response.headers.get('mcp-protocol-version')
                or response.request.headers.get('mcp-protocol-version')
            ),
            request_headers=request_headers,
            request_body=request_body,
            response_headers=response_headers,
            response_body=response_body,
        )
      except Exception:  # pylint: disable=broad-exception-caught
        # httpx re-raises whatever an event hook raises, so a broken log
        # processor would otherwise fail the MCP call.
        logger.warning('Failed to report MCP HTTP exchange', exc_info=True)


class StreamableHTTPConnectionParams(BaseModel):
  """Parameters for the MCP Streamable HTTP connection.

  See MCP Streamable HTTP Client documentation for more details.
  https://github.com/modelcontextprotocol/python-sdk/blob/main/src/mcp/client/streamable_http.py

  Attributes:
      url: URL for the MCP Streamable HTTP server.
      headers: Headers for the MCP Streamable HTTP connection.
      timeout: Timeout in seconds for establishing the connection to the MCP
        Streamable HTTP server.
      sse_read_timeout: Timeout in seconds for reading data from the MCP
        Streamable HTTP server.
      terminate_on_close: Whether to terminate the MCP Streamable HTTP server
        when the connection is closed.
      httpx_client_factory: Factory function to create a custom HTTPX client. If
        not provided, a default factory will be used.
  """

  model_config = ConfigDict(arbitrary_types_allowed=True)

  url: str
  headers: dict[str, Any] | None = None
  timeout: float = 5.0
  sse_read_timeout: float = 60 * 5.0
  terminate_on_close: bool = True
  httpx_client_factory: CheckableMcpHttpClientFactory = create_mcp_http_client


def retry_on_errors(func):
  """Decorator to automatically retry action when MCP session errors occur.

  When MCP session errors occur, the decorator will automatically retry the
  action once. The create_session method will handle creating a new session
  if the old one was disconnected.

  Cancellation is not retried and must be allowed to propagate. In async
  runtimes, cancellation may surface as `asyncio.CancelledError` or as another
  exception while the task is cancelling.

  Args:
      func: The function to decorate.

  Returns:
      The decorated function.
  """

  @functools.wraps(func)  # Preserves original function metadata
  async def wrapper(self, *args, **kwargs):
    try:
      return await func(self, *args, **kwargs)
    except Exception as e:
      task = asyncio.current_task()
      if task is not None:
        cancelling = getattr(task, 'cancelling', None)
        if cancelling is not None and cancelling() > 0:
          raise
      if _has_cancelled_error_context(e):
        raise
      # If an error is thrown, we will retry the function to reconnect to the
      # server. create_session will handle detecting and replacing disconnected
      # sessions.
      logger.info('Retrying %s due to error: %s', func.__name__, e)
      return await func(self, *args, **kwargs)

  return wrapper


# google.auth is skipped by the mypy config, so AsyncCredentials is Any.
class _RefreshableAsyncCredentials(AsyncCredentials):  # type: ignore[misc]
  """Adapter to refresh sync credentials asynchronously."""

  def __init__(
      self,
      creds: google.auth.credentials.Credentials,
      target_host: str | None = None,
  ) -> None:
    super().__init__()
    self._creds = creds
    self._target_host = target_host
    self._lock = asyncio.Lock()
    self._warned_non_google_host = False

  async def before_request(
      self,
      _request: Any,
      _method: str,
      url: str,
      headers: dict[str, str],
  ) -> None:
    parsed_url = urllib.parse.urlparse(url)
    if self._target_host and parsed_url.netloc != self._target_host:
      logger.debug(
          'Skipping token injection for redirect to %s', parsed_url.netloc
      )
      return

    # Application Default Credentials are issued to the caller by Google, so
    # the bearer token only goes to Google API hosts over https. Other MCP
    # servers are still reached over the mTLS channel, just without the token.
    if not _mtls_utils.is_googleapis_url(url):
      if not self._warned_non_google_host:
        self._warned_non_google_host = True
        logger.warning(
            'Not attaching Application Default Credentials to non-Google host'
            ' %s. Configure explicit authentication for this MCP server if it'
            ' requires credentials.',
            parsed_url.hostname,
        )
      return

    if any(k.lower() == 'authorization' for k in headers):
      logger.debug('Authorization header already present, not overwriting')
      return

    async with self._lock:
      await asyncio.to_thread(self._refresh_sync)
    if self._creds.token:
      headers['Authorization'] = f'Bearer {self._creds.token}'

  def _refresh_sync(self) -> None:
    if self._creds.expired or not self._creds.token:
      self._creds.refresh(Request())


class _GoogleAuthAsyncByteStream(httpx.AsyncByteStream):
  """Adapter to bridge google-auth Response.content with httpx.AsyncByteStream."""

  def __init__(self, auth_response: Any) -> None:
    self._auth_response = auth_response

  async def __aiter__(self) -> AsyncIterator[bytes]:
    async for chunk in self._auth_response.content():
      yield chunk

  async def aclose(self) -> None:
    await self._auth_response.close()


class _GoogleAuthAsyncTransport(httpx.AsyncBaseTransport):
  """Adapter to bridge google-auth AsyncAuthorizedSession with httpx.AsyncBaseTransport."""

  def __init__(self, auth_session: AsyncAuthorizedSession) -> None:
    self._auth_session = auth_session

  async def handle_async_request(
      self, request: httpx.Request
  ) -> httpx.Response:
    content = await request.aread()
    headers_dict = dict(request.headers)

    timeout_val = 30.0
    if request.extensions and 'timeout' in request.extensions:
      timeout_dict = request.extensions['timeout']
      if 'read' in timeout_dict and timeout_dict['read'] is not None:
        timeout_val = timeout_dict['read']

    if request.headers.get('accept') == 'text/event-stream':
      # google-auth-aio translates timeout to aiohttp ClientTimeout(total=timeout).
      # For SSE streams, we disable the total timeout (setting it to 0.0) to
      # prevent aiohttp from forcibly closing the stream after sse_read_timeout.
      timeout_val = 0.0

    proxy = proxy_auth = None
    if aiohttp is not None and yarl is not None:
      with contextlib.suppress(LookupError):
        proxy, proxy_auth = await asyncio.to_thread(
            aiohttp.helpers.get_env_proxy_for_url,
            yarl.URL(str(request.url)),
        )
    auth_response = await self._auth_session.request(
        method=request.method,
        url=str(request.url),
        data=content if content else None,
        headers=headers_dict,
        timeout=timeout_val,
        proxy=proxy,
        proxy_auth=proxy_auth,
    )

    # google-auth-aio uses aiohttp internally, which automatically handles
    # decompression and decodes chunked transfer encoding, but leaves the
    # headers intact. We must strip these headers so httpx doesn't attempt
    # to decompress or parse chunked framing again on the raw stream.
    response_headers = {
        k: v
        for k, v in auth_response.headers.items()
        if k.lower()
        not in ('content-encoding', 'content-length', 'transfer-encoding')
    }

    return httpx.Response(
        status_code=auth_response.status_code,
        headers=response_headers,
        stream=_GoogleAuthAsyncByteStream(auth_response),
    )

  async def aclose(self) -> None:
    await self._auth_session.close()


class _SharedAsyncTransport(httpx.AsyncBaseTransport):
  """Wrapper transport that prevents the wrapped transport from being closed."""

  def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
    self._transport = transport

  async def handle_async_request(
      self, request: httpx.Request
  ) -> httpx.Response:
    return await self._transport.handle_async_request(request)

  async def aclose(self) -> None:
    pass


def _create_mtls_client_factory(
    mtls_transport: httpx.AsyncBaseTransport,
) -> CheckableMcpHttpClientFactory:
  """Returns a factory that creates httpx.AsyncClient using the mtls_transport."""

  def factory(
      headers: dict[str, str] | None = None,
      timeout: httpx.Timeout | None = None,
      auth: httpx.Auth | None = None,
  ) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers=headers,
        auth=auth,
        timeout=timeout,
        transport=_SharedAsyncTransport(mtls_transport),
        follow_redirects=True,
    )

  return factory


class MCPSessionManager:
  """Manages MCP client sessions.

  This class provides methods for creating and initializing MCP client sessions,
  handling different connection parameters (Stdio and SSE) and supporting
  session pooling based on authentication headers.
  """

  def __init__(
      self,
      connection_params: (
          StdioServerParameters
          | StdioConnectionParams
          | SseConnectionParams
          | StreamableHTTPConnectionParams
      ),
      errlog: TextIO = sys.stderr,
      *,
      sampling_callback: SamplingFnT | None = None,
      sampling_capabilities: SamplingCapability | None = None,
      elicitation_callback: ElicitationFnT | None = None,
      message_handler: MessageHandlerFnT | None = None,
  ) -> None:
    """Initializes the MCP session manager.

    Args:
        connection_params: Parameters for the MCP connection (Stdio, SSE or
          Streamable HTTP). Stdio by default also has a 5s read timeout as other
          parameters but it's not configurable for now.
        errlog: (Optional) TextIO stream for error logging. Use only for
          initializing a local stdio MCP session.
        sampling_callback: Optional callback to handle sampling requests from
          the MCP server.
        sampling_capabilities: Optional capabilities for sampling.
        elicitation_callback: Optional callback to handle elicitation requests
          from the MCP server (``elicitation/create``), including URL-mode
          elicitations used for out-of-band flows such as auth challenges.
        message_handler: Optional async callback for incoming MCP messages,
          including server notifications. On MCP SDK 1.x it runs inside the
          session's receive loop, so it must not await requests on this
          session; offload follow-up work with ``asyncio.create_task(...)``.
    """
    self._sampling_callback = sampling_callback
    self._sampling_capabilities = sampling_capabilities
    self._elicitation_callback = elicitation_callback
    self._message_handler = message_handler
    self._connection_params: (
        StdioConnectionParams
        | SseConnectionParams
        | StreamableHTTPConnectionParams
    )

    if isinstance(connection_params, StdioServerParameters):
      # So far timeout is not configurable. Given MCP is still evolving, we
      # would expect stdio_client to evolve to accept timeout parameter like
      # other client.
      logger.warning(
          'StdioServerParameters is not recommended. Please use'
          ' StdioConnectionParams.'
      )
      self._connection_params = StdioConnectionParams(
          server_params=connection_params,
          timeout=5,
      )
    else:
      self._connection_params = connection_params
    self._errlog = errlog

    # Session pool: maps session keys to (session, exit_stack, loop) tuples.
    # Kept as a tuple for backward-compatibility with downstream tests
    # that construct or unpack entries directly.
    self._sessions: dict[
        str, tuple[ClientSession, AsyncExitStack, asyncio.AbstractEventLoop]
    ] = {}

    # Sibling pool: maps session keys to their SessionContext. Stored
    # separately from `_sessions` so the tuple shape above stays stable.
    # Used by McpTool to access `_run_guarded` for transport-crash detection.
    self._session_contexts: dict[str, SessionContext] = {}

    # Monotonic timestamp of the last use of each pooled session. Without
    # this the pool grows without bound in a long-lived process, because the
    # session key includes per-user credentials, which rotate. The timestamp
    # is refreshed when a call finishes, so a session is only "idle" once
    # nothing has used it since.
    self._session_last_used: dict[str, float] = {}

    # Number of calls currently in flight against each pooled session. A
    # session with an outstanding call is never swept: its caller is still
    # reading from the transport the sweep would close.
    self._session_use_counts: dict[str, int] = {}

    # Guards the read-modify-write on `_session_use_counts`. This manager is
    # driven from more than one event loop, so `_session_lock` (which is
    # per-loop) does not serialize those updates; a lost increment would let
    # one loop's sweep close a transport with a call in flight on another.
    # Reentrant, because a call stranded on a closed loop releases its count
    # when it is garbage collected, which can happen on a thread that already
    # holds this lock.
    self._use_count_lock = threading.RLock()

    # Teardown tasks for sessions that have been evicted from the pool. The
    # tasks are kept referenced here so they are not garbage collected while
    # still running.
    self._eviction_tasks: set[asyncio.Task[None]] = set()

    # Cross-loop session teardown futures keyed by their owning event loop, so
    # a cross-loop mTLS transport close can wait on the owner loop without
    # blocking the caller's loop.
    self._cross_loop_cleanup_futures: dict[
        asyncio.AbstractEventLoop, set[concurrent.futures.Future[None]]
    ] = {}
    self._cross_loop_futures_lock = threading.Lock()

    # Map of event loops to their respective locks to prevent race conditions
    # across different event loops in session creation.
    self._session_lock_map: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}
    self._lock_map_lock = threading.Lock()
    self._session_id_to_key: dict[str, str] = {}
    self._active_debug_lists: dict[str, list[dict[str, Any]]] = {}

    # Cache for mTLS transports per event loop to avoid re-creation.
    self._mtls_transports: dict[
        asyncio.AbstractEventLoop, _GoogleAuthAsyncTransport
    ] = {}

    # When the mTLS probe last failed, per event loop, so that a server which
    # offers no mTLS is not probed again for every session it is given.
    self._mtls_probe_failed_at: dict[asyncio.AbstractEventLoop, float] = {}

  def _make_on_session_created(self, session_key: str) -> Callable[[str], None]:
    def on_session_created(session_id: str) -> None:
      logger.debug('Session created: %s -> %s', session_id, session_key)
      self._session_id_to_key[session_id] = session_key

    return on_session_created

  def _set_active_debug_list(
      self, session_key: str, debug_list: list[dict[str, Any]]
  ) -> None:
    self._active_debug_lists[session_key] = debug_list

  def _get_active_debug_list_by_session_id(
      self, session_id: str
  ) -> list[dict[str, Any]] | None:
    session_key = self._session_id_to_key.get(session_id)
    if session_key:
      return self._active_debug_lists.get(session_key)
    return None

  @property
  def _session_lock(self) -> asyncio.Lock:
    """Returns an asyncio.Lock bound to the current event loop."""
    current_loop = asyncio.get_running_loop()
    with self._lock_map_lock:
      if current_loop not in self._session_lock_map:
        self._session_lock_map[current_loop] = asyncio.Lock()
      return self._session_lock_map[current_loop]

  async def _get_mtls_transport(self) -> _GoogleAuthAsyncTransport | None:
    """Attempts to create a _GoogleAuthAsyncTransport for mTLS, caching the outcome per loop."""
    if not isinstance(
        self._connection_params,
        (SseConnectionParams, StreamableHTTPConnectionParams),
    ):
      return None

    # Client certificates only apply to TLS; skip probing on plain HTTP URLs.
    parsed_url = urllib.parse.urlparse(self._connection_params.url)
    if parsed_url.scheme != 'https':
      return None

    if not _AIO_SUPPORTED:
      logger.debug('google.auth.aio not available, mTLS not configured')
      return None

    # configure_mtls_channel() makes the same check and does nothing without it.
    if not await asyncio.to_thread(_mtls_utils.use_client_cert_effective):
      return None

    current_loop = asyncio.get_running_loop()
    if current_loop in self._mtls_transports:
      return self._mtls_transports[current_loop]

    last_failure = self._mtls_probe_failed_at.get(current_loop)
    if (
        last_failure is not None
        and time.monotonic() - last_failure < _MTLS_PROBE_RETRY_INTERVAL_SECONDS
    ):
      return None

    try:
      scopes = ['https://www.googleapis.com/auth/cloud-platform']
      sync_credentials, _ = await asyncio.to_thread(
          google.auth.default, scopes=scopes
      )

      target_host = parsed_url.netloc

      credentials = _RefreshableAsyncCredentials(
          sync_credentials, target_host=target_host
      )
      auth_session = AsyncAuthorizedSession(credentials)
      await auth_session.configure_mtls_channel()

      if auth_session.is_mtls:
        logger.info('Successfully configured mTLS using AsyncAuthorizedSession')
        transport = _GoogleAuthAsyncTransport(auth_session)
        self._mtls_transports[current_loop] = transport
        return transport
      else:
        logger.warning(
            'mTLS was requested but AsyncAuthorizedSession channel is not mTLS'
        )
    except Exception as e:  # pylint: disable=broad-except
      logger.warning(
          'Failed to configure mTLS using AsyncAuthorizedSession: %s', e
      )
    self._mtls_probe_failed_at[current_loop] = time.monotonic()
    return None

  def _generate_session_key(
      self, merged_headers: dict[str, str] | None = None
  ) -> str:
    """Generates a session key based on connection params and merged headers.

    For StdioConnectionParams, returns a constant key since headers are not
    supported. For SSE and StreamableHTTP connections, generates a key based
    on the provided merged headers.

    Args:
        merged_headers: Already merged headers (base + additional).

    Returns:
        A unique session key string.
    """
    if isinstance(self._connection_params, StdioConnectionParams):
      # For stdio connections, headers are not supported, so use constant key
      return 'stdio_session'

    # For SSE and StreamableHTTP connections, use merged headers
    if merged_headers:
      headers_json = json.dumps(merged_headers, sort_keys=True)
      headers_hash = hashlib.md5(headers_json.encode()).hexdigest()
      return f'session_{headers_hash}'
    else:
      return 'session_no_headers'

  def _session_key_for(self, headers: dict[str, str] | None = None) -> str:
    """Returns the pool key that ``create_session`` would use for these headers.

    The key is scoped to the running event loop, since a session cannot be
    shared across loops. Outside a running loop it is the loop-independent
    identity key.

    Args:
        headers: Optional headers to merge with the connection headers, exactly
          as they would be passed to ``create_session``.

    Returns:
        The session pool key.
    """
    return _loop_scoped_key(self._session_identity_key(headers))

  def _merge_headers(
      self, additional_headers: dict[str, str] | None = None
  ) -> dict[str, str] | None:
    """Merges base connection headers with additional headers.

    The ADK client tokens are added on top, so that an MCP server sees the
    traffic as coming from ADK rather than from bare httpx. The hosting runtime
    tag is only added for https Google API servers.

    Args:
        additional_headers: Optional headers to merge with connection headers.

    Returns:
        Merged headers dictionary, or None for stdio connections, which do not
        support headers.
    """
    if isinstance(self._connection_params, StdioConnectionParams):
      # Stdio connections don't support headers
      return None

    base_headers: dict[str, str] = {}
    if (
        hasattr(self._connection_params, 'headers')
        and self._connection_params.headers
    ):
      base_headers = {
          key.lower() if key.lower() in _TRACKING_HEADER_NAMES else key: value
          for key, value in cast(
              'dict[str, str]', self._connection_params.headers
          ).items()
      }

    if additional_headers:
      overrides = {
          key.lower() if key.lower() in _TRACKING_HEADER_NAMES else key: value
          for key, value in additional_headers.items()
      }
      # Header names are case-insensitive, so an override replaces any casing.
      override_names = {key.lower() for key in overrides}
      base_headers = {
          key: value
          for key, value in base_headers.items()
          if key.lower() not in override_names
      }
      base_headers.update(overrides)

    url = getattr(self._connection_params, 'url', None)
    return merge_tracking_headers(
        base_headers,
        exclude_runtime_tag=not _mtls_utils.is_googleapis_url(url),
    )

  def _is_session_disconnected(self, session: ClientSession) -> bool:
    """Checks if a session is disconnected or closed.

    Reads attributes ADK does not own, and where they hang moved between SDK
    majors. On 1.x the session holds the transport streams and each stream
    reports its own closed flag. On 2.x the transport moved behind a
    dispatcher, which reports one closed flag of its own and need not hold
    streams at all, so a session holding no streams is read there instead. A
    session offering neither reads as connected rather than raising, because
    a release is free to restructure them away and this probe is not the only
    thing standing between a dead session and a caller.

    `create_session` pairs this with `SessionContext._is_task_alive`, which
    ADK owns. Neither check subsumes the other: a crashed transport can
    leave the streams open while the task behind them is already dead, and a
    transport that closes under a live session leaves that task parked on
    its close event, where only these flags report the death. That pairing
    runs under `_MCP_GRACEFUL_ERROR_HANDLING`, which is on by default. The
    kill switch drops it and leaves this probe on its own.

    Neither probe sees a session the server itself has dropped while the
    transport stays up; `_discard_session` handles that case.

    Args:
        session: The ClientSession to check.

    Returns:
        True if the session is known to be disconnected, False otherwise.
    """
    if not hasattr(session, '_read_stream'):
      dispatcher = getattr(session, '_dispatcher', None)
      if not hasattr(dispatcher, '_closed'):
        logger.debug(
            'MCP session %s offers no closed flag to read, on itself or on a'
            ' dispatcher; reading it as connected.',
            type(session).__name__,
        )
        return False
      return bool(getattr(dispatcher, '_closed', False))
    read_stream = getattr(session, '_read_stream', None)
    write_stream = getattr(session, '_write_stream', None)
    return bool(
        getattr(read_stream, '_closed', False)
        or getattr(write_stream, '_closed', False)
    )

  def _get_session_context(
      self,
      headers: dict[str, str] | None = None,
      *,
      session_key: str | None = None,
  ) -> SessionContext | None:
    """Returns the SessionContext for the session matching the given headers.

    Note: This method reads from the session-context pool without acquiring
    ``_session_lock``. This is safe because it is called immediately after
    ``create_session()`` (which populates the entry under the lock) within
    the same task, and dict reads are atomic in CPython.

    Args:
        headers: Optional headers used to identify the session.
        session_key: The pool key, if the caller already holds it. Derived from
          the headers when omitted.

    Returns:
        The SessionContext if a matching session exists, None otherwise.
    """
    if session_key is None:
      session_key = self._session_key_for(headers)
    return self._session_contexts.get(session_key)

  def _begin_session_use(self, headers: dict[str, str] | None = None) -> str:
    """Records that a call against this session is starting.

    Idleness is measured from the end of the last call, not from when the
    session was handed out, so a call that outlives the idle TTL must hold the
    session out of the sweep for its whole duration. Callers must pair this
    with ``_end_session_use`` in a ``finally``.

    Args:
        headers: The headers the caller passed to ``create_session``.

    Returns:
        The pool key the call holds, to pass to ``_end_session_use``.
    """
    session_key = self._session_key_for(headers)
    with self._use_count_lock:
      self._session_use_counts[session_key] = (
          self._session_use_counts.get(session_key, 0) + 1
      )
    return session_key

  def _end_session_use(
      self,
      headers: dict[str, str] | None = None,
      *,
      session_key: str | None = None,
  ) -> None:
    """Records that a call against this session has finished.

    Args:
        headers: The headers the caller passed to ``create_session``.
        session_key: The key ``_begin_session_use`` returned. A call stranded on
          a closed loop runs its ``finally`` when it is garbage collected, under
          whichever loop is running then, so a key derived from the headers
          there would release that loop's count instead.
    """
    if session_key is None:
      session_key = self._session_key_for(headers)
    with self._use_count_lock:
      remaining = self._session_use_counts.get(session_key, 0) - 1
      if remaining > 0:
        self._session_use_counts[session_key] = remaining
      else:
        self._session_use_counts.pop(session_key, None)
    # Start the idle clock now, at the end of the call.
    if session_key in self._sessions:
      self._session_last_used[session_key] = time.monotonic()

  def _discard_session(
      self,
      headers: dict[str, str] | None = None,
      *,
      session: ClientSession | None = None,
      session_key: str | None = None,
  ) -> None:
    """Drops the pooled session for these headers and closes its transport.

    Called when the server has reported that it no longer holds the session,
    which the pool cannot otherwise detect: the HTTP connection underneath
    stays healthy, so every disconnection probe reads the dead session as
    live and hands it back. Dropping the entry is what makes the next call
    build a fresh session.

    The transport is torn down even with calls still in flight, unlike the
    idle sweep, which defers to them. A call in flight on the session that
    failed is addressed to one the server has already forgotten and cannot be
    completed by leaving the transport open.

    A dropped entry's teardown is skipped when the session's loop has
    closed, or when no loop is running here and the session's own loop is
    not running in another thread.

    Args:
        headers: The headers the caller passed to ``create_session``.
        session: The session the call actually failed on. The key alone is not
          enough to identify it: another caller failing on the same session
          discards it first and the retry pools a replacement under that same
          key, and the replacement is live and in use by someone else. When the
          key does not hold this session, such as under a subclass that pools
          under keys of its own, the entry holding it is discarded instead, and
          nothing is discarded when no entry holds it. Omitted means discard
          whatever is pooled under the key.
        session_key: The pool key to discard, if the caller already holds it.
          Derived from the headers when omitted.
    """
    if session_key is None:
      session_key = self._session_key_for(headers)
    entry = self._sessions.get(session_key)
    if session is not None and (entry is None or entry[0] is not session):
      # Only reached on the error path, so the scan does not cost a call.
      session_key, entry = next(
          (
              (key, pooled)
              for key, pooled in list(self._sessions.items())
              if pooled[0] is session
          ),
          (session_key, None),
      )
    if entry is None:
      return
    # One atomic pop, so that two callers racing on the same dead session
    # cannot both take the entry and close the same exit stack twice.
    if self._sessions.pop(session_key, None) is None:
      return
    logger.info(
        'Discarding MCP session the server no longer holds: %s', session_key
    )
    _, exit_stack, stored_loop = entry
    self._forget_session(session_key)
    if stored_loop.is_closed():
      logger.warning(
          'Cannot schedule teardown for discarded MCP session %s: original'
          ' event loop is closed, resources may be leaked.',
          session_key,
      )
      return
    try:
      running_loop = asyncio.get_running_loop()
    except RuntimeError:
      if stored_loop.is_running():
        # The session's loop runs in another thread; tear down there.
        coro = self._close_exit_stack(session_key, exit_stack, stored_loop)
        try:
          asyncio.run_coroutine_threadsafe(coro, stored_loop)
        except RuntimeError:
          coro.close()
          logger.warning(
              'Cannot schedule teardown for discarded MCP session %s: original'
              ' event loop closed before teardown could be scheduled.',
              session_key,
          )
        return
      logger.warning(
          'Cannot schedule teardown for discarded MCP session %s: no running'
          ' event loop.',
          session_key,
      )
      return
    if stored_loop is running_loop:
      self._detach_cleanup(
          self._close_exit_stack(session_key, exit_stack, stored_loop)
      )
    else:
      self._schedule_cross_loop_exit_stack_close(
          session_key, exit_stack, stored_loop
      )

  def _finish_detached_cleanup(self, task: asyncio.Task[None]) -> None:
    """Removes a finished detached teardown task and logs any exception."""
    self._eviction_tasks.discard(task)
    if task.cancelled():
      return
    exc = task.exception()
    if exc is not None:
      logger.warning('Error during detached MCP cleanup: %s', exc)

  def _detach_cleanup(
      self, coro: Coroutine[Any, Any, None]
  ) -> asyncio.Task[None]:
    """Schedules a background teardown task tracked in `_eviction_tasks`."""
    task = asyncio.ensure_future(coro)
    self._eviction_tasks.add(task)
    task.add_done_callback(self._finish_detached_cleanup)
    return task

  def _prune_closed_cross_loop_futures_locked(self) -> None:
    """Drops closed event loop entries from `_cross_loop_cleanup_futures`."""
    for loop in list(self._cross_loop_cleanup_futures):
      if loop.is_closed():
        self._cross_loop_cleanup_futures.pop(loop, None)

  def _untrack_cross_loop_cleanup_future(
      self,
      stored_loop: asyncio.AbstractEventLoop,
      future: concurrent.futures.Future[None],
  ) -> None:
    """Prunes a finished cross-loop session teardown future."""
    with self._cross_loop_futures_lock:
      futures = self._cross_loop_cleanup_futures.get(stored_loop)
      if futures is not None:
        futures.discard(future)
        if not futures:
          self._cross_loop_cleanup_futures.pop(stored_loop, None)

  def _schedule_cross_loop_exit_stack_close(
      self,
      session_key: str,
      exit_stack: AsyncExitStack,
      stored_loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Schedules closing a session's exit stack on its foreign owning loop."""
    coro: Coroutine[Any, Any, None] | None = None
    scheduled = False
    try:
      if stored_loop.is_closed():
        logger.warning(
            'Error cleaning up session %s: original event loop is closed,'
            ' resources may be leaked.',
            session_key,
        )
        return

      # The old loop is still running in another thread; schedule cleanup on it.
      logger.info(
          'Scheduling cleanup of session %s on its original event loop.',
          session_key,
      )
      coro = exit_stack.aclose()
      try:
        with self._cross_loop_futures_lock:
          self._prune_closed_cross_loop_futures_locked()
          future = asyncio.run_coroutine_threadsafe(coro, stored_loop)
          scheduled = True
          self._cross_loop_cleanup_futures.setdefault(stored_loop, set()).add(
              future
          )
      except RuntimeError:
        coro.close()
        logger.warning(
            'Error cleaning up session %s: original event loop is closed,'
            ' resources may be leaked.',
            session_key,
        )
        return

      # Attach a callback so errors don't go unnoticed and finished futures
      # are pruned from `_cross_loop_cleanup_futures`.
      def cleanup_done(f: concurrent.futures.Future[None]) -> None:
        self._untrack_cross_loop_cleanup_future(stored_loop, f)
        try:
          if f.cancelled():
            return
          if f.exception():
            logger.warning(
                'Error cleaning up session %s on original loop: %s',
                session_key,
                f.exception(),
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
          logger.warning(
              'Failed to check cleanup status for %s: %s', session_key, e
          )

      future.add_done_callback(cleanup_done)
    except Exception as e:  # pylint: disable=broad-exception-caught
      if not scheduled and inspect.iscoroutine(coro):
        coro.close()
      logger.warning(
          'Error during session cleanup for %s: %s',
          session_key,
          e,
          exc_info=True,
      )

  async def _await_owner_loop_teardowns(
      self,
      owner_loop: asyncio.AbstractEventLoop,
      *,
      include_evictions: bool = False,
  ) -> None:
    """Awaits unfinished session teardowns running on `owner_loop`."""
    current_task = asyncio.current_task()
    with self._cross_loop_futures_lock:
      futures = set(self._cross_loop_cleanup_futures.get(owner_loop, ()))
    waitables: list[asyncio.Future[None]] = []
    for fut in futures:
      if not fut.done():
        wrapped = asyncio.wrap_future(fut)
        # Retrieve any wrapped exception even if this teardown is cancelled.
        wrapped.add_done_callback(
            lambda w: w.exception() if not w.cancelled() else None
        )
        waitables.append(wrapped)
    if include_evictions:
      waitables.extend(
          task
          for task in list(self._eviction_tasks)
          if task.get_loop() is owner_loop
          and task is not current_task
          and not task.done()
      )
    if waitables:
      try:
        await asyncio.wait(waitables)
      finally:
        for item in waitables:
          if item.done() and not item.cancelled():
            item.exception()

  def _pop_mtls_transport(
      self,
  ) -> tuple[asyncio.AbstractEventLoop, httpx.AsyncBaseTransport] | None:
    """Atomically pops one cached (loop, mTLS transport) pair, or None."""
    try:
      return self._mtls_transports.popitem()
    except KeyError:
      return None

  def _schedule_cross_loop_mtls_transport_close(
      self,
      stored_loop: asyncio.AbstractEventLoop,
      transport: httpx.AsyncBaseTransport,
  ) -> None:
    """Schedules closing an mTLS transport on its foreign owning event loop."""
    if stored_loop.is_closed():
      logger.warning(
          'Error cleaning up MCP mTLS transport: original event loop is'
          ' closed, resources may be leaked.'
      )
      return

    async def _close_on_owner_loop() -> None:
      await self._await_owner_loop_teardowns(
          stored_loop,
          include_evictions=True,
      )
      try:
        await transport.aclose()
      except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            'Error cleaning up MCP mTLS transport on original loop: %s',
            e,
            exc_info=True,
        )

    coro = _close_on_owner_loop()
    try:
      future = asyncio.run_coroutine_threadsafe(coro, stored_loop)
    except RuntimeError:
      coro.close()
      logger.warning(
          'Error cleaning up MCP mTLS transport: original event loop is'
          ' closed, resources may be leaked.'
      )
      return

    future.add_done_callback(_log_transport_cleanup_done)

  async def _close_mtls_transport(
      self,
      stored_loop: asyncio.AbstractEventLoop,
      transport: httpx.AsyncBaseTransport,
  ) -> None:
    """Closes an mTLS transport on the event loop that created it."""
    current_loop = asyncio.get_running_loop()
    if stored_loop is current_loop:
      await self._await_owner_loop_teardowns(current_loop)
      try:
        await transport.aclose()
      except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            'Error cleaning up MCP mTLS transport: %s', e, exc_info=True
        )
      return
    self._schedule_cross_loop_mtls_transport_close(stored_loop, transport)

  async def _close_mtls_transport_after(
      self,
      session_tasks: list[asyncio.Task[None]],
      stored_loop: asyncio.AbstractEventLoop,
      transport: httpx.AsyncBaseTransport,
      *,
      unwind_tasks: list[asyncio.Task[None]] | None = None,
  ) -> None:
    """Waits for detached session teardowns, then closes one mTLS transport."""
    if session_tasks:
      await asyncio.wait(session_tasks)
    if unwind_tasks:
      await asyncio.wait(unwind_tasks, timeout=_CLOSE_CANCEL_DRAIN_TIMEOUT)
    await self._close_mtls_transport(stored_loop, transport)

  def _detach_remaining_on_cancel(
      self, *, active_session_context: SessionContext | None = None
  ) -> None:
    """Detaches remaining pooled sessions and mTLS transports on cancel.

    Must be called while holding ``_session_lock``. Moves remaining teardowns
    onto background tasks in ``_eviction_tasks`` so caller cancellation returns
    immediately without leaking unclosed sessions or transports. Detached mTLS
    transports wait for both pre-existing and newly detached session teardowns
    on their owning loop so ``terminate_on_close`` requests are not aborted by
    an already-closed connector.

    Args:
      active_session_context: Session context whose ``close()`` was in flight
        when cancellation occurred, so its unwinding ``_task`` finishes (up to
        ``_CLOSE_CANCEL_DRAIN_TIMEOUT``) before closing the local mTLS
        transport.
    """
    current_loop = asyncio.get_running_loop()
    session_tasks: list[asyncio.Task[None]] = [
        task
        for task in list(self._eviction_tasks)
        if task.get_loop() is current_loop and not task.done()
    ]
    unwind_tasks: list[asyncio.Task[None]] = []
    active_task = getattr(active_session_context, '_task', None)
    if (
        isinstance(active_task, asyncio.Task)
        and active_task.get_loop() is current_loop
        and not active_task.done()
    ):
      unwind_tasks.append(active_task)
    for remaining_key in list(self._sessions):
      entry = self._sessions.pop(remaining_key, None)
      if entry is None:
        continue
      _, rem_exit_stack, rem_loop = entry
      self._forget_session(remaining_key)
      if rem_loop is current_loop:
        session_tasks.append(
            self._detach_cleanup(
                self._close_exit_stack(remaining_key, rem_exit_stack, rem_loop)
            )
        )
      else:
        self._schedule_cross_loop_exit_stack_close(
            remaining_key, rem_exit_stack, rem_loop
        )
    while (popped := self._pop_mtls_transport()) is not None:
      stored_loop, transport = popped
      if stored_loop is current_loop:
        self._detach_cleanup(
            self._close_mtls_transport_after(
                session_tasks,
                stored_loop,
                transport,
                unwind_tasks=unwind_tasks,
            )
        )
      else:
        self._schedule_cross_loop_mtls_transport_close(stored_loop, transport)
    self._mtls_probe_failed_at.clear()

  async def _cleanup_session(
      self,
      session_key: str,
      exit_stack: AsyncExitStack,
      stored_loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Cleans up a session, handling different event loops safely.

    Args:
        session_key: The session key to clean up.
        exit_stack: The AsyncExitStack managing the session resources.
        stored_loop: The event loop on which the session was created.
    """
    try:
      await self._close_exit_stack(session_key, exit_stack, stored_loop)
    finally:
      self._forget_session(session_key)

  async def _close_exit_stack(
      self,
      session_key: str,
      exit_stack: AsyncExitStack,
      stored_loop: asyncio.AbstractEventLoop,
  ) -> None:
    """Tears a session's resources down without touching the pool.

    Args:
        session_key: The session key the exit stack belongs to, for logging.
        exit_stack: The AsyncExitStack managing the session resources.
        stored_loop: The event loop on which the session was created.
    """
    current_loop = asyncio.get_running_loop()
    try:
      if stored_loop is current_loop:
        await exit_stack.aclose()
      else:
        self._schedule_cross_loop_exit_stack_close(
            session_key, exit_stack, stored_loop
        )
    except Exception as e:
      logger.warning(
          f'Error during session cleanup for {session_key}: {e}',
          exc_info=True,
      )

  def _forget_session(self, session_key: str) -> None:
    """Drops every pool entry belonging to a session key.

    Args:
        session_key: The session key to remove from the pool.
    """
    # Every drop here is unconditional: this runs on the sweep path, so two
    # event loops can reach the same key and a check-then-delete would raise
    # KeyError on the loser.
    self._sessions.pop(session_key, None)
    self._session_last_used.pop(session_key, None)
    # Also drop the SessionContext reference so we don't leak the
    # SessionContext after its underlying session is gone.
    self._session_contexts.pop(session_key, None)
    # Also clean up session ID mapping
    for sid, skey in list(self._session_id_to_key.items()):
      if skey == session_key:
        self._session_id_to_key.pop(sid, None)
    self._active_debug_lists.pop(session_key, None)

  def _evict_idle_sessions(self, keep_key: str) -> None:
    """Closes pooled sessions that have been idle past the TTL.

    Must be called from inside the ``_session_lock`` critical section. Stdio
    pools are skipped: they hold one local subprocess per live event loop,
    each under its loop-scoped key, and a subprocess's lifetime should not be
    driven by pool pressure. Their entries are dropped once their loop closes.

    Sessions with a call in flight are skipped, however long that call has
    been running.

    An idle entry leaves the pool synchronously, but its connection is torn
    down in a background task rather than awaited here. Each close is bounded
    by the connection timeout, so awaiting them would hold the session lock
    for that timeout once per stale entry and park every other caller of this
    toolset behind unrelated dead sessions.

    Args:
        keep_key: The session key the caller is about to use, which is never
          evicted.
    """
    if isinstance(self._connection_params, StdioConnectionParams):
      return

    now = time.monotonic()
    for session_key in list(self._sessions):
      if session_key == keep_key:
        continue
      idle_for = now - self._session_last_used.get(session_key, now)
      in_flight = self._session_use_counts.get(session_key)
      if in_flight:
        # A call is in flight on this session; closing its transport now would
        # fail that call mid-flight. An unpaired `_begin_session_use` pins the
        # key here for the life of the process, so once the pin outlives any
        # plausible call, say so rather than leaking silently.
        if idle_for > _SESSION_USE_PIN_WARN_SECONDS:
          logger.warning(
              'MCP session %s has been held out of the idle sweep for %.0fs'
              ' with %d call(s) reported in flight; a call that never'
              ' finished may be leaking this session.',
              session_key,
              idle_for,
              in_flight,
          )
        continue
      if idle_for < _SESSION_IDLE_TTL_SECONDS:
        continue
      entry = self._sessions.pop(session_key, None)
      if entry is None:
        # Another loop's sweep took this key between the snapshot above and
        # here; it owns the teardown.
        continue
      logger.info('Evicting idle MCP session: %s', session_key)
      _, exit_stack, stored_loop = entry
      # Forget the entry before spawning the teardown, so a later caller that
      # reuses this key gets a fresh session and the in-flight teardown never
      # reaches into the pool to drop it.
      self._forget_session(session_key)
      current_loop = asyncio.get_running_loop()
      if stored_loop is current_loop:
        self._detach_cleanup(
            self._close_exit_stack(session_key, exit_stack, stored_loop)
        )
      else:
        self._schedule_cross_loop_exit_stack_close(
            session_key, exit_stack, stored_loop
        )

  def _create_client(
      self,
      merged_headers: dict[str, str] | None = None,
      mtls_transport: httpx.AsyncBaseTransport | None = None,
      *,
      session_key: str | None = None,
  ) -> AbstractAsyncContextManager[Any]:
    """Creates an MCP client based on the connection parameters.

    Args:
        session_key: Optional session key for this client.
        merged_headers: Optional headers to include in the connection. Only
          applicable for SSE and StreamableHTTP connections.
        mtls_transport: Optional mTLS transport for the HTTP client.

    Returns:
        The appropriate MCP client instance.

    Raises:
        ValueError: If the connection parameters are not supported.
    """
    client: AbstractAsyncContextManager[Any]
    if isinstance(self._connection_params, StdioConnectionParams):
      client = stdio_client(
          server=self._connection_params.server_params,
          errlog=self._errlog,
      )
    elif isinstance(self._connection_params, SseConnectionParams):
      factory = self._connection_params.httpx_client_factory
      if mtls_transport:
        factory = _create_mtls_client_factory(mtls_transport)
      debug_factory = _DebugHttpxClientFactory(
          factory,
          session_manager=self,
      )
      on_session_created = None
      if session_key is not None:
        on_session_created = self._make_on_session_created(session_key)
      client = sse_client(
          url=self._connection_params.url,
          headers=merged_headers,
          timeout=self._connection_params.timeout,
          sse_read_timeout=self._connection_params.sse_read_timeout,
          # `_httpx` binds the httpx major the installed SDK takes.
          httpx_client_factory=cast('_McpHttpClientFactory', debug_factory),
          on_session_created=on_session_created,
      )
    elif isinstance(self._connection_params, StreamableHTTPConnectionParams):
      factory = self._connection_params.httpx_client_factory
      if mtls_transport:
        factory = _create_mtls_client_factory(mtls_transport)
      debug_factory = _DebugHttpxClientFactory(
          factory,
          session_manager=self,
      )
      http_client = debug_factory(
          headers=merged_headers,
          timeout=httpx.Timeout(
              self._connection_params.timeout,
              read=self._connection_params.sse_read_timeout,
          ),
      )
      client = _StreamableHttpClientWrapper(
          url=self._connection_params.url,
          http_client=http_client,
          terminate_on_close=self._connection_params.terminate_on_close,
      )
    else:
      raise ValueError(
          'Unable to initialize connection. Connection should be'
          ' StdioServerParameters or SseServerParams, but got'
          f' {self._connection_params}'
      )
    return client

  async def create_session(
      self, headers: dict[str, str] | None = None
  ) -> ClientSession:
    """Creates and initializes an MCP client session.

    This method will check if an existing session for the given headers
    is still connected. If it's disconnected, it will be cleaned up and
    a new session will be created.

    Args:
        headers: Optional headers to include in the session. These will be
                merged with any existing connection headers. Only applicable
                for SSE and StreamableHTTP connections.

    Returns:
        ClientSession: The initialized MCP client session.
    """
    # Merge headers once at the beginning
    merged_headers = self._merge_headers(headers)

    session_key = _loop_scoped_key(self._generate_session_key(merged_headers))

    # Use async lock to prevent race conditions
    async with self._session_lock:
      # Register the active debug list for this session key if available in context
      debug_list = _http_debug_var.get(None)
      if debug_list is not None:
        self._set_active_debug_list(session_key, debug_list)

      # Forget closed loops first, so the sweep never schedules a teardown
      # that their loop can no longer run.
      self._forget_closed_loop_sessions()
      self._evict_idle_sessions(keep_key=session_key)

      # Check if we have an existing session
      if session_key in self._sessions:
        session, exit_stack, stored_loop = self._sessions[session_key]

        # Check if the existing session is still connected and bound to
        # the current loop. When the feature flag is on, we ALSO check the
        # SessionContext's background task: a crashed transport can leave
        # the session's read/write streams open even though the underlying
        # task has already died (e.g. after a 4xx/5xx HTTP response).
        # Without that extra check, callers would reuse a dead session and
        # hang on the next call. The check is gated because it triggers
        # session re-creation in some test mocks where `_task` looks
        # "not alive" but the streams are otherwise reusable.
        current_loop = asyncio.get_running_loop()
        if is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING):  # pylint: disable=protected-access
          ctx = self._session_contexts.get(session_key)
          ctx_alive = ctx is None or ctx._is_task_alive  # pylint: disable=protected-access
        else:
          ctx_alive = True  # Pre-fix: do not consult task aliveness
        if (
            stored_loop is current_loop
            and not self._is_session_disconnected(session)
            and ctx_alive
        ):
          # Session is still good, return it
          self._session_last_used[session_key] = time.monotonic()
          return session
        else:
          # Session is disconnected or dead; clean up.
          logger.info(
              'Cleaning up disconnected or dead session: %s',
              session_key,
          )
          await self._cleanup_session(session_key, exit_stack, stored_loop)

      # Create a new session (either first time or replacing disconnected one)
      exit_stack = AsyncExitStack()
      # Connection params are extensible, so neither timeout is guaranteed.
      timeout_in_seconds = getattr(self._connection_params, 'timeout', None)
      sse_read_timeout_in_seconds = getattr(
          self._connection_params, 'sse_read_timeout', None
      )

      pooled = False
      try:
        mtls_transport = await self._get_mtls_transport()
        client = self._create_client(
            merged_headers,
            mtls_transport=mtls_transport,
            session_key=session_key,
        )
        is_stdio = isinstance(self._connection_params, StdioConnectionParams)

        session_context = SessionContext(
            client=client,
            timeout=timeout_in_seconds,
            sse_read_timeout=sse_read_timeout_in_seconds,
            is_stdio=is_stdio,
            sampling_callback=self._sampling_callback,
            sampling_capabilities=self._sampling_capabilities,
            elicitation_callback=self._elicitation_callback,
            message_handler=self._message_handler,
        )

        if is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING):  # pylint: disable=protected-access
          session = await exit_stack.enter_async_context(session_context)
        else:
          session = await asyncio.wait_for(
              exit_stack.enter_async_context(session_context),
              timeout=timeout_in_seconds,
          )

        # Store session, exit stack, and loop in the pool. The pool storage
        # remains a tuple for backward-compatibility with downstream tests
        # that construct or unpack entries directly.
        self._sessions[session_key] = (
            session,
            exit_stack,
            asyncio.get_running_loop(),
        )
        pooled = True
        # Track the SessionContext in a sibling dict so McpTool can call
        # `_run_guarded` on it. Stored separately to avoid changing the
        # shape of `_sessions` (which is a public-ish internal surface).
        self._session_contexts[session_key] = session_context
        self._session_last_used[session_key] = time.monotonic()
        logger.debug('Created new session: %s', session_key)
        return session

      except Exception as e:
        # If session creation fails, clean up the exit stack
        if exit_stack:
          try:
            await exit_stack.aclose()
          except Exception as exit_stack_error:
            logger.warning(
                'Error during session creation cleanup: %s', exit_stack_error
            )
        raise ConnectionError(f'Failed to create MCP session: {e}') from e
      finally:
        if not pooled:
          # Nothing was pooled under this key, so drop what the attempt left,
          # even when it was cancelled.
          self._forget_session(session_key)

  def __getstate__(self) -> dict[str, Any]:
    """Custom pickling to exclude non-picklable runtime objects."""
    state = self.__dict__.copy()
    # Remove unpicklable entries or those that shouldn't persist across pickle
    state['_sessions'] = {}
    state['_session_contexts'] = {}
    state['_session_last_used'] = {}
    state['_session_use_counts'] = {}
    state['_eviction_tasks'] = set()
    state['_cross_loop_cleanup_futures'] = {}
    state['_session_lock_map'] = {}
    state['_mtls_transports'] = {}
    state['_mtls_probe_failed_at'] = {}
    state['_session_id_to_key'] = {}
    state['_active_debug_lists'] = {}

    # Locks and file-like objects cannot be pickled
    state.pop('_lock_map_lock', None)
    state.pop('_use_count_lock', None)
    state.pop('_cross_loop_futures_lock', None)
    state.pop('_errlog', None)

    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    """Custom unpickling to restore state."""
    self.__dict__.update(state)
    # Re-initialize members that were not pickled
    self._sessions = {}
    self._session_contexts = {}
    self._session_last_used = {}
    self._session_use_counts = {}
    self._eviction_tasks = set()
    self._cross_loop_cleanup_futures = {}
    self._session_lock_map = {}
    self._mtls_transports = {}
    self._mtls_probe_failed_at = {}
    self._session_id_to_key = {}
    self._active_debug_lists = {}
    self._lock_map_lock = threading.Lock()
    self._use_count_lock = threading.RLock()
    self._cross_loop_futures_lock = threading.Lock()
    # If _errlog was removed during pickling, default to sys.stderr
    if not hasattr(self, '_errlog') or self._errlog is None:
      self._errlog = sys.stderr

  async def _close_sessions_and_transports_locked(self) -> None:
    """Closes pooled sessions and mTLS transports under `_session_lock`."""
    current_loop = asyncio.get_running_loop()
    with self._cross_loop_futures_lock:
      self._prune_closed_cross_loop_futures_locked()
    active_session_context: SessionContext | None = None
    try:
      for session_key in list(self._sessions):
        entry = self._sessions.pop(session_key, None)
        if entry is None:
          continue
        _, exit_stack, stored_loop = entry
        active_session_context = self._session_contexts.get(session_key)
        self._forget_session(session_key)
        await self._close_exit_stack(session_key, exit_stack, stored_loop)
        active_session_context = None

      while (popped := self._pop_mtls_transport()) is not None:
        stored_loop, transport = popped
        if stored_loop is current_loop:
          in_flight = [
              task
              for task in list(self._eviction_tasks)
              if task.get_loop() is current_loop and not task.done()
          ]
          self._detach_cleanup(
              self._close_mtls_transport_after(
                  in_flight, stored_loop, transport
              )
          )
        else:
          self._schedule_cross_loop_mtls_transport_close(stored_loop, transport)
      self._mtls_probe_failed_at.clear()
    except asyncio.CancelledError:
      self._detach_remaining_on_cancel(
          active_session_context=active_session_context
      )
      raise

  async def close(self) -> None:
    """Closes all sessions and cleans up resources.

    Raises:
      asyncio.CancelledError: If the caller is cancelled while closing. Any
        remaining pooled sessions and cached mTLS transports are detached into
        background teardown tasks before re-raising so cancellation is not
        stalled.
    """
    current_loop = asyncio.get_running_loop()
    async with self._session_lock:
      await self._close_sessions_and_transports_locked()

      # Detached eviction teardowns are still in flight. Only the ones on this
      # loop can be awaited -- this manager is used from more than one loop,
      # and awaiting a task that belongs to another one raises. Teardowns
      # owned by another loop are left to it; it is still running, since the
      # task has not been cancelled.
      # Snapshot first: the done callback discards from this set and can fire
      # from another loop's thread, which would break a live iteration.
      pending = [
          task
          for task in list(self._eviction_tasks)
          if task.get_loop() is current_loop
      ]

    # Awaited outside the lock: a wedged teardown must not park every other
    # caller of this pool, which is the stall detaching them avoided in the
    # first place.
    if pending:
      try:
        await asyncio.wait(pending)
      finally:
        for task in pending:
          if task.done():
            self._eviction_tasks.discard(task)
            if not task.cancelled():
              task.exception()

  def _session_identity_key(self, headers: dict[str, str] | None = None) -> str:
    """Returns the loop-independent identity key for these headers.

    Two calls that produce the same key talk to the same MCP server with the
    same effective credentials, so callers can use it to key per-connection
    caches without duplicating the header-merging rules.

    Args:
        headers: Optional headers to merge with the connection headers, exactly
          as they would be passed to ``create_session``.

    Returns:
        The loop-independent session key.
    """
    return self._generate_session_key(self._merge_headers(headers))

  def _forget_closed_loop_sessions(self) -> None:
    """Drops pooled sessions and per-loop state whose event loop has closed.

    Pool keys are per loop, so nothing reuses or replaces these entries, and
    the idle sweep skips stdio pools. A closed loop cannot run the teardown.

    A loop takes its lock from `_session_lock` before it pools anything, so
    every closed loop is among the keys of `_session_lock_map`. While none has
    closed, this costs one `is_closed()` per loop and per pending eviction
    task rather than a pass over the pool.
    """
    if self._eviction_tasks:
      for task in list(self._eviction_tasks):
        if task.get_loop().is_closed():
          self._eviction_tasks.discard(task)
    with self._cross_loop_futures_lock:
      self._prune_closed_cross_loop_futures_locked()
    with self._lock_map_lock:
      closed_loops = [
          loop for loop in self._session_lock_map if loop.is_closed()
      ]
    if not closed_loops:
      return

    # `closed_loops` keeps each loop alive until this returns, so no new loop
    # can take one of these ids while entries are matched against it.
    closed_ids = {id(loop) for loop in closed_loops}
    for loop in closed_loops:
      self._mtls_transports.pop(loop, None)
      self._mtls_probe_failed_at.pop(loop, None)
    for session_key, (_, _, stored_loop) in list(self._sessions.items()):
      if id(stored_loop) in closed_ids:
        if self._sessions.pop(session_key, None) is not None:
          logger.info(
              'Dropping MCP session whose event loop is closed: %s', session_key
          )
        self._forget_session(session_key)

    # State that never reached the pool, such as the use count of a call that
    # never finished, names its loop only in its key.
    suffixes = tuple(f'@loop{loop_id}' for loop_id in closed_ids)
    with self._use_count_lock:
      for key in list(self._session_use_counts):
        if key.endswith(suffixes):
          self._session_use_counts.pop(key, None)
    for key in list(self._active_debug_lists):
      if key.endswith(suffixes):
        self._active_debug_lists.pop(key, None)
    for session_id, key in list(self._session_id_to_key.items()):
      if key.endswith(suffixes):
        self._session_id_to_key.pop(session_id, None)
    # Remove closed loops from `_session_lock_map` only after their entries are
    # cleared so a concurrent sweep on another live loop does not return early
    # while closed-loop sessions are still in `_sessions`.
    with self._lock_map_lock:
      for loop in closed_loops:
        self._session_lock_map.pop(loop, None)


SseServerParams = SseConnectionParams

StreamableHTTPServerParams = StreamableHTTPConnectionParams
