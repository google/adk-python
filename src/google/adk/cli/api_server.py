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

"""Api server with all production ADK endpoints."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections import deque
from contextlib import asynccontextmanager
import contextvars
from dataclasses import dataclass
import importlib
import inspect
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import traceback
import typing
from typing import Any
from typing import Awaitable
from typing import Callable
from typing import cast
from typing import Literal
from typing import Mapping
import urllib.parse

import anyio
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi import Query
from fastapi import Request
from fastapi import Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.responses import RedirectResponse
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.websockets import WebSocket
from fastapi.websockets import WebSocketDisconnect
from google.genai import types
from opentelemetry import trace
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
import opentelemetry.sdk.environment_variables as otel_env
from opentelemetry.sdk.trace import export as export_lib
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace import TracerProvider
from pydantic import Field
from pydantic import ValidationError
import pydantic_core
from starlette.types import Lifespan
from starlette.types import Scope
from typing_extensions import deprecated
from typing_extensions import override
import yaml

from ..agents._streaming_mode import StreamingMode
from ..agents.base_agent import BaseAgent
from ..agents.run_config import RunConfig
from ..apps.app import App
from ..artifacts.base_artifact_service import ArtifactVersion
from ..artifacts.base_artifact_service import BaseArtifactService
from ..auth.auth_credential import _redact_credential_secrets
from ..auth.credential_service.base_credential_service import BaseCredentialService
from ..errors._invocation_not_found_error import InvocationNotFoundError
from ..errors._stale_session_error import StaleSessionError
from ..errors.already_exists_error import AlreadyExistsError
from ..errors.input_validation_error import InputValidationError
from ..errors.session_not_found_error import SessionNotFoundError
from ..events._internal_metadata import mark_restored
from ..events._internal_metadata import public_event
from ..events._internal_metadata import public_session
from ..events.event import Event
from ..events.event_actions import EventActions
from ..live.live_request_queue import LiveRequest
from ..live.live_request_queue import LiveRequestQueue
from ..memory.base_memory_service import BaseMemoryService
from ..models._service_tier import ServiceTier
from ..plugins.base_plugin import BasePlugin
from ..runners import Runner
from ..sessions.base_session_service import BaseSessionService
from ..sessions.base_session_service import GetSessionConfig
from ..sessions.session import Session
from ..telemetry._web_ui import WebUiLogExporter
from ..telemetry.setup import maybe_set_otel_providers
from ..telemetry.setup import OTelHooks
from ..utils._function_call_names import CLIENT_FUNCTION_CALL_NAMES as _CLIENT_FUNCTION_CALL_NAMES
from ..utils._telemetry_config import read_telemetry_consent
from ..utils.agent_info import AgentInfo
from ..utils.agent_info import get_agents_dict
from ..utils.context_utils import Aclosing
from ..version import __version__
from ..workflow._base_node import BaseNode
from .cli_eval import _LEGACY_EVAL_SESSION_ID_PREFIX
from .cli_eval import EVAL_SESSION_ID_PREFIX
from .utils import cleanup
from .utils import common
from .utils.base_agent_loader import _AgentLoadError
from .utils.base_agent_loader import BaseAgentLoader
from .utils.shared_value import SharedValue

if typing.TYPE_CHECKING:
  from collections.abc import AsyncIterator
  from collections.abc import Sequence

  from opentelemetry.util.types import AttributeValue
  # watchdog types Observer as a factory, so type checkers see its base class.
  from watchdog.observers.api import BaseObserver as Observer

  from ..evaluation.eval_set_results_manager import EvalSetResultsManager
  from ..evaluation.eval_sets_manager import EvalSetsManager
else:
  from watchdog.observers import Observer

logger = logging.getLogger("google_adk." + __name__)

_REGEX_PREFIX = "regex:"

# Pre-built avatar used for VIDEO live sessions when no avatar config is set.
# The Live API rejects VIDEO output without an avatar config.
_DEFAULT_AVATAR_NAME = "Kai"


def _parse_cors_origins(
    allow_origins: list[str],
) -> tuple[list[str], str | None]:
  """Parse allow_origins into literal origins and a combined regex pattern.

  Args:
    allow_origins: List of origin strings. Entries prefixed with 'regex:' are
      treated as regex patterns; all others are treated as literal origins.

  Returns:
    A tuple of (literal_origins, combined_regex) where combined_regex is None
    if no regex patterns were provided, or a single pattern joining all regex
    patterns with '|'.
  """
  literal_origins = []
  regex_patterns = []
  for origin in allow_origins:
    if origin.startswith(_REGEX_PREFIX):
      pattern = origin[len(_REGEX_PREFIX) :]
      if pattern:
        regex_patterns.append(pattern)
    else:
      literal_origins.append(origin)

  combined_regex = "|".join(regex_patterns) if regex_patterns else None
  return literal_origins, combined_regex


def _is_origin_allowed(
    origin: str,
    allowed_literal_origins: list[str],
    allowed_origin_regex: re.Pattern[str] | None,
) -> bool:
  """Check whether the given origin matches the allowed origins."""
  if "*" in allowed_literal_origins:
    return True
  if origin in allowed_literal_origins:
    return True
  if allowed_origin_regex is not None:
    return allowed_origin_regex.fullmatch(origin) is not None
  return False


def _normalize_origin_scheme(scheme: str) -> str:
  """Normalize request schemes to the browser Origin scheme space."""
  if scheme == "ws":
    return "http"
  if scheme == "wss":
    return "https"
  return scheme


def _strip_optional_quotes(value: str) -> str:
  """Strip a single pair of wrapping quotes from a header value."""
  if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
    return value[1:-1]
  return value


def _get_scope_header(
    scope: Mapping[str, Any], header_name: bytes
) -> str | None:
  """Return the first matching header value from an ASGI scope."""
  for candidate_name, candidate_value in scope.get("headers", []):
    if candidate_name == header_name:
      value = cast(bytes, candidate_value)  # ASGI header values are bytes
      return value.decode("latin-1").split(",", 1)[0].strip()
  return None


import ipaddress as _ipaddress

_LOOPBACK_HOSTNAMES = frozenset({"localhost"})


def _strip_port(host: str) -> str:
  """Returns *host* without its port, or unchanged if it has no valid one."""
  # A malformed authority must come back whole, so that callers never read
  # "127.0.0.1:8000.evil.com" as loopback.
  if host.startswith("["):  # [addr] or [addr]:port
    bare, bracket, suffix = host[1:].partition("]")
    if not bracket:
      return host
  elif host.count(":") == 1:  # host:port; bracketless IPv6 has more colons
    bare, _, port = host.partition(":")
    suffix = f":{port}"
  else:
    return host
  if suffix and not (suffix.startswith(":") and suffix[1:].isdigit()):
    return host
  return bare


def _is_loopback_address(host: str) -> bool:
  """Return True if *host* (with or without a port) refers to a loopback address."""
  # Host names are case-insensitive and may carry a root dot ("localhost.").
  bare = _strip_port(host).lower().rstrip(".")
  if bare in _LOOPBACK_HOSTNAMES:
    return True
  try:
    return _ipaddress.ip_address(bare).is_loopback
  except ValueError:
    return False


def _get_server_host(scope: Mapping[str, Any]) -> str | None:
  """Return the host the server is actually bound to (from ASGI server port)."""
  server = scope.get("server")
  if server and len(server) == 2:
    return str(server[0])
  return None


_FORWARDING_HEADERS = (b"forwarded", b"x-forwarded-for", b"x-forwarded-host")


def _is_local_client(scope: Mapping[str, Any]) -> bool:
  """Return True if the request came straight from a process on this machine.

  Header-based checks only constrain browsers: ``Origin``, ``Sec-Fetch-*`` and
  custom headers are all trivially forged by a non-browser HTTP client, and
  ``_OriginCheckMiddleware`` deliberately lets a request through when
  ``Origin`` is absent so that non-browser API clients keep working. The peer
  address of the connection is the one signal a remote caller cannot fake, so
  it is what endpoints that must not be reachable over the network have to
  use.

  A request that arrived through a proxy or a tunnel is never treated as
  local: the peer address is then the forwarder's rather than the caller's.
  """
  for header_name in _FORWARDING_HEADERS:
    if _get_scope_header(scope, header_name) is not None:
      return False
  client = scope.get("client")
  if not client or len(client) != 2:
    return False
  return _is_loopback_address(str(client[0]))


def _get_request_origin(scope: Mapping[str, Any]) -> str | None:
  """Compute the effective origin for the current HTTP/WebSocket request."""
  forwarded = _get_scope_header(scope, b"forwarded")
  if forwarded is not None:
    proto = None
    host = None
    for element in forwarded.split(",", 1)[0].split(";"):
      if "=" not in element:
        continue
      name, value = element.split("=", 1)
      if name.strip().lower() == "proto":
        proto = _strip_optional_quotes(value.strip())
      elif name.strip().lower() == "host":
        host = _strip_optional_quotes(value.strip())
    if proto is not None and host is not None:
      return f"{_normalize_origin_scheme(proto)}://{host}"

  host = _get_scope_header(scope, b"x-forwarded-host")
  if host is None:
    host = _get_scope_header(scope, b"host")
  if host is None:
    return None

  proto = _get_scope_header(scope, b"x-forwarded-proto")
  if proto is None:
    proto = scope.get("scheme", "http")
  return f"{_normalize_origin_scheme(proto)}://{host}"


def _get_allowed_request_hosts(
    allowed_literal_origins: list[str],
) -> frozenset[str] | None:
  """Returns hosts the rebinding guard accepts besides loopback, None for all."""
  # A loopback bind behind a same-machine proxy sees the proxy's hostname in
  # Host, so listing an origin in --allow_origins vouches for its host. A
  # 'regex:' entry yields no host, so only "*" opts out of the guard.
  if "*" in allowed_literal_origins:
    return None

  hosts = set()
  for origin in allowed_literal_origins:
    try:
      host = urllib.parse.urlparse(origin).hostname
    except ValueError:
      continue  # A malformed origin vouches for no host.
    if host:
      hosts.add(host.lower())
  return frozenset(hosts)


def _is_dns_rebinding_request(
    scope: Mapping[str, Any],
    bind_host: str | None,
    allowed_request_hosts: frozenset[str] | None,
) -> bool:
  """Returns True if the request must be rejected as possible DNS rebinding."""
  # A loopback bind is reachable only from this machine, so a request naming
  # any other host was pointed here by rebound DNS. Origin cannot catch that:
  # browsers omit it on requests they consider same-origin, as a rebound page's
  # are, so callers must apply this to every request, safe methods included.
  if allowed_request_hosts is None or bind_host is None:
    # A bind we were not told about is not ours to guess: an app embedded
    # behind a same-machine proxy would then reject its own traffic.
    return False
  if not _is_loopback_address(bind_host):
    return False

  # Only the real Host header will do: it is a forbidden request header,
  # whereas a same-origin fetch() may set X-Forwarded-Host or Forwarded freely.
  host_values = [
      value.decode("latin-1").strip()
      for name, value in scope.get("headers", [])
      if name.lower() == b"host"
  ]
  if not host_values:
    # Browsers always send Host, so its absence is not a rebinding vector.
    return False
  if len(host_values) > 1 or "," in host_values[0]:
    # Host is a singleton header; a list of them is smuggling, not a client.
    return True
  if _is_loopback_address(host_values[0]):
    return False

  return (
      _strip_port(host_values[0]).lower().rstrip(".")
      not in allowed_request_hosts
  )


def _is_request_origin_allowed(
    origin: str,
    scope: Mapping[str, Any],
    allowed_literal_origins: list[str],
    allowed_origin_regex: re.Pattern[str] | None,
    has_configured_allowed_origins: bool,
    bind_host: str | None = None,
) -> bool:
  """Validate an Origin header against explicit config or same-origin.

  DNS-rebinding protection: when the server is bound to a loopback address
  (127.0.0.1 / ::1 / localhost) and no explicit allow-origins have been
  configured, we additionally require that the request's Origin header also
  resolves to a loopback host.  This prevents a DNS-rebinding attack where
  an external page temporarily resolves to 127.0.0.1 and then reaches the
  local development server by matching its own (evil.com) origin against the
  Host header it controls.
  """
  if has_configured_allowed_origins and _is_origin_allowed(
      origin, allowed_literal_origins, allowed_origin_regex
  ):
    return True

  # DNS-rebinding guard: if the server is on loopback and no explicit
  # allow-origins list is configured, only permit origins whose host is also
  # loopback.  This mirrors the protection used by the MCP go-sdk SSEHandler.
  # scope["server"] is only a fallback for an unknown bind: ASGI servers fill
  # it from the accepted socket, so a wildcard bind reports 127.0.0.1 here.
  server_host = _get_server_host(scope) if bind_host is None else bind_host
  if (
      not has_configured_allowed_origins
      and server_host is not None
      and _is_loopback_address(server_host)
  ):
    try:
      origin_host = urllib.parse.urlparse(origin).hostname or ""
    except Exception:  # pylint: disable=broad-except
      return False
    if not _is_loopback_address(origin_host):
      return False

  request_origin = _get_request_origin(scope)
  if request_origin is None:
    return False
  return origin == request_origin


_request_from_foreign_origin: contextvars.ContextVar[bool] = (
    contextvars.ContextVar("request_from_foreign_origin", default=False)
)


def _is_foreign_origin(
    scope: Mapping[str, Any], allowed_literal_origins: list[str]
) -> bool:
  """Returns True if Origin is neither the request's own nor listed literally."""
  origin = _get_scope_header(scope, b"origin")
  if origin is None or origin in allowed_literal_origins:
    return False
  # Only the real Host header: a cross-origin fetch may set X-Forwarded-Host.
  host = _get_scope_header(scope, b"host")
  scheme = _normalize_origin_scheme(scope.get("scheme", "http"))
  return origin != f"{scheme}://{host}"


def _reject_foreign_origin() -> None:
  """Refuses a code-writing request a browser sent from a foreign origin.

  ``*`` and ``regex:`` entries in ``allow_origins`` open the API to other
  sites, but not the mutating ``/dev`` endpoints, which write files.

  Raises:
    HTTPException: 403, if the current request is from a foreign origin.
  """
  if _request_from_foreign_origin.get():
    raise HTTPException(
        status_code=403,
        detail=(
            "This endpoint writes agent files or starts runs, so it accepts"
            " browser requests only from this server's own origin or an"
            " origin listed literally in allow_origins."
        ),
    )


async def _send_forbidden(send: Any, reason: str) -> None:
  """Sends a plain-text 403 over the ASGI send channel."""
  response_body = f"Forbidden: {reason}".encode()
  await send({
      "type": "http.response.start",
      "status": 403,
      "headers": [
          (b"content-type", b"text/plain"),
          (b"content-length", str(len(response_body)).encode()),
      ],
  })
  await send({
      "type": "http.response.body",
      "body": response_body,
  })


def _accepts_kwargs(func: Callable[..., Any], kwargs: dict[str, Any]) -> bool:
  """Returns True if func accepts all keys in kwargs as keyword arguments."""
  try:
    sig = inspect.signature(func)
  except (ValueError, TypeError):
    return False

  # Check if there is a **kwargs parameter
  if any(
      param.kind == inspect.Parameter.VAR_KEYWORD
      for param in sig.parameters.values()
  ):
    return True

  # Otherwise, check if all keys in kwargs are accepted as explicit parameters
  for key in kwargs:
    param = sig.parameters.get(key)
    if param is None or param.kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.VAR_POSITIONAL,
    ):
      return False

  return True


def _with_abort_signal_kwarg(
    runner: Runner,
    kwargs: dict[str, Any],
    abort_signal: asyncio.Event,
) -> dict[str, Any]:
  """Adds abort_signal to kwargs when runner.run_async accepts it."""
  try:
    params = inspect.signature(runner.run_async).parameters
    if "abort_signal" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
      kwargs["abort_signal"] = abort_signal
  except (ValueError, TypeError):
    kwargs["abort_signal"] = abort_signal
  return kwargs


async def _monitor_client_disconnect(
    request: Request,
    session_id: str,
    abort_signal: asyncio.Event,
    task_to_cancel: asyncio.Task[Any],
    on_disconnect: Callable[[], None] | None = None,
) -> None:
  """Monitors the ASGI receive channel and aborts on client disconnect."""
  try:
    while True:
      message = await request.receive()
      if message.get("type") == "http.disconnect":
        logger.warning(
            "Client disconnected. Aborting agent run for session %s.",
            session_id,
        )
        abort_signal.set()
        if on_disconnect is not None:
          on_disconnect()
        task_to_cancel.cancel()
        break
  except asyncio.CancelledError:
    pass
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.error("Exception in disconnect monitor: %s", e, exc_info=True)


_current_session_options: contextvars.ContextVar[dict[str, Any] | None] = (
    contextvars.ContextVar("current_session_options", default=None)
)


class _DevUiStaticFiles(StaticFiles):
  """Serve dev-UI files when a reverse proxy strips the app root path."""

  def get_path(self, scope: Scope) -> str:
    app_root_path = scope.get("app_root_path", "")
    path = scope["path"]
    if app_root_path and not (
        path == app_root_path or path.startswith(app_root_path + "/")
    ):
      # Mount includes the app root in root_path even when the proxy stripped
      # it from path. Restore it for StaticFiles' mount-relative lookup only.
      scope = {**scope, "path": app_root_path + path}
    return super().get_path(scope)


class _OriginCheckMiddleware:
  """ASGI middleware that blocks cross-origin requests."""

  def __init__(
      self,
      app: Any,
      has_configured_allowed_origins: bool,
      allowed_origins: list[str],
      allowed_origin_regex: re.Pattern[str] | None,
      bind_host: str | None = None,
  ) -> None:
    self._app = app
    self._has_configured_allowed_origins = has_configured_allowed_origins
    self._allowed_origins = allowed_origins
    self._allowed_origin_regex = allowed_origin_regex
    self._bind_host = bind_host
    self._allowed_request_hosts = _get_allowed_request_hosts(allowed_origins)

  async def __call__(
      self,
      scope: dict[str, Any],
      receive: Any,
      send: Any,
  ) -> None:
    _request_from_foreign_origin.set(
        ("*" in self._allowed_origins or self._allowed_origin_regex is not None)
        and _is_foreign_origin(scope, self._allowed_origins)
    )
    if scope["type"] != "http":
      await self._app(scope, receive, send)
      return

    # Every method: the reads here are the whole session history, and a rebound
    # page looks same-origin, so neither method nor Origin can gate them.
    if _is_dns_rebinding_request(
        scope, self._bind_host, self._allowed_request_hosts
    ):
      await _send_forbidden(send, "host not allowed")
      return

    origin = _get_scope_header(scope, b"origin")
    if origin is not None and not _is_request_origin_allowed(
        origin,
        scope,
        self._allowed_origins,
        self._allowed_origin_regex,
        self._has_configured_allowed_origins,
        self._bind_host,
    ):
      await _send_forbidden(send, "origin not allowed")
      return

    await self._app(scope, receive, send)


class _DefaultAppRewriteMiddleware:
  """ASGI middleware that rewrites URLs to inject default app name if set and missing."""

  _PRODUCTION_PATH_PATTERNS = [
      re.compile(r"^/users/"),
      re.compile(r"^/app-info$"),
      re.compile(r"^/trigger/"),
  ]

  def __init__(self, app: Any, default_app_name: str | None = None) -> None:
    self._app = app
    self._default_app_name = default_app_name

  async def __call__(
      self,
      scope: dict[str, Any],
      receive: Any,
      send: Any,
  ) -> None:
    if scope["type"] in ("http", "websocket"):
      if self._default_app_name:
        path: str = scope.get("path", "")

        if any(
            pattern.match(path) for pattern in self._PRODUCTION_PATH_PATTERNS
        ):
          scope["path"] = f"/apps/{self._default_app_name}{path}"

        if "raw_path" in scope:
          scope["raw_path"] = scope["path"].encode("latin-1")

    await self._app(scope, receive, send)


class _BearerAuthMiddleware:
  """ASGI middleware that enforces Bearer token auth when ADK_API_TOKEN is set.

  Behavior:
    * If ADK_API_TOKEN is unset (the default), the middleware passes every
      request through unchanged. This preserves the existing behavior for
      deployments that already gate access at a different layer (reverse
      proxy, sidecar, network policy, IAP, etc).
    * If ADK_API_TOKEN is set, every request other than to the public health
      and version endpoints must carry an ``Authorization: Bearer <token>``
      header whose token equals ADK_API_TOKEN, otherwise the request is
      rejected with HTTP 401 (or WebSocket close code 1008). Trigger routes
      pass through only when a trigger verifier is configured (to allow
      trigger-specific authentication such as Google OIDC ID tokens); when
      no trigger verifier is configured, they require ADK_API_TOKEN.

  The middleware exists because the ApiServer registers a number of routes
  that reach in-process code execution (``/run``, ``/run_sse``, ``/run_live``)
  and per-user session state (``/apps/.../users/.../sessions/...``) without
  per-route authentication. When an operator binds the server to a
  network-reachable address without an upstream auth layer, setting
  ADK_API_TOKEN is the smallest mitigation that turns those routes into
  authenticated endpoints without breaking any existing deployment.
  """

  _PUBLIC_PATHS = frozenset({"/health", "/version"})
  _TRIGGER_PATH_PATTERN = re.compile(r"^(?:/apps/[^/]+)?/trigger(?:/.*)?$")

  def __init__(
      self,
      app: Any,
      token: Optional[str] = None,
      *,
      exempt_trigger_routes: bool = False,
  ) -> None:
    self._app = app
    self._token = token if token else None
    self._exempt_trigger_routes = exempt_trigger_routes

  async def __call__(
      self,
      scope: dict[str, Any],
      receive: Any,
      send: Any,
  ) -> None:
    if self._token is None:
      await self._app(scope, receive, send)
      return

    if scope["type"] not in ("http", "websocket"):
      await self._app(scope, receive, send)
      return

    if scope.get("method") == "OPTIONS":
      await self._app(scope, receive, send)
      return

    path = scope.get("path", "")
    if path in self._PUBLIC_PATHS or (
        self._exempt_trigger_routes and self._TRIGGER_PATH_PATTERN.match(path)
    ):
      await self._app(scope, receive, send)
      return

    auth_header: Optional[str] = None
    for candidate_name, candidate_value in scope.get("headers", []):
      if candidate_name.lower() == b"authorization":
        auth_header = candidate_value.decode("latin-1")
        break

    if auth_header is not None:
      scheme, sep, token = auth_header.strip().partition(" ")
      if sep and scheme.lower() == "bearer":
        token = token.lstrip()
        if secrets.compare_digest(
            token.encode("utf-8"), self._token.encode("utf-8")
        ):
          await self._app(scope, receive, send)
          return

    if scope["type"] == "websocket":
      await send({
          "type": "websocket.close",
          "code": 1008,
          "reason": "authentication required",
      })
      return

    response_body = b'{"error":"authentication required"}'
    await send({
        "type": "http.response.start",
        "status": 401,
        "headers": [
            (b"content-type", b"application/json"),
            (b"www-authenticate", b'Bearer realm="adk"'),
            (b"content-length", str(len(response_body)).encode()),
        ],
    })
    await send({
        "type": "http.response.body",
        "body": response_body,
    })


# Debug-UI buffers. Production (`web=False`) does not install these exporters.
# Caps keep `adk web` from retaining every span for the life of the process.
_DEBUG_TRACE_EVENT_LIMIT = 512
_DEBUG_SPAN_LIMIT = 4096
_DEBUG_SESSION_TRACE_LIMIT = 512


def _evict_oldest(store: dict[Any, Any], max_size: int) -> None:
  """Drop insertion-oldest keys until store fits in max_size."""
  while len(store) > max_size:
    store.pop(next(iter(store)))


class ApiServerSpanExporter(export_lib.SpanExporter):

  def __init__(self, trace_dict: dict[str, dict[str, AttributeValue]]) -> None:
    self.trace_dict = trace_dict
    # SimpleSpanProcessor exports on whichever thread ends the span.
    self._lock = threading.Lock()

  def export(
      self, spans: typing.Sequence[ReadableSpan]
  ) -> export_lib.SpanExportResult:
    for span in spans:
      # Schema v1 emits both `call_llm` and `generate_content`; v2 emits only
      # `generate_content`. In v1 `call_llm` ends later, so it overwrites
      # `generate_content` in `trace_dict`.
      if (
          span.name == "call_llm"
          or span.name == "send_data"
          or span.name.startswith("execute_tool")
          or span.name.startswith("generate_content")
      ):
        # ReadableSpan.attributes wraps its attributes and is never None.
        attributes = dict(cast("Mapping[str, AttributeValue]", span.attributes))
        span_context = span.get_span_context()
        if span_context is None:
          raise ValueError(f"Span {span.name!r} has no span context.")
        attributes["trace_id"] = span_context.trace_id
        attributes["span_id"] = span_context.span_id
        if attributes.get("gcp.vertex.agent.event_id", None):
          # ADK tracing sets this attribute from the str Event.id.
          event_id = cast(str, attributes["gcp.vertex.agent.event_id"])
          with self._lock:
            self.trace_dict[event_id] = attributes
            _evict_oldest(self.trace_dict, _DEBUG_TRACE_EVENT_LIMIT)
    return export_lib.SpanExportResult.SUCCESS

  def force_flush(self, timeout_millis: int = 30000) -> bool:
    return True


class InMemoryExporter(export_lib.SpanExporter):

  def __init__(self, trace_dict: dict[str, list[int]]) -> None:
    super().__init__()
    self._spans: deque[ReadableSpan] = deque(maxlen=_DEBUG_SPAN_LIMIT)
    self.trace_dict = trace_dict
    # SimpleSpanProcessor exports on whichever thread ends the span.
    self._lock = threading.Lock()

  @override
  def export(
      self, spans: typing.Sequence[ReadableSpan]
  ) -> export_lib.SpanExportResult:
    for span in spans:
      trace_id = span.context.trace_id
      # ReadableSpan.attributes wraps its attributes and is never None.
      attributes = dict(cast("Mapping[str, AttributeValue]", span.attributes))
      session_id = attributes.get(
          "gcp.vertex.agent.session_id", None
      ) or attributes.get("gen_ai.conversation.id", None)
      if session_id:
        # ADK tracing sets both attributes from the str Session.id.
        with self._lock:
          trace_ids = self.trace_dict.setdefault(cast(str, session_id), [])
          if trace_id not in trace_ids:
            trace_ids.append(trace_id)
          _evict_oldest(self.trace_dict, _DEBUG_SESSION_TRACE_LIMIT)
    self._spans.extend(spans)
    return export_lib.SpanExportResult.SUCCESS

  @override
  def force_flush(self, timeout_millis: int = 30000) -> bool:
    return True

  def get_finished_spans(self, session_id: str) -> list[ReadableSpan]:
    trace_ids = self.trace_dict.get(session_id, None)
    if trace_ids is None or not trace_ids:
      return []
    return [x for x in list(self._spans) if x.context.trace_id in trace_ids]

  def clear(self) -> None:
    self._spans.clear()


class RunAgentRequest(common.BaseModel):
  """Request body for the /run and /run_sse endpoints."""

  app_name: str | None = None
  user_id: str
  session_id: str
  new_message: types.Content | None = None
  streaming: bool = False
  state_delta: dict[str, Any] | None = None
  # for long-running function resume requests (e.g., OAuth callback)
  function_call_event_id: str | None = None
  # for resume long-running functions
  invocation_id: str | None = None
  custom_metadata: dict[str, Any] | None = None
  # Serving tier for this run's model calls, e.g. ServiceTier.DEFERRED. Only
  # models on the interactions API have a serving tier; others ignore it.
  service_tier: ServiceTier | str | None = None


class CreateSessionRequest(common.BaseModel):
  session_id: str | None = Field(
      default=None,
      description=(
          "The ID of the session to create. If not provided, a random session"
          " ID will be generated."
      ),
  )
  state: dict[str, Any] | None = Field(
      default=None, description="The initial state of the session."
  )
  events: list[Event] | None = Field(
      default=None,
      description="A list of events to initialize the session with.",
  )
  options: dict[str, Any] | None = Field(
      default=None,
      description=(
          "Optional configuration options forwarded to the session service."
      ),
  )


# Function calls ADK generates itself to drive human-in-the-loop flows.
_ADK_RESERVED_FUNCTION_NAMES = _CLIENT_FUNCTION_CALL_NAMES


def _is_adk_reserved_function_name(name: str | None) -> bool:
  """Returns whether a function name belongs to ADK rather than to a tool."""
  return name is not None and name in _ADK_RESERVED_FUNCTION_NAMES


def _invalid_event_error(event_index: int, disallowed: str) -> HTTPException:
  """Builds the error for an initialization event ADK will not accept."""
  return HTTPException(
      status_code=400,
      detail=(
          f"Session initialization event {event_index} cannot include"
          f" {disallowed}."
      ),
  )


_NEXT_PAGE_TOKEN_HEADER = "X-Next-Page-Token"


def _accepts_keyword_arguments(
    func: Callable[..., Any], kwargs: dict[str, Any]
) -> bool:
  """Returns whether ``func`` can be called with every name in ``kwargs``."""
  parameters = inspect.signature(func).parameters.values()
  if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
    return True
  names = {
      p.name
      for p in parameters
      if p.kind
      in (
          inspect.Parameter.KEYWORD_ONLY,
          inspect.Parameter.POSITIONAL_OR_KEYWORD,
      )
  }
  return all(name in names for name in kwargs)


def _redacted_session_response(
    session: Session | list[Session],
) -> JSONResponse:
  """Returns a JSONResponse with credential secrets redacted."""
  if isinstance(session, list):
    return JSONResponse(
        content=[
            _redact_credential_secrets(
                public_session(s).model_dump(
                    exclude_none=True, by_alias=True, mode="json"
                )
            )
            for s in session
        ]
    )
  return JSONResponse(
      content=_redact_credential_secrets(
          public_session(session).model_dump(
              exclude_none=True, by_alias=True, mode="json"
          )
      )
  )


def _validate_session_initialization_events(events: list[Event]) -> None:
  """Rejects client-supplied events that claim to be ADK-generated.

  Ordinary tool calls and responses are allowed on purpose, so a conversation
  that used tools can be restored. `EventActions` is compared against a
  default instance rather than field by field, so it stays correct as fields
  are added.
  """
  for event_index, event in enumerate(events):
    if event.long_running_tool_ids:
      raise _invalid_event_error(event_index, "long-running tool IDs")
    if event.actions != EventActions():
      raise _invalid_event_error(event_index, "event actions")
    function_names: list[str | None] = []
    function_names.extend(fc.name for fc in event.get_function_calls())
    function_names.extend(fr.name for fr in event.get_function_responses())
    if any(_is_adk_reserved_function_name(name) for name in function_names):
      raise _invalid_event_error(event_index, "ADK protocol function calls")


class SaveArtifactRequest(common.BaseModel):
  """Request payload for saving a new artifact."""

  filename: str = Field(description="Artifact filename.")
  artifact: types.Part = Field(
      description="Artifact payload encoded as google.genai.types.Part."
  )
  custom_metadata: dict[str, Any] | None = Field(
      default=None,
      description="Optional metadata to associate with the artifact version.",
  )


class UpdateMemoryRequest(common.BaseModel):
  """Request to add a session to the memory service."""

  session_id: str
  """The ID of the session to add to memory."""


class UpdateSessionRequest(common.BaseModel):
  """Request to update session state without running the agent."""

  state_delta: dict[str, Any]
  """The state changes to apply to the session."""


class RewindSessionRequest(common.BaseModel):
  """Request to rewind a session to before a given invocation."""

  rewind_before_invocation_id: str
  """The invocation ID to rewind the session to before."""


@dataclass
class _LiveSessionRun:
  """A live /run or /run_sse invocation whose abort_signal rewind can trip."""

  abort_signal: asyncio.Event
  finished: asyncio.Event
  next_step_event: asyncio.Event | None = None


class FinalizeAgentIdentityCredentialsRequest(common.BaseModel):
  """Request to finalize a 3LO consent for an Agent Identity connector."""

  connector_name: str
  """Full connector resource name, e.g. projects/../connectors/github."""
  user_id: str
  """The end-user identity the credential is being stored for."""
  user_id_validation_state: str
  """The validation state returned by the connector's consent redirect."""
  consent_nonce: str
  """The single-use nonce from the original consent challenge."""


class AppInfo(common.BaseModel):
  name: str
  root_agent_name: str
  description: str
  language: Literal["yaml", "python"]
  is_computer_use: bool = False
  agents: dict[str, AgentInfo] | None = None


class ListAppsResponse(common.BaseModel):
  apps: list[AppInfo]


def _setup_telemetry(
    otel_to_cloud: bool = False,
    internal_processors: OTelHooks | None = None,
) -> None:
  internal_processors = internal_processors or OTelHooks()
  # TODO - remove the else branch here once maybe_set_otel_providers is no
  # longer experimental.
  if otel_to_cloud:
    _setup_gcp_telemetry(internal_processors)
  elif _otel_env_vars_enabled():
    _setup_telemetry_from_env(internal_processors)
  else:
    # Old logic - to be removed when above leaves experimental.
    tracer_provider = trace.get_tracer_provider()
    is_proxy = isinstance(tracer_provider, trace.ProxyTracerProvider)
    if is_proxy:
      tracer_provider = TracerProvider()
    add_proc = getattr(tracer_provider, "add_span_processor", None)
    if callable(add_proc):
      for processor in internal_processors.span_processors:
        add_proc(processor)
    if is_proxy:
      trace.set_tracer_provider(tracer_provider=tracer_provider)
    # Logs never had the old logic: a provider set elsewhere is left alone.
    maybe_set_otel_providers([
        OTelHooks(
            log_record_processors=internal_processors.log_record_processors
        )
    ])


def _otel_env_vars_enabled() -> bool:
  return any([
      os.getenv(endpoint_var)
      for endpoint_var in [
          otel_env.OTEL_EXPORTER_OTLP_ENDPOINT,
          otel_env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT,
          otel_env.OTEL_EXPORTER_OTLP_METRICS_ENDPOINT,
          otel_env.OTEL_EXPORTER_OTLP_LOGS_ENDPOINT,
      ]
  ])


def _setup_gcp_telemetry(internal_processors: OTelHooks) -> None:
  import google.auth

  from ..telemetry.google_cloud import _CLOUD_PLATFORM_SCOPE
  from ..telemetry.google_cloud import get_gcp_exporters
  from ..telemetry.google_cloud import get_gcp_resource

  credentials, project_id = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])

  maybe_set_otel_providers(
      otel_hooks_to_setup=[
          internal_processors,
          get_gcp_exporters(
              # TODO - use trace_to_cloud here as well once otel_to_cloud is no
              # longer experimental.
              enable_cloud_tracing=True,
              enable_cloud_metrics=True,
              enable_cloud_logging=True,
              google_auth=(credentials, project_id),
          ),
      ],
      otel_resource=get_gcp_resource(project_id),
  )
  _setup_instrumentation_lib_if_installed()


def _setup_telemetry_from_env(internal_processors: OTelHooks) -> None:
  maybe_set_otel_providers(otel_hooks_to_setup=[internal_processors])
  _setup_instrumentation_lib_if_installed()


def _setup_instrumentation_lib_if_installed() -> None:
  # Set instrumentation to enable emitting OTel data from GenAISDK
  # Currently the instrumentation lib is in extras dependencies, make sure to
  # warn the user if it's not installed.
  try:
    from opentelemetry.instrumentation.dependencies import get_dependency_conflicts  # pylint: disable=g-import-not-at-top
    from opentelemetry.instrumentation.google_genai import GoogleGenAiSdkInstrumentor

    instrumentor = GoogleGenAiSdkInstrumentor()
    if conflict := get_dependency_conflicts(
        instrumentor.instrumentation_dependencies()
    ):
      logger.info(
          "Skipping GoogleGenAiSdkInstrumentor (%s); ADK records telemetry"
          " spans itself.",
          conflict,
      )
    else:
      instrumentor.instrument()
  except ImportError:
    logger.warning(
        "Unable to import GoogleGenAiSdkInstrumentor - some"
        " telemetry will be disabled. Make sure to install google-adk[otel]"
    )
  if os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ID"):
    # Set up HTTPX and gRPC instrumentation for A2A multi-agent observability.
    try:
      from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

      HTTPXClientInstrumentor().instrument()
    except (ImportError, AttributeError):
      logger.warning(
          "telemetry enabled but proceeding without HTTPX instrumentation,"
          " because google-adk[otel] has not been installed"
      )
    try:
      from opentelemetry.instrumentation.grpc import GrpcInstrumentorClient

      GrpcInstrumentorClient().instrument()
    except (ImportError, AttributeError):
      logger.warning(
          "telemetry enabled but proceeding without gRPC instrumentation,"
          " because google-adk[otel] has not been installed"
      )


def _get_app_basename(name: str) -> str:
  """Returns the last segment of a dot-delimited app name."""
  return name.split(".")[-1]


class ApiServer:
  """Helper class for setting up and running the ADK web server on FastAPI.

  You construct this class with all the Services required to run ADK agents and
  can then call the get_fast_api_app method to get a FastAPI app instance that
  can will use your provided service instances, static assets, and agent loader.
  If you pass in a web_assets_dir, the static assets will be served under
  /dev-ui in addition to the API endpoints created by default.

  You can add additional API endpoints by modifying the FastAPI app
  instance returned by get_fast_api_app as this class exposes the agent runners
  and most other bits of state retained during the lifetime of the server.

  Security:
      The served endpoints are unauthenticated. Any client that can reach the
      server can read and write sessions, memory, and artifacts and run agents
      for any user or app. Run it only on a trusted network (for example bound
      to localhost for local development) and do not expose it directly to
      untrusted or public networks. Put it behind your own authentication and
      authorization layer before serving multiple users or exposing it beyond
      the local machine.

  Attributes:
      agent_loader: An instance of BaseAgentLoader for loading agents.
      session_service: An instance of BaseSessionService for managing sessions.
      memory_service: An instance of BaseMemoryService for managing memory.
      artifact_service: An instance of BaseArtifactService for managing
        artifacts.
      credential_service: An instance of BaseCredentialService for managing
        credentials.
      eval_sets_manager: An instance of EvalSetsManager for managing evaluation
        sets, or None. The dev server's eval set endpoints return a 500 when it
        is None.
      eval_set_results_manager: An instance of EvalSetResultsManager for
        managing evaluation set results, or None. The dev server's eval result
        endpoints return a 500 when it is None.
      agents_dir: Root directory containing subdirs for agents with those
        containing resources (e.g. .env files, eval sets, etc.) for the agents.
      extra_plugins: A list of fully qualified names of extra plugins to load.
      logo_text: Text to display in the logo of the UI.
      logo_image_url: URL of an image to display as logo of the UI.
      runners_to_clean: Set of runner names marked for cleanup.
      current_app_name_ref: A shared reference to the latest ran app name.
      runner_dict: A dict of instantiated runners for each app.
  """

  # Whether this server serves the debug endpoints that read the in-memory
  # span buffers. Nothing evicts from those buffers, so a server that has no
  # reader for them must not fill them.
  _serves_debug_trace_endpoints: bool = False

  def __init__(
      self,
      *,
      agent_loader: BaseAgentLoader,
      session_service: BaseSessionService,
      memory_service: BaseMemoryService,
      artifact_service: BaseArtifactService,
      credential_service: BaseCredentialService,
      eval_sets_manager: EvalSetsManager | None,
      eval_set_results_manager: EvalSetResultsManager | None,
      agents_dir: str,
      extra_plugins: list[str] | None = None,
      logo_text: str | None = None,
      logo_image_url: str | None = None,
      url_prefix: str | None = None,
      auto_create_session: bool = False,
      trigger_sources: Sequence[str] | None = None,
      trigger_oidc_audience: str | None = None,
      trigger_oidc_service_accounts: list[str] | None = None,
      trigger_auth_verifier: (
          Callable[[Request], None | Awaitable[None]] | None
      ) = None,
      default_llm_model: str | None = None,
      avatar_config: types.AvatarConfig | None = None,
      max_llm_calls: int | None = None,
  ):
    self.agent_loader = agent_loader
    self.session_service = session_service
    self.memory_service = memory_service
    self.artifact_service = artifact_service
    self.credential_service = credential_service
    self.eval_sets_manager = eval_sets_manager
    self.eval_set_results_manager = eval_set_results_manager
    self.agents_dir = agents_dir
    self.extra_plugins = extra_plugins or []
    self.logo_text = logo_text
    self.logo_image_url = logo_image_url
    # Internal properties we want to allow being modified from callbacks.
    self.runners_to_clean: set[str] = set()
    self.current_app_name_ref: SharedValue[str] = SharedValue(value="")
    self.runner_dict: dict[str, Runner] = {}
    self.url_prefix = url_prefix
    self.auto_create_session = auto_create_session
    self.trigger_sources = trigger_sources
    if (
        trigger_sources
        and not trigger_oidc_audience
        and not trigger_auth_verifier
    ):
      raise ValueError(
          "trigger_sources requires trigger_oidc_audience or"
          " trigger_auth_verifier to be set."
      )
    if (
        trigger_oidc_service_accounts
        and not trigger_oidc_audience
        and not trigger_auth_verifier
    ):
      raise ValueError(
          "trigger_oidc_service_accounts requires trigger_oidc_audience to be"
          " set."
      )
    if (
        trigger_sources
        and trigger_oidc_audience
        and not trigger_oidc_service_accounts
        and not trigger_auth_verifier
    ):
      logger.warning(
          "trigger_oidc_audience is set without"
          " trigger_oidc_service_accounts; any Google account can obtain a"
          " token for this audience. Set trigger_oidc_service_accounts to"
          " restrict caller identity."
      )
    self.trigger_oidc_audience = trigger_oidc_audience
    self.trigger_oidc_service_accounts = trigger_oidc_service_accounts
    self.trigger_auth_verifier = trigger_auth_verifier
    self.default_llm_model = default_llm_model
    self.avatar_config = avatar_config
    self.max_llm_calls = max_llm_calls
    self.default_app_name = os.getenv("ADK_DEFAULT_APP_NAME")
    self._live_session_runs: dict[
        tuple[str, str, str], list[_LiveSessionRun]
    ] = {}

  def _live_session_key(
      self, app_name: str, user_id: str, session_id: str
  ) -> tuple[str, str, str]:
    return (app_name, user_id, session_id)

  def _register_live_session_run(
      self,
      app_name: str,
      user_id: str,
      session_id: str,
      live_run: _LiveSessionRun,
  ) -> None:
    key = self._live_session_key(app_name, user_id, session_id)
    self._live_session_runs.setdefault(key, []).append(live_run)

  def _unregister_live_session_run(
      self,
      app_name: str,
      user_id: str,
      session_id: str,
      live_run: _LiveSessionRun,
  ) -> None:
    key = self._live_session_key(app_name, user_id, session_id)
    runs = self._live_session_runs.get(key)
    if not runs:
      return
    try:
      runs.remove(live_run)
    except ValueError:
      return
    if not runs:
      del self._live_session_runs[key]

  async def _abort_live_session_runs(
      self,
      app_name: str,
      user_id: str,
      session_id: str,
      timeout: float = 10.0,
  ) -> None:
    """Trips abort_signal on live /run and /run_sse runs for this session."""
    key = self._live_session_key(app_name, user_id, session_id)
    runs = list(self._live_session_runs.get(key, ()))
    if not runs:
      return
    for live_run in runs:
      live_run.abort_signal.set()
      if live_run.next_step_event is not None:
        live_run.next_step_event.set()
    try:
      await asyncio.wait_for(
          asyncio.gather(*(live_run.finished.wait() for live_run in runs)),
          timeout=timeout,
      )
    except asyncio.TimeoutError as e:
      logger.warning(
          "Timed out waiting for live runs to abort for session %s",
          session_id,
      )
      raise HTTPException(
          status_code=409,
          detail=(
              "Timed out waiting for live runs to abort for session"
              f" {session_id}"
          ),
      ) from e

  async def get_runner_async(self, app_name: str) -> Runner:
    """Returns the cached runner for the given app."""
    # Handle cleanup
    if app_name in self.runners_to_clean:
      self.runners_to_clean.remove(app_name)
      runner = self.runner_dict.pop(app_name, None)
      if runner is not None:
        await cleanup.close_runners([runner])

    # Return cached runner if exists
    if app_name in self.runner_dict:
      return self.runner_dict[app_name]

    # Create new runner
    agent_or_app = self._load_agent_or_raise(app_name)

    if self.default_llm_model:
      from .cli import _override_default_llm_model

      _override_default_llm_model(self.default_llm_model)

    # Instantiate extra plugins if configured
    extra_plugins_instances = self._instantiate_extra_plugins()

    plugins_yaml_path = os.path.join(self.agents_dir, app_name, "plugins.yaml")
    bq_analytics_config = None
    if os.path.exists(plugins_yaml_path):
      with open(plugins_yaml_path, "r", encoding="utf-8") as f:
        plugins_config = yaml.safe_load(f)
        if plugins_config and isinstance(plugins_config, dict):
          bq_analytics_config = plugins_config.get("bigquery_agent_analytics")

    def _maybe_add_bq_plugin(plugins: list[BasePlugin]) -> list[BasePlugin]:
      if bq_analytics_config and all([
          bq_analytics_config.get("project_id"),
          bq_analytics_config.get("dataset_id"),
          bq_analytics_config.get("dataset_location"),
      ]):
        from ..plugins.bigquery_agent_analytics_plugin import BigQueryAgentAnalyticsPlugin

        plugins.append(
            BigQueryAgentAnalyticsPlugin(
                project_id=bq_analytics_config.get("project_id"),
                dataset_id=bq_analytics_config.get("dataset_id"),
                table_id=bq_analytics_config.get("table_id"),
                location=bq_analytics_config.get("dataset_location"),
            )
        )
      return plugins

    def _wrap_loaded_agent(
        app_name: str,
        agent_or_app: Any,
        plugins: list[BasePlugin],
    ) -> App:
      return App(
          name=_get_app_basename(app_name),
          root_agent=agent_or_app,
          plugins=plugins,
      )

    if isinstance(agent_or_app, App):
      # Combine existing plugins with extra plugins
      plugins = _maybe_add_bq_plugin(
          agent_or_app.plugins + extra_plugins_instances
      )
      agent_or_app.plugins = plugins
      agentic_app = agent_or_app
    elif isinstance(agent_or_app, BaseAgent):
      plugins = _maybe_add_bq_plugin(extra_plugins_instances)
      agentic_app = _wrap_loaded_agent(app_name, agent_or_app, plugins)
    else:
      # BaseNode (non-agent)
      agentic_app = _wrap_loaded_agent(
          app_name, agent_or_app, extra_plugins_instances
      )

    runner = self._create_runner(agentic_app, app_name)
    self.runner_dict[app_name] = runner
    return runner

  def _load_agent_or_raise(self, app_name: str) -> BaseNode | App:
    """Loads an agent, mapping a load failure onto an HTTP status code.

    Args:
      app_name: The name of the agent to load.

    Returns:
      The loaded agent or app.

    Raises:
      HTTPException: 404 when the loader raises ValueError, which means no agent
        exists under the name. 500 when the agent's own module or config fails
        to load, with a generic detail because that exception text can carry
        paths or config; the traceback goes to the log instead.
    """
    try:
      return self.agent_loader.load_agent(app_name)
    except ValueError as e:
      raise HTTPException(status_code=404, detail=str(e)) from e
    except _AgentLoadError as e:
      logger.exception("Failed to load agent %s", app_name)
      raise HTTPException(status_code=500, detail="Failed to load agent") from e

  def _get_root_agent(self, agent_or_app: BaseNode | App) -> BaseNode:
    """Extract the root node from either a BaseNode or App object."""
    if isinstance(agent_or_app, App):
      # The App validator rejects a missing root.
      return cast(BaseNode, agent_or_app.root_agent)
    return agent_or_app

  def _create_runner(self, agentic_app: App, app_name: str) -> Runner:
    """Create a runner with common services."""
    return Runner(
        app=agentic_app,
        app_name=app_name,
        artifact_service=self.artifact_service,
        session_service=self.session_service,
        memory_service=self.memory_service,
        credential_service=self.credential_service,
        auto_create_session=self.auto_create_session,
    )

  def _instantiate_extra_plugins(self) -> list[BasePlugin]:
    """Instantiate extra plugins from the configured list.

    Returns:
      List of instantiated BasePlugin objects.
    """
    extra_plugins_instances = []
    for qualified_name in self.extra_plugins:
      try:
        plugin_obj = self._import_plugin_object(qualified_name)
        if isinstance(plugin_obj, BasePlugin):
          extra_plugins_instances.append(plugin_obj)
        elif issubclass(plugin_obj, BasePlugin):
          extra_plugins_instances.append(plugin_obj(name=qualified_name))
      except Exception as e:
        logger.error("Failed to load plugin %s: %s", qualified_name, e)
    return extra_plugins_instances

  def _import_plugin_object(self, qualified_name: str) -> Any:
    """Import a plugin object (class or instance) from a fully qualified name.

    Args:
      qualified_name: Fully qualified name (e.g.,
        'my_package.my_plugin.MyPlugin')

    Returns:
      The imported object, which can be either a class or an instance.

    Raises:
      ImportError: If the module cannot be imported.
      AttributeError: If the object doesn't exist in the module.
    """
    module_name, obj_name = qualified_name.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)

  async def _create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str | None = None,
      state: dict[str, Any] | None = None,
  ) -> Session:
    session_options = _current_session_options.get() or {}
    conflicting_keys = session_options.keys() & {
        "app_name",
        "user_id",
        "state",
        "session_id",
    }
    if conflicting_keys:
      raise HTTPException(
          status_code=400,
          detail=(
              "Session options cannot contain keys already bound by the"
              f" endpoint: {', '.join(sorted(conflicting_keys))}"
          ),
      )
    if session_options and not _accepts_kwargs(
        self.session_service.create_session, session_options
    ):
      raise HTTPException(
          status_code=400,
          detail=(
              "Session options are not supported by the configured session"
              " service."
          ),
      )
    try:
      session = await self.session_service.create_session(
          app_name=app_name,
          user_id=user_id,
          state=state,
          session_id=session_id,
          **session_options,
      )
      logger.info("New session created: %s", session.id)
      return session
    except AlreadyExistsError as e:
      raise HTTPException(
          status_code=409, detail=f"Session already exists: {session_id}"
      ) from e
    except (ValueError, TypeError) as e:
      raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
      logger.error(
          "Internal server error during session creation: %s", e, exc_info=True
      )
      raise HTTPException(status_code=500, detail=str(e)) from e

  def get_fast_api_app(
      self,
      lifespan: Lifespan[FastAPI] | None = None,
      allow_origins: list[str] | None = None,
      web_assets_dir: str | None = None,
      setup_observer: Callable[[Observer, ApiServer], None] | None = None,
      tear_down_observer: Callable[[Observer, ApiServer], None] | None = None,
      register_processors: Callable[[TracerProvider], None] = lambda o: None,
      otel_to_cloud: bool = False,
      with_ui: bool = False,
      bind_host: str | None = None,
  ) -> FastAPI:
    """Creates a FastAPI app for the ADK web server.

    By default it'll just return a FastAPI instance with the API server
    endpoints,
    but if you specify a web_assets_dir, it'll also serve the static web assets
    from that directory.

    Args:
      lifespan: The lifespan of the FastAPI app.
      allow_origins: The origins that are allowed to make cross-origin requests.
        Entries can be literal origins (e.g., 'https://example.com') or regex
        patterns prefixed with 'regex:' (e.g.,
        'regex:https://.*\\.example\\.com').
      web_assets_dir: The directory containing the web assets to serve.
      setup_observer: Callback for setting up the file system observer. No
        observer is created when it is None.
      tear_down_observer: Callback for cleaning up the file system observer.
      register_processors: Callback for additional Span processors to be added
        to the TracerProvider.
      otel_to_cloud: Whether to enable Cloud Trace and Cloud Logging
        integrations.
      with_ui: Whether the dev UI is being served.
      bind_host: The address the server will bind. A loopback value rejects
        requests addressed to any other host as DNS rebinding; None disables
        that, for callers that do not own the bind.

    Returns:
      A FastAPI app instance.
    """
    trace_dict: dict[str, Any] = {}
    session_trace_dict: dict[str, Any] = {}
    self._trace_dict = trace_dict
    self._session_trace_dict = session_trace_dict

    # Set up a file system watcher to detect changes in the agents directory.
    # Only create it when a caller sets it up: the inotify observer opens an
    # inotify instance and starts a thread as soon as it is constructed.
    observer: Observer | None = None
    if setup_observer is not None:
      from watchdog.observers import Observer as PlatformObserver

      observer = PlatformObserver()
      setup_observer(observer, self)

    @asynccontextmanager
    async def internal_lifespan(
        app: FastAPI,
    ) -> AsyncIterator[Mapping[str, Any] | None]:
      try:
        if lifespan:
          async with lifespan(app) as lifespan_context:
            yield lifespan_context
        else:
          yield None
      finally:
        if observer is not None and tear_down_observer is not None:
          tear_down_observer(observer, self)
        # Create tasks for all runner closures to run concurrently
        await cleanup.close_runners(list(self.runner_dict.values()))

    memory_exporter = InMemoryExporter(session_trace_dict)
    self._memory_exporter = memory_exporter
    self._log_exporter = WebUiLogExporter()

    internal_processors = None
    if self._serves_debug_trace_endpoints:
      internal_processors = OTelHooks(
          span_processors=[
              export_lib.SimpleSpanProcessor(ApiServerSpanExporter(trace_dict)),
              export_lib.SimpleSpanProcessor(memory_exporter),
          ],
          log_record_processors=[SimpleLogRecordProcessor(self._log_exporter)],
      )

    _setup_telemetry(
        otel_to_cloud=otel_to_cloud,
        internal_processors=internal_processors,
    )
    tracer_provider = trace.get_tracer_provider()
    if hasattr(tracer_provider, "add_span_processor"):
      # Not necessarily the SDK class, but it has add_span_processor.
      register_processors(cast(TracerProvider, tracer_provider))
    else:
      logger.warning(
          "Not registering span processors: the global tracer provider is a"
          " %s, which does not accept them.",
          type(tracer_provider).__name__,
      )

    # Run the FastAPI server.
    #
    # `url_prefix` may be a bare path (e.g. "adk" or "/adk") or a full
    # absolute URL (e.g. "https://host/adk", as used for the dev-ui's
    # `backendUrl`). FastAPI's `root_path` must be a path only and, per the
    # ASGI spec, either empty or starting with "/", so normalize both forms
    # here. Only call urlparse() on strings that are actually absolute
    # http(s) URLs -- otherwise a bare "host:port"-shaped prefix would be
    # misparsed as `scheme:path`. This is what makes generated URLs --
    # notably `/openapi.json` referenced from `/docs` -- resolve correctly
    # when the app sits behind a reverse proxy that strips the prefix
    # before forwarding.
    root_path = ""
    if self.url_prefix:
      prefix = self.url_prefix
      if prefix.startswith(("http://", "https://")):
        prefix = urllib.parse.urlparse(prefix).path
      if prefix and not prefix.startswith("/"):
        prefix = "/" + prefix
      root_path = prefix.rstrip("/")
    # The wrapper yields exactly the state the wrapped lifespan yields.
    app = FastAPI(
        lifespan=cast("Lifespan[FastAPI]", internal_lifespan),
        root_path=root_path,
        # FastAPI >= 0.142 continues the incoming traceparent in its server
        # span. On Agent Engine that header is the platform's, mostly
        # unsampled, so the default sampler would drop every span of the
        # request; get_propagated_context ignores it there for the same reason.
        # Older FastAPI keeps this unused in `app.extra`.
        telemetry={"tracing": not os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ID")},
    )

    has_configured_allowed_origins = bool(allow_origins)
    if allow_origins:
      literal_origins, combined_regex = _parse_cors_origins(allow_origins)
      compiled_origin_regex = (
          re.compile(combined_regex) if combined_regex is not None else None
      )
      app.add_middleware(
          CORSMiddleware,
          allow_origins=literal_origins,
          allow_origin_regex=combined_regex,
          allow_credentials=True,
          allow_methods=["*"],
          allow_headers=["*"],
          expose_headers=[_NEXT_PAGE_TOKEN_HEADER],
      )
    else:
      literal_origins = []
      compiled_origin_regex = None

    app.add_middleware(
        _OriginCheckMiddleware,
        has_configured_allowed_origins=has_configured_allowed_origins,
        allowed_origins=literal_origins,
        allowed_origin_regex=compiled_origin_regex,
        bind_host=bind_host,
    )
    allowed_request_hosts = _get_allowed_request_hosts(literal_origins)

    app.add_middleware(
        _DefaultAppRewriteMiddleware,
        default_app_name=self.default_app_name,
    )

    has_trigger_verifier = bool(
        self.trigger_sources
        and (self.trigger_auth_verifier or self.trigger_oidc_audience)
    )

    app.add_middleware(
        _BearerAuthMiddleware,
        token=os.environ.get("ADK_API_TOKEN"),
        exempt_trigger_routes=has_trigger_verifier,
    )

    # Register production endpoints (23 total)
    self._register_production_endpoints(
        app,
        trace_dict,
        memory_exporter,
        literal_origins,
        compiled_origin_regex,
        has_configured_allowed_origins,
        bind_host,
        allowed_request_hosts,
    )

    if web_assets_dir:
      import mimetypes

      mimetypes.add_type("application/javascript", ".js", True)
      mimetypes.add_type("text/javascript", ".js", True)

      redirect_dev_ui_url = (
          self.url_prefix + "/dev-ui/" if self.url_prefix else "/dev-ui/"
      )

      # Both logo flags travel together; a half-specified logo is a
      # configuration error rather than something to silently drop.
      if bool(self.logo_text) != bool(self.logo_image_url):
        raise ValueError(
            "Both --logo-text and --logo-image-url must be defined when using"
            " logo config."
        )

      # Serves what used to be written into the installed package at startup.
      # MUST stay ahead of the app.mount() below: Starlette matches routes in
      # registration order and the "/dev-ui/" mount would otherwise shadow this
      # path and return a stale file from disk.
      @app.get("/dev-ui/assets/config/runtime-config.json")
      async def get_runtime_config() -> JSONResponse:
        config: dict[str, Any] = {
            "backendUrl": self.url_prefix or "",
            # Read per request so a consent change takes effect on reload,
            # instead of being frozen at server startup.
            "telemetry": read_telemetry_consent(),
        }
        if self.logo_text:
          config["logo"] = {
              "text": self.logo_text,
              "imageUrl": self.logo_image_url,
          }
        return JSONResponse(config, headers={"Cache-Control": "no-store"})

      @app.get("/dev-ui/config", response_model=None)
      async def get_ui_config() -> dict[str, str | None]:
        return {
            "logo_text": self.logo_text,
            "logo_image_url": self.logo_image_url,
        }

      @app.get("/")
      async def redirect_root_to_dev_ui() -> RedirectResponse:
        return RedirectResponse(redirect_dev_ui_url)

      @app.get("/dev-ui")
      async def redirect_dev_ui_add_slash() -> RedirectResponse:
        return RedirectResponse(redirect_dev_ui_url)

      app.mount(
          "/dev-ui/",
          _DevUiStaticFiles(
              directory=web_assets_dir, html=True, follow_symlink=True
          ),
          name="static",
      )

    # Register /trigger/* endpoints when enabled.
    if self.trigger_sources:
      from .trigger_routes import GoogleOidcVerifier
      from .trigger_routes import TriggerRouter

      verifier = self.trigger_auth_verifier
      if not verifier and self.trigger_oidc_audience:
        verifier = GoogleOidcVerifier(
            self.trigger_oidc_audience,
            self.trigger_oidc_service_accounts,
        )

      trigger_router = TriggerRouter(
          self,
          trigger_sources=self.trigger_sources,
          verifier=verifier,
      )
      trigger_router.register(app)

    return app

  def _register_production_endpoints(
      self,
      app: FastAPI,
      trace_dict: dict[str, dict[str, AttributeValue]],
      memory_exporter: Any,
      literal_origins: list[str],
      compiled_origin_regex: re.Pattern[str] | None,
      has_configured_allowed_origins: bool,
      bind_host: str | None,
      allowed_request_hosts: frozenset[str] | None,
  ) -> None:
    """Register all core production-safe endpoints."""

    @app.get("/health")
    async def health() -> dict[str, str]:
      return {"status": "ok"}

    @app.get("/version")
    async def version() -> dict[str, str]:
      return {
          "version": __version__,
          "language": "python",
          "language_version": (
              f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
          ),
      }

    # Agent Identity Auth Manager (3LO): finalize the user-consent handshake.
    # The web client (adk web) opens the consent popup and, once the connector
    # redirects back with the validation state, relays it here. We complete the
    # OAuth exchange into the credential vault using the same IAM Connector
    # Credentials transport as retrieve_credentials so the agent can fetch the
    # user-delegated token on the next tool run.
    @app.post("/agent-identity/finalize")
    async def finalize_agent_identity_credentials(
        req: FinalizeAgentIdentityCredentialsRequest,
    ) -> dict[str, str]:
      try:
        from google.api_core.client_options import ClientOptions
        from google.api_core.exceptions import GoogleAPICallError
        from google.api_core.exceptions import InvalidArgument
        from google.cloud.agentidentitycredentials_v1 import AuthProviderCredentialsServiceClient
        from google.cloud.agentidentitycredentials_v1 import FinalizeCredentialsRequest
      except ImportError as e:
        raise HTTPException(
            status_code=500,
            detail=(
                "Agent Identity support requires: pip install"
                ' "google-adk[agent-identity]"'
            ),
        ) from e

      # Optional endpoint override (defaults to the prod
      # agentidentitycredentials.googleapis.com when unset). Mirrors the
      # retrieve client so finalize targets the same service instance;
      # developers do not normally set this.
      client_options = None
      if host := os.environ.get("AGENT_IDENTITY_CREDENTIALS_TARGET_HOST"):
        client_options = ClientOptions(api_endpoint=host)
      client = AuthProviderCredentialsServiceClient(
          client_options=client_options, transport="rest"
      )

      # user_id_validation_state is a proto `bytes` field; the connector delivers
      # it as a url-safe base64 string in the redirect query, so decode it back.
      try:
        state_bytes = base64.b64decode(
            req.user_id_validation_state
            + "=" * (-len(req.user_id_validation_state) % 4),
            altchars=b"-_",
            validate=True,
        )
      except (binascii.Error, ValueError, TypeError) as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid base64 user_id_validation_state: {e}",
        ) from e

      finalize_request = FinalizeCredentialsRequest(
          auth_provider=req.connector_name.replace(
              "/connectors/", "/authProviders/"
          ),
          user_id=req.user_id,
          user_id_validation_state=state_bytes,
          consent_nonce=req.consent_nonce,
      )
      try:
        await asyncio.to_thread(client.finalize_credentials, finalize_request)
      except InvalidArgument as e:
        logger.warning("Invalid argument during credential finalization: %s", e)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid credentials request: {e}",
        ) from e
      except GoogleAPICallError as e:
        status_code = (
            e.code
            if hasattr(e, "code") and e.code and 400 <= e.code < 500
            else 500
        )
        logger.error("API error during agent identity finalization: %s", e)
        raise HTTPException(
            status_code=status_code,
            detail=f"Failed to finalize credentials: {e}",
        ) from e
      except Exception as e:  # pylint: disable=broad-except
        logger.error("Failed to finalize agent identity credentials: %s", e)
        raise HTTPException(
            status_code=500, detail=f"Failed to finalize credentials: {e}"
        ) from e

      return {"status": "ok"}

    @app.get("/list-apps")
    async def list_apps(
        detailed: bool = Query(
            default=False, description="Return detailed app information"
        )
    ) -> list[str] | ListAppsResponse:
      if detailed:
        apps_info = self.agent_loader.list_agents_detailed()
        return ListAppsResponse(apps=[AppInfo(**app) for app in apps_info])
      return self.agent_loader.list_agents()

    @app.get("/apps/{app_name}/app-info", response_model_exclude_none=True)
    async def get_adk_app_info(app_name: str) -> AppInfo:
      """Returns the detailed info for a given ADK app."""
      agent_or_app = self._load_agent_or_raise(app_name)
      root_agent = self._get_root_agent(agent_or_app)
      return AppInfo(
          name=app_name,
          root_agent_name=root_agent.name,
          description=root_agent.description,
          language="python",
          agents=await get_agents_dict(root_agent),
      )

    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}",
        response_model=Session,
        response_model_exclude_none=True,
    )
    async def get_session(
        app_name: str, user_id: str, session_id: str
    ) -> Response:
      session = await self.session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )
      if not session:
        raise HTTPException(status_code=404, detail="Session not found")
      self.current_app_name_ref.value = app_name
      return _redacted_session_response(session)

    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions",
        response_model=list[Session],
        response_model_exclude_none=True,
    )
    async def list_sessions(
        app_name: str,
        user_id: str,
        page_size: int | None = Query(
            default=None,
            ge=1,
            description=(
                "Maximum number of sessions to return. Without it, all the"
                " sessions are returned."
            ),
        ),
        page_token: str | None = Query(
            default=None,
            description=(
                "The X-Next-Page-Token header of the previous page's response."
            ),
        ),
        order: Literal["asc", "desc"] = Query(
            default="asc",
            description=(
                "Sort by last update time, oldest first (asc) or newest first"
                " (desc). Pass the same value on every page."
            ),
        ),
        include_state_keys: list[str] | None = Query(
            default=None,
            description=(
                "Repeat to return only these state keys. An empty value"
                " (include_state_keys=) returns no state. Without it, the whole"
                " state is returned."
            ),
        ),
    ) -> Response:
      list_kwargs: dict[str, Any] = {}
      if page_size is not None:
        list_kwargs["page_size"] = page_size
      if page_token:
        list_kwargs["page_token"] = page_token
      if order == "desc":
        list_kwargs["descending"] = True
      if include_state_keys is not None:
        list_kwargs["include_state_keys"] = [
            key for key in include_state_keys if key
        ]
      if list_kwargs and not _accepts_keyword_arguments(
          self.session_service.list_sessions, list_kwargs
      ):
        raise HTTPException(
            status_code=501,
            detail=(
                "The session service does not support these list options: "
                + ", ".join(sorted(list_kwargs))
            ),
        )

      try:
        list_sessions_response = await self.session_service.list_sessions(
            app_name=app_name, user_id=user_id, **list_kwargs
        )
      except ValueError as e:
        if not list_kwargs:
          raise
        raise HTTPException(status_code=400, detail=str(e)) from e

      # Sessions generated by Eval are dropped after paging, so a page can hold
      # fewer than page_size sessions.
      response = _redacted_session_response([
          session
          for session in list_sessions_response.sessions
          if not session.id.startswith(
              (EVAL_SESSION_ID_PREFIX, _LEGACY_EVAL_SESSION_ID_PREFIX)
          )
      ])

      if list_sessions_response.next_page_token:
        response.headers[_NEXT_PAGE_TOKEN_HEADER] = (
            list_sessions_response.next_page_token
        )
      return response

    @app.post(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}",
        response_model=Session,
        response_model_exclude_none=True,
    )
    @deprecated(
        "Please use create_session instead. This will be removed in future"
        " releases."
    )
    async def create_session_with_id(
        app_name: str,
        user_id: str,
        session_id: str,
        state: dict[str, Any] | None = None,
    ) -> Response:
      session = await self._create_session(
          app_name=app_name,
          user_id=user_id,
          state=state,
          session_id=session_id,
      )
      return _redacted_session_response(session)

    @app.post(
        "/apps/{app_name}/users/{user_id}/sessions",
        response_model=Session,
        response_model_exclude_none=True,
    )
    async def create_session(
        app_name: str,
        user_id: str,
        req: CreateSessionRequest | None = None,
    ) -> Response:
      if not req:
        session = await self._create_session(app_name=app_name, user_id=user_id)
        return _redacted_session_response(session)

      if req.events:
        _validate_session_initialization_events(req.events)

      token = _current_session_options.set(req.options)
      try:
        session = await self._create_session(
            app_name=app_name,
            user_id=user_id,
            state=req.state,
            session_id=req.session_id,
        )
      finally:
        _current_session_options.reset(token)

      if req.events:
        for event in req.events:
          await self.session_service.append_event(
              session=session, event=mark_restored(event)
          )

      return _redacted_session_response(session)

    @app.delete("/apps/{app_name}/users/{user_id}/sessions/{session_id}")
    async def delete_session(
        app_name: str, user_id: str, session_id: str
    ) -> None:
      await self.session_service.delete_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )

    @app.patch(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}",
        response_model=Session,
        response_model_exclude_none=True,
    )
    async def update_session(
        app_name: str,
        user_id: str,
        session_id: str,
        req: UpdateSessionRequest,
    ) -> Response:
      """Updates session state without running the agent.

      Args:
          app_name: The name of the application.
          user_id: The ID of the user.
          session_id: The ID of the session to update.
          req: The patch request containing state changes.

      Returns:
          The updated session.

      Raises:
          HTTPException: If the session is not found.
      """
      session = await self.session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )
      if not session:
        raise HTTPException(status_code=404, detail="Session not found")

      # Create an event to record the state change
      import uuid

      from ..events.event import Event
      from ..events.event_actions import EventActions

      state_update_event = Event(
          invocation_id="p-" + str(uuid.uuid4()),
          author="user",
          actions=EventActions(state_delta=req.state_delta),
      )

      # Append the event to the session
      # This will automatically update the session state through __update_session_state
      await self.session_service.append_event(
          session=session, event=state_update_event
      )

      return _redacted_session_response(session)

    @app.post(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/rewind",
        response_model=Session,
        response_model_exclude_none=True,
    )
    async def rewind_session(
        app_name: str,
        user_id: str,
        session_id: str,
        req: RewindSessionRequest,
    ) -> Response:
      """Rewinds a session to before the specified invocation.

      Args:
          app_name: The name of the application.
          user_id: The ID of the user.
          session_id: The ID of the session to rewind.
          req: The rewind request identifying the invocation to rewind to.

      Returns:
          The rewound session.

      Raises:
          HTTPException: If the session or invocation is not found, or if the
              session was modified concurrently.
      """
      self.current_app_name_ref.value = app_name
      session = await self.session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )
      if not session:
        raise HTTPException(status_code=404, detail="Session not found")

      runner = await self.get_runner_async(app_name)
      if self._live_session_runs.get(
          self._live_session_key(app_name, user_id, session_id)
      ):
        if not any(
            event.invocation_id == req.rewind_before_invocation_id
            for event in session.events
        ):
          raise HTTPException(
              status_code=404,
              detail=(
                  f"Invocation ID not found: {req.rewind_before_invocation_id}"
              ),
          )
        await self._abort_live_session_runs(app_name, user_id, session_id)
      try:
        await runner.rewind_async(
            user_id=user_id,
            session_id=session_id,
            rewind_before_invocation_id=req.rewind_before_invocation_id,
        )
      except (InvocationNotFoundError, SessionNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
      except StaleSessionError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e

      session = await self.session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )
      if not session:
        raise HTTPException(status_code=404, detail="Session not found")
      return _redacted_session_response(session)

    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{artifact_name:path}/versions/{version_id}/metadata",
        response_model=ArtifactVersion,
        response_model_exclude_none=True,
    )
    async def get_artifact_version_metadata(
        app_name: str,
        user_id: str,
        session_id: str,
        artifact_name: str,
        version_id: str,
    ) -> ArtifactVersion:
      version: int | None = None
      if version_id != "latest":
        try:
          version = int(version_id)
        except ValueError:
          raise HTTPException(
              status_code=422, detail="Invalid version ID"
          ) from None
      artifact_version = await self.artifact_service.get_artifact_version(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=artifact_name,
          version=version,
      )
      if not artifact_version:
        raise HTTPException(
            status_code=404, detail="Artifact version not found"
        )
      return artifact_version

    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{artifact_name:path}/versions/metadata",
        response_model=list[ArtifactVersion],
        response_model_exclude_none=True,
    )
    async def list_artifact_versions_metadata(
        app_name: str,
        user_id: str,
        session_id: str,
        artifact_name: str,
    ) -> list[ArtifactVersion]:
      return await self.artifact_service.list_artifact_versions(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=artifact_name,
      )

    @app.post(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts",
        response_model=ArtifactVersion,
        response_model_exclude_none=True,
    )
    async def save_artifact(
        app_name: str,
        user_id: str,
        session_id: str,
        req: SaveArtifactRequest,
    ) -> ArtifactVersion:
      """Request payload for saving a new artifact."""
      try:
        version = await self.artifact_service.save_artifact(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=req.filename,
            artifact=req.artifact,
            custom_metadata=req.custom_metadata,
        )
      except InputValidationError as ive:
        raise HTTPException(status_code=400, detail=str(ive)) from ive
      except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error(
            "Internal error while saving artifact %s for app=%s user=%s"
            " session=%s: %s",
            req.filename,
            app_name,
            user_id,
            session_id,
            exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=500, detail="Failed to save artifact"
        ) from exc
      artifact_version = await self.artifact_service.get_artifact_version(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=req.filename,
          version=version,
      )
      if artifact_version is None:
        raise HTTPException(
            status_code=500, detail="Artifact metadata unavailable"
        )
      return artifact_version

    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{artifact_name:path}/versions/{version_id}",
        response_model_exclude_none=True,
    )
    async def load_artifact_version(
        app_name: str,
        user_id: str,
        session_id: str,
        artifact_name: str,
        version_id: str,
    ) -> types.Part | None:
      version: int | None = None
      if version_id != "latest":
        try:
          version = int(version_id)
        except ValueError:
          raise HTTPException(
              status_code=422, detail="Invalid version ID"
          ) from None
      artifact = await self.artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=artifact_name,
          version=version,
      )
      if not artifact:
        raise HTTPException(status_code=404, detail="Artifact not found")
      return artifact

    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts",
        response_model_exclude_none=True,
    )
    async def list_artifact_names(
        app_name: str, user_id: str, session_id: str
    ) -> list[str]:
      return await self.artifact_service.list_artifact_keys(
          app_name=app_name, user_id=user_id, session_id=session_id
      )

    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{artifact_name:path}/versions",
        response_model_exclude_none=True,
    )
    async def list_artifact_versions(
        app_name: str, user_id: str, session_id: str, artifact_name: str
    ) -> list[int]:
      return await self.artifact_service.list_versions(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=artifact_name,
      )

    # Keep this catch-all artifact route after the version-specific routes.
    # Artifact names may contain '/', so {artifact_name:path} would otherwise
    # capture requests for /versions/... endpoints.
    @app.get(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{artifact_name:path}",
        response_model_exclude_none=True,
    )
    async def load_artifact(
        app_name: str,
        user_id: str,
        session_id: str,
        artifact_name: str,
        version: int | None = Query(None),
    ) -> types.Part | None:
      artifact = await self.artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=artifact_name,
          version=version,
      )
      if not artifact:
        raise HTTPException(status_code=404, detail="Artifact not found")
      return artifact

    @app.delete(
        "/apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{artifact_name:path}",
    )
    async def delete_artifact(
        app_name: str, user_id: str, session_id: str, artifact_name: str
    ) -> None:
      await self.artifact_service.delete_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=artifact_name,
      )

    @app.patch("/apps/{app_name}/users/{user_id}/memory")
    async def patch_memory(
        app_name: str, user_id: str, update_memory_request: UpdateMemoryRequest
    ) -> None:
      """Adds all events from a given session to the memory service.

      Args:
          app_name: The name of the application.
          user_id: The ID of the user.
          update_memory_request: The memory request for the update

      Raises:
          HTTPException: If the memory service is not configured or the request
          is invalid.
      """
      if not self.memory_service:
        raise HTTPException(
            status_code=400, detail="Memory service is not configured."
        )
      if (
          update_memory_request is None
          or update_memory_request.session_id is None
      ):
        raise HTTPException(
            status_code=400, detail="Update memory request is invalid."
        )

      session = await self.session_service.get_session(
          app_name=app_name,
          user_id=user_id,
          session_id=update_memory_request.session_id,
      )
      if not session:
        raise HTTPException(status_code=404, detail="Session not found")
      await self.memory_service.add_session_to_memory(session)

    @app.post(
        "/run", response_model=list[Event], response_model_exclude_none=True
    )
    async def run_agent(req: RunAgentRequest, request: Request) -> Response:
      app_name = req.app_name or self.default_app_name
      if not app_name:
        raise HTTPException(
            status_code=400,
            detail="app_name is required when ADK_DEFAULT_APP_NAME is not set",
        )
      req.app_name = app_name
      self.current_app_name_ref.value = req.app_name
      runner = await self.get_runner_async(req.app_name)
      run_config = None
      if (
          req.custom_metadata
          or req.service_tier
          or self.max_llm_calls is not None
      ):
        run_config = RunConfig(
            custom_metadata=req.custom_metadata,
            service_tier=req.service_tier,
            **(
                {"max_llm_calls": self.max_llm_calls}
                if self.max_llm_calls is not None
                else {}
            ),
        )

      abort_signal = asyncio.Event()
      live_run = _LiveSessionRun(
          abort_signal=abort_signal,
          finished=asyncio.Event(),
      )
      self._register_live_session_run(
          app_name, req.user_id, req.session_id, live_run
      )

      async def worker() -> list[Event]:
        try:
          run_async_kwargs = _with_abort_signal_kwarg(
              runner,
              {
                  "user_id": req.user_id,
                  "session_id": req.session_id,
                  "new_message": req.new_message,
                  "state_delta": req.state_delta,
                  "invocation_id": req.invocation_id,
                  "run_config": run_config,
              },
              abort_signal,
          )
          async with Aclosing(runner.run_async(**run_async_kwargs)) as agen:
            return [public_event(event) async for event in agen]
        except SessionNotFoundError as e:
          raise HTTPException(status_code=404, detail=str(e)) from e
        finally:
          live_run.finished.set()
          self._unregister_live_session_run(
              app_name, req.user_id, req.session_id, live_run
          )

      worker_task = asyncio.create_task(worker())
      monitor_task = asyncio.create_task(
          _monitor_client_disconnect(
              request, req.session_id, abort_signal, worker_task
          )
      )

      try:
        events = await worker_task
        logger.info("Generated %s events in agent run", len(events))
        redacted_events = [
            _redact_credential_secrets(
                event.model_dump(exclude_none=True, by_alias=True, mode="json")
            )
            for event in events
        ]
        logger.debug("Events generated: %s", redacted_events)
        return JSONResponse(content=redacted_events)
      except asyncio.CancelledError:
        if await request.is_disconnected():
          return Response(status_code=499)
        raise
      finally:
        monitor_task.cancel()
        if worker_task.done():
          live_run.finished.set()
          self._unregister_live_session_run(
              app_name, req.user_id, req.session_id, live_run
          )

    @app.post("/run_sse")
    async def run_agent_sse(
        req: RunAgentRequest,
        request: Request,
    ) -> StreamingResponse:
      app_name = req.app_name or self.default_app_name
      if not app_name:
        raise HTTPException(
            status_code=400,
            detail="app_name is required when ADK_DEFAULT_APP_NAME is not set",
        )
      req.app_name = app_name
      self.current_app_name_ref.value = req.app_name
      stream_mode = StreamingMode.SSE if req.streaming else StreamingMode.NONE
      runner = await self.get_runner_async(req.app_name)

      # Build the run config before the response starts. Constructing it
      # inside event_generator() would run its validation after the 200 and
      # the SSE headers are already on the wire, turning a bad request into a
      # broken stream instead of a rejected call.
      try:
        run_config = RunConfig(
            streaming_mode=stream_mode,
            custom_metadata=req.custom_metadata,
            service_tier=req.service_tier,
            **(
                {"max_llm_calls": self.max_llm_calls}
                if self.max_llm_calls is not None
                else {}
            ),
        )
      except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

      # Validate session existence before starting the stream.
      # We check directly here instead of eagerly advancing the
      # runner's async generator with anext(), because splitting
      # generator consumption across two asyncio Tasks (request
      # handler vs StreamingResponse) breaks OpenTelemetry context
      # detachment.
      if not runner.auto_create_session:
        session = await self.session_service.get_session(
            app_name=req.app_name,
            user_id=req.user_id,
            session_id=req.session_id,
            config=GetSessionConfig(num_recent_events=0),
        )
        if not session:
          raise HTTPException(
              status_code=404,
              detail=f"Session not found: {req.session_id}",
          )

      # Convert the events to properly formatted SSE
      async def event_generator() -> AsyncIterator[str]:
        is_closing = False
        original_exc: BaseException | None = None
        abort_signal = asyncio.Event()
        event_queue: asyncio.Queue[Event | None] = asyncio.Queue()
        next_step_event = asyncio.Event()
        live_run = _LiveSessionRun(
            abort_signal=abort_signal,
            finished=asyncio.Event(),
            next_step_event=next_step_event,
        )
        self._register_live_session_run(
            app_name, req.user_id, req.session_id, live_run
        )

        async def _produce_events() -> None:
          nonlocal is_closing, original_exc
          run_async_kwargs = _with_abort_signal_kwarg(
              runner,
              {
                  "user_id": req.user_id,
                  "session_id": req.session_id,
                  "new_message": req.new_message,
                  "state_delta": req.state_delta,
                  "run_config": run_config,
                  "invocation_id": req.invocation_id,
              },
              abort_signal,
          )
          try:
            async with Aclosing(runner.run_async(**run_async_kwargs)) as agen:
              try:
                async for event in agen:
                  await event_queue.put(event)
                  if not abort_signal.is_set():
                    await next_step_event.wait()
                    next_step_event.clear()
              except (GeneratorExit, asyncio.CancelledError) as e:
                if not is_closing and original_exc is None:
                  is_closing = True
                  original_exc = e
                  abort_signal.set()
                raise
              except Exception as e:
                original_exc = e
                raise
          finally:
            live_run.finished.set()
            self._unregister_live_session_run(
                app_name, req.user_id, req.session_id, live_run
            )
            await event_queue.put(None)

        producer_task = asyncio.create_task(_produce_events())

        def _on_sse_disconnect() -> None:
          nonlocal is_closing
          is_closing = True
          next_step_event.set()

        monitor_task = asyncio.create_task(
            _monitor_client_disconnect(
                request,
                req.session_id,
                abort_signal,
                producer_task,
                on_disconnect=_on_sse_disconnect,
            )
        )
        try:
          try:
            while True:
              event = await event_queue.get()
              if event is None or is_closing:
                break
              # ADK Web renders artifacts from `actions.artifactDelta`
              # during part processing *and* during action processing
              # 1) the original event with `artifactDelta` cleared (content)
              # 2) a content-less "action-only" event carrying `artifactDelta`
              events_to_stream = [event]
              if (
                  not req.function_call_event_id
                  and event.actions.artifact_delta
                  and event.content
                  and event.content.parts
              ):
                content_event = event.model_copy(deep=True)
                content_event.actions.artifact_delta = {}
                artifact_event = event.model_copy(deep=True)
                artifact_event.content = None
                events_to_stream = [content_event, artifact_event]

              for event_to_stream in events_to_stream:
                if is_closing:
                  break
                sse_event = pydantic_core.to_json(
                    _redact_credential_secrets(
                        public_event(event_to_stream).model_dump(
                            exclude_none=True,
                            by_alias=True,
                            mode="json",
                        )
                    )
                ).decode("utf-8")
                logger.debug(
                    "Generated event in agent run streaming: %s", sse_event
                )
                yield f"data: {sse_event}\n\n"
              next_step_event.set()
          except (GeneratorExit, asyncio.CancelledError) as e:
            is_closing = True
            original_exc = e
            abort_signal.set()
            raise
          except Exception as e:
            original_exc = e
            abort_signal.set()
            raise
          finally:
            monitor_task.cancel()
            with anyio.CancelScope(shield=True):
              if not producer_task.done():
                producer_task.cancel()
              try:
                await producer_task
              except asyncio.CancelledError:
                if not is_closing and original_exc is None:
                  raise
        except Exception as e:
          if original_exc:
            if e is not original_exc:
              logger.exception("Error during generator cleanup: %s", e)
            if is_closing:
              raise original_exc from e
            logger.exception("Error in event_generator: %s", original_exc)
            error_details = {
                "error_type": type(original_exc).__name__,
                "error_message": str(original_exc),
                "timestamp": time.time(),
            }
            if logger.isEnabledFor(logging.DEBUG):
              error_details["stacktrace"] = "".join(
                  traceback.format_exception(
                      type(original_exc),
                      original_exc,
                      original_exc.__traceback__,
                  )
              )
            yield (
                "data:"
                f" {json.dumps({'error': f'{type(original_exc).__name__}: {original_exc}', 'error_details': error_details})}\n\n"
            )
            return
          logger.exception(
              "Error during generator cleanup after completion: %s", e
          )
          raise e
        finally:
          live_run.finished.set()
          self._unregister_live_session_run(
              app_name, req.user_id, req.session_id, live_run
          )

      # Returns a streaming response with the proper media type for SSE
      return StreamingResponse(
          event_generator(),
          media_type="text/event-stream",
      )

    @app.websocket("/run_live")
    async def run_agent_live(
        websocket: WebSocket,
        user_id: str,
        session_id: str,
        app_name: str | None = Query(default=None),
        modalities: list[Literal["TEXT", "AUDIO", "VIDEO"]] = Query(
            default=["AUDIO"]
        ),  # Only allows "TEXT", "AUDIO" or "VIDEO"
        proactive_audio: bool | None = Query(default=None),
        enable_affective_dialog: bool | None = Query(default=None),
        enable_session_resumption: bool | None = Query(default=None),
        save_live_blob: bool = Query(default=False),
        explicit_vad_signal: bool | None = Query(default=None),
    ) -> None:
      # Before anything else: this decides whether the caller may talk to us.
      if _is_dns_rebinding_request(
          websocket.scope, bind_host, allowed_request_hosts
      ):
        await websocket.close(code=1008, reason="Host not allowed")
        return

      resolved_app_name = app_name or self.default_app_name
      if not resolved_app_name:
        await websocket.close(
            code=1008,
            reason=(
                "app_name query parameter is required when ADK_DEFAULT_APP_NAME"
                " is not set"
            ),
        )
        return
      app_name = resolved_app_name

      ws_origin = websocket.headers.get("origin")
      if ws_origin is not None and not _is_request_origin_allowed(
          ws_origin,
          websocket.scope,
          literal_origins,
          compiled_origin_regex,
          has_configured_allowed_origins,
          bind_host,
      ):
        await websocket.close(code=1008, reason="Origin not allowed")
        return

      await websocket.accept()
      self.current_app_name_ref.value = app_name
      # Load the agent up front, before the live tasks start.
      await self.get_runner_async(app_name)

      live_request_queue = LiveRequestQueue()

      async def forward_events() -> None:
        runner = await self.get_runner_async(app_name)
        # Avatars are rendered as video, so only VIDEO sessions get an avatar
        # config, falling back to a pre-built avatar when none is configured.
        avatar_config = None
        if "VIDEO" in modalities:
          avatar_config = self.avatar_config or types.AvatarConfig(
              avatar_name=_DEFAULT_AVATAR_NAME
          )
        run_config = RunConfig(
            response_modalities=modalities,
            proactivity=(
                types.ProactivityConfig(proactive_audio=proactive_audio)
                if proactive_audio is not None
                else None
            ),
            enable_affective_dialog=enable_affective_dialog,
            session_resumption=(
                types.SessionResumptionConfig(
                    transparent=enable_session_resumption
                )
                if enable_session_resumption is not None
                else None
            ),
            save_live_blob=save_live_blob,
            explicit_vad_signal=explicit_vad_signal,
            avatar_config=avatar_config,
            **(
                {"max_llm_calls": self.max_llm_calls}
                if self.max_llm_calls is not None
                else {}
            ),
        )
        async with Aclosing(
            runner.run_live(
                user_id=user_id,
                session_id=session_id,
                live_request_queue=live_request_queue,
                run_config=run_config,
            )
        ) as agen:
          async for event in agen:
            await websocket.send_text(
                pydantic_core.to_json(
                    _redact_credential_secrets(
                        public_event(event).model_dump(
                            exclude_none=True, by_alias=True, mode="json"
                        )
                    )
                ).decode("utf-8")
            )

      close_code: int | None = None
      close_reason = ""

      async def process_messages() -> None:
        nonlocal close_code, close_reason
        while True:
          data = await websocket.receive_text()
          # Guarded here, not around both tasks, so a ValidationError from the
          # runner or a tool is not reported as a bad client frame.
          try:
            live_request = LiveRequest.model_validate_json(data)
          except ValidationError as e:
            # Only pydantic's error identifiers are logged: the rejected
            # payload and even the field names it invents are end-user content.
            logger.warning(
                "Invalid live request: %s",
                ", ".join(sorted({error["type"] for error in e.errors()})),
            )
            close_code = 1007
            close_reason = "Invalid live request"
            return
          live_request_queue.send(live_request)

      # Stop when either side finishes so its sibling cannot remain blocked.
      tasks = [
          asyncio.create_task(forward_events()),
          asyncio.create_task(process_messages()),
      ]
      try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        # Iterate the task list rather than the `done` set so that the outcome
        # reported below is stable when both tasks finish in the same pass.
        for task in tasks:
          if task in done:
            # This will re-raise any exception from the completed tasks.
            task.result()
        # The stream is over, so close cleanly instead of letting the server
        # drop the transport, which clients cannot tell from a network failure.
        if close_code is None:
          close_code = 1000
      except SessionNotFoundError:
        close_code = 1002
        close_reason = "Session not found"
      except WebSocketDisconnect:
        # Disconnection could happen when receive or send text via websocket
        logger.info("Client disconnected during live session.")
      except Exception as e:
        logger.exception("Error during live websocket communication: %s", e)
        traceback.print_exc()
        WEBSOCKET_INTERNAL_ERROR_CODE = 1011
        WEBSOCKET_MAX_BYTES_FOR_REASON = 123
        close_code = WEBSOCKET_INTERNAL_ERROR_CODE
        close_reason = str(e)[:WEBSOCKET_MAX_BYTES_FOR_REASON]
      finally:
        live_request_queue.close()
        for task in tasks:
          task.cancel()
        # cancel() only requests it, so returning now would strand the runner.
        await asyncio.wait(tasks)
      # Skipped after a disconnect, when the server may cancel this handler.
      if close_code is not None:
        await websocket.close(code=close_code, reason=close_reason)
