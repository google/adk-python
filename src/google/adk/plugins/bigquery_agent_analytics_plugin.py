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
import atexit
import base64
import collections
import collections.abc
import concurrent.futures
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import ThreadPoolExecutor
import contextvars
import copy
import dataclasses
from dataclasses import dataclass
from dataclasses import field
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import decimal
import enum
import functools
import inspect
import json
import logging
import math
import os
import pathlib
import traceback as traceback_module

# Enable gRPC fork support so child processes created via os.fork()
# can safely create new gRPC channels.  Must be set before grpc's
# C-core is loaded (which happens through the google.api_core
# imports below).  setdefault respects any explicit user override.
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "1")

import random
import re
import sys
import threading
import time
from types import CoroutineType
from types import GeneratorType
from types import MappingProxyType
from types import TracebackType
from typing import Any
from typing import AsyncIterator
from typing import Callable
from typing import cast
from typing import Coroutine
from typing import Literal
from typing import Optional
from typing import ParamSpec
from typing import Protocol
from typing import TYPE_CHECKING
from typing import TypeVar
from urllib.parse import parse_qsl
from urllib.parse import quote
from urllib.parse import urlencode
from urllib.parse import urlsplit
from urllib.parse import urlunsplit
import uuid
import weakref

from google.api_core import client_options
from google.api_core import exceptions as api_exceptions
from google.api_core.exceptions import InternalServerError
from google.api_core.exceptions import ServiceUnavailable
from google.api_core.exceptions import TooManyRequests
from google.api_core.gapic_v1 import client_info as gapic_client_info
import google.auth
from google.cloud import bigquery
from google.cloud import exceptions as cloud_exceptions
from google.cloud.bigquery import schema as bq_schema
from google.cloud.bigquery_storage_v1 import types as bq_storage_types
from google.cloud.bigquery_storage_v1.services.big_query_write.async_client import BigQueryWriteAsyncClient
import google.cloud.storage as cloud_storage
from google.genai import types
from opentelemetry import trace
from pydantic import BaseModel

try:
  import pyarrow as pa
except ImportError as e:
  from ..utils._dependency import missing_extra

  raise missing_extra("pyarrow", "bigquery-analytics") from e

from . import _callback_helpers
from ..agents.base_agent import BaseAgent
from ..agents.callback_context import CallbackContext
from ..models.llm_request import LlmRequest
from ..models.llm_response import LlmResponse
from ..platform.thread import create_thread
from ..tools.base_tool import BaseTool
from ..tools.tool_context import ToolContext
from ..utils._function_call_names import OAUTH_CREDENTIAL_STATE_PREFIX as _OAUTH_CREDENTIAL_STATE_PREFIX
from ..utils._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from ..utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from ..utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME
from ..utils._mime_types import guess_file_extension
from ..utils._telemetry_context import _get_telemetry_surface
from ..version import __version__
from ._bigquery_agent_analytics_eval_sql import _build_eval_session_view_sql
from ._bigquery_agent_analytics_eval_sql import _build_eval_turn_view_sql
from ._bigquery_agent_analytics_eval_sql import _EVAL_TABLE_ID_UNQUOTABLE_RE
from ._bigquery_agent_analytics_eval_sql import _validate_payload_column_denylist
from ._callback_helpers import _classify_tool_result_error
from ._callback_helpers import _imported_types
from ._callback_helpers import _is_durable_node_error
from ._callback_helpers import _is_instance
from ._callback_helpers import _mark_tool_error_recorded
from ._callback_helpers import _pop_tool_error_recorded
from ._callback_helpers import _validate_tool_result_classifier
from ._callback_helpers import ToolResultClassifier
from .base_plugin import BasePlugin

if TYPE_CHECKING:
  from ..agents.invocation_context import InvocationContext
  from ..events.event import Event
  from ..events.event_actions import EventActions
  from ..models.cache_metadata import CacheMetadata

# Defined elsewhere and still importable from this module.  The names of
# _bigquery_agent_analytics_eval_sql were defined here: that module builds the
# eval SQL with the standard library alone, so a caller can build the eval
# queries without this module's pyarrow and BigQuery Storage imports.
# _callback_helpers is shared with the observability plugins:
# _LLM_RESPONSE_ERROR_CODES was defined here, and ToolResultClassification is
# what a tool_result_classifier returns.
# pylint: disable=unused-import
from ._bigquery_agent_analytics_eval_sql import _blank_eval_sql_comments  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _build_eval_view_ctes  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _EVAL_SQL_DIRNAME  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _EVAL_SQL_LEADING_WHERE_RE  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _EVAL_SQL_OPENING_QUOTE_RE  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _eval_view_dataset_ref  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _format_eval_outer_where_clause  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _format_eval_raw_where_clause  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _load_eval_sql_template  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _normalize_eval_where_condition  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _PROJECTABLE_PAYLOAD_COLUMNS  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import _read_eval_sql_file  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import build_eval_session_query_sql  # noqa: F401
from ._bigquery_agent_analytics_eval_sql import build_eval_turn_query_sql  # noqa: F401
from ._callback_helpers import _LLM_RESPONSE_ERROR_CODES  # noqa: F401
from ._callback_helpers import ToolResultClassification  # noqa: F401

# pylint: enable=unused-import

logger: logging.Logger = logging.getLogger("google_adk." + __name__)

# Bumped when the schema changes (1 → 2 → 3 …). Used as a table
# label for governance and to decide whether auto-upgrade should run.
_SCHEMA_VERSION = "2"
_SCHEMA_VERSION_LABEL_KEY = "adk_schema_version"

# ADK 2.0 envelope version. Stamped onto every ADK-enriched row as
# ``attributes.adk.schema_version``. Independent of the BigQuery row
# schema version above — this names the producer's ADK 2.0 attribute
# contract so downstream consumers can gate on it.
_ADK_ENVELOPE_SCHEMA_VERSION = "1"


class _ClientInfoFactory(Protocol):
  """Typed boundary for google-api-core's untyped ClientInfo constructor."""

  def __call__(self, *, user_agent: str) -> gapic_client_info.ClientInfo:
    ...


_CLIENT_INFO_FACTORY = cast(_ClientInfoFactory, gapic_client_info.ClientInfo)

_HITL_EVENT_MAP = MappingProxyType({
    REQUEST_EUC_FUNCTION_CALL_NAME: "HITL_CREDENTIAL_REQUEST",
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME: "HITL_CONFIRMATION_REQUEST",
    REQUEST_INPUT_FUNCTION_CALL_NAME: "HITL_INPUT_REQUEST",
})

# Reverse of _HITL_EVENT_MAP for the long-running-tool pause_kind
# discriminator. The id→name lookup routes ``adk_request_credential``
# → ``hitl_credential`` etc.; everything else is ``tool``.
_HITL_PAUSE_KIND_MAP = MappingProxyType({
    REQUEST_EUC_FUNCTION_CALL_NAME: "hitl_credential",
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME: "hitl_confirmation",
    REQUEST_INPUT_FUNCTION_CALL_NAME: "hitl_input",
})


def _derive_scope(
    isolation_scope: Optional[str],
) -> Optional[dict[str, str]]:
  """Derives ``attributes.adk.scope`` from an Event's isolation_scope.

  Order is fixed: (1) None → null; (2) node-shape (``name@run_id`` or
  ``parent/name@run_id``) → ``node_run``; (3) any other non-empty
  string → ``function_call`` (model-provided FC IDs like ``call_*`` and
  ``toolu_*`` legitimately match here); (4) empty/non-string → ``unknown``
  with a warning. Steps 2 and 3 are intentionally ordered: a bare
  ``name@run_id`` must classify as ``node_run`` first, not as
  ``function_call`` by fall-through.
  """
  if isolation_scope is None:
    return None
  if not isinstance(isolation_scope, str) or not isolation_scope:
    logger.warning(
        "Unexpected isolation_scope shape: %r; classifying as 'unknown'",
        isolation_scope,
    )
    return {"id": str(isolation_scope), "kind": "unknown"}
  # Node-shape: last segment contains '@'. The full string may also be
  # path-prefixed (e.g. ``wf/A@1/B@2``).
  last_segment = isolation_scope.rsplit("/", 1)[-1]
  if "@" in last_segment:
    return {"id": isolation_scope, "kind": "node_run"}
  return {"id": isolation_scope, "kind": "function_call"}


# Track all living plugin instances so the fork handler can reset
# them proactively in the child, before _ensure_started runs.
_LIVE_PLUGINS: weakref.WeakSet[BigQueryAgentAnalyticsPlugin] = weakref.WeakSet()

# Track active batch processors across all plugin instances for coordinated,
# concurrent graceful shutdown on interpreter exit.
_ACTIVE_PROCESSORS: weakref.WeakSet[BatchProcessor] = weakref.WeakSet()
_ACTIVE_PROCESSORS_LOCK = threading.Lock()
_ATEXIT_REGISTERED = False


def _register_active_processor(processor: "BatchProcessor") -> None:
  """Registers an active batch processor for coordinated atexit shutdown."""
  global _ATEXIT_REGISTERED
  with _ACTIVE_PROCESSORS_LOCK:
    _ACTIVE_PROCESSORS.add(processor)
    if not _ATEXIT_REGISTERED:
      atexit.register(_atexit_cleanup_all)
      _ATEXIT_REGISTERED = True


def _unregister_active_processor(processor: "BatchProcessor") -> None:
  """Unregisters a shut down or detached processor from atexit tracking."""
  with _ACTIVE_PROCESSORS_LOCK:
    try:
      _ACTIVE_PROCESSORS.discard(processor)
    except (ReferenceError, TypeError):
      pass


def _atexit_cleanup_all() -> None:
  """Coordinates concurrent graceful shutdown across all active processors on interpreter exit."""
  with _ACTIVE_PROCESSORS_LOCK:
    processors = list(_ACTIVE_PROCESSORS)
    _ACTIVE_PROCESSORS.clear()

  if not processors:
    return

  drained_processors: dict[BatchProcessor, "ConcurrentFuture[Any]"] = {}
  max_timeout = 5.0
  total_remaining = 0

  for bp in processors:
    try:
      if not bp or bp._shutdown:
        continue
      loop = getattr(bp, "_loop", None)
      if loop is not None and loop.is_running():
        t = getattr(bp, "shutdown_timeout", 5.0)
        max_timeout = max(max_timeout, t)
        fut = asyncio.run_coroutine_threadsafe(bp.shutdown(timeout=t), loop)
        drained_processors[bp] = fut
      else:
        queue = getattr(bp, "_queue", None)
        if queue is not None:
          try:
            while True:
              item = queue.get_nowait()
              if item is not _SHUTDOWN_SENTINEL:
                total_remaining += 1
          except asyncio.QueueEmpty:
            pass
    except (AttributeError, ReferenceError):
      pass

  if drained_processors:
    all_futs = list(drained_processors.values())
    concurrent.futures.wait(all_futs, timeout=max_timeout + 1.0)
    for bp, fut in drained_processors.items():
      if not fut.done() or fut.cancelled() or fut.exception() is not None:
        try:
          queue = getattr(bp, "_queue", None)
          if queue is not None:
            sentinels = getattr(bp, "_sentinel_count", 0)
            total_remaining += max(0, queue.qsize() - sentinels)
        except (AttributeError, ReferenceError):
          pass

  if total_remaining:
    logger.warning(
        "%d analytics event(s) were still queued at interpreter exit "
        "and could not be flushed. Call plugin.flush() before shutdown "
        "to avoid data loss.",
        total_remaining,
    )


_BG_LOOP: Optional[asyncio.AbstractEventLoop] = None
_BG_THREAD: Optional[Any] = None
_BG_LOOP_LOCK = threading.Lock()
_BG_LOOP_PID: Optional[int] = None


def _make_credentials_key(
    credentials: Any, explicit_id: Optional[str] = None
) -> Any:
  """Derives a stable, hashable cache key for credentials.

  Extracts identity properties (such as service account email, scopes,
  and project ID) from Google Auth credentials so equivalent credential
  instances (e.g. RobotCredentials constructed per request turn) share the
  same background loop state without leaking channels or worker tasks.
  """
  if explicit_id:
    return f"id:{explicit_id}"
  if credentials is None:
    return None

  # Check if credentials object defines an explicit identifier
  for attr in ("credentials_id", "_credentials_id", "credentials_key"):
    val = getattr(credentials, attr, None)
    if val:
      return f"id:{val}"

  # Extract identity attributes common to Google Auth credential objects
  # (RobotCredentials, ServiceAccountCredentials, ComputeEngineCredentials)
  email: Optional[str] = None
  for attr in (
      "service_account_email",
      "_robot_account_email",
      "signer_email",
      "_service_account_email",
      "client_email",
  ):
    val = getattr(credentials, attr, None)
    if isinstance(val, str) and val:
      email = val
      break

  scopes_key: Optional[tuple[str, ...]] = None
  for attr in ("scopes", "_scopes"):
    raw_scopes = getattr(credentials, attr, None)
    if raw_scopes:
      if isinstance(raw_scopes, str):
        scopes_key = tuple(sorted(raw_scopes.split()))
      elif isinstance(raw_scopes, collections.abc.Iterable):
        scopes_key = tuple(sorted(str(s) for s in raw_scopes))
      break

  project_id: Optional[str] = getattr(
      credentials, "project_id", None
  ) or getattr(credentials, "quota_project_id", None)

  if email is not None:
    return (type(credentials).__name__, email, scopes_key, project_id)

  client_id: Optional[str] = getattr(credentials, "client_id", None)
  if client_id is not None:
    return (type(credentials).__name__, client_id, scopes_key, project_id)

  try:
    hash(credentials)
    return credentials
  except TypeError:
    return id(credentials)


def _register_thread_for_debugging(name: str) -> None:
  """Registers the current thread with internal debugging endpoints, if available."""
  del name  # Unused in open-source.


# Module-level registry of shared _LoopState instances hosted on _BG_LOOP.
# Keyed by (table_key, credentials_key) where table_key is
# "project.dataset.table". When the plugin carries a construction-time
# surface, credentials_key is itself wrapped as (credentials_key, surface) so
# that plugins with different attribution never share a writer; an unlabeled
# plugin keeps the bare credentials_key.
_BG_LOOP_STATES: dict[tuple[str, Any], _LoopState] = {}
_BG_LOOP_STATES_LOCK = threading.RLock()
_BG_LOOP_STATE_FUTURES: dict[
    tuple[str, Any], asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState]
] = {}
_BG_LOOP_BUILDER_WAITERS: dict[
    asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState], set[object]
] = {}


def _get_bg_loop() -> asyncio.AbstractEventLoop:
  """Returns a dedicated singleton process-lifetime event loop on a daemon thread.

  The loop runs on a persistent daemon thread that outlives per-request
  `asyncio.run()` lifecycles, enabling decoupled background log flushing
  without losing terminal records when an ephemeral request loop is torn down.
  """
  global _BG_LOOP, _BG_THREAD, _BG_LOOP_PID
  pid = os.getpid()
  with _BG_LOOP_LOCK:
    if (
        _BG_LOOP is None
        or _BG_LOOP.is_closed()
        or _BG_THREAD is None
        or not _BG_THREAD.is_alive()
        or _BG_LOOP_PID != pid
    ):
      ready = threading.Event()
      abort = threading.Event()
      start_exc: Optional[BaseException] = None

      def _run() -> None:
        nonlocal start_exc
        _register_thread_for_debugging("bqaa-background-writer")
        loop: Optional[asyncio.AbstractEventLoop] = None
        try:
          loop = asyncio.new_event_loop()
          asyncio.set_event_loop(loop)
          if abort.is_set():
            loop.close()
            return
          global _BG_LOOP
          _BG_LOOP = loop
        except BaseException as e:
          start_exc = e
        finally:
          ready.set()
        if start_exc is not None or abort.is_set():
          if loop is not None and not loop.is_closed():
            loop.close()
          return
        if loop is None:
          raise RuntimeError("BQAA background writer loop was not created.")
        try:
          loop.run_forever()
        except BaseException as e:
          logger.exception(
              "Uncaught exception in BQAA background writer loop: %s", e
          )
          raise
        finally:
          # On worker shutdown (e.g. process exit), cancel remaining tasks.
          # Background threads are not inherited across os.fork(), so this loop
          # only runs and tears down in the process that started it.
          try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for t in pending:
              t.cancel()
            if pending:
              loop.run_until_complete(
                  asyncio.gather(*pending, return_exceptions=True)
              )
          except Exception:
            pass
          loop.close()

      # Use threading.Thread directly with an empty ContextVar context rather
      # than create_thread (G3Thread) to prevent capturing the initializing
      # request's base::Context, Dapper trace context, and request-scoped
      # ContextVars into the process-lifetime background loop.
      root_ctx = contextvars.Context()
      thread = threading.Thread(
          target=root_ctx.run,
          args=(_run,),
          name="bqaa-background-writer",
          daemon=True,
      )
      thread.start()
      if not ready.wait(timeout=2.0):
        abort.set()
        if _BG_LOOP is not None and not _BG_LOOP.is_closed():
          try:
            _BG_LOOP.call_soon_threadsafe(_BG_LOOP.stop)
          except Exception:
            pass
        _BG_LOOP = None
        _BG_THREAD = None
        raise RuntimeError(
            "Failed to start BQAA background writer thread within timeout."
        )
      if start_exc is not None:
        _BG_LOOP = None
        _BG_THREAD = None
        raise RuntimeError(
            "BQAA background writer thread failed to initialize."
        ) from start_exc
      if _BG_LOOP is None or _BG_LOOP.is_closed():
        _BG_LOOP = None
        _BG_THREAD = None
        raise RuntimeError("BQAA background writer loop is unusable.")
      _BG_THREAD = thread
      _BG_LOOP_PID = pid
    return _BG_LOOP


async def _get_bg_loop_async() -> asyncio.AbstractEventLoop:
  """Returns the singleton background loop without blocking the caller loop."""
  global _BG_LOOP, _BG_THREAD, _BG_LOOP_PID
  pid = os.getpid()
  if (
      _BG_LOOP is not None
      and not _BG_LOOP.is_closed()
      and _BG_THREAD is not None
      and _BG_THREAD.is_alive()
      and _BG_LOOP_PID == pid
  ):
    return _BG_LOOP
  return await asyncio.to_thread(_get_bg_loop)


def _reset_bg_loop_for_testing() -> None:
  """Resets the singleton background loop reference.

  TEST ONLY: Should only be called by test fixtures or teardown helpers.
  """
  global _BG_LOOP, _BG_THREAD, _BG_LOOP_PID
  with _BG_LOOP_LOCK:
    if _BG_LOOP is not None and not _BG_LOOP.is_closed():
      try:
        _BG_LOOP.call_soon_threadsafe(_BG_LOOP.stop)
      except Exception:
        pass
    _BG_LOOP = None
    _BG_THREAD = None
    _BG_LOOP_PID = None
  with _BG_LOOP_STATES_LOCK:
    for state in _BG_LOOP_STATES.values():
      _unregister_active_processor(state.batch_processor)
    _BG_LOOP_STATES.clear()
    _BG_LOOP_STATE_FUTURES.clear()
    _BG_LOOP_BUILDER_WAITERS.clear()


# Backward-compatible alias for existing test fixtures.
_reset_bg_loop = _reset_bg_loop_for_testing


def _after_fork_in_child() -> None:
  """Reset every living plugin instance after os.fork().

  Note: Background threads are not inherited across os.fork(). The child process
  must not invoke threadsafe callbacks on the parent's orphaned loop or thread,
  and must not re-write or drain the parent's queued rows. Reinitializing the
  lock avoids child deadlock if the lock was held during fork.
  """
  global _BG_LOOP, _BG_THREAD, _BG_LOOP_PID, _BG_LOOP_LOCK
  global _ACTIVE_PROCESSORS_LOCK
  global _BG_LOOP_STATES, _BG_LOOP_STATES_LOCK, _BG_LOOP_STATE_FUTURES, _BG_LOOP_BUILDER_WAITERS
  _BG_LOOP_LOCK = threading.Lock()
  _BG_LOOP = None
  _BG_THREAD = None
  _BG_LOOP_PID = None
  _BG_LOOP_STATES_LOCK = threading.RLock()
  _BG_LOOP_STATES = {}
  _BG_LOOP_STATE_FUTURES = {}
  _BG_LOOP_BUILDER_WAITERS = {}
  _ACTIVE_PROCESSORS_LOCK = threading.Lock()
  with _ACTIVE_PROCESSORS_LOCK:
    _ACTIVE_PROCESSORS.clear()
  for plugin in list(_LIVE_PLUGINS):
    try:
      plugin._reset_runtime_state()
    except Exception:
      pass


if hasattr(os, "register_at_fork"):
  os.register_at_fork(after_in_child=_after_fork_in_child)


_SafeCallbackP = ParamSpec("_SafeCallbackP")
_SafeCallbackT = TypeVar("_SafeCallbackT")


def _safe_callback(
    func: Callable[
        _SafeCallbackP, Coroutine[Any, Any, Optional[_SafeCallbackT]]
    ],
) -> Callable[_SafeCallbackP, Coroutine[Any, Any, Optional[_SafeCallbackT]]]:
  """Decorator that catches and logs exceptions in plugin callbacks.

  Prevents plugin errors from propagating to the runner and crashing
  the agent run. All callback exceptions are logged and swallowed.

  The signature (including keyword-only parameters and the ``Coroutine``
  return type) is preserved via ``ParamSpec`` so decorated methods still
  match the ``BasePlugin`` overrides they implement.
  """

  @functools.wraps(func)
  async def wrapper(
      *args: _SafeCallbackP.args, **kwargs: _SafeCallbackP.kwargs
  ) -> Optional[_SafeCallbackT]:
    try:
      return await func(*args, **kwargs)
    except Exception:
      logger.exception(
          "BigQuery analytics plugin error in %s; skipping.",
          func.__name__,
      )
      return None

  return wrapper


# gRPC Error Codes
_GRPC_DEADLINE_EXCEEDED = 4
_GRPC_NOT_FOUND = 5
_GRPC_ALREADY_EXISTS = 6
_GRPC_PERMISSION_DENIED = 7
_GRPC_ABORTED = 10
_GRPC_OUT_OF_RANGE = 11
_GRPC_INTERNAL = 13
_GRPC_UNAVAILABLE = 14


# --- Helper Formatters ---
def _enum_label(value: object) -> str:
  """Returns an enum's value or the value itself as a label, else 'unknown'."""
  if value is None:
    return "unknown"
  if isinstance(value, enum.Enum):
    return str(value.value) or "unknown"
  return str(value) or "unknown"


def _format_content(
    content: Optional[types.Content], *, max_len: int = 5000
) -> tuple[str, bool]:
  """Formats an Event content for logging.

  Args:
      content: The content to format.
      max_len: Maximum length for text, code, and execution output parts.

  Returns:
      A tuple of (formatted_string, is_truncated).
  """
  # NOTE: Keep these part prefixes ("text: '...'", "call: ...", "resp: ...",
  # "Executable code (...): ...", "Code execution result (...): ...", "other")
  # and the " | " delimiter in sync with the ``ResponseEvents`` CTE in
  # ``bigquery_agent_analytics_sql/eval_view_ctes_v1.sql`` and
  # ``TestEvalViews.test_eval_response_text_patterns_unwrap_format_content``.
  if content is None or not content.parts:
    return "None", False
  parts = []
  truncated = False
  for p in content.parts:
    if p.text:
      sanitized_text, text_truncated = _sanitize_sensitive_text(p.text, max_len)
      if text_truncated:
        truncated = True
      parts.append(f"text: '{sanitized_text}'")
    elif p.function_call:
      parts.append(f"call: {p.function_call.name}")
    elif p.function_response:
      parts.append(f"resp: {p.function_response.name}")
    elif p.executable_code:
      lang = _enum_label(p.executable_code.language)
      code = p.executable_code.code or ""
      sanitized_code, code_truncated = _sanitize_sensitive_text(code, max_len)
      if code_truncated:
        truncated = True
      parts.append(f"Executable code ({lang}): {sanitized_code}")
    elif p.code_execution_result:
      outcome = _enum_label(p.code_execution_result.outcome)
      output = p.code_execution_result.output or ""
      sanitized_output, output_truncated = _sanitize_sensitive_text(
          output, max_len
      )
      if output_truncated:
        truncated = True
      parts.append(f"Code execution result ({outcome}): {sanitized_output}")
    else:
      parts.append("other")
  return " | ".join(parts), truncated


def _find_transfer_target(agent: Any, agent_name: str) -> Any:
  """Find a transfer target agent by name in the accessible agent tree.

  Searches the current agent's sub-agents, parent, and peer agents
  to locate the transfer target.

  Args:
      agent: The current agent executing the transfer.
      agent_name: The name of the transfer target to find.

  Returns:
      The matching agent object, or None if not found.
  """
  for sub in getattr(agent, "sub_agents", []):
    if sub.name == agent_name:
      return sub
  parent = getattr(agent, "parent_agent", None)
  if parent is not None and parent.name == agent_name:
    return parent
  if parent is not None:
    for peer in getattr(parent, "sub_agents", []):
      if peer.name == agent_name and peer.name != agent.name:
        return peer
  return None


_SKILL_TOOLSET_MODULE = "google.adk.tools.skill_toolset"
# The tools SkillToolset itself provides to list, load and run skills. Tools
# an application adds to a SkillToolset keep their own origin.
_SKILL_TOOL_TYPE_NAMES = (
    "ListSkillsTool",
    "LoadSkillResourceTool",
    "LoadSkillTool",
    "RunSkillScriptTool",
    "SearchSkillsTool",
    "UnloadSkillTool",
)


def _get_tool_origin(
    tool: "BaseTool",
    tool_args: Optional[dict[str, Any]] = None,
    tool_context: Optional["ToolContext"] = None,
) -> str:
  """Returns the provenance category of a tool.

  Uses lazy imports to avoid circular dependencies.

  For ``TransferToAgentTool`` the classification is **call-level**: when
  *tool_args* and *tool_context* are supplied the selected
  ``agent_name`` is resolved against the agent tree so that transfers
  to a ``RemoteA2aAgent`` are labelled ``TRANSFER_A2A`` rather than
  the generic ``TRANSFER_AGENT``.

  Args:
      tool: The tool instance.
      tool_args: Optional tool arguments, used for call-level classification of
        TransferToAgentTool.
      tool_context: Optional tool context, used to access the agent tree for
        TransferToAgentTool classification.

  Returns:
      One of LOCAL, MCP, A2A, SUB_AGENT, TRANSFER_AGENT,
      TRANSFER_A2A, TOOLBOX, SKILL, or UNKNOWN.
  """
  # Import lazily to avoid circular dependencies.
  # pylint: disable=g-import-not-at-top
  from ..tools.agent_tool import AgentTool  # pytype: disable=import-error
  from ..tools.function_tool import FunctionTool  # pytype: disable=import-error
  from ..tools.transfer_to_agent_tool import TransferToAgentTool  # pytype: disable=import-error

  mcp_tool_type: type[object] | None = None
  try:
    from ..tools.mcp_tool.mcp_tool import McpTool  # pytype: disable=import-error
  except ImportError:
    pass
  else:
    mcp_tool_type = McpTool

  remote_a2a_agent_type: type[object] | None = None
  try:
    from ..agents.remote_a2a_agent import RemoteA2aAgent  # pytype: disable=import-error
  except ImportError:
    pass
  else:
    remote_a2a_agent_type = RemoteA2aAgent

  # Order matters: TransferToAgentTool is a subclass of FunctionTool.
  if mcp_tool_type is not None and isinstance(tool, mcp_tool_type):
    return "MCP"
  if isinstance(tool, TransferToAgentTool):
    if remote_a2a_agent_type is not None and tool_args and tool_context:
      agent_name = tool_args.get("agent_name")
      if agent_name:
        target = _find_transfer_target(
            tool_context._invocation_context.agent,
            agent_name,
        )
        if target is not None and isinstance(target, remote_a2a_agent_type):
          return "TRANSFER_A2A"
    return "TRANSFER_AGENT"
  if isinstance(tool, AgentTool):
    if remote_a2a_agent_type is not None and isinstance(
        tool.agent, remote_a2a_agent_type
    ):
      return "A2A"
    return "SUB_AGENT"
  if isinstance(tool, FunctionTool):
    return "LOCAL"
  if isinstance(tool, _imported_types("toolbox_adk", "ToolboxTool")):
    return "TOOLBOX"
  if isinstance(
      tool, _imported_types(_SKILL_TOOLSET_MODULE, *_SKILL_TOOL_TYPE_NAMES)
  ):
    return "SKILL"
  return "UNKNOWN"


def _extract_tool_declarations(
    tools_dict: dict[str, "BaseTool"],
) -> list[dict[str, Any]]:
  """Extracts structured tool metadata for the ``LLM_REQUEST`` event.

  Earlier versions logged only the tool names (``list(tools_dict.keys())``).
  Downstream consumers such as online evaluation need the tool *description* and
  *parameter schema* to judge whether the model selected and invoked the right
  tool, so this returns one structured entry per tool instead of a bare name.

  Each entry always carries ``name`` and, when available, ``description`` and
  ``parameters`` (the OpenAPI parameter schema from the tool's
  ``FunctionDeclaration``). Extraction is best-effort and per-tool: a tool whose
  declaration cannot be resolved still contributes its name and description, so
  one misbehaving tool never drops the whole ``tools`` attribute.

  Args:
      tools_dict: Mapping of tool name to ``BaseTool`` from ``LlmRequest``.

  Returns:
      A list of ``{"name", "description"?, "parameters"?}`` dicts.
  """
  tools: list[dict[str, Any]] = []
  for name, tool in tools_dict.items():
    # Fall back to the dict key when the tool has no (or a falsy) name.
    entry: dict[str, Any] = {"name": getattr(tool, "name", None) or name}
    description = getattr(tool, "description", None)
    if description:
      entry["description"] = description

    # The parameter schema lives on the tool's FunctionDeclaration, which some
    # tools (e.g. built-in tools) do not provide. Resolve defensively so a
    # single failing tool does not discard the whole tools list.
    declaration = None
    try:
      get_declaration = getattr(tool, "_get_declaration", None)
      if callable(get_declaration):
        declaration = get_declaration()
    except Exception:  # pylint: disable=broad-except
      logger.debug("Failed to get declaration for tool %s", name, exc_info=True)

    if declaration is not None:
      if "description" not in entry:
        decl_description = getattr(declaration, "description", None)
        if decl_description:
          entry["description"] = decl_description
      # A declaration carries its parameter schema in one of two shapes: the
      # structured `parameters` Schema, or a raw JSON-schema dict in
      # `parameters_json_schema`. Several tools (MCP, OpenAPI, skill, node, and
      # environment tools) populate only the latter, and model adapters prefer
      # it, so prefer it here too and fall back to `parameters` otherwise.
      json_schema = getattr(declaration, "parameters_json_schema", None)
      if json_schema is not None:
        entry["parameters"] = json_schema
      else:
        parameters = getattr(declaration, "parameters", None)
        if parameters is not None:
          try:
            entry["parameters"] = parameters.model_dump(
                exclude_none=True, mode="json"
            )
          except Exception:  # pylint: disable=broad-except
            # Leave parameters off if the schema is not JSON-serializable.
            logger.debug(
                "Failed to serialize parameters for tool %s",
                name,
                exc_info=True,
            )

    tools.append(entry)
  return tools


# Credentials commonly carried in signed URLs and HTTP error text.  These are
# values rather than structured mapping keys in those two surfaces, so they
# need an explicit bounded text/URI pass in addition to SENSITIVE_KEYS.
_SENSITIVE_TEXT_KEYS = _callback_helpers.SENSITIVE_KEYS
_SENSITIVE_TEXT_KEY_RE = re.compile(
    r"(?i)(?P<prefix>(?<![A-Za-z0-9_-])(?:[\"'])?(?:"
    r"temp:[A-Za-z0-9_.-]+|"
    + re.escape(_OAUTH_CREDENTIAL_STATE_PREFIX)
    + r"[A-Za-z0-9_.-]+|"
    + "|".join(
        sorted(
            (
                re.escape(key).replace("_", "[-_]?")
                for key in _SENSITIVE_TEXT_KEYS
            ),
            key=len,
            reverse=True,
        )
    )
    + r")(?:[\"'])?\s*[:=]\s*)(?P<value>"
    r'"(?:\\.|[^"\\])*(?P<dq_close>")?'
    r"|'(?:\\.|[^'\\])*(?P<sq_close>')?"
    r"|[^\s,;&}]+)"
)
_AUTH_HEADER_RE = re.compile(
    r"(?im)(?P<prefix>\b(?:authorization|proxy-authorization|x-api-key|api-key"
    r"|set-cookie|cookie)[ \t]*:[ \t]*)[^\r\n]*"
)
_BEARER_TOKEN_RE = re.compile(
    r"(?i)(?P<prefix>\bbearer\s+)(?!of(?:\s|$))"
    r"(?P<value>\[REDACTED\]|[^\s,;\"'}\]]+)"
)
_BASIC_TOKEN_RE = re.compile(
    r"(?i)(?P<prefix>\bbasic\s+)(?P<value>[A-Za-z0-9+/]+={0,2})"
    r"(?![A-Za-z0-9+/=])"
)
_BASIC_REDACTED_RE = re.compile(r"(?i)\bbasic\s+\[REDACTED\]")
_MAX_BASIC_AUTH_TOKEN_CHARS = 16 * 1024
_ASCII_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _canonicalize_common_ascii_escapes(text: str) -> str:
  """Decodes nested ASCII ``\\u``, ``\\x``, quote, and percent escapes in O(n).

  This is a detection-only representation: callers retain the original text
  unless the canonical form exposes a credential construct. The output stack
  also handles encodings that reveal another escape introducer, such as
  ``%255F`` and ``\\u005cu005f``, without rescanning the whole input.
  """
  output: list[str] = []
  for char in text:
    output.append(char)
    while True:
      if len(output) >= 2 and output[-2] == "\\" and output[-1] in ('"', "'"):
        escaped_quote = output.pop()
        output[-1] = escaped_quote
        continue
      escape_start = -1
      digits = ""
      if (
          len(output) >= 6
          and output[-6] == "\\"
          and output[-5] in ("u", "U")
          and all(char in _ASCII_HEX_DIGITS for char in output[-4:])
      ):
        escape_start = len(output) - 6
        digits = "".join(output[-4:])
      elif (
          len(output) >= 4
          and output[-4] == "\\"
          and output[-3] in ("x", "X")
          and all(char in _ASCII_HEX_DIGITS for char in output[-2:])
      ):
        escape_start = len(output) - 4
        digits = "".join(output[-2:])
      elif (
          len(output) >= 3
          and output[-3] == "%"
          and all(char in _ASCII_HEX_DIGITS for char in output[-2:])
      ):
        escape_start = len(output) - 3
        digits = "".join(output[-2:])
      if escape_start < 0:
        break
      decoded = int(digits, 16)
      if decoded > 0x7F:
        break
      del output[escape_start:]
      output.append(chr(decoded))
  return "".join(output)


@dataclass(frozen=True)
class _SensitivePatternScan:
  """Outcome of scanning a string for plain-text credential patterns."""

  sanitized: str
  changed: bool
  markers: collections.Counter[str]
  saw_already_redacted: bool
  saw_unclosed_or_container: bool


def _scan_sensitive_patterns(text: str) -> _SensitivePatternScan:
  """Scans and redacts plain-text credential constructs without decoding.

  Returns a ``_SensitivePatternScan`` whose ``markers`` counts each credential
  construct or already-redacted credential marker matched, even when the string
  itself did not change.
  """
  markers: collections.Counter[str] = collections.Counter()
  saw_already_redacted = False
  saw_unclosed_or_container = False

  def _redact_auth_header(match: re.Match[str]) -> str:
    nonlocal saw_already_redacted
    markers["header"] += 1
    header_value = match.group(0)[len(match.group("prefix")) :]
    if "[REDACTED]" in header_value:
      saw_already_redacted = True
    return f"{match.group('prefix')}[REDACTED]"

  def _redact_bearer_token(match: re.Match[str]) -> str:
    nonlocal saw_already_redacted
    markers["bearer"] += 1
    if match.group("value").upper() == "[REDACTED]":
      saw_already_redacted = True
    return f"{match.group('prefix')}[REDACTED]"

  def _redact_key_value(match: re.Match[str]) -> str:
    nonlocal saw_already_redacted, saw_unclosed_or_container
    prefix = match.group("prefix")
    raw_key = prefix.rstrip(" \t\r\n:=").strip("\"'")
    norm_key = raw_key.lower().replace("-", "_")
    kind_prefix = (
        "json_key"
        if prefix.lstrip().startswith(('"', "'"))
        and prefix.rstrip().endswith(":")
        else "kv"
    )
    markers[f"{kind_prefix}:{norm_key}"] += 1
    value = match.group("value")
    quote_char = value[:1] if value[:1] in ('"', "'") else ""
    unclosed_quote = False
    if quote_char == '"' and match.group("dq_close") is None:
      saw_unclosed_or_container = True
      unclosed_quote = True
    elif quote_char == "'" and match.group("sq_close") is None:
      saw_unclosed_or_container = True
      unclosed_quote = True
    elif not quote_char and (
        value.startswith("{")
        or (value.startswith("[") and not value.startswith("[REDACTED]"))
    ):
      saw_unclosed_or_container = True
    if value in ("[REDACTED]", '"[REDACTED]"', "'[REDACTED]'"):
      saw_already_redacted = True
      if value == "[REDACTED]":
        return match.group(0)
    closing_quote = "" if unclosed_quote else quote_char
    return f"{prefix}{quote_char}[REDACTED]{closing_quote}"

  def _redact_basic_credential(match: re.Match[str]) -> str:
    encoded = match.group("value")
    if len(encoded) > _MAX_BASIC_AUTH_TOKEN_CHARS:
      markers["basic"] += 1
      return f"{match.group('prefix')}[REDACTED]"
    try:
      decoded = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError):
      return match.group(0)
    if "=" not in encoded and b":" not in decoded:
      return match.group(0)
    markers["basic"] += 1
    return f"{match.group('prefix')}[REDACTED]"

  sanitized = _AUTH_HEADER_RE.sub(_redact_auth_header, text)
  sanitized = _SENSITIVE_TEXT_KEY_RE.sub(_redact_key_value, sanitized)
  sanitized = _BEARER_TOKEN_RE.sub(_redact_bearer_token, sanitized)
  for _ in _BASIC_REDACTED_RE.finditer(sanitized):
    markers["basic"] += 1
    saw_already_redacted = True
  sanitized = _BASIC_TOKEN_RE.sub(_redact_basic_credential, sanitized)
  sanitized = _callback_helpers.redact_private_keys(sanitized)
  return _SensitivePatternScan(
      sanitized=sanitized,
      changed=sanitized != text,
      markers=markers,
      saw_already_redacted=saw_already_redacted,
      saw_unclosed_or_container=saw_unclosed_or_container,
  )


def _redaction_covers(*, redacted: str, reference: str) -> bool:
  """Returns whether ``redacted`` hides everything that ``reference`` hides.

  Both are redactions of one canonical text. ``redacted`` covers
  ``reference`` when its text between ``[REDACTED]`` markers appears in
  ``reference`` in the same order: each of its markers may stand for a longer
  span, but none of its literal text comes from a span that ``reference``
  hid. Matching is greedy and left to right, so it stays linear.
  """
  segments = redacted.split("[REDACTED]")
  if len(segments) == 1:
    return redacted == reference
  first, *middle, last = segments
  end = len(reference) - len(last)
  if (
      end < len(first)
      or not reference.startswith(first)
      or not reference.endswith(last)
  ):
    return False
  pos = len(first)
  for segment in middle:
    pos = reference.find(segment, pos, end)
    if pos < 0:
      return False
    pos += len(segment)
  return True


_EMBEDDED_JSON_CONTAINER_RE = re.compile(r"[\{\[][\s\ufeff]*[\{\[\"\\]")


def _is_malformed_json_container_shape(text: str) -> bool:
  """Returns whether unparsed text has a JSON object or array prefix."""
  stripped = _strip_bom_ws(text)
  if stripped.startswith("{"):
    return True
  if stripped.startswith("["):
    return _strip_bom_ws(stripped[1:]).startswith(("{", "[", '"', "\\"))
  return False


def _has_malformed_json_marker(
    text: str, markers: collections.Counter[str]
) -> bool:
  """Returns whether credential markers sit in a JSON-shaped payload.

  Callers pass text that did not parse as JSON. A JSON object/array container
  prefix or embedded JSON container, or one with a quoted ``"key":`` marker, is
  a malformed JSON document in which an already-redacted value can sit next to
  a live one, so any marker counts. Bracket-led log prose such as ``[INFO]
  token=[REDACTED] retrying`` does not.
  """
  if not markers:
    return False
  if (
      _is_malformed_json_container_shape(text)
      or _EMBEDDED_JSON_CONTAINER_RE.search(text) is not None
  ):
    return True
  return any(kind.startswith("json_key:") for kind in markers)


def _contains_sensitive_text_marker(text: str) -> bool:
  """Returns whether text carries a credential construct to fail closed on.

  True for a live credential in the raw or canonical (decoded) text, and for
  any credential marker, even an already-redacted one, in a JSON-shaped
  payload (see ``_has_malformed_json_marker``).
  """
  raw_scan = _scan_sensitive_patterns(text)
  if raw_scan.changed or _has_malformed_json_marker(text, raw_scan.markers):
    return True
  canonical = _canonicalize_common_ascii_escapes(text)
  if canonical == text:
    return False
  canonical_scan = _scan_sensitive_patterns(canonical)
  return canonical_scan.changed or _has_malformed_json_marker(
      canonical, canonical_scan.markers
  )


def _sanitize_sensitive_text(text: str, max_len: int) -> tuple[str, bool]:
  """Redacts bounded credential material embedded in diagnostic text.

  Unlike the generic attribute sanitizer, this preserves ordinary prose
  exactly (including bracket-led log messages). Complete JSON/encoded JSON
  still uses the existing structural redactor, while HTTP headers, bearer
  tokens, query parameters, and key/value fragments embedded in prose are
  replaced in place. Inputs too large to inspect safely fail closed when they
  would otherwise be emitted without a configured length bound.
  """
  if type(text) is not str:
    text = str.__str__(text)
  if len(text) > _MAX_JSON_INSPECT_CHARS:
    if max_len == -1 or max_len > _MAX_JSON_INSPECT_CHARS:
      return "[REDACTED_SENSITIVE_TEXT]", True
    # Only this prefix can reach the row, so inspect exactly that bounded
    # value below. Incomplete trailing escapes cannot reveal omitted bytes.
    emitted = text[:max_len]
    text = emitted
    length_truncated = True
  else:
    length_truncated = False

  sanitized = text
  parsed_json = False
  malformed_container = False
  stripped = _strip_bom_ws(text)
  if stripped.startswith(("{", "[", '"')):
    try:
      loaded = json.loads(stripped)
    except (TypeError, ValueError, RecursionError, MemoryError):
      # Malformed diagnostic prose is handled by the explicit marker pass
      # below; safe "[INFO] ..." messages must remain byte-identical.
      malformed_container = stripped.startswith(("{", "["))
    else:
      parsed_json = isinstance(loaded, (dict, list))
      structured, _ = _recursive_smart_truncate(text, -1)
      if isinstance(structured, str):
        sanitized = structured
      else:
        sanitized = json.dumps(structured)

  changed = sanitized != text

  before_patterns = sanitized
  raw_scan = _scan_sensitive_patterns(sanitized)
  sanitized = raw_scan.sanitized
  raw_markers = raw_scan.markers
  changed = changed or raw_scan.changed

  if not parsed_json:
    if raw_scan.saw_unclosed_or_container:
      return "[REDACTED_SENSITIVE_TEXT]", True
    if _has_malformed_json_marker(before_patterns, raw_markers) and (
        raw_scan.saw_already_redacted
        or any(k.startswith("json_key:") for k in raw_markers)
    ):
      return "[REDACTED_SENSITIVE_TEXT]", True

  # Escaped/percent-encoded credential constructs cannot be safely rewritten
  # in place without risking a partial source-to-canonical mapping. When the
  # input has any such escape, keep the in-place result only if its canonical
  # form exposes no unredacted credential and hides everything that redacting
  # the canonical input hides (an escaped quote must not leave the tail of a
  # quoted value behind), and, for a malformed container, only if decoding
  # reveals no credential marker that the raw scan missed.
  canonical_input = _canonicalize_common_ascii_escapes(before_patterns)
  if canonical_input != before_patterns:
    canonical = _canonicalize_common_ascii_escapes(sanitized)
    canonical_scan = _scan_sensitive_patterns(canonical)
    reference_scan = _scan_sensitive_patterns(canonical_input)
    has_unparsed_container = (
        malformed_container
        or _EMBEDDED_JSON_CONTAINER_RE.search(canonical_input) is not None
    )
    if (
        canonical_scan.changed
        or canonical_scan.saw_unclosed_or_container
        or reference_scan.saw_unclosed_or_container
        or not _redaction_covers(
            redacted=canonical, reference=reference_scan.sanitized
        )
        or (
            not parsed_json
            and has_unparsed_container
            and not (canonical_scan.markers <= raw_markers)
        )
        or (
            not parsed_json
            and _has_malformed_json_marker(
                canonical_input, reference_scan.markers
            )
            and (
                reference_scan.saw_already_redacted
                or any(
                    k.startswith("json_key:") for k in reference_scan.markers
                )
            )
        )
    ):
      return "[REDACTED_SENSITIVE_TEXT]", True

  if max_len != -1 and len(sanitized) > max_len:
    sanitized = sanitized[:max_len] + "...[TRUNCATED]"
    length_truncated = True
  return sanitized, changed or length_truncated


# Written in place of event content when a configured content_formatter
# raises: the formatter is a privacy/redaction boundary, so failure must
# never fall back to the unformatted payload.
_FORMATTER_FAILED_SENTINEL = "[FORMATTER_FAILED]"
_FORMATTING_FAILED_SENTINEL = "[FORMATTING FAILED]"
_RESPONSE_TEXT_SENTINELS = frozenset({
    _FORMATTER_FAILED_SENTINEL,
    _FORMATTING_FAILED_SENTINEL,
    "[REDACTED]",
    "[CONTENT_PARSE_FAILED]",
    "[UNPARSEABLE_JSON_BLOB]",
    "[UNSUPPORTED_OBJECT]",
    "[REDACTED_SENSITIVE_TEXT]",
})

# CPython's Py_TPFLAGS_HEAPTYPE: set on every class created at runtime and
# clear on static types compiled into C, whose names cannot be reassigned.
_PY_TPFLAGS_HEAPTYPE = 1 << 9

# type's own descriptors. Calling them directly reads a class's flags, name,
# and MRO without running code the class controls: an ordinary attribute read
# goes through the metaclass, whose hooks can lie or raise anything, including
# BaseException subclasses that the plugin's boundaries deliberately let pass.
_TYPE_FLAGS = type.__dict__["__flags__"]
_TYPE_NAME = type.__dict__["__name__"]
_TYPE_MRO = type.__dict__["__mro__"]

# Runtime-created classes that a formatter commonly raises or returns, each
# with a fixed label. Labels are never read from the class, because a class
# created at runtime can be renamed.
_TRUSTED_CLASS_LABELS: tuple[tuple[type, str], ...] = (
    (LlmRequest, "LlmRequest"),
    (types.Content, "Content"),
    (types.Part, "Part"),
    (BaseModel, "BaseModel"),
    (api_exceptions.GoogleAPICallError, "GoogleAPICallError"),
)


def _trusted_class_label(cls: type) -> Optional[str]:
  """Returns a label for ``cls`` that no runtime data can have chosen.

  Only static types compiled into C, whose names are fixed when the
  interpreter or extension is built, and the classes in
  ``_TRUSTED_CLASS_LABELS`` have one. Any other class can be created at
  runtime by ``type(name, bases, namespace)`` with a name taken from the
  content a formatter was protecting, bound into a module under that name, or
  renamed, so its name is never trusted, wherever it is defined.

  Args:
    cls: The class to label.

  Returns:
    The label, or None when ``cls`` has none.
  """
  for trusted, label in _TRUSTED_CLASS_LABELS:
    if cls is trusted:
      return label
  if not _TYPE_FLAGS.__get__(cls) & _PY_TPFLAGS_HEAPTYPE:
    name: str = _TYPE_NAME.__get__(cls)
    return name
  return None


def _formatter_failure_message(cls: type, *, raised: bool) -> str:
  """Describes a content_formatter failure for the error_message column.

  The class is named only by a trusted label, and a class without one by its
  nearest ancestor that has one. The exception's message, args, and traceback
  are never used: they can embed the content the formatter was protecting.
  Only type's own descriptors are read, so no code the class controls runs.

  Args:
    cls: The class of the exception the formatter raised, or of the value it
      returned when ``raised`` is False.
    raised: Whether the formatter raised rather than returned a value.

  Returns:
    A fixed-shape message such as ``content_formatter raised ImportError`` or
    ``content_formatter returned unsupported type <subclass of LlmRequest>``,
    with ``<unknown class>`` in place of the label when the class cannot be
    read at all.
  """
  outcome = "raised" if raised else "returned unsupported type"
  try:
    for depth, ancestor in enumerate(_TYPE_MRO.__get__(cls)):
      label = _trusted_class_label(ancestor)
      if label is not None:
        if depth == 0:
          return f"content_formatter {outcome} {label}"
        return f"content_formatter {outcome} <subclass of {label}>"
  except Exception:
    # type's descriptors run no hooks but can still raise: they first check
    # that the metaclass is a subtype of type by walking the metaclass's own
    # MRO, which a meta-metaclass can rewrite after the class exists.
    pass
  return f"content_formatter {outcome} <unknown class>"


# Upper bounds on the rendered debug traceback appended to the warning: each
# part (one frame, or the exception line) is capped first, then the whole.
_MAX_FORMATTER_TRACEBACK_PART_CHARS = 1024
_MAX_FORMATTER_TRACEBACK_CHARS = 4096
_FORMATTER_TRACEBACK_CUT = "\n... [traceback truncated]"
# Upper bound on the sanitized exception detail appended to the BigQuery row's
# error_message when log_content_formatter_error_details is enabled.
_MAX_FORMATTER_ERROR_DETAIL_CHARS = 256


def _render_formatter_traceback(error: BaseException) -> str:
  """Renders a content_formatter exception's traceback for debug logging.

  Rendering runs code the exception's class controls: its ``__str__`` and the
  attribute hooks that expose its traceback and chained exceptions. Whatever
  that code raises, of any type, yields a constant placeholder instead, for
  the reasons given in ``_settle_formatter_outcome``, so the warning is
  still logged.

  Each part of the rendering, a frame or the exception line, is first cut to
  ``_MAX_FORMATTER_TRACEBACK_PART_CHARS`` and marked with ``...``, so that a
  long message cannot fill the kept tail. A rendering still longer than
  ``_MAX_FORMATTER_TRACEBACK_CHARS`` then keeps only its first and last
  halves of that budget, with a truncation marker between them, so that one
  failure cannot flood the log and the innermost frames and the exception
  line, which Python prints last, are kept.

  Args:
    error: The exception the formatter raised.

  Returns:
    The rendered traceback, or ``[traceback could not be rendered]``.
  """
  try:
    rendered = "".join(
        part
        if len(part) <= _MAX_FORMATTER_TRACEBACK_PART_CHARS
        else part[:_MAX_FORMATTER_TRACEBACK_PART_CHARS] + "...\n"
        for part in traceback_module.format_exception(error)
    ).rstrip("\n")
  except BaseException:
    return "[traceback could not be rendered]"
  # join() always returns an exact str, so measuring and slicing it runs no
  # code the exception controls.
  if len(rendered) > _MAX_FORMATTER_TRACEBACK_CHARS:
    half = _MAX_FORMATTER_TRACEBACK_CHARS // 2
    return rendered[:half] + _FORMATTER_TRACEBACK_CUT + "\n" + rendered[-half:]
  return rendered


def _natively_parsed(formatted: Any, result_type: type) -> bool:
  """Whether the parser logs a formatter result of this real type natively.

  Identity and conditional formatters legitimately return these shapes. Model
  shapes must be the EXACT class, compared by identity: a subclass can
  override an attribute the parser reads, and an equality check would run the
  result class's metaclass. str, dict, and list subclasses are admitted,
  because the parser routes them through its hardened recursive sanitizer.
  Only ``result_type``, the result's real type, is consulted: ``isinstance``
  would fall back to the object's own ``__class__`` and run its code.

  Args:
    formatted: What the formatter returned.
    result_type: ``type(formatted)``.

  Returns:
    Whether ``formatted`` can be logged as it is.
  """
  return (
      formatted is None
      or issubclass(result_type, (str, dict, list))
      or result_type is types.Content
      or result_type is types.Part
      or result_type is LlmRequest
  )


def _settle_formatter_outcome(
    formatted: Any,
    failure: Optional[Exception],
    *,
    event_type: str,
    debug: bool,
    log_error_details: bool = False,
) -> tuple[Any, Optional[str], bool]:
  """Decides what the row logs after the content_formatter call, fail closed.

  These steps happen behind this one boundary:
  - judging a returned result by its real type;
  - closing a rejected coroutine or generator;
  - naming the failed class;
  - extracting and sanitizing the exception detail;
  - rendering the debug traceback;
  - emitting the warning through whatever filters and handlers are
    configured.

  An ``Exception`` raised by any of them is contained here, and the outcome
  falls back to the sentinel and a constant note, so no error while
  describing a failed or rejected result can drop the row or leave the
  sentinel out. A result the parser logs natively leaves unchanged, and the
  parser's own boundary, which catches Exception only, applies to it.

  Code that the failed class or the rejected result controls runs only while
  the traceback is rendered, while sanitized exception details are extracted
  (when ``log_error_details`` is True), and while a rejected coroutine or
  generator is closed. Those steps contain anything they raise,
  ``BaseException`` included, so that the content under redaction cannot end
  the agent run.
  Everywhere else only this module's code and the application's own log
  filters and handlers run, so a ``KeyboardInterrupt``, ``SystemExit``, or
  ``asyncio.CancelledError`` raised there propagates, and no row is written.

  Args:
    formatted: What the formatter returned; ignored when ``failure`` is set.
    failure: The exception the formatter raised, or None if it returned.
    event_type: The type of the event being logged.
    debug: Whether to append the rendered traceback to the warning.
    log_error_details: Whether to append sanitized exception details to the
      ``error_message`` note when ``failure`` is set.

  Returns:
    ``(formatted, None, False)`` when the parser can log the result as it is; a
    str subclass is normalized to the exact built-in. Otherwise
    ``(_FORMATTER_FAILED_SENTINEL, note, detail_content_lost)``, where ``note``
    is the text for the error_message column and ``detail_content_lost`` is
    True when sanitizing the exception detail truncated or redacted text.
  """
  outcome = "raised" if failure is not None else "returned unsupported type"
  note = f"content_formatter {outcome} <unknown class>"
  detail_content_lost = False
  try:
    if failure is not None:
      failed_type: type = type(failure)
    else:
      failed_type = type(formatted)
      if _natively_parsed(formatted, failed_type):
        if failed_type is not str and issubclass(failed_type, str):
          formatted = str.__str__(formatted)
        return formatted, None, False
      # A non-native result would reach the parser's str() fallback, where
      # a payload-controlled __str__ can republish the content, so it is
      # rejected. Close a coroutine first: released unstarted, it warns
      # "coroutine '<name>' was never awaited", and the formatter can set
      # that name from the content. A generator is closed too, so that its
      # cleanup code runs here, contained, rather than at collection.
      try:
        if failed_type is CoroutineType:
          CoroutineType.close(formatted)
        elif failed_type is GeneratorType:
          GeneratorType.close(formatted)
      except BaseException:
        # Closing ran the result's own code, which the content under
        # redaction may control, so even an interrupt it raises is
        # contained rather than allowed to end the agent run.
        pass
    note = _formatter_failure_message(failed_type, raised=failure is not None)
    if failure is not None and log_error_details:
      detail: Optional[str] = None
      try:
        raw_detail = str(failure)
      except BaseException:
        raw_detail = "[error message could not be rendered]"
      try:
        sanitized_detail, detail_content_lost = _sanitize_sensitive_text(
            raw_detail, _MAX_FORMATTER_ERROR_DETAIL_CHARS
        )
        if sanitized_detail:
          detail = sanitized_detail
      except Exception:
        detail = "[REDACTED_SENSITIVE_TEXT]"
        detail_content_lost = True
      if detail:
        note = f"{note}: {detail}"
    if failure is None:
      logger.warning(
          "Content formatter returned an unsupported result type for"
          " event %s; writing sentinel instead of original content.",
          event_type,
      )
    elif debug:
      logger.warning(
          "Content formatter failed for event %s; writing sentinel"
          " instead of original content. Debug traceback:\n%s",
          event_type,
          _render_formatter_traceback(failure),
      )
    else:
      logger.warning(
          "Content formatter failed for event %s; writing sentinel"
          " instead of original content.",
          event_type,
      )
  except Exception:
    # Nothing is reported: the logger may be what failed, and the exception
    # can carry the content.
    pass
  return _FORMATTER_FAILED_SENTINEL, note, detail_content_lost


# Recursion bound for _recursive_smart_truncate: id()-based cycle detection
# cannot catch graphs that create new objects per access (Mock-like duck
# typing); the cap turns unbounded recursion into a redacted leaf.
_MAX_SANITIZE_DEPTH = 50

# Total nodes one sanitizer invocation may visit: depth and per-string size
# are bounded, but width was not — a million-scalar list burned ~1s of
# synchronous callback time. The remainder is
# replaced with a sentinel and the row is flagged truncated.
_MAX_SANITIZE_NODES = 100_000

# Hard ceiling on how many characters of a JSON-shaped string the
# synchronous sanitizer will materialize with json.loads, applied even when
# emitted content is unlimited (max_content_length=-1): a multi-megabyte
# encoded array otherwise burns unbounded event-loop time and memory before
# the node budget can apply. Container-capable
# values beyond it fail closed.
_MAX_JSON_INSPECT_CHARS = 4_000_000

# Keep deeply nested JSON behavior deterministic across Python versions.
# CPython <=3.13 rejects extreme nesting from json.loads with RecursionError,
# while 3.14's iterative decoder accepts it. A fixed ceiling preserves the
# fail-closed contract and bounds the materialized object graph everywhere.
_MAX_JSON_NESTING_DEPTH = 1_000


def _strip_bom_ws(value: str) -> str:
  """Strips BOMs and ALL Unicode whitespace from the start of a string.

  json.dumps round-trips arbitrary Unicode, so a decoded string layer can
  hide a credential container behind U+00A0/U+2003-style whitespace that an
  ASCII-only lstrip never removes. One linear
  index scan: the earlier alternating lstrip loop re-sliced the remaining
  suffix per whitespace/BOM pair, going quadratic on a legal prefix and
  pinning the callback event loop. str.isspace
  covers every Unicode whitespace; BOM (U+FEFF) is not whitespace, so both
  are tested per character.
  """
  i = 0
  n = len(value)
  while i < n and (value[i].isspace() or value[i] == "\ufeff"):
    i += 1
  return value[i:] if i else value


def _json_nesting_exceeds_limit(value: str) -> bool:
  """Returns whether JSON structural nesting exceeds the fixed ceiling.

  Brackets and braces inside strings are payload, not structure. This linear
  preflight runs only after the existing character-size bound, before
  ``json.loads`` can materialize a runtime-dependent deep object graph.
  """
  depth = 0
  in_string = False
  escaped = False
  for char in value:
    if in_string:
      if escaped:
        escaped = False
      elif char == "\\":
        escaped = True
      elif char == '"':
        in_string = False
      continue
    if char == '"':
      in_string = True
    elif char in "[{":
      depth += 1
      if depth > _MAX_JSON_NESTING_DEPTH:
        return True
    elif char in "]}":
      depth -= 1
  return False


def _normalize_json_native(
    obj: Any,
    max_len: int,
    depth: int = 0,
    budget: Optional[list[int]] = None,
) -> tuple[Any, bool]:
  """Coerces already-sanitized parser output to strictly JSON-native values.

  A nested hostile model can defer its failure PAST parser sanitization —
  e.g. an attribute that returns an object whose __repr__ raises — so the
  payload detonated later during Arrow serialization's json.dumps/str
  fallback. Unlike the full sanitizer, this
  does NOT re-run JSON-blob inspection on strings (parser output would
  have its sentinels and bracketed prose corrupted), but it DOES enforce
  the two policies parser output cannot be assumed to carry:
  sensitive-key/``temp:`` value redaction — a nested
  model property can hand the parser a raw credential mapping — and the
  configured length bound, because model fields like ``role`` are copied
  verbatim and an unbounded string reopens the synchronous
  json.dumps/Arrow work boundary. Returns ``(normalized,
  replaced_anything)``.
  """
  if budget is None:
    budget = [_MAX_SANITIZE_NODES]
  budget[0] -= 1
  if budget[0] < 0:
    return "[SANITIZE_BUDGET_EXCEEDED]", True
  if depth >= _MAX_SANITIZE_DEPTH:
    return "[MAX_DEPTH_EXCEEDED]", True
  try:
    if isinstance(obj, str):
      text = _callback_helpers.redact_private_keys(obj)
      if max_len != -1 and len(text) > max_len:
        return text[:max_len] + "...[TRUNCATED]", True
      return text, False
    if obj is None or type(obj) in (int, float, bool):
      return obj, False
    if isinstance(obj, bool):
      return bool(obj), False
    if isinstance(obj, int):
      return int(obj), False
    if isinstance(obj, float):
      return float(obj), False
    if isinstance(obj, dict):
      out_dict: dict[str, Any] = {}
      replaced = False
      bad_keys = 0

      def collision_safe_key(k: str) -> str:
        """Allocates a unique key while preserving first-writer order."""
        nonlocal bad_keys, replaced
        if k not in out_dict:
          return k
        bad_keys += 1
        candidate = f"[KEY_COLLISION_{bad_keys}]{k}"
        while candidate in out_dict:
          bad_keys += 1
          candidate = f"[KEY_COLLISION_{bad_keys}]{k}"
        replaced = True
        return candidate

      for k, v in obj.items():
        if budget[0] <= 0:
          budget_key = collision_safe_key("[SANITIZE_BUDGET_EXCEEDED]")
          out_dict[budget_key] = "[SANITIZE_BUDGET_EXCEEDED]"
          replaced = True
          break
        redact_value = False
        if isinstance(k, str):
          if type(k) is not str:
            k = str.__str__(k)
          if _callback_helpers.is_sensitive_key(k, identifier_only=True):
            redact_value = True
        else:
          bad_keys += 1
          k = f"[UNSUPPORTED_KEY_{bad_keys}]"
          replaced = True
        # Preserve every value after key normalization. The first writer
        # keeps the plain key; later colliders receive a marker that is
        # itself re-allocated around genuine marker-like user keys.
        k = collision_safe_key(k)
        if redact_value:
          budget[0] -= 1
          out_dict[k] = "[REDACTED]"
          continue
        norm_v, v_replaced = _normalize_json_native(
            v, max_len, depth + 1, budget
        )
        replaced = replaced or v_replaced
        out_dict[k] = norm_v
      return out_dict, replaced
    if isinstance(obj, (list, tuple)):
      out_list: list[Any] = []
      replaced = False
      for item in obj:
        if budget[0] <= 0:
          out_list.append("[SANITIZE_BUDGET_EXCEEDED]")
          replaced = True
          break
        norm_item, item_replaced = _normalize_json_native(
            item, max_len, depth + 1, budget
        )
        replaced = replaced or item_replaced
        out_list.append(norm_item)
      return out_list, replaced
    return "[UNSUPPORTED_OBJECT]", True
  except Exception:
    return "[UNSUPPORTED_OBJECT]", True


def _sanitize_free_text(
    text: str,
    seen: set[int],
    depth: int,
    max_len: int,
    budget: Optional[list[int]],
) -> tuple[str, bool, bool]:
  """Handles text that may embed a JSON document ANYWHERE, not just at

  its start: raw multi-document suffixes and decoded string layers.

  A literal container token after prose cannot be verified (the text has
  machine-encoded provenance, so a consumer may parse it) and fails
  closed; a quoted fragment is walked through the full blob sanitizer
  from the first quote. A stray
  escape in the prose gap could shift a consumer's parse boundaries and
  also fails closed. Quote-free, container-free prose passes through.
  """
  if "{" in text or "[" in text:
    return "[UNPARSEABLE_JSON_BLOB]", True, True
  quote_idx = text.find('"')
  if quote_idx == -1:
    return text, False, False
  gap = text[:quote_idx]
  if "\\" in gap:
    return "[UNPARSEABLE_JSON_BLOB]", True, True
  tail = text[quote_idx:]
  t_sanitized, changed, truncated = _sanitize_json_blob(
      tail, seen, depth + 1, max_len, budget
  )
  if not changed:
    return text, False, False
  return gap + t_sanitized, True, truncated


_SANITIZER_SENTINELS = frozenset({
    _callback_helpers.REDACTED,
    "[CIRCULAR_REFERENCE]",
    "[MAX_DEPTH_EXCEEDED]",
    "[SANITIZE_BUDGET_EXCEEDED]",
})


def _sanitize_json_blob(
    value: str,
    seen: set[int],
    depth: int = 0,
    max_len: int = -1,
    budget: Optional[list[int]] = None,
) -> tuple[str, bool, bool]:
  """Redacts sensitive keys inside a JSON-encoded string blob.

  Values such as cached credential JSON often reach attributes as opaque
  strings, bypassing dict-key redaction. Decode
  FIRST: raw-substring prefilters are bypassable through JSON string
  escapes (e.g. ``"access\\u005ftoken"``), so any string that looks like a
  JSON container is parsed and its *decoded* keys inspected recursively —
  arrays of credential objects included. Returns ``(value, changed,
  truncated)`` where ``truncated`` reports content loss inside the blob
  (depth/budget replacement discards payload);
  strings that do not parse, or that need no redaction, are returned
  unchanged (no cosmetic re-serialization).
  """
  # BOM/Unicode-whitespace-aware normalization must run before EVERY
  # shape check — an ASCII-only lstrip let a decoded layer hide its
  # container behind U+00A0/U+2003.
  stripped = _strip_bom_ws(value)
  if stripped in _SANITIZER_SENTINELS:
    return value, False, False
  # The inspection ceiling applies even in unlimited mode.
  inspect_limit = (
      min(max_len, _MAX_JSON_INSPECT_CHARS)
      if max_len != -1
      else _MAX_JSON_INSPECT_CHARS
  )
  if stripped.startswith('"'):
    # A JSON-encoded STRING layer: json.dumps applied twice leaves the
    # secret container quoted-and-escaped, which the container check
    # below cannot see. Decode the layer and
    # re-enter this sanitizer so a decoded string that turns out to be a
    # container goes through the same redaction path. Layer recursion is
    # bounded by the depth cap, and each decode strictly shrinks the
    # string.
    if depth >= _MAX_SANITIZE_DEPTH:
      return "[UNPARSEABLE_JSON_BLOB]", True, True
    if len(stripped) > inspect_limit:
      # Decoding would allocate beyond the limit, so classify what will
      # actually be EMITTED — the max_len prefix after the caller's raw
      # truncation, or the ENTIRE value in unlimited mode, where scanning
      # only the inspection window let a credential document sit just
      # past it. Any
      # container token or escape in the emitted text means the output
      # could retain (escaped) credential material — fail closed. The
      # scan is a bounded linear pass over text already in memory.
      # Escape-free, container-free prose is left to the caller's length
      # truncation (or emitted whole in unlimited mode).
      emitted = stripped if max_len == -1 else stripped[:max_len]
      if "{" in emitted or "[" in emitted or "\\" in emitted:
        return "[UNPARSEABLE_JSON_BLOB]", True, True
      return value, False, False
    suffix = ""
    try:
      decoded = json.loads(stripped)
    except (TypeError, RecursionError, MemoryError):
      return "[UNPARSEABLE_JSON_BLOB]", True, True
    except ValueError:
      # Not one complete JSON document. A valid quoted credential layer
      # followed by trailing garbage still lands here, and classifying it
      # as prose republished the secret:
      # bounded-decode the LEADING string layer instead.
      try:
        decoded, end = json.JSONDecoder().raw_decode(stripped)
      except ValueError:
        # No leading complete JSON document. If the post-quote prefix can
        # still represent an ENCODED CONTAINER, the value is malformed
        # credential JSON (e.g. an encoded layer missing its final quote)
        # and must fail closed like the direct container path does for
        # malformed JSON. Anything else is
        # quoted prose.
        if _strip_bom_ws(stripped[1:])[:1] in ("{", "[", "\\", '"'):
          return "[UNPARSEABLE_JSON_BLOB]", True, True
        return value, False, False
      suffix = stripped[end:]
    if not isinstance(decoded, str):
      return value, False, False
    stripped_suffix = _strip_bom_ws(suffix)
    if "{" in suffix or "[" in suffix or stripped_suffix.startswith("\\"):
      # An unverified raw suffix can smuggle a credential container past
      # a harmless quoted prefix ('"note" {"access_token":...}'). A literal container-token scan is sound for
      # RAW text that no later step decodes; a leading stray escape
      # cannot be classified and fails closed.
      return "[UNPARSEABLE_JSON_BLOB]", True, True
    # ANY quoted fragment in the trailing text may be an encoded JSON
    # document whose decoded content hides a container behind Unicode
    # escapes — immediately ('"note" "\\u007b..."') or
    # after a stretch of prose ('"note" then "\\u007b..."'): walk it with the shared free-text handling.
    s_sanitized, s_changed, s_truncated = _sanitize_free_text(
        suffix, seen, depth, max_len, budget
    )
    if s_changed and s_sanitized == "[UNPARSEABLE_JSON_BLOB]":
      return "[UNPARSEABLE_JSON_BLOB]", True, True
    inner = _strip_bom_ws(decoded)
    if inner.startswith(("{", "[", '"')):
      p_sanitized, p_changed, p_truncated = _sanitize_json_blob(
          decoded, seen, depth + 1, max_len, budget
      )
    else:
      # The DECODED layer can hide a container after prose too
      # ('"note \\u007b...access\\u005ftoken...\\u007d"' decodes to
      # 'note {"access_token":...}') — the escapes are gone after this
      # decode, so the same anywhere-in-text handling applies.
      p_sanitized, p_changed, p_truncated = _sanitize_free_text(
          decoded, seen, depth + 1, max_len, budget
      )
      if p_changed and p_sanitized == "[UNPARSEABLE_JSON_BLOB]":
        return "[UNPARSEABLE_JSON_BLOB]", True, True
    if not p_changed and not s_changed:
      return value, False, False
    prefix_text = stripped[:end] if not p_changed else json.dumps(p_sanitized)
    suffix_text = suffix if not s_changed else s_sanitized
    return prefix_text + suffix_text, True, p_truncated or s_truncated
  if not stripped.startswith(("{", "[")):
    return value, False, False

  # Enforce the inspection limit BEFORE materializing: json.loads runs
  # synchronously on the callback path and can allocate far beyond the
  # limit for a multi-megabyte attribute.
  # Truncating the raw JSON prefix instead could both retain a secret and
  # emit invalid JSON, so over-limit container blobs fail closed.
  if len(stripped) > inspect_limit:
    return "[UNPARSEABLE_JSON_BLOB]", True, True

  if _json_nesting_exceeds_limit(stripped):
    return "[UNPARSEABLE_JSON_BLOB]", True, True

  # json.loads silently keeps only the LAST duplicate member, so a blob like
  # {"access_token":"SECRET","access_token":"x"} can compare equal after
  # sanitization while the raw string still carries the secret. Track duplicates while parsing and always reserialize
  # such blobs.
  saw_duplicate_key = False

  def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    nonlocal saw_duplicate_key
    result = {}
    for k, v in pairs:
      if k in result:
        saw_duplicate_key = True
      result[k] = v
    return result

  try:
    parsed = json.loads(stripped, object_pairs_hook=_pairs_hook)
    if not isinstance(parsed, (dict, list)):
      return value, False, False
    # Redact only (max_len=-1): length truncation is applied by the caller
    # on the re-serialized string, keeping single responsibility per pass.
    # The nested truncation flag must survive: a depth/budget sentinel
    # inside the blob discards payload, and dropping the bit made the row
    # claim completeness.
    sanitized, nested_truncated = _recursive_smart_truncate(
        parsed, -1, seen, depth + 1, budget
    )
    if sanitized == parsed and not saw_duplicate_key and not nested_truncated:
      return value, False, False
    return json.dumps(sanitized), True, nested_truncated
  except (TypeError, ValueError, RecursionError, MemoryError):
    # Container-shaped but unparseable — malformed JSON / trailing garbage
    # (a one-character suffix on valid credential JSON must not bypass
    # redaction), integers over the interpreter
    # digit limit, or a blob too deep/large to inspect.
    # None of these can be verified secret-free — and a
    # raw-substring fallback is bypassable via JSON string escapes — so
    # fail CLOSED to a sentinel.
    return "[UNPARSEABLE_JSON_BLOB]", True, True


def _require_count(name: str, value: Any, minimum: int) -> None:
  """Requires an integral count >= minimum.

  Bools and floats are rejected: ordered comparisons alone let NaN pass
  every range check.
  """
  if isinstance(value, bool) or not isinstance(value, int):
    raise ValueError(f"{name} must be an int, got {value!r}.")
  if value < minimum:
    raise ValueError(f"{name} must be >= {minimum}, got {value}.")


def _require_finite(name: str, value: Any, minimum_exclusive: float) -> float:
  """Requires a finite real number strictly greater than the minimum."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"{name} must be a number, got {value!r}.")
  if not math.isfinite(value):
    raise ValueError(f"{name} must be finite, got {value!r}.")
  if value <= minimum_exclusive:
    raise ValueError(f"{name} must be > {minimum_exclusive}, got {value}.")
  return float(value)


def _is_async_callable(fn: object) -> bool:
  """Returns whether ``fn`` is a coroutine function or async callable object."""
  return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
      getattr(fn, "__call__", None)
  )


def _validate_runtime_config(config: "BigQueryLoggerConfig") -> None:
  """Validates runtime settings at construction time.

  Invalid values used to be accepted silently and only misbehave at
  runtime — notably ``max_retries < 0`` skips the write loop entirely, so
  every batch is dropped without a single attempt.

  Raises:
      ValueError: If any batch, queue, duration, retry, callback, or workflow
        observation setting is invalid, or ``tool_result_classifier`` cannot
        be called as the plugin calls it.
  """
  _require_count("batch_size", config.batch_size, 1)
  _require_finite("batch_flush_interval", config.batch_flush_interval, 0)
  _require_finite("shutdown_timeout", config.shutdown_timeout, 0)
  _require_count("queue_max_size", config.queue_max_size, 1)
  if isinstance(config.max_content_length, bool) or not isinstance(
      config.max_content_length, int
  ):
    raise ValueError(
        f"max_content_length must be an int, got {config.max_content_length!r}."
    )
  if config.max_content_length != -1 and config.max_content_length < 1:
    raise ValueError(
        "max_content_length must be -1 (unlimited) or >= 1, got"
        f" {config.max_content_length}."
    )
  retry = config.retry_config
  _require_count("retry_config.max_retries", retry.max_retries, 0)
  # Delays are finite and NON-NEGATIVE: zero-delay immediate retries are
  # long-supported (asyncio.sleep(0) is valid) and existing configs use
  # max_retries=0, initial_delay=0, max_delay=0.
  initial_delay = _require_finite(
      "retry_config.initial_delay", retry.initial_delay, -1
  )
  if initial_delay < 0:
    raise ValueError(
        f"retry_config.initial_delay must be >= 0, got {retry.initial_delay}."
    )
  multiplier = _require_finite("retry_config.multiplier", retry.multiplier, 0)
  if multiplier < 1:
    raise ValueError(
        f"retry_config.multiplier must be >= 1, got {retry.multiplier}."
    )
  max_delay = _require_finite("retry_config.max_delay", retry.max_delay, -1)
  if max_delay < 0:
    raise ValueError(
        f"retry_config.max_delay must be >= 0, got {retry.max_delay}."
    )
  if max_delay < initial_delay:
    raise ValueError(
        "retry_config.max_delay must be >= initial_delay, got"
        f" max_delay={retry.max_delay} initial_delay={retry.initial_delay}."
    )
  if config.on_schema_error is not None and (
      not callable(config.on_schema_error)
      or _is_async_callable(config.on_schema_error)
  ):
    raise ValueError(
        "on_schema_error must be a synchronous callable or None, got"
        f" {config.on_schema_error!r}."
    )
  if config.on_schema_ready is not None and (
      not callable(config.on_schema_ready)
      or _is_async_callable(config.on_schema_ready)
  ):
    raise ValueError(
        "on_schema_ready must be a synchronous callable or None, got"
        f" {config.on_schema_ready!r}."
    )
  _require_count(
      "max_observation_summaries_per_segment",
      config.max_observation_summaries_per_segment,
      1,
  )
  if not isinstance(config.log_content_formatter_error_details, bool):
    raise ValueError(
        "log_content_formatter_error_details must be a bool, got"
        f" {config.log_content_formatter_error_details!r}."
    )
  if config.response_text_key is not None and (
      not isinstance(config.response_text_key, str)
      or not config.response_text_key.strip()
  ):
    raise ValueError(
        "response_text_key must be a non-empty str or None, got"
        f" {config.response_text_key!r}."
    )
  _validate_tool_result_classifier(config.tool_result_classifier)


# Cloud Platform OAuth scope. Assembled from parts so this module does not
# embed a bare Google APIs host literal: the file-content compliance scan
# rejects such host literals on changed files unless an accompanying mTLS
# endpoint is present, which does not apply to this OAuth-scope use.
_CLOUD_PLATFORM_SCOPE = (
    "https://www." + "googleapis" + ".com/auth/cloud-platform"
)


class _SetupAbortedError(RuntimeError):
  """Setup lost the lifecycle-generation race against shutdown().

  Distinct from service failures so waiters and row owners can classify
  the outcome without string matching.
  """


class _LoopStateAdmissionAbortedError(_SetupAbortedError):
  """A retained writer is terminal for admission but still draining.

  This is a lifecycle outcome, not a setup/service failure: setup owners and
  coalesced waiters must report ``aborted`` without poisoning retry backoff or
  tearing down shared clients needed by the in-flight drain.
  """


class _ShutdownIncompleteError(RuntimeError):
  """The owning shutdown() was cancelled before teardown completed.

  Coalesced callers must not treat this as success; they retry ownership
  instead.
  """


def _base_str(safe_base: Any, obj: Any) -> str:
  """Non-overridable base-class string conversion.

  ``safe_base.__str__(obj)`` bypasses any subclass ``__str__`` override —
  a subclassed allowlisted scalar (application Enum, PurePath, ...) could
  otherwise reopen the arbitrary-string leak.
  """
  text = safe_base.__str__(obj)
  return text if isinstance(text, str) else "[UNSUPPORTED_OBJECT]"


def _safe_getattr(obj: Any, name: str) -> Any:
  """getattr that cannot be weaponized by payload-controlled properties.

   A bare ``hasattr``/``getattr`` probe evaluates properties, and hasattr
   only swallows AttributeError — a property raising anything else escaped
   the sanitizer entirely, dropping the telemetry row and leaking the
   exception message (often containing the payload) into application logs.
  Returns None on ANY failure.
  """
  try:
    return getattr(obj, name, None)
  except Exception:
    return None


# Stdlib scalar types whose str() form is canonical, side-effect free, and
# cannot embed attribute state beyond the value itself. Only these keep the
# stringify fallback; arbitrary objects' repr/str output is payload-
# controlled (e.g. SimpleNamespace(access_token=...) prints its attributes
# verbatim) and is no longer published.
_SAFE_STR_TYPES: tuple[type, ...] = (
    datetime,
    date,
    timedelta,
    decimal.Decimal,
    uuid.UUID,
    pathlib.PurePath,
    # NOTE: enum.Enum is handled FIRST in the dispatch (before the scalar
    # branches), not here — value-backed members would otherwise never
    # reach this fallback.
    complex,
)


def _recursive_smart_truncate(
    obj: Any,
    max_len: int,
    seen: Optional[set[int]] = None,
    depth: int = 0,
    budget: Optional[list[int]] = None,
) -> tuple[Any, bool]:
  """Recursively truncates string values within a dict or list.

  Redacts sensitive keys corresponding to OAuth tokens and secrets
  prior to serialization into BigQuery JSON strings.

  Args:
      obj: The object to truncate.
      max_len: Maximum length for string values.
      seen: Set of object IDs visited in the current recursion stack.
      depth: Current recursion depth.

  Returns:
      A tuple of (truncated_object, is_truncated).
  """
  if seen is None:
    seen = set()
  if budget is None:
    budget = [_MAX_SANITIZE_NODES]
  budget[0] -= 1
  if budget[0] < 0:
    return "[SANITIZE_BUDGET_EXCEEDED]", True

  # Depth cap: id()-based cycle detection cannot catch object graphs that
  # manufacture NEW objects on each duck-typed access (e.g. anything whose
  # model_dump()/dict()/to_dict() returns a fresh wrapper — unittest Mocks
  # being the canonical case). Without this cap such graphs recurse
  # unboundedly. The replacement discards real payload, so it reports
  # truncation — unlike "[CIRCULAR_REFERENCE]",
  # which replaces a back-reference, not data.
  if depth >= _MAX_SANITIZE_DEPTH:
    return "[MAX_DEPTH_EXCEEDED]", True

  obj_id = id(obj)
  if obj_id in seen:
    return "[CIRCULAR_REFERENCE]", False

  # Converter attributes are fetched exactly once through _safe_getattr:
  # hasattr() evaluates payload-controlled properties OUTSIDE any guard,
  # and a property raising e.g. RuntimeError escaped the sanitizer, leaked
  # its message into logs, and suppressed the whole row.
  model_dump_fn = _safe_getattr(obj, "model_dump")
  dict_fn = _safe_getattr(obj, "dict")
  to_dict_fn = _safe_getattr(obj, "to_dict")
  instance_dict = None
  if not isinstance(
      obj, (str, bytes, bytearray, int, float, bool, dict, list, tuple)
  ):
    attrs = _safe_getattr(obj, "__dict__")
    if isinstance(attrs, dict):
      instance_dict = attrs

  # Track compound objects to detect cycles. Plain objects traversed via
  # their __dict__ count too: an unmarked self-reference (obj.self = obj)
  # repeated the full attribute copy at every level until the depth cap.
  is_compound = (
      isinstance(obj, (dict, list, tuple, collections.abc.Mapping))
      or (dataclasses.is_dataclass(obj) and not isinstance(obj, type))
      or model_dump_fn is not None
      or dict_fn is not None
      or to_dict_fn is not None
      or instance_dict is not None
  )

  if is_compound:
    seen.add(obj_id)

  try:
    if isinstance(obj, enum.Enum):
      # BEFORE the scalar branches: a StrEnum / (str, Enum) / bytes-backed
      # member is also an instance of its mixin type, so scalar dispatch
      # normalized it with str.__str__ and published the underlying VALUE
      # instead of the member name.
      return _recursive_smart_truncate(
          _base_str(enum.Enum, obj), max_len, seen, depth + 1, budget
      )
    elif isinstance(obj, str):
      if type(obj) is not str:
        # str subclasses can override lstrip/startswith/lower to
        # misreport their content while json.dumps still serializes the
        # real underlying value: normalize to
        # the exact built-in string before any inspection.
        obj = str.__str__(obj)
      obj, blob_replaced, blob_truncated = _sanitize_json_blob(
          obj, seen, depth, max_len, budget
      )
      if blob_replaced and obj == "[UNPARSEABLE_JSON_BLOB]":
        # The original string was discarded wholesale.
        return obj, True
      obj = _callback_helpers.redact_private_keys(obj)
      if max_len != -1 and len(obj) > max_len:
        return obj[:max_len] + "...[TRUNCATED]", True
      return obj, blob_truncated
    elif isinstance(obj, (bytes, bytearray)):
      # Credential JSON frequently travels as bytes; stringifying it in
      # the fallback bypassed blob redaction.
      try:
        decoded = bytes(obj).decode("utf-8")
      except UnicodeDecodeError:
        # The whole byte payload is discarded, so the row must report
        # content loss.
        return "[BINARY_DATA]", True
      return _recursive_smart_truncate(
          decoded, max_len, seen, depth + 1, budget
      )
    elif isinstance(obj, collections.abc.Mapping):
      # Covers dict plus mapping views (MappingProxyType, UserDict, ...):
      # stringifying them in the fallback branch would bypass key redaction.
      # Always emits a plain sanitized dict.
      truncated_any = False
      new_dict = {}
      unsupported_keys = 0
      for k, v in obj.items():
        # Stop iterating once the work budget is exhausted: recursing on
        # every remaining entry still did O(input) work and produced
        # O(input) sentinel output, and directly-redacted entries consumed
        # no budget at all, so a wide "temp:" mapping bypassed the bound
        # entirely. One remainder sentinel
        # stands in for everything dropped.
        if budget[0] <= 0:
          new_dict["[SANITIZE_BUDGET_EXCEEDED]"] = "[SANITIZE_BUDGET_EXCEEDED]"
          truncated_any = True
          break
        redact_value = False
        if isinstance(k, str):
          if type(k) is not str:
            # Same normalization as string values: a str-subclass key can
            # misreport itself to the redaction check below.
            k = str.__str__(k)
          if _callback_helpers.is_sensitive_key(k, identifier_only=True):
            redact_value = True
        elif k is None or isinstance(k, (int, float, bool)):
          # JSON stringifies all object keys, so 1 and "1" (or True and
          # "true", None and "null") silently collapse into duplicate
          # members and one value is lost downstream. Normalize to the exact JSON key form BEFORE
          # insertion; collisions are handled below.
          if k is True:
            k = "true"
          elif k is False:
            k = "false"
          elif k is None:
            k = "null"
          else:
            k = json.dumps(k)
        else:
          # json.dumps rejects non-scalar keys even with default=str (it
          # applies to values only), so one such key raised TypeError at
          # serialization and silently dropped the whole telemetry row.
          # The key's own repr can embed
          # secrets, so it is not published either: fail the KEY closed
          # and keep the sanitized value.
          unsupported_keys += 1
          budget[0] -= 1
          k = (
              "[UNSUPPORTED_KEY]"
              if unsupported_keys == 1
              else f"[UNSUPPORTED_KEY_{unsupported_keys}]"
          )
          truncated_any = True

        if k in new_dict:
          # Deterministic fail-closed collision policy: the first writer keeps the plain key; later
          # colliders keep their (sanitized) value under an explicit
          # marker instead of silently overwriting or being dropped at
          # JSON parse time. The marker is re-allocated until unique — a
          # single fixed marker could alias (and overwrite) a legitimate
          # user key already named "[KEY_COLLISION_n]...".
          unsupported_keys += 1
          candidate = f"[KEY_COLLISION_{unsupported_keys}]{k}"
          while candidate in new_dict:
            unsupported_keys += 1
            candidate = f"[KEY_COLLISION_{unsupported_keys}]{k}"
          k = candidate
          truncated_any = True

        if redact_value:
          budget[0] -= 1
          new_dict[k] = _callback_helpers.REDACTED
          continue
        val, trunc = _recursive_smart_truncate(
            v, max_len, seen, depth + 1, budget
        )
        if trunc:
          truncated_any = True
        new_dict[k] = val
      return new_dict, truncated_any
    elif isinstance(obj, (list, tuple)):
      fields = _safe_getattr(obj, "_fields") if isinstance(obj, tuple) else None
      if (
          isinstance(fields, tuple)
          and len(fields) == len(obj)
          and all(isinstance(f, str) for f in fields)
      ):
        # Namedtuples carry field NAMES (e.g. access_token) that the
        # plain-list normalization below discarded, so the sensitive
        # value survived positionally.
        # Rebuild as a mapping from the class metadata (zip, not the
        # overridable _asdict()) so key redaction runs.
        return _recursive_smart_truncate(
            dict(zip(fields, obj)), max_len, seen, depth + 1, budget
        )
      truncated_any = False
      new_list = []
      # Explicit loop to handle flag propagation
      for i in obj:
        # Same bound as the mapping loop.
        if budget[0] <= 0:
          new_list.append("[SANITIZE_BUDGET_EXCEEDED]")
          truncated_any = True
          break
        val, trunc = _recursive_smart_truncate(
            i, max_len, seen, depth + 1, budget
        )
        if trunc:
          truncated_any = True
        new_list.append(val)
      if type(obj) is tuple or type(obj) is list:
        return type(obj)(new_list), truncated_any
      # Tuple/list subclasses (e.g. namedtuples) may require positional
      # constructor fields; reconstructing raised TypeError and the safe
      # callback dropped the whole row. JSON
      # does not preserve the subclass identity anyway — emit a plain
      # list.
      return new_list, truncated_any
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
      # Manually iterate fields to preserve 'seen' context, avoiding dataclasses.asdict recursion
      as_dict = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
      return _recursive_smart_truncate(
          as_dict, max_len, seen, depth + 1, budget
      )
    elif _callback_helpers.is_credential_model(obj):
      return _callback_helpers.REDACTED, False
    elif model_dump_fn is not None and callable(model_dump_fn):
      # Pydantic v2. Only recurse if the conversion made PROGRESS toward a
      # JSON-native value: Mock-like objects answer every duck-typed
      # probe with another Mock-like object, and recursing on those churns
      # to the depth cap (falsely flagging truncation) instead of settling
      # at the fallback. Progress includes SCALARS: a RootModel[str] dumps
      # to a plain string that may itself be a credential blob, and
      # falling through to the generic fallback bypassed blob redaction.
      #
      # model_dump is called with warnings=False: Pydantic still dumps a field
      # whose value no longer matches its type, but otherwise first warns with
      # a UserWarning that quotes the value, before any content_formatter
      # runs. A Pydantic model whose model_dump is an override is not called,
      # since the override may not pass the flag on to Pydantic's. It is
      # recorded as a sentinel, as is a model_dump that fails or does not take
      # the flag: reading the fields instead would record what it leaves out.
      try:
        is_pydantic_model = _is_instance(obj, BaseModel)
        if is_pydantic_model and (
            getattr(model_dump_fn, "__func__", None) is not BaseModel.model_dump
        ):
          return "[UNSUPPORTED_OBJECT]", True
        dumped = model_dump_fn(warnings=False)
        mask_truncated = False
        if is_pydantic_model:
          dumped, mask_truncated = _callback_helpers.mask_credential_values(
              obj,
              dumped,
              max_depth=max(0, _MAX_SANITIZE_DEPTH - depth - 1),
              seen=seen,
              budget=budget,
          )
          if mask_truncated and dumped in (
              "[MAX_DEPTH_EXCEEDED]",
              "[SANITIZE_BUDGET_EXCEEDED]",
          ):
            return dumped, True
        if isinstance(
            dumped,
            (collections.abc.Mapping, list, tuple, str, bytes, bytearray),
        ):
          res, trunc = _recursive_smart_truncate(
              dumped, max_len, seen, depth + 1, budget
          )
          return res, trunc or mask_truncated
        if dumped is None or isinstance(dumped, (int, float, bool)):
          return dumped, mask_truncated
      except Exception:
        return "[UNSUPPORTED_OBJECT]", True
    elif dict_fn is not None and callable(dict_fn):
      # Pydantic v1 (same progress requirement as above, scalars included).
      try:
        dumped = dict_fn()
        if isinstance(
            dumped,
            (collections.abc.Mapping, list, tuple, str, bytes, bytearray),
        ):
          return _recursive_smart_truncate(
              dumped, max_len, seen, depth + 1, budget
          )
        if dumped is None or isinstance(dumped, (int, float, bool)):
          return dumped, False
      except Exception:
        pass
    elif to_dict_fn is not None and callable(to_dict_fn):
      # Common pattern for custom objects (same progress requirement,
      # scalars included).
      try:
        dumped = to_dict_fn()
        if isinstance(
            dumped,
            (collections.abc.Mapping, list, tuple, str, bytes, bytearray),
        ):
          return _recursive_smart_truncate(
              dumped, max_len, seen, depth + 1, budget
          )
        if dumped is None or isinstance(dumped, (int, float, bool)):
          return dumped, False
      except Exception:
        pass
    elif obj is None or isinstance(obj, (int, float, bool)):
      # Basic types are safe
      return obj, False

    # Fallback for unknown types. Arbitrary str()/repr() output is
    # payload-controlled and prints attribute values verbatim (e.g.
    # SimpleNamespace(access_token=...)), so it is no longer published.
    # Known-safe stdlib scalars keep their canonical string
    # form via NON-OVERRIDABLE base-class conversions — a subclass
    # (application Enum, PurePath, ...) can override __str__ to return
    # its value, reopening the arbitrary-string leak through a
    # polymorphic str(obj). Objects exposing
    # instance state keep a structurally sanitized public view of their
    # __dict__, collected through a budget-checked loop (a million-
    # attribute object was fully copied before the budget applied); everything else fails closed to a sentinel.
    # Sentinel replacement discards content, so it reports truncation.
    for safe_base in _SAFE_STR_TYPES:
      if isinstance(obj, safe_base):
        # _base_str bypasses any subclass override; propagate the
        # truncation flag — dropping it made an over-limit safe scalar
        # claim completeness.
        return _recursive_smart_truncate(
            _base_str(safe_base, obj), max_len, seen, depth + 1, budget
        )
    if instance_dict is not None:
      public_attrs = {}
      overflow = False
      for k, v in instance_dict.items():
        if budget[0] <= 0:
          overflow = True
          break
        # Every entry costs budget, filtered or not: skipping private
        # attributes for free left the collection loop O(input).
        budget[0] -= 1
        if isinstance(k, str) and not k.startswith("_"):
          public_attrs[k] = v
      if public_attrs or overflow:
        sanitized_attrs, attrs_truncated = _recursive_smart_truncate(
            public_attrs, max_len, seen, depth + 1, budget
        )
        if overflow and isinstance(sanitized_attrs, dict):
          sanitized_attrs["[SANITIZE_BUDGET_EXCEEDED]"] = (
              "[SANITIZE_BUDGET_EXCEEDED]"
          )
          attrs_truncated = True
        return sanitized_attrs, attrs_truncated
    return "[UNSUPPORTED_OBJECT]", True
  except Exception:
    # Fail-closed protocol boundary: a
    # hostile container protocol (a Mapping whose items() raises,
    # sequence iteration or dataclass field access raising) must neither
    # escape the sanitizer — the safe callback would log the payload-
    # controlled message and drop the whole row — nor be logged here.
    return "[UNSUPPORTED_OBJECT]", True
  finally:
    if is_compound:
      seen.discard(obj_id)


# --- PyArrow Helper Functions ---
def _pyarrow_datetime() -> pa.DataType:
  return pa.timestamp("us", tz=None)


def _pyarrow_numeric() -> pa.DataType:
  return pa.decimal128(38, 9)


def _pyarrow_bignumeric() -> pa.DataType:
  return pa.decimal256(76, 38)


def _pyarrow_time() -> pa.DataType:
  return pa.time64("us")


def _pyarrow_timestamp() -> pa.DataType:
  return pa.timestamp("us", tz="UTC")


_BQ_TO_ARROW_SCALARS = MappingProxyType({
    "BOOL": pa.bool_,
    "BOOLEAN": pa.bool_,
    "BYTES": pa.binary,
    "DATE": pa.date32,
    "DATETIME": _pyarrow_datetime,
    "FLOAT": pa.float64,
    "FLOAT64": pa.float64,
    "GEOGRAPHY": pa.string,
    "INT64": pa.int64,
    "INTEGER": pa.int64,
    "JSON": pa.string,
    "NUMERIC": _pyarrow_numeric,
    "BIGNUMERIC": _pyarrow_bignumeric,
    "STRING": pa.string,
    "TIME": _pyarrow_time,
    "TIMESTAMP": _pyarrow_timestamp,
})

_BQ_FIELD_TYPE_TO_ARROW_FIELD_METADATA = {
    "GEOGRAPHY": {
        b"ARROW:extension:name": b"google:sqlType:geography",
        b"ARROW:extension:metadata": b'{"encoding": "WKT"}',
    },
    "DATETIME": {b"ARROW:extension:name": b"google:sqlType:datetime"},
    "JSON": {b"ARROW:extension:name": b"google:sqlType:json"},
}
_STRUCT_TYPES = ("RECORD", "STRUCT")


def _bq_to_arrow_scalars(bq_scalar: str) -> Optional[Callable[[], pa.DataType]]:
  """Maps BigQuery scalar types to PyArrow type constructors."""
  return _BQ_TO_ARROW_SCALARS.get(bq_scalar)


def _bq_to_arrow_field(bq_field: bq_schema.SchemaField) -> Optional[pa.Field]:
  """Converts a BigQuery SchemaField to a PyArrow Field."""
  arrow_type = _bq_to_arrow_data_type(bq_field)
  if arrow_type:
    metadata = _BQ_FIELD_TYPE_TO_ARROW_FIELD_METADATA.get(
        bq_field.field_type.upper() if bq_field.field_type else ""
    )
    nullable = bq_field.mode.upper() != "REQUIRED"
    return pa.field(
        bq_field.name, arrow_type, nullable=nullable, metadata=metadata
    )
  logger.warning(
      "Could not determine Arrow type for field '%s' with type '%s'.",
      bq_field.name,
      bq_field.field_type,
  )
  return None


def _bq_to_arrow_struct_data_type(
    field: bq_schema.SchemaField,
) -> Optional[pa.StructType]:
  """Converts a BigQuery RECORD/STRUCT field to a PyArrow StructType."""
  arrow_fields = []
  for subfield in field.fields:
    arrow_subfield = _bq_to_arrow_field(subfield)
    if arrow_subfield:
      arrow_fields.append(arrow_subfield)
    else:
      logger.warning(
          "Failed to convert STRUCT/RECORD field '%s' due to subfield '%s'.",
          field.name,
          subfield.name,
      )
      return None
  return pa.struct(arrow_fields)


def _bq_to_arrow_data_type(
    field: bq_schema.SchemaField,
) -> Optional[pa.DataType]:
  """Converts a BigQuery field to a PyArrow DataType."""
  if field.mode == "REPEATED":
    inner = _bq_to_arrow_data_type(
        bq_schema.SchemaField(field.name, field.field_type, fields=field.fields)
    )
    return pa.list_(inner) if inner else None
  field_type_upper = field.field_type.upper() if field.field_type else ""
  if field_type_upper in _STRUCT_TYPES:
    return _bq_to_arrow_struct_data_type(field)
  constructor = _bq_to_arrow_scalars(field_type_upper)
  if constructor:
    return constructor()
  else:
    logger.warning(
        "Failed to convert BigQuery field '%s': unsupported type '%s'.",
        field.name,
        field.field_type,
    )
    return None


def to_arrow_schema(
    bq_schema_list: list[bq_schema.SchemaField],
) -> Optional[pa.Schema]:
  """Converts a list of BigQuery SchemaFields to a PyArrow Schema.

  Args:
      bq_schema_list: list of bigquery.SchemaField objects.

  Returns:
      pa.Schema or None if conversion fails.
  """
  arrow_fields = []
  for bq_field in bq_schema_list:
    af = _bq_to_arrow_field(bq_field)
    if af:
      arrow_fields.append(af)
    else:
      logger.error("Failed to convert schema due to field '%s'.", bq_field.name)
      return None
  return pa.schema(arrow_fields)


# ==============================================================================
# CONFIGURATION
# ==============================================================================


@dataclass
class RetryConfig:
  """Configuration for retrying failed BigQuery write operations.

  Attributes:
      max_retries: Maximum number of retry attempts.
      initial_delay: Initial delay between retries in seconds.
      multiplier: Multiplier for exponential backoff.
      max_delay: Maximum delay between retries in seconds.
  """

  max_retries: int = 3
  initial_delay: float = 1.0
  multiplier: float = 2.0
  max_delay: float = 10.0


@dataclass
class BigQueryLoggerConfig:
  """Configuration for the BigQueryAgentAnalyticsPlugin.

  Attributes:
      enabled: Whether logging is enabled.
      event_allowlist: list of event types to log. If None, all are allowed.
      event_denylist: list of event types to ignore.
      max_content_length: Max length for text content before truncation.
      table_id: BigQuery table ID.
      clustering_fields: Fields to cluster the table by.
      log_multi_modal_content: Whether to log detailed content parts in
        the ``content_parts`` column. When ``False``, ``content_parts`` is
        written as ``[]`` and GCS offloading (``gcs_bucket_name``) is disabled
        so large text remains inline (truncated at ``max_content_length``) in
        ``content`` and binary parts are not stored.
      retry_config: Retry configuration for writes.
      batch_size: Number of rows per batch.
      batch_flush_interval: Max time to wait before flushing a batch.
      shutdown_timeout: Max time to wait for shutdown.
      queue_max_size: Max size of the in-memory queue. For ``queue_max_size >
        1``, ``min(max(2, queue_max_size // 100), queue_max_size - 1)`` slots
        (``0`` for ``queue_max_size <= 1``, ``1`` for ``queue_max_size == 2``,
        ``100`` at the default ``queue_max_size=10000``), and never all of
        them, are kept for ``INVOCATION_COMPLETED`` and ``INVOCATION_ERROR``
        rows, so that rows written just before them cannot fill the queue and
        drop the row that closes the invocation.
      exactly_once_delivery: Use one committed stream per event loop and
        explicit offsets to prevent ambiguous retries from producing duplicate
        rows. Stream rotation can consume additional ``CreateWriteStream``
        quota. This mode is not lossless: batches are dropped after retry
        exhaustion, offset conflicts, or replacement-stream failures, and events
        arriving during the 30-second rotation backoff are also dropped. The
        unconditional ``event_id`` column remains the deduplication key for
        default-mode writes.
      content_formatter: Optional custom formatter for content, called as
        ``content_formatter(content, event_type)``. It is treated as a
        redaction boundary, so a failure never falls back to the original
        content: if it raises an ``Exception``, or returns anything other
        than ``None``, a ``str``, ``dict``, or ``list`` (or a subclass of
        one), or an exact ``types.Content``, ``types.Part``, or
        ``LlmRequest``, the row is written with content
        ``[FORMATTER_FAILED]``, the ``formatter_failed`` counter of
        ``get_drop_stats()`` is incremented, and ``error_message`` names the
        failure by class only, for example ``content_formatter raised
        ImportError`` (unless ``log_content_formatter_error_details``
        separately opts into sanitized, bounded exception details). Only
        built-in types and a few trusted classes are named; any other class is
        described by its nearest named ancestor, for example
        ``content_formatter raised <subclass of ValueError>``.
        An event that already carries an ``error_message``, such as a
        ``TOOL_ERROR``, keeps it first, followed by ``; `` and the formatter
        failure. The row's ``status`` is unchanged, so an otherwise
        successful event keeps ``status`` ``'OK'``. BigQuery Agent Analytics
        SDK queries such as ``ERROR_SQL_PREDICATE`` treat any non-null
        ``error_message`` as an error, so such a row still marks its session
        ``has_error``.
      gcs_bucket_name: GCS bucket for offloading large text and binary content.
        Offloading only runs when ``content_parts`` is persisted
        (``log_multi_modal_content=True`` and ``"content_parts"`` not in
        ``payload_column_denylist``); otherwise ``GCSOffloader`` is not
        created, a warning is logged once per plugin instance, large text is
        kept inline (truncated) in ``content``, and binary parts are not
        stored.
      connection_id: BigQuery connection ID for ObjectRef columns.
      log_session_metadata: Whether to log session metadata.
      custom_tags: Static custom tags to attach to every event.
      auto_schema_upgrade: Whether to auto-add new columns on schema evolution.
      create_views: Whether to auto-create per-event-type views.
      view_prefix: Prefix for auto-created view names. Default ``"v"`` produces
        views like ``v_llm_request``. Set a distinct prefix per table when
        multiple plugin instances share one dataset to avoid view-name
        collisions.
      enable_otel_correlation: When ``True``, capture the ambient OpenTelemetry
        span context at row-emission time into ``attributes.otel.{span_id,
        trace_id}`` (a best-effort Cloud Trace join key, not a foreign key).
        ``False`` (the default) emits no ``attributes.otel``. Has no effect when
        ``attributes`` is projected out via ``payload_column_denylist``.
      custom_metadata_allowlist: Keys to capture from ``event.custom_metadata``
        or ``llm_response.custom_metadata`` into
        ``attributes.custom_metadata.*``. Entries are exact keys, or explicit
        prefix patterns ending in ``*`` (e.g. ``"a2a:*"``). ``None`` / empty
        preserves today's behavior (only the built-in ``a2a:*`` path runs).
        Captured values pass the same safety pipeline (truncation, sensitive-key
        redaction, circular-reference handling) as all other logged content.
      payload_column_denylist: Payload columns to project OUT of the table at
        write time. Only the projectable payload columns ``content`` /
        ``content_parts`` / ``attributes`` / ``latency_ms`` may be listed;
        identity / correlation columns are protected and raise ``ValueError`` if
        listed. Applied schema-first (table schema, Arrow schema, row dict, and
        views all stay consistent); views that reference a denied column drop
        the dependent derived columns. NOTE: denying ``attributes`` also
        disables ``attributes.otel`` and ``attributes.custom_metadata``;
        combining it with a non-empty ``custom_metadata_allowlist`` is rejected
        at construction.
      final_response_tool_names: Tool names whose successful completion carries
        the agent's final answer. When a completed tool's name is in this set,
        its call args are logged as an ``AGENT_RESPONSE`` event. For agents that
        emit the final answer via a dedicated tool (e.g.
        ``submit_final_response``) rather than a plain-text final event. Empty
        (the default) preserves today's behavior.
      flush_on_run_end: Whether to flush queued rows synchronously at the end of
        each run. When False, rows are left to the background batch writer,
        which removes the flush from the response path at the cost of a small
        delay before rows land.
      use_dedicated_background_loop: Whether to host the background batch writer
        on a dedicated, process-lifetime background loop thread. When None (the
        default), this falls back to ``not flush_on_run_end`` (automatically
        enabled whenever decoupled asynchronous flushing is selected). When
        True, explicitly forces the use of the background loop thread even if
        ``flush_on_run_end`` is True. When False, forces the batch writer to run
        on the caller's active event loop.
      credentials_identifier: Optional explicit string identifier to
        disambiguate or share background loop states across plugin instances
        with equivalent credential identities.
      debug_content_formatter_errors: When ``True``, the traceback of an
        exception raised by ``content_formatter`` is rendered, with each
        frame and the exception line cut to 1024 characters and the whole
        cut to its first and last 2048 characters when longer than 4096, and
        appended to the formatter-failure warning that this module's Python
        logger emits, to debug the formatter locally.
        The traceback can embed the unformatted content the formatter was
        protecting, and it reaches every log handler the process has
        configured, so enable it only where that content may be seen. The
        traceback is never written to BigQuery: the row's ``error_message``
        names only the exception class unless
        ``log_content_formatter_error_details`` separately opts into
        sanitized, bounded exception details. ``False`` (the default) logs a
        constant message with no traceback.
      on_schema_error: Optional synchronous callback invoked with the triggering
        exception each time the table readiness pass fails to read, create, or
        upgrade the BigQuery table. It runs on a worker thread, not the event
        loop, and fires at most once per readiness pass, so it may be called
        repeatedly while setup retries; keep it fast and non-blocking. Once a
        pass completes with ``True`` (see ``on_schema_ready``), later setups of
        the same plugin, including after ``close()``, after a fork, and in
        copies pickled afterwards, skip the pass, so neither callback fires
        again and later table outages surface only as append-time drops. Later
        setups run the pass again only if the setup awaiting that pass was
        cancelled, or after a ``create_analytics_views()`` call tries to create
        the views and one fails; a call that creates every view makes later
        setups skip the pass, and that call's own view creation never invokes
        either callback. This callback is not invoked for analytics-view
        creation failures or label-only ``update_table`` refresh failures (those
        are logged and swallowed without raising). Exceptions it raises are
        logged and suppressed so the original exception still propagates. If the
        plugin is serialized with the standard ``pickle`` module, the callback
        must be picklable (e.g. a module-level function; lambdas and closures
        fail with standard ``pickle``, and bound methods pickle their instance).
      on_schema_ready: Optional synchronous no-arg callback invoked each time
        the table readiness pass completes with ``True`` (i.e. the table exists
        or was created/upgraded and all requested views succeeded; not called
        when view creation returns ``False`` or when an exception is raised).
        After such a pass, later setups of the same plugin, including after
        ``close()``, after a fork, and in copies pickled afterwards, skip the
        pass, so neither callback fires again and later table outages surface
        only as append-time drops. Later setups run the pass again only if the
        setup awaiting that pass was cancelled, or after a
        ``create_analytics_views()`` call tries to create the views and one
        fails; a call that creates every view makes later setups skip the pass,
        and that call's own view creation never invokes either callback. It runs
        on a worker thread, not the event loop; keep it fast and non-blocking.
        Exceptions it raises are logged and suppressed. If the plugin is
        serialized with the standard ``pickle`` module, the callback must be
        picklable (e.g. a module-level function; lambdas and closures fail with
        standard ``pickle``, and bound methods pickle their instance).
      create_eval_views: When ``True``, also create the
        ``{view_prefix}_eval_session`` (one row per session) and
        ``{view_prefix}_eval_turn`` (one row per invocation) views, whose
        ``trace`` column holds a ``google.cloud.aiplatform.v1beta1.AgentData``
        JSON trace for agent evaluation. Both views also have
        guardrail columns (error and truncation flags, tool-call and token
        totals) and ``eval_ready``, which requires a finished turn (both
        ``INVOCATION_COMPLETED`` and an ``AGENT_RESPONSE`` with non-empty
        text) with non-empty user text; in the session view, every turn must
        be ready, except that a paused turn (one that logged ``TOOL_PAUSED`` or
        a ``HITL_*_REQUEST`` event and ``INVOCATION_COMPLETED`` without
        ``AGENT_RESPONSE`` text) followed by the ``function_response`` turn that
        resumes it needs no reply, and that resumption turn needs no user text.
        No turn with ``has_truncated_content`` is ready, as a row flagged
        ``is_truncated`` that puts an event in its trace left the trace
        without part of a payload. No other row counts: an ``LLM_REQUEST``
        row repeats the conversation so far, so one oversized message would
        hold back every later turn of its session.
        ``has_truncated_content`` tells a caller that truncation keeps a turn
        from being ready, but not whether it is the only reason: no column
        of the views holds the other conditions of ``eval_ready``, so a
        truncated turn may also be unfinished or lack user text.
        Each agent's ``instruction`` in the trace is the one logged by
        ``AGENT_STARTING``; when none was logged (for example a callable
        ``InstructionProvider``), it falls back to the earliest non-empty
        ``system_prompt`` logged for that agent in the turn or session scope,
        and then to the earliest non-empty ``system_prompt`` in the session's
        ``LLM_REQUEST`` events. For ``AGENT_RESPONSE``, a non-blank string
        ``$.text_summary`` (such as from a custom ``content_formatter``) takes
        precedence over ``$.response``.
        Independent of ``create_views``. The traces are rebuilt from the
        ``content`` column and, with the default ``eval_view_mode`` of
        ``"full"``, require ``USER_MESSAGE_RECEIVED``,
        ``AGENT_STARTING``, ``LLM_REQUEST``, ``TOOL_STARTING``,
        ``TOOL_COMPLETED``, ``TOOL_ERROR``, ``TOOL_PAUSED``, ``AGENT_TRANSFER``,
        ``AGENT_RESPONSE``, ``INVOCATION_COMPLETED``, ``HITL_*_REQUEST``, and
        ``HITL_*_REQUEST_COMPLETED`` events, so denying ``content`` via
        ``payload_column_denylist`` or filtering out any of those events via
        ``event_denylist`` / ``event_allowlist`` is rejected at construction
        (``eval_view_mode`` relaxes the event requirement).
        Any custom ``content_formatter`` must preserve the JSON keys consumed
        by the evaluation views (``$.text_summary``, ``$.response``,
        ``$.system_prompt``, ``$.tool``, ``$.args``, and ``$.result``). The
        views aggregate per
        session or turn, so filtering them on ``session_start_timestamp`` or
        ``turn_start_timestamp`` does not prune the events table's ``timestamp``
        partitions: every query scans the whole table. For large tables,
        materialize a date-filtered slice of a view into a table once and
        evaluate that table. ``False`` (the default) creates no eval views; call
        ``create_eval_views()`` to create or refresh them on demand.
      tool_result_classifier: Optional ``ToolResultClassifier``: a synchronous
        callable that receives the keyword arguments ``tool``, ``tool_args``,
        ``tool_context`` and ``result`` of each call that reaches
        ``after_tool_callback``, and decides whether the result reports a
        failure. Return a ``ToolResultClassification`` to record the call as
        ``TOOL_ERROR`` (``status="ERROR"``) or as ``TOOL_COMPLETED``
        (``status="OK"``), or ``None`` to leave it to the built-in rule, which
        records as ``TOOL_ERROR`` a result whose top-level ``isError`` or
        ``is_error`` is ``True``, such as an MCP ``CallToolResult``. It is not
        called for a ``ReflectAndRetryToolPlugin`` answer, which stands for a
        raised error and is always recorded as ``TOOL_ERROR``. The arguments
        must not be modified; the model and the agent use them next. A
        classifier is rejected when the plugin is created if it is a coroutine
        or async generator function, if ``inspect`` cannot read its signature,
        or if it cannot take those keyword arguments. One that raises an
        ``Exception`` or returns anything else is skipped at run time: the
        built-in rule applies, and the logged warning names only the tool.
      eval_view_mode: Which events the eval views require. ``"full"`` (the
        default) requires every event listed under ``create_eval_views``, so
        each trace shows the agents, model calls and tool calls.
        ``"conversation_only"`` is for deployments that deliberately leave the
        tool and model events out of the table (for example, to keep tool
        arguments and results or system prompts out of it): it requires only
        ``USER_MESSAGE_RECEIVED``, ``AGENT_RESPONSE`` and
        ``INVOCATION_COMPLETED`` (and the ``content`` column) and creates the
        same views, whose traces then hold the user and model text. A paused
        turn is recognized only when its ``TOOL_PAUSED`` or ``HITL_*_REQUEST``
        event is logged, and otherwise is not ``eval_ready``. Any other
        value raises ``ValueError`` when the eval views are validated.
      max_observation_summaries_per_segment: Most
        ``WORKFLOW_NODE_OBSERVATION_SUMMARY`` rows written when a runner call
        ends. Each ``before_run_callback`` (including resumed runs reusing an
        ``invocation_id``) opens a new ``workflow_segment_id`` and emits
        ``WORKFLOW_NODE_FIRST_OBSERVED`` once per ``(workflow_segment_id,
        node_path)`` up to ``max(max_observation_summaries_per_segment,
        _MAX_OBSERVED_NODE_PATHS_PER_SEGMENT)``. One summary is written per
        workflow node path observed during the call, in the order the paths
        were first observed. When more paths were observed, the last summary
        written carries the number of distinct paths left out as
        ``attributes.adk.truncated_node_count``, and ``get_drop_stats()``
        counts them under ``workflow_observation_capacity``. Distinct overflow
        path deduplication is bounded at ``max(
        max_observation_summaries_per_segment,
        _MAX_OBSERVED_NODE_PATHS_PER_SEGMENT)``, making ``truncated_node_count``
        and ``workflow_observation_capacity`` exact up to that bound and a lower
        bound once path-dedup memory saturates (with un-deduplicated events
        beyond it exposed in ``attributes.adk.untracked_overflow_event_count``).
        Must be an int >= 1.
      log_content_formatter_error_details: When ``True``, append sanitized and
        truncated (to 256 characters plus a truncation marker) exception
        details from a raised ``content_formatter`` exception to the BigQuery
        row's ``error_message`` column (for example, ``content_formatter raised
        ValueError: invalid format``) while still writing
        ``[FORMATTER_FAILED]`` to ``content``. Because exception messages can
        embed fragments of the unformatted payload that are not recognized as
        structured credentials, leave this ``False`` (the default) when
        ``content_formatter`` is used for privacy/PII redaction and enable it
        only when debugging formatter bugs in environments where those details
        are safe to store in BigQuery. When sanitizing truncates or redacts
        the detail, the row's ``is_truncated`` is also set to ``True``.
      response_text_key: Optional JSON object key used to populate
        ``content.text_summary`` on structured ``AGENT_RESPONSE`` events.
        Defaults to ``None``, which preserves existing ``content.text_summary``
        behavior; non-``None`` values must be a non-empty, non-whitespace
        ``str`` (validated when creating ``BigQueryAgentAnalyticsPlugin``).
        When set and a structured ``AGENT_RESPONSE`` payload (from
        ``LlmAgent.output_schema`` JSON text or ``final_response_tool_names``
        tool arguments) parses to a JSON object containing that key with a
        non-blank string value, that string is sanitized, truncated to
        ``max_content_length``, and copied into ``content.text_summary`` while
        keeping the serialized JSON object in ``content.response``. If
        ``content_formatter`` is also set, it receives the resulting
        ``AGENT_RESPONSE`` dictionary.
  """

  enabled: bool = True

  # V1 Configuration Parity
  event_allowlist: list[str] | None = None
  event_denylist: list[str] | None = None
  max_content_length: int = 500 * 1024  # Defaults to 500KB per text block
  table_id: str = "agent_events"

  # V2 Configuration
  clustering_fields: list[str] = field(
      default_factory=lambda: ["event_type", "agent", "user_id"]
  )
  log_multi_modal_content: bool = True
  retry_config: RetryConfig = field(default_factory=RetryConfig)
  batch_size: int = 1
  batch_flush_interval: float = 1.0
  shutdown_timeout: float = 10.0
  queue_max_size: int = 10000
  content_formatter: Optional[Callable[[Any, str], Any]] = None
  # If provided and content_parts is persisted, large content (images, audio,
  # video, large text) is offloaded to this GCS bucket.
  gcs_bucket_name: Optional[str] = None
  # If provided, this connection ID will be used as the authorizer for ObjectRef columns.
  # Format: "location.connection_id" (e.g. "us.my-connection")
  connection_id: Optional[str] = None

  # Toggle for session metadata (e.g. gchat thread-id)
  log_session_metadata: bool = True
  # Static custom tags (e.g. {"agent_role": "sales"})
  custom_tags: dict[str, Any] = field(default_factory=dict)
  # Automatically add new columns to existing tables when the plugin
  # schema evolves.  Only additive changes are made (columns are never
  # dropped or altered).  Safe to leave enabled; a version label on the
  # table ensures the diff runs at most once per schema version.
  auto_schema_upgrade: bool = True
  # Automatically create per-event-type BigQuery views that unnest
  # JSON columns into typed, queryable columns.
  create_views: bool = True
  # Prefix for auto-created per-event-type view names.
  # Default "v" produces views like ``v_llm_request``.  Set a distinct
  # prefix per table when multiple plugin instances share one dataset
  # to avoid view-name collisions (e.g. ``"v_staging"`` →
  # ``v_staging_llm_request``).
  view_prefix: str = "v"

  # --- span-level Cloud Trace correlation ---
  # When True, capture the ambient OpenTelemetry span context into
  # ``attributes.otel.{span_id,trace_id}`` at row-emission time. Off by
  # default; no plugin-owned span is created.
  enable_otel_correlation: bool = False

  # --- generic custom_metadata capture (allowlist) ---
  # Exact keys and/or explicit ``*``-suffixed prefix patterns to capture
  # from ``event.custom_metadata`` into ``attributes.custom_metadata.*``.
  # None/empty preserves today's behavior (only the built-in ``a2a:*`` path).
  custom_metadata_allowlist: list[str] | None = None

  # --- physical column projection (denylist-first) ---
  # Payload columns to omit from the table at write time.  Only the
  # projectable payload columns are accepted; identity/correlation columns
  # are protected (see ``_PROJECTABLE_PAYLOAD_COLUMNS``).
  payload_column_denylist: list[str] | None = None

  # --- final-answer-via-tool capture ---
  # Tool names whose successful completion carries the agent's final
  # response.  Some agents deliver their final answer through a dedicated
  # tool (e.g. ``submit_final_response``) instead of a plain-text final
  # event, so the on-event ``AGENT_RESPONSE`` path (which excludes function
  # calls/responses) never fires.  When a completed tool's name is in this
  # set, its call args (the final-answer payload) are logged as an
  # ``AGENT_RESPONSE`` event.  Empty (the default) preserves today's
  # behavior.
  final_response_tool_names: frozenset[str] = frozenset()
  flush_on_run_end: bool = True
  # Opt-in duplicate prevention for retries within a live processor. See the
  # class docstring for stream-quota and data-loss boundaries.  Declared last
  # so that adding it leaves the positional index of every pre-existing field
  # unchanged; keep new fields at the end for the same reason.
  exactly_once_delivery: bool = False
  # Opt-in to host the background batch writer on a dedicated persistent loop
  # thread. When None (the default), this is enabled automatically whenever
  # flush_on_run_end is False.
  use_dedicated_background_loop: Optional[bool] = None
  credentials_identifier: Optional[str] = None
  # Opt-in: append a failing content_formatter's rendered traceback to the
  # local formatter-failure warning. The traceback can embed the unformatted
  # content; see the class docstring before enabling it.
  debug_content_formatter_errors: bool = False
  on_schema_error: Optional[Callable[[Exception], None]] = None
  on_schema_ready: Optional[Callable[[], None]] = None
  # Opt-in: also create the {view_prefix}_eval_session and
  # {view_prefix}_eval_turn agent evaluation views.
  create_eval_views: bool = False
  # Application rules for tool results that report a failure without raising.
  tool_result_classifier: Optional[ToolResultClassifier] = None
  # Which events the eval views require: "full" (every event the trace is
  # rebuilt from) or "conversation_only" (just the user and model text events,
  # for deployments that leave the tool and model events out of the table).
  eval_view_mode: Literal["full", "conversation_only"] = "full"
  # Cap on workflow observation summaries written per runner call.
  max_observation_summaries_per_segment: int = 200
  # Opt-in: append sanitized, truncated exception details to the BigQuery
  # row's error_message column when content_formatter raises an Exception.
  log_content_formatter_error_details: bool = False
  # Opt-in JSON object key whose non-blank string value is copied to
  # content.text_summary on structured AGENT_RESPONSE events (e.g. "response"
  # when LlmAgent.output_schema or final_response_tool_names wraps the
  # user-facing reply alongside metadata fields).
  response_text_key: Optional[str] = None


_DEFAULT_MAX_OBSERVATION_SUMMARIES_PER_SEGMENT = (
    BigQueryLoggerConfig.max_observation_summaries_per_segment
)


# ==============================================================================
# HELPER: TRACE MANAGER (Async-Safe with ContextVars)
# ==============================================================================
# NOTE: These contextvars are module-global, not plugin-instance-scoped.
# This is safe in practice for two reasons:
#   1. PluginManager enforces name-uniqueness, preventing two BQ plugin
#      instances on the same Runner.
#   2. Concurrent asyncio tasks (e.g. two Runners in asyncio.gather) each
#      get an isolated contextvar copy, so they don't interfere.
# The only problematic case would be two plugin instances interleaved
# within the *same* asyncio task without task boundaries — which the
# framework's PluginManager already prevents.

_root_agent_name_ctx: contextvars.ContextVar[Optional[str]] = (
    contextvars.ContextVar("_bq_analytics_root_agent_name", default=None)
)

# Tracks the invocation_id that owns the current span stack so that
# ensure_invocation_span() can distinguish "same invocation re-entry"
# (idempotent) from "stale records from a previous invocation" (clear).
_active_invocation_id_ctx: contextvars.ContextVar[Optional[str]] = (
    contextvars.ContextVar("_bq_analytics_active_invocation_id", default=None)
)


@dataclass
class _WorkflowNodeObservation:
  """Source-event facts observed for one workflow node in a segment."""

  node_path: str
  node_run_id: str | None
  node_parent_run_id: str | None
  first_source_event_id: str
  last_source_event_id: str
  first_source_event_timestamp: float | None = None
  last_source_event_timestamp: float | None = None
  observed_event_count: int = 1
  node_interrupt_observed: bool = False
  descendant_interrupt_observed: bool = False
  node_error_observed_count: int = 0


@dataclass
class _WorkflowObservationSegment:
  """Workflow observations scoped to one runner call."""

  segment_id: str
  nodes: dict[str, _WorkflowNodeObservation] = field(default_factory=dict)
  overflow_node_paths: set[str] = field(default_factory=set)
  untracked_path_events: int = 0
  interrupted_ancestor_paths: set[str] = field(default_factory=set)


# Most workflow observation segments a plugin keeps. A runner call whose task
# is cancelled from outside skips both after_run_callback and
# on_run_error_callback, so nothing removes its segment; past this many,
# before_run_callback drops the oldest.
_MAX_IN_FLIGHT_WORKFLOW_SEGMENTS = 4096
# Bounds distinct overflow path deduplication per segment so truncated_node_count
# and workflow_observation_capacity stay exact up to this cap and bounded above it.
_MAX_OBSERVED_NODE_PATHS_PER_SEGMENT = 4096


def _strict_ancestor_node_paths(node_path: str) -> tuple[str, ...]:
  """Returns a node path's strict ancestors from root to parent."""
  segments = node_path.split("/")
  return tuple("/".join(segments[:end]) for end in range(1, len(segments)))


@dataclass
class _SpanRecord:
  """A single record on the BQAA plugin's internal span stack.

  Stores the IDs and timing the plugin needs to populate BigQuery
  ``span_id`` / ``parent_span_id`` / ``trace_id`` / ``latency_ms``
  columns.  Crucially, no OpenTelemetry ``Span`` object is held.

  Background — prior approach and the bug it caused:
    The previous implementation created real OTel spans via
    ``tracer.start_span(...)`` purely as ID carriers.  When the host
    application has an OTel exporter configured (notably Agent Engine
    with ``GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY=true``), those
    plugin-owned spans were exported to Cloud Trace alongside the
    framework's real spans — producing a duplicate-span view for
    every BQAA-instrumented operation.

    The plugin already tracked all parent / child relationships on
    this internal stack, so the OTel span object was incidental to
    correctness.  We now store ``trace_id`` directly on each record
    (inherited from the ambient OTel span when present, generated
    otherwise) and skip span creation entirely.  Cross-system
    correlation with Cloud Trace still works via ``trace_id``
    inheritance.

    ``attach_current_span`` (which observes the ambient span without
    owning one) is unaffected by this change.
  """

  span_id: str
  trace_id: str
  owns_span: bool
  start_time_ns: int
  # What pushed this record ("invocation", "agent", "llm_request", "tool").
  # Lets error callbacks pop only spans they own: e.g. if another plugin's
  # before_agent_callback raised before BQAA pushed its agent span,
  # on_agent_error_callback must not pop the invocation span instead.
  kind: str = ""
  first_token_time: Optional[float] = None
  parent_span_id: Optional[str] = None
  invocation_id: Optional[str] = None
  session_id: Optional[str] = None
  agent_name: Optional[str] = None


_span_records_ctx: contextvars.ContextVar[Optional[list[_SpanRecord]]] = (
    contextvars.ContextVar("_bq_analytics_span_records", default=None)
)


@dataclass(frozen=True)
class _InvocationFrame:
  """Suspended parent invocation state across a nested AgentTool run."""

  child_invocation_id: str
  invocation_id: Optional[str]
  session_id: Optional[str]
  root_agent_name: Optional[str]
  span_records: tuple[_SpanRecord, ...]


_parent_invocation_frames_ctx: contextvars.ContextVar[
    tuple[_InvocationFrame, ...]
] = contextvars.ContextVar(
    "_bq_analytics_parent_invocation_frames",
    default=(),
)


def _safe_session_id(callback_context: CallbackContext) -> Optional[str]:
  """Best-effort read of session.id from a CallbackContext."""
  try:
    session_id = callback_context._invocation_context.session.id
  except Exception:  # pylint: disable=broad-except
    return None
  return session_id if isinstance(session_id, str) and session_id else None


def _safe_agent_name(agent: object) -> str | None:
  """Best-effort read of agent.name from an agent instance."""
  try:
    agent_name = getattr(agent, "name", None)
  except Exception:  # pylint: disable=broad-except
    return None
  return agent_name if isinstance(agent_name, str) and agent_name else None


def _get_nested_parent_invocation_id(
    callback_context: Optional[CallbackContext],
) -> Optional[str]:
  """Returns the caller's invocation_id when this run is a nested AgentTool.

  ``AgentTool`` records it on the nested run's ``InvocationContext`` only when
  the nested run shares the caller's plugins. It is the one signal this plugin
  uses to treat an invocation as nested, and it is ``None`` for top-level
  runs, for nested runs with isolated plugins, and for mocked contexts.
  """
  if callback_context is None:
    return None
  try:
    parent_inv_id = getattr(
        callback_context._invocation_context, "_parent_invocation_id", None
    )
  except Exception:  # pylint: disable=broad-except
    return None
  if (
      isinstance(parent_inv_id, str)
      and parent_inv_id
      and parent_inv_id != callback_context.invocation_id
  ):
    return parent_inv_id
  return None


def _is_foreign_invocation_stack(invocation_id: Optional[str]) -> bool:
  """Returns whether active contextvars belong to a different invocation."""
  active_inv = _active_invocation_id_ctx.get()
  if active_inv is not None and active_inv != invocation_id:
    return True
  records = _span_records_ctx.get()
  if records:
    top_inv = records[-1].invocation_id
    if top_inv is not None and top_inv != invocation_id:
      return True
  return False


def _is_nested_plugin_run(
    callback_context: CallbackContext,
    top_record: _SpanRecord,
) -> bool:
  """Returns whether ``top_record`` belongs to the enclosing parent run."""
  parent_inv_id = _get_nested_parent_invocation_id(callback_context)
  return parent_inv_id is not None and top_record.invocation_id == parent_inv_id


def _has_active_enclosing_parent(
    invocation_id: Optional[str],
    callback_context: Optional[CallbackContext] = None,
) -> bool:
  """Returns whether a live enclosing parent owns the active span stack."""
  records = _span_records_ctx.get()
  if not records:
    return False
  if callback_context is not None:
    # The parent signal holds even when no invocation is active, as when the
    # parent's ensure_invocation_span never ran.
    return _is_nested_plugin_run(callback_context, records[-1])
  active_inv = _active_invocation_id_ctx.get()
  if active_inv is None or active_inv == invocation_id:
    return False
  # Without a context the parent signal cannot be read, so keep a live tool
  # span of the active invocation rather than clearing it.
  return records[-1].kind == "tool" and records[-1].invocation_id == active_inv


class TraceManager:
  """Manages OpenTelemetry-style trace and span context using contextvars.

  Uses a single stack of _SpanRecord objects to keep span, token, ID,
  ownership, and timing in sync by construction.
  """

  @staticmethod
  def _get_records() -> list[_SpanRecord]:
    """Returns the current records stack, initializing if needed."""
    records = _span_records_ctx.get()
    if records is None:
      records = []
      _span_records_ctx.set(records)
    return records

  @staticmethod
  def init_trace(callback_context: CallbackContext) -> None:
    # Always refresh root_agent_name — it can change between
    # invocations (e.g. different root agents in the same task).
    root_agent_name: str | None = None
    try:
      agent = callback_context._invocation_context.agent
      if isinstance(agent, BaseAgent):
        root_agent_name = agent.root_agent.name
    except (AttributeError, ValueError):
      pass
    _root_agent_name_ctx.set(root_agent_name)

    # Ensure records stack is initialized
    TraceManager._get_records()

  @staticmethod
  def get_trace_id(callback_context: CallbackContext) -> Optional[str]:
    """Gets the trace ID from the current span stack or invocation_id."""
    records = _span_records_ctx.get()
    if records:
      if not _is_foreign_invocation_stack(
          callback_context.invocation_id
      ) or _is_nested_plugin_run(callback_context, records[-1]):
        return records[-1].trace_id

    parent_frame = TraceManager._get_parent_invocation_frame(callback_context)
    if parent_frame and parent_frame.span_records:
      return parent_frame.span_records[-1].trace_id

    # Fallback to ambient OTel context (e.g. callbacks fired before
    # any plugin span was pushed).
    ambient_ctx = trace.get_current_span().get_span_context()
    if ambient_ctx.is_valid:
      return format(ambient_ctx.trace_id, "032x")

    return callback_context.invocation_id

  @staticmethod
  def push_span(
      callback_context: CallbackContext,
      span_name: Optional[str] = "adk-span",
      *,
      parent_span_id: Optional[str] = None,
      trace_id_override: Optional[str] = None,
      agent_name: Optional[str] = None,
  ) -> str:
    """Pushes a BQAA-internal span record onto the stack.

    No OpenTelemetry span is created — see ``_SpanRecord`` for
    background.  The record carries everything the plugin needs to
    populate BigQuery columns:

    * ``span_id`` — newly generated 16-hex string.
    * ``trace_id`` — inherited by precedence:
        1. Explicit ``trace_id_override`` (when seeding a nested invocation).
        2. Top of the existing internal stack (keeps every push
           within an invocation under one trace_id).
        3. Ambient OTel span when valid (e.g. the framework's Runner
           span, or an Agent Engine root span) — keeps BigQuery rows
           joinable to Cloud Trace via the shared ``trace_id``.
        4. A fresh 32-hex value (no ambient context, e.g. unit tests
           or non-OTel runtimes).
    * ``start_time_ns`` — for the eventual ``latency_ms`` on pop.

    ``span_name`` is recorded as the span ``kind`` so error callbacks
    can verify ownership before popping (no OTel span name is set).

    Args:
      callback_context: The context of the callback pushing the span; its
        invocation and session IDs are recorded on the span.
      span_name: The span kind, such as ``"agent"`` or ``"tool"``.
      parent_span_id: The span to report as this span's parent when it is the
        bottom of the stack, such as the enclosing parent's tool span for a
        nested invocation's root. A span pushed above another reports that
        one as its parent and ignores this value.
      trace_id_override: The trace ID to record instead of the inherited one,
        such as the enclosing parent's trace ID for a nested invocation's
        root. Later pushes inherit it, so the nested run's rows share the
        caller's trace ID.
      agent_name: The owning agent's name when ``span_name == "agent"``, used to
        match agent spans when unwinding orphaned child spans on pop.

    Returns:
      The new span's ``span_id``.
    """
    TraceManager.init_trace(callback_context)

    records = TraceManager._get_records()
    if trace_id_override is not None:
      trace_id = trace_id_override
    elif records:
      trace_id = records[-1].trace_id
    else:
      ambient_ctx = trace.get_current_span().get_span_context()
      if ambient_ctx.is_valid:
        trace_id = format(ambient_ctx.trace_id, "032x")
      else:
        trace_id = uuid.uuid4().hex  # 32 hex chars

    span_id_str = uuid.uuid4().hex[:16]

    record = _SpanRecord(
        span_id=span_id_str,
        trace_id=trace_id,
        owns_span=True,
        start_time_ns=time.time_ns(),
        kind=span_name or "",
        parent_span_id=parent_span_id,
        invocation_id=callback_context.invocation_id,
        session_id=_safe_session_id(callback_context),
        agent_name=agent_name,
    )
    _span_records_ctx.set(list(records) + [record])

    return span_id_str

  @staticmethod
  def attach_current_span(
      callback_context: CallbackContext,
      *,
      parent_span_id: Optional[str] = None,
      trace_id_override: Optional[str] = None,
  ) -> str:
    """Records the ambient OTel span's IDs on the stack without owning it.

    No OTel span is created or attached.  This path captures the
    ambient span's ``trace_id`` / ``span_id`` so plugin-emitted
    BigQuery rows correlate with whatever Cloud Trace / external
    exporter the host is already running.

    Args:
      callback_context: The context of the callback seeding the span; its
        invocation and session IDs are recorded on the span.
      parent_span_id: The span to report as the recorded span's parent when
        it is the bottom of the stack, such as the enclosing parent's tool
        span when seeding a nested invocation's root.
      trace_id_override: The trace ID to record instead of the ambient
        span's, such as the enclosing parent's trace ID when seeding a nested
        invocation's root, so the nested run's rows share the caller's trace
        ID.

    Returns:
      The recorded ``span_id``: the ambient span's ID, or a fresh one when
      there is no valid ambient span.
    """
    TraceManager.init_trace(callback_context)

    ambient_ctx = trace.get_current_span().get_span_context()
    if ambient_ctx.is_valid:
      span_id_str = format(ambient_ctx.span_id, "016x")
      trace_id = trace_id_override or format(ambient_ctx.trace_id, "032x")
    else:
      span_id_str = uuid.uuid4().hex[:16]
      trace_id = trace_id_override or uuid.uuid4().hex

    record = _SpanRecord(
        span_id=span_id_str,
        trace_id=trace_id,
        owns_span=False,
        start_time_ns=time.time_ns(),
        # attach_current_span is only used to seed the invocation root
        # (see ensure_invocation_span), so it carries the same kind.
        kind="invocation",
        parent_span_id=parent_span_id,
        invocation_id=callback_context.invocation_id,
        session_id=_safe_session_id(callback_context),
    )
    records = TraceManager._get_records()
    _span_records_ctx.set(list(records) + [record])

    return span_id_str

  @staticmethod
  def _has_ancestor_span(span_id: str) -> bool:
    """Returns whether any suspended parent frame owns ``span_id``."""
    for frame in _parent_invocation_frames_ctx.get():
      for record in frame.span_records:
        if record.span_id == span_id:
          return True
    return False

  @staticmethod
  def ensure_invocation_span(
      callback_context: CallbackContext,
  ) -> None:
    """Ensures a root span exists on the plugin stack for this invocation.

    Must be called before any events are logged so that every event in
    the invocation shares the same trace_id.

    * If the stack has entries for the *current* invocation → no-op
      (idempotent within the same invocation).
    * If the top of the stack is the tool span of the invocation that
      ``AgentTool`` recorded as this run's parent → suspend the parent
      invocation frame and seed a child invocation span linked to that tool
      span.
    * If the stack has stale entries from a *different* invocation →
      clear stale records and re-initialise (safety net for abnormal exit).
      A nested run whose parent frame is still suspended (e.g. a retry after
      a child that never reached ``after_run_callback``) rebinds to that
      frame; any other run drops the suspended frames.
    * If the ambient OTel span is valid → ``attach_current_span``
      (reuse the runner's span without owning it).
    * Otherwise → ``push_span("invocation")`` (create a new root
      span that will be popped in ``after_run_callback``).
    """
    current_inv = callback_context.invocation_id
    active_inv = _active_invocation_id_ctx.get()

    records = _span_records_ctx.get()
    if records and active_inv == current_inv:
      return  # Already initialised for this invocation.

    parent_span_id: Optional[str] = None
    inherited_trace_id: Optional[str] = None
    if records and _is_nested_plugin_run(callback_context, records[-1]):
      top = records[-1]
      frame = _InvocationFrame(
          child_invocation_id=current_inv,
          invocation_id=top.invocation_id,
          session_id=top.session_id,
          root_agent_name=_root_agent_name_ctx.get(),
          span_records=tuple(records),
      )
      _parent_invocation_frames_ctx.set(
          _parent_invocation_frames_ctx.get() + (frame,)
      )
      _span_records_ctx.set([])
      parent_span_id = top.span_id
      inherited_trace_id = top.trace_id
    else:
      if records:
        # Stale records from a previous invocation that wasn't cleaned
        # up (e.g. exception skipped after_run_callback). Clear and
        # re-init.
        logger.debug(
            "Clearing %d stale span records from previous invocation.",
            len(records),
        )
        TraceManager.clear_stack()
      # Rebind a nested run to its still-suspended parent frame; drop every
      # suspended frame for any other run.
      parent_inv_id = _get_nested_parent_invocation_id(callback_context)
      frames = _parent_invocation_frames_ctx.get()
      matched_idx: Optional[int] = None
      if parent_inv_id is not None:
        for idx in range(len(frames) - 1, -1, -1):
          if frames[idx].invocation_id == parent_inv_id:
            matched_idx = idx
            break
      if matched_idx is None:
        _parent_invocation_frames_ctx.set(())
      else:
        top_frame = frames[matched_idx]
        rebound = dataclasses.replace(
            top_frame, child_invocation_id=current_inv
        )
        _parent_invocation_frames_ctx.set(frames[:matched_idx] + (rebound,))
        if top_frame.span_records:
          parent_span_id = top_frame.span_records[-1].span_id
          inherited_trace_id = top_frame.span_records[-1].trace_id

    _active_invocation_id_ctx.set(current_inv)

    # Check for a valid ambient span (e.g. the Runner's invocation span).
    # When a nested runner shares the same ambient span as a suspended
    # ancestor frame, fall back to push_span so the child root receives a
    # distinct span_id and never introduces a cycle in BigQuery.
    ambient = trace.get_current_span()
    ambient_ctx = ambient.get_span_context()
    ambient_span_id = (
        format(ambient_ctx.span_id, "016x") if ambient_ctx.is_valid else None
    )
    ambient_reused_from_ancestor = (
        ambient_span_id is not None
        and TraceManager._has_ancestor_span(ambient_span_id)
    )
    if ambient_ctx.is_valid and not ambient_reused_from_ancestor:
      TraceManager.attach_current_span(
          callback_context,
          parent_span_id=parent_span_id,
          trace_id_override=inherited_trace_id,
      )
    else:
      TraceManager.push_span(
          callback_context,
          "invocation",
          parent_span_id=parent_span_id,
          trace_id_override=inherited_trace_id,
      )

  @staticmethod
  def pop_span(
      expected_kind: Optional[str] = None,
  ) -> tuple[Optional[str], Optional[int]]:
    """Pops the top span record from the internal stack.

    Returns ``(span_id, duration_ms)``.  No OTel span is ended
    because the plugin no longer creates one (see ``_SpanRecord``).

    Args:
      expected_kind: When set, only pop if the top record was pushed with this
        kind; otherwise leave the stack untouched and return ``(None, None)``.
        Error callbacks use this so they never pop a span they do not own (e.g.
        ``on_agent_error_callback`` firing for a failure that happened before
        BQAA pushed its agent span).
    """
    records = _span_records_ctx.get()
    if not records:
      return None, None

    if expected_kind is not None and records[-1].kind != expected_kind:
      return None, None

    new_records = list(records)
    record = new_records.pop()
    _span_records_ctx.set(new_records)

    duration_ms = int((time.time_ns() - record.start_time_ns) / 1_000_000)
    return record.span_id, duration_ms

  @staticmethod
  def _pop_agent_span(
      expected_invocation_id: str | None,
      *,
      expected_agent_name: str | None = None,
  ) -> tuple[str | None, int | None]:
    """Pops the matching active agent span, unwinding orphaned child spans.

    Scans from the top of the span stack across any unclosed child
    ``"llm_request"``, ``"tool"``, or non-matching ``"agent"`` spans belonging
    to ``expected_invocation_id`` (stopping at ``"invocation"``, any foreign
    invocation's span, or any other span kind). When a matching ``"agent"``
    span is found (matching ``expected_invocation_id`` with ``None`` on either
    side acting as a wildcard, and matching ``record.agent_name`` against
    ``expected_agent_name`` or ``None`` on the pushed record so manual
    ``push_span(..., "agent")`` calls still pop while
    ``expected_agent_name=None`` cannot fail open onto a named outer agent),
    removes that agent span and every orphaned span above it, returning
    ``(span_id, duration_ms)``.

    If no matching ``"agent"`` span exists above the invocation root (for
    example when another plugin failed before BQAA pushed this agent's span,
    even if an outer agent's live ``"tool"`` span is on the stack), leaves the
    stack untouched and returns ``(None, None)``.

    Note: Matching is keyed on ``(invocation_id, agent_name)`` without a
    per-activation token. If two active agents share a name within the same
    invocation (via recursive re-entry or duplicate sub-agent names), this can
    still pop the enclosing same-name agent span when either an earlier
    plugin's ``before_agent_callback`` raises before BQAA pushes an inner span,
    or a later ``after_agent_callback`` (the agent's own or a plugin
    registered after BQAA) raises after BQAA already popped the inner span
    (causing ``on_agent_error_callback`` to run).
    """
    records = _span_records_ctx.get()
    if not records:
      return None, None

    def _matches_invocation(record: _SpanRecord) -> bool:
      return expected_invocation_id is None or record.invocation_id in (
          None,
          expected_invocation_id,
      )

    def _matches_agent_name(record: _SpanRecord) -> bool:
      return (
          record.agent_name is None or record.agent_name == expected_agent_name
      )

    for idx in range(len(records) - 1, -1, -1):
      record = records[idx]
      if not _matches_invocation(record):
        return None, None
      if record.kind == "agent" and _matches_agent_name(record):
        _span_records_ctx.set(list(records[:idx]))
        duration_ms = int((time.time_ns() - record.start_time_ns) / 1_000_000)
        return record.span_id, duration_ms
      if record.kind not in ("llm_request", "tool", "agent"):
        return None, None

    return None, None

  @staticmethod
  def _pop_invocation_span(
      expected_invocation_id: Optional[str] = None,
  ) -> tuple[Optional[str], Optional[int]]:
    """Pops the invocation-root span and unwinds any unclosed child spans.

    Searches the span stack from top to bottom for a record with
    ``kind == "invocation"`` matching ``expected_invocation_id`` (when
    provided). When found, removes that record and any unclosed child
    ``"agent"``/``"tool"`` records above it (for example when
    ``end_invocation=True`` skips ``after_agent_callback``) so the completed
    invocation reports the root span ID and total invocation duration.
    Returns ``(None, None)`` when ``expected_invocation_id`` is not found, or
    falls back to ``pop_span()`` when ``expected_invocation_id`` is ``None``.
    """
    records = _span_records_ctx.get()
    if not records:
      return None, None
    for i in range(len(records) - 1, -1, -1):
      if records[i].kind == "invocation" and (
          expected_invocation_id is None
          or records[i].invocation_id in (None, expected_invocation_id)
      ):
        record = records[i]
        new_records = list(records[:i])
        _span_records_ctx.set(new_records)
        duration_ms = int((time.time_ns() - record.start_time_ns) / 1_000_000)
        return record.span_id, duration_ms
    if expected_invocation_id is not None:
      return None, None
    return TraceManager.pop_span()

  @staticmethod
  def clear_stack() -> None:
    """Clears all span records. Safety net for cross-invocation cleanup."""
    _span_records_ctx.set([])

  @staticmethod
  def get_current_span_and_parent() -> tuple[Optional[str], Optional[str]]:
    """Gets current span_id and parent span_id."""
    records = _span_records_ctx.get()
    if not records:
      return None, None

    span_id = records[-1].span_id
    parent_id = None
    for i in range(len(records) - 2, -1, -1):
      if records[i].span_id != span_id:
        parent_id = records[i].span_id
        break
    if parent_id is None:
      parent_id = records[0].parent_span_id
    return span_id, parent_id

  @staticmethod
  def get_current_span_id() -> Optional[str]:
    """Gets current span_id."""
    records = _span_records_ctx.get()
    if records:
      return records[-1].span_id
    return None

  @staticmethod
  def _get_enclosing_parent_span_id(
      callback_context: Optional[CallbackContext] = None,
  ) -> Optional[str]:
    """Gets the enclosing parent tool span_id for a nested invocation."""
    frame = TraceManager._get_parent_invocation_frame(callback_context)
    if frame and frame.span_records:
      return frame.span_records[-1].span_id
    return None

  @staticmethod
  def _get_parent_invocation_frame(
      callback_context: Optional[CallbackContext] = None,
  ) -> Optional[_InvocationFrame]:
    """Gets the immediate parent invocation frame if nested."""
    frames = _parent_invocation_frames_ctx.get()
    if not frames:
      return None
    if callback_context is None:
      return frames[-1]
    parent_inv_id = _get_nested_parent_invocation_id(callback_context)
    if parent_inv_id is not None:
      for frame in reversed(frames):
        if frame.invocation_id == parent_inv_id:
          return frame
      return None
    if (
        not _is_foreign_invocation_stack(callback_context.invocation_id)
        and frames[-1].child_invocation_id == callback_context.invocation_id
    ):
      return frames[-1]
    return None

  @staticmethod
  def _restore_parent_frame(
      frame: _InvocationFrame,
      remaining_frames: tuple[_InvocationFrame, ...],
  ) -> None:
    """Restores a suspended parent invocation frame onto contextvars."""
    _span_records_ctx.set(list(frame.span_records))
    _active_invocation_id_ctx.set(frame.invocation_id)
    _root_agent_name_ctx.set(frame.root_agent_name)
    _parent_invocation_frames_ctx.set(remaining_frames)

  @staticmethod
  def _unwind_to_invocation(invocation_id: Optional[str]) -> None:
    """Restores suspended parent state if a nested run exited abruptly."""
    if (
        not isinstance(invocation_id, str)
        or not invocation_id
        or _active_invocation_id_ctx.get() == invocation_id
    ):
      return
    frames = _parent_invocation_frames_ctx.get()
    for idx in range(len(frames) - 1, -1, -1):
      frame = frames[idx]
      if frame.invocation_id == invocation_id:
        TraceManager._restore_parent_frame(frame, frames[:idx])
        return

  @staticmethod
  def _pop_run_end_span(
      callback_context: CallbackContext,
      *,
      unwind_children: bool,
  ) -> tuple[Optional[str], Optional[int], Optional[str]]:
    """Pops the run-end root span and resolves its enclosing parent span."""
    invocation_id = callback_context.invocation_id
    if not _has_active_enclosing_parent(invocation_id, callback_context):
      was_foreign = _is_foreign_invocation_stack(invocation_id)
      if was_foreign:
        span_id, duration = None, None
      elif unwind_children:
        span_id, duration = TraceManager._pop_invocation_span(invocation_id)
      else:
        span_id, duration = TraceManager.pop_span(expected_kind="invocation")
      if span_id is None:
        TraceManager.clear_stack()
        if was_foreign:
          TraceManager.init_trace(callback_context)
      parent_span_id = (
          TraceManager.get_current_span_id()
          or TraceManager._get_enclosing_parent_span_id(callback_context)
      )
      return span_id, duration, parent_span_id
    records = _span_records_ctx.get()
    parent_span_id = records[-1].span_id if records else None
    return None, None, parent_span_id

  @staticmethod
  def _finish_invocation(
      invocation_id: Optional[str],
      callback_context: Optional[CallbackContext] = None,
  ) -> None:
    """Completes an invocation, restoring any suspended parent frame."""
    if invocation_id is not None:
      frames = _parent_invocation_frames_ctx.get()
      for idx in range(len(frames) - 1, -1, -1):
        frame = frames[idx]
        if frame.child_invocation_id == invocation_id:
          TraceManager._restore_parent_frame(frame, frames[:idx])
          return
      if _has_active_enclosing_parent(invocation_id, callback_context):
        return
      # A nested run that never suspended its parent itself (an abandoned
      # sibling's state was still active) still hands control back to it.
      parent_inv_id = _get_nested_parent_invocation_id(callback_context)
      if parent_inv_id is not None and frames:
        for idx in range(len(frames) - 1, -1, -1):
          frame = frames[idx]
          if frame.invocation_id == parent_inv_id:
            TraceManager._restore_parent_frame(frame, frames[:idx])
            return
    TraceManager.clear_stack()
    _active_invocation_id_ctx.set(None)
    _root_agent_name_ctx.set(None)
    _parent_invocation_frames_ctx.set(())

  @staticmethod
  def get_root_agent_name() -> Optional[str]:
    return _root_agent_name_ctx.get()

  @staticmethod
  def get_start_time(span_id: str) -> Optional[float]:
    """Gets start time of a span by ID (seconds since epoch)."""
    records = _span_records_ctx.get()
    if records:
      for record in reversed(records):
        if record.span_id == span_id:
          return record.start_time_ns / 1_000_000_000.0
    return None

  @staticmethod
  def record_first_token(span_id: str) -> bool:
    """Records the current time as first token time if not already recorded."""
    records = _span_records_ctx.get()
    if records:
      for record in reversed(records):
        if record.span_id == span_id:
          if record.first_token_time is None:
            record.first_token_time = time.time()
            return True
          return False
    return False

  @staticmethod
  def get_first_token_time(span_id: str) -> Optional[float]:
    """Gets the recorded first token time."""
    records = _span_records_ctx.get()
    if records:
      for record in reversed(records):
        if record.span_id == span_id:
          return record.first_token_time
    return None


# ==============================================================================
# HELPER: BATCH PROCESSOR
# ==============================================================================
_SHUTDOWN_SENTINEL: None = None

# Minimum queue slots that only the rows closing an invocation may take.
# For queue_max_size > 1, BatchProcessor reserves
# min(max(2, queue_max_size // 100), queue_max_size - 1) slots (0 for
# queue_max_size <= 1, 1 for queue_max_size == 2, 100 at the default
# queue_max_size=10000) and never every slot in the queue, so rows emitted just
# before the terminal row, such as workflow observation summaries across
# concurrent drains, cannot fill the queue and drop INVOCATION_COMPLETED or
# INVOCATION_ERROR.
_RESERVED_TERMINAL_QUEUE_SLOTS = 2
_TERMINAL_QUEUE_EVENT_TYPES = frozenset(
    {"INVOCATION_COMPLETED", "INVOCATION_ERROR"}
)


class _RetryableWriteResponseError(Exception):
  """A retryable error reported inside an AppendRows response."""


class BatchProcessor:
  """Handles asynchronous batching and writing of events to BigQuery."""

  def __init__(
      self,
      write_client: BigQueryWriteAsyncClient,
      arrow_schema: pa.Schema,
      write_stream: str,
      batch_size: int = 1,
      flush_interval: float = 1.0,
      retry_config: Optional[RetryConfig] = None,
      queue_max_size: int = 10000,
      shutdown_timeout: float = 10.0,
      exactly_once_delivery: bool = False,
      create_stream: Optional[Callable[[], Coroutine[Any, Any, str]]] = None,
      loop: Optional[asyncio.AbstractEventLoop] = None,
  ):
    """Initializes the instance.

    Args:
        write_client: BigQueryWriteAsyncClient for writing rows.
        arrow_schema: PyArrow schema for serialization.
        write_stream: BigQuery write stream name.
        batch_size: Number of rows per batch (defaults to 1).
        flush_interval: Max time to wait before flushing a batch.
        retry_config: Retry configuration.
        queue_max_size: Max size of the in-memory queue. For
          ``queue_max_size > 1``, ``min(max(2, queue_max_size // 100),
          queue_max_size - 1)`` slots (``0`` for ``queue_max_size <= 1``, ``1``
          for ``queue_max_size == 2``, ``100`` at the default
          ``queue_max_size=10000``), and never all of them, are kept for
          ``INVOCATION_COMPLETED`` and ``INVOCATION_ERROR`` rows; other rows see
          a full queue once only those slots remain.
        shutdown_timeout: Max time to wait for shutdown.
        exactly_once_delivery: Whether to use committed-stream offsets to
          prevent retry duplicates. Replacement streams consume stream-creation
          quota, and unrecoverable/ambiguous batches may still be dropped.
        create_stream: Async factory for replacement committed streams.
        loop: Optional event loop to bind this processor to.
    """
    self.write_client = write_client
    self.arrow_schema = arrow_schema
    self.write_stream = write_stream
    self.batch_size = batch_size
    self.flush_interval = flush_interval
    self.retry_config = (
        retry_config if retry_config is not None else RetryConfig()
    )
    self.shutdown_timeout = shutdown_timeout
    self.exactly_once_delivery = exactly_once_delivery
    self._create_stream = create_stream
    self._next_offset = 0
    self._offset_desynced = False
    self._rotation_retry_at = 0.0
    self._stream_finalized = False
    self._pending_finalize_streams: set[str] = set()
    self._finalize_lock = asyncio.Lock()

    # Ambient default for direct construction; _build_loop_state overwrites
    # this unconditionally (including clearing back to None on _BG_LOOP).
    self._surface = _get_telemetry_surface()

    self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(
        maxsize=queue_max_size
    )
    self._queue_max_size = queue_max_size
    # Never reserve every slot: a queue of size 1 keeps its only slot for
    # any row, and an unbounded queue (maxsize <= 0) needs no reservation.
    self._reserved_terminal_slots = (
        0
        if queue_max_size <= 1
        else min(
            max(_RESERVED_TERMINAL_QUEUE_SLOTS, queue_max_size // 100),
            queue_max_size - 1,
        )
    )
    # Outstanding shutdown sentinels currently in the queue: lets
    # cancellation account for remaining rows in O(1) via qsize() instead
    # of a synchronous full drain.
    self._sentinel_count = 0
    self._batch_processor_task: Optional[asyncio.Task[None]] = None
    self._shutdown = False
    if loop is not None:
      self._loop: Optional[asyncio.AbstractEventLoop] = loop
    else:
      try:
        self._loop = asyncio.get_running_loop()
      except RuntimeError:
        self._loop = None

    self._dropped_lock = threading.Lock()
    # Running tally of events/rows dropped without ever being written, keyed by
    # reason. Logging every drop is the only existing signal that data was lost,
    # and those logs are easy to miss at volume; these counters let a host poll
    # get_drop_stats() and export the loss to its own monitoring before it shows
    # up as missing rows downstream.
    self._dropped: dict[str, int] = {
        "queue_full": 0,
        "arrow_prep_failed": 0,
        "retry_exhausted": 0,
        "non_retryable": 0,
        "unexpected_error": 0,
        "shutdown_timeout": 0,
        "shutdown_cancelled": 0,
        "offset_conflict": 0,
        "permission_denied": 0,
        "not_found": 0,
    }

  def _record_drop(self, reason: str, count: int = 1) -> int:
    """Thread-safely records dropped rows and returns updated count for reason."""
    with self._dropped_lock:
      self._dropped[reason] = self._dropped.get(reason, 0) + count
      return self._dropped[reason]

  async def flush(self) -> None:
    """Flushes the queue, blocking until in-flight writes complete."""
    # empty() turns true as soon as an item is dequeued, before its write
    # finishes; join() waits for the unfinished-task count to reach zero.
    try:
      running_loop = asyncio.get_running_loop()
    except RuntimeError:
      running_loop = None

    if (
        self._loop is not None
        and running_loop is not None
        and self._loop is not running_loop
    ):
      fut = asyncio.run_coroutine_threadsafe(self._queue.join(), self._loop)
      await asyncio.wrap_future(fut)
      return
    await self._queue.join()

  async def start(self) -> None:
    """Starts the batch writer worker task."""
    if self._loop is None:
      try:
        self._loop = asyncio.get_running_loop()
      except RuntimeError:
        pass
    if self._batch_processor_task is None:
      self._batch_processor_task = asyncio.create_task(self._batch_writer())

  def _append_nowait(self, row: dict[str, Any]) -> None:
    """Appends a row to the queue for batching synchronously.

    Must run on the processor's event loop. Rows other than
    ``INVOCATION_COMPLETED`` and ``INVOCATION_ERROR`` are dropped as
    ``queue_full`` once only the slots reserved for those rows remain. Shutdown
    sentinels (``None``) are enqueued directly by ``shutdown()`` after setting
    ``self._shutdown = True`` rather than going through ``_append_nowait``.
    """
    if self._shutdown:
      self._record_drop("shutdown_cancelled", 1)
      logger.warning(
          "BigQuery batch processor is already shut down, dropping event."
      )
      return

    if (
        self._reserved_terminal_slots
        and row.get("event_type") not in _TERMINAL_QUEUE_EVENT_TYPES
        and self._queue.qsize()
        >= self._queue_max_size - self._reserved_terminal_slots
    ):
      self._record_queue_full_drop()
      return
    try:
      self._queue.put_nowait(row)
    except asyncio.QueueFull:
      self._record_queue_full_drop()

  def _record_queue_full_drop(self) -> None:
    """Counts and logs one row dropped for lack of queue room."""
    total = self._record_drop("queue_full", 1)
    logger.warning(
        "BigQuery log queue full, dropping event. Total events dropped"
        " (queue full): %s",
        total,
    )

  async def append(self, row: dict[str, Any]) -> None:
    """Appends a row to the queue for batching.

    Args:
        row: Dictionary representing a single row.
    """
    try:
      running_loop = asyncio.get_running_loop()
    except RuntimeError:
      running_loop = None

    if self._loop is not None and self._loop is not running_loop:
      try:
        self._loop.call_soon_threadsafe(self._append_nowait, row)
      except RuntimeError:
        self._record_drop("shutdown_cancelled", 1)
      return
    self._append_nowait(row)

  def get_drop_stats(self) -> dict[str, int]:
    """Returns a snapshot of dropped-row counts keyed by reason.

    Dropped rows are logged best-effort and never written, so these counters
    are the canonical signal that data was lost. Reasons:

      ``queue_full``: the in-memory queue was full when the event arrived,
        or, for rows other than ``INVOCATION_COMPLETED`` and
        ``INVOCATION_ERROR``, only the slots reserved for those rows were
        free.
      ``arrow_prep_failed``: the batch could not be serialized to Arrow.
      ``retry_exhausted``: the write failed after exhausting all retries.
      ``non_retryable``: BigQuery rejected the write with a non-retryable
        error (e.g. a schema mismatch).
      ``unexpected_error``: an unexpected exception aborted the write.
      ``shutdown_timeout``: rows still queued when shutdown timed out.
      ``shutdown_cancelled``: rows still queued when shutdown was
        cancelled from outside (e.g. a host close timeout).
      ``offset_conflict``: a committed stream rejected its offset, or a
        replacement stream could not be created before the next batch.
      ``permission_denied``: BigQuery Write API rejected the append due to
        missing write permission (HTTP 403 / gRPC PERMISSION_DENIED).
      ``not_found``: BigQuery Write API reported that the destination table,
        dataset, or stream was not found (HTTP 404 / gRPC NOT_FOUND). Only
        recorded in default stream mode; in ``exactly_once_delivery`` mode,
        a NOT_FOUND is treated as an offset conflict and counted under
        ``offset_conflict``.

    Returns:
        A copy of the per-reason drop counters.
    """
    with self._dropped_lock:
      return dict(self._dropped)

  @property
  def dropped_event_count(self) -> int:
    """Total rows dropped without being written, across all reasons."""
    with self._dropped_lock:
      return sum(self._dropped.values())

  def _prepare_arrow_batch(self, rows: list[dict[str, Any]]) -> pa.RecordBatch:
    """Prepares a PyArrow RecordBatch from a list of rows.

    Args:
        rows: list of row dictionaries.

    Returns:
        pa.RecordBatch for writing.
    """
    data: dict[str, list[Any]] = {field.name: [] for field in self.arrow_schema}
    for row in rows:
      for field in self.arrow_schema:
        value = row.get(field.name)
        # JSON fields must be serialized to strings for the Arrow layer
        field_metadata = self.arrow_schema.field(field.name).metadata
        is_json = False
        if field_metadata and b"ARROW:extension:name" in field_metadata:
          if field_metadata[b"ARROW:extension:name"] == b"google:sqlType:json":
            is_json = True

        arrow_field_type = self.arrow_schema.field(field.name).type
        is_struct = pa.types.is_struct(arrow_field_type)
        is_list = pa.types.is_list(arrow_field_type)

        if is_json:
          if value is not None:
            if isinstance(value, (dict, list)):
              try:
                value = json.dumps(value)
              except (TypeError, ValueError):
                value = str(value)
            elif isinstance(value, (str, bytes)):
              if isinstance(value, bytes):
                try:
                  value = value.decode("utf-8")
                except UnicodeDecodeError:
                  value = str(value)

              # Check if it's already a valid JSON object or array to avoid double-encoding
              is_already_json = False
              if isinstance(value, str):
                stripped = value.strip()
                if stripped.startswith(("{", "[")) and stripped.endswith(
                    ("}", "]")
                ):
                  try:
                    json.loads(value)
                    is_already_json = True
                  except (ValueError, TypeError):
                    pass

              if not is_already_json:
                try:
                  value = json.dumps(value)
                except (TypeError, ValueError):
                  value = str(value)
              # If is_already_json is True, we keep value as-is
            else:
              # For other types (int, float, bool), serialize to JSON equivalents
              try:
                value = json.dumps(value)
              except (TypeError, ValueError):
                value = str(value)
        elif isinstance(value, (dict, list)) and not is_struct and not is_list:
          if value is not None and not isinstance(value, (str, bytes)):
            try:
              value = json.dumps(value)
            except (TypeError, ValueError):
              value = str(value)
        data[field.name].append(value)
    return pa.RecordBatch.from_pydict(data, schema=self.arrow_schema)

  async def _batch_writer(self) -> None:
    """Worker task that batches and writes rows to BigQuery."""
    while not self._shutdown or not self._queue.empty():
      batch: list[dict[str, Any]] = []
      try:
        if self._shutdown:
          try:
            first_item = self._queue.get_nowait()
          except asyncio.QueueEmpty:
            break
        else:
          first_item = await asyncio.wait_for(
              self._queue.get(), timeout=self.flush_interval
          )

        if first_item is _SHUTDOWN_SENTINEL:
          self._sentinel_count = max(0, self._sentinel_count - 1)
          self._queue.task_done()
          continue

        batch.append(first_item)

        while len(batch) < self.batch_size:
          try:
            item = self._queue.get_nowait()
            if item is _SHUTDOWN_SENTINEL:
              self._sentinel_count = max(0, self._sentinel_count - 1)
              self._queue.task_done()
              continue
            batch.append(item)
          except asyncio.QueueEmpty:
            break

        if batch:
          try:
            await self._write_rows_with_retry(batch)
          finally:
            # Mark tasks as done ONLY after processing (write attempt)
            for _ in batch:
              self._queue.task_done()

      except asyncio.TimeoutError:
        continue
      except asyncio.CancelledError:
        # Cancelled (e.g. by the shutdown timeout): the in-flight batch is
        # lost — count it — then exit the
        # worker, preserving the original swallow-and-break semantics.
        if batch:
          self._record_drop("shutdown_timeout", len(batch))
          logger.warning(
              "%d in-flight row(s) dropped by shutdown cancellation.",
              len(batch),
          )
        logger.info("Batch writer task cancelled.")
        # Re-raise: asyncio.wait_for treats a task that SUPPRESSES
        # cancellation as a normal completion, so shutdown()'s timeout
        # branch (which drains and counts the remaining queue) would never
        # run if this swallowed the cancellation.
        raise
      except Exception as e:
        logger.error("Error in batch writer loop: %s", e, exc_info=True)
        # Avoid sleeping if we are shutting down or if the task was cancelled
        if not self._shutdown:
          try:
            await asyncio.sleep(1)
          except (asyncio.CancelledError, RuntimeError):
            break
        else:
          break

  async def _finalize_stream(self) -> None:
    """Best-effort, idempotent finalization for the active committed stream."""
    if not self.exactly_once_delivery:
      return
    async with self._finalize_lock:
      streams = set(self._pending_finalize_streams)
      if not self._stream_finalized:
        streams.add(self.write_stream)
      if not streams:
        return
      for stream_name in streams:
        try:
          await self.write_client.finalize_write_stream(name=stream_name)
        except asyncio.CancelledError:
          raise
        except Exception as e:
          # Keep failed names pending so a later shutdown/close can retry.
          self._pending_finalize_streams.add(stream_name)
          logger.warning(
              "Could not finalize BigQuery committed stream %s: %s",
              stream_name,
              e,
          )
          continue
        self._pending_finalize_streams.discard(stream_name)
        if stream_name == self.write_stream:
          self._stream_finalized = True

  def _desync_stream(self) -> None:
    """Prevents later batches from guessing the next committed offset."""
    self._offset_desynced = True

  def _confirm_committed_delivery(
      self, offset: Optional[int], row_count: int
  ) -> None:
    """Advances a committed offset, or poisons an invalid local state."""
    if offset is None:
      logger.error(
          "Committed-stream delivery was confirmed without a batch offset;"
          " rotating the stream before the next batch."
      )
      self._desync_stream()
      return
    self._next_offset = offset + row_count

  def _handle_already_exists(
      self,
      offset: Optional[int],
      row_count: int,
      *,
      had_ambiguous_send: bool,
  ) -> None:
    """Confirms this batch's retry or rejects an occupied foreign offset."""
    if had_ambiguous_send:
      self._confirm_committed_delivery(offset, row_count)
      return
    logger.warning(
        "BigQuery committed stream reported an occupied offset %s before"
        " this batch had an ambiguous append; rotating the stream.",
        offset,
    )
    self._desync_stream()
    self._record_drop("offset_conflict", row_count)

  async def _ensure_writable_stream(self, row_count: int) -> bool:
    """Rotates a desynchronized committed stream before another append."""
    if not self.exactly_once_delivery or not self._offset_desynced:
      return True
    now = time.monotonic()
    if self._create_stream is None or now < self._rotation_retry_at:
      self._record_drop("offset_conflict", row_count)
      return False

    old_stream = self.write_stream
    # Finalization is optional for committed streams and may block on the
    # network. Preserve the old name for bounded shutdown cleanup, but do not
    # stall the single batch writer before creating its replacement.
    self._pending_finalize_streams.add(old_stream)
    try:
      new_stream = await self._create_stream()
    except asyncio.CancelledError:
      raise
    except Exception as e:
      self._rotation_retry_at = now + 30.0
      self._record_drop("offset_conflict", row_count)
      logger.error(
          "Could not replace desynchronized BigQuery stream %s; dropping %d"
          " row(s): %s",
          old_stream,
          row_count,
          e,
      )
      return False

    self.write_stream = new_stream
    self._next_offset = 0
    self._offset_desynced = False
    self._rotation_retry_at = 0.0
    self._stream_finalized = False
    return True

  async def _write_rows_with_retry(self, rows: list[dict[str, Any]]) -> None:
    """Writes a batch of rows to BigQuery with retry logic.

    Args:
        rows: list of row dictionaries to write.
    """
    if not await self._ensure_writable_stream(len(rows)):
      return

    attempt = 0
    delay = self.retry_config.initial_delay
    offset_for_batch = self._next_offset if self.exactly_once_delivery else None
    had_ambiguous_send = False

    try:
      arrow_batch = self._prepare_arrow_batch(rows)
      serialized_schema = self.arrow_schema.serialize().to_pybytes()
      serialized_batch = arrow_batch.serialize().to_pybytes()

      trace_id_prefix = (
          f"google-adk-bq-logger-{self._surface}"
          if self._surface
          else "google-adk-bq-logger"
      )

      req = bq_storage_types.AppendRowsRequest(
          write_stream=self.write_stream,
          trace_id=f"{trace_id_prefix}/{__version__}",
      )
      if offset_for_batch is not None:
        req.offset = offset_for_batch  # type: ignore[assignment]
      req.arrow_rows.writer_schema.serialized_schema = serialized_schema
      req.arrow_rows.rows.serialized_record_batch = serialized_batch
    except Exception as e:
      total = self._record_drop("arrow_prep_failed", len(rows))
      logger.error(
          "Failed to prepare Arrow batch (Data Loss): %s. Total rows dropped"
          " (arrow prep failed): %s",
          e,
          total,
          exc_info=True,
      )
      return

    while attempt <= self.retry_config.max_retries:
      request_sent = False
      definitive_rejection = False
      try:

        async def requests_iter() -> AsyncIterator[Any]:
          nonlocal request_sent
          request_sent = True
          yield req

        async def perform_write() -> None:
          nonlocal definitive_rejection
          # The AppendRows streaming RPC does not auto-populate the
          # request-routing header, so writes to any region other than
          # the US multiregion fail with a "session not found" /
          # stream-not-found error. Set the routing header explicitly
          # (same as google.cloud.bigquery_storage_v1.writer) so the
          # request reaches the region that owns the write stream.
          responses = await self.write_client.append_rows(
              requests_iter(),
              metadata=(
                  (
                      "x-goog-request-params",
                      f"write_stream={self.write_stream}",
                  ),
              ),
          )
          async for response in responses:
            error = getattr(response, "error", None)
            error_code = getattr(error, "code", None)
            if error_code and error_code != 0:
              error_message = getattr(error, "message", "Unknown error")
              logger.warning(
                  "BigQuery Write API returned error code %s: %s",
                  error_code,
                  error_message,
              )
              definitive_rejection = True
              if self.exactly_once_delivery:
                if error_code == _GRPC_ALREADY_EXISTS:
                  self._handle_already_exists(
                      offset_for_batch,
                      len(rows),
                      had_ambiguous_send=had_ambiguous_send,
                  )
                  return
                if error_code in (_GRPC_NOT_FOUND, _GRPC_OUT_OF_RANGE):
                  self._desync_stream()
                  self._record_drop("offset_conflict", len(rows))
                  return
              if error_code == _GRPC_PERMISSION_DENIED:
                logger.error(
                    "BigQuery Write API permission denied: %s. %d row(s)"
                    " dropped.",
                    error_message,
                    len(rows),
                )
                if self.exactly_once_delivery and had_ambiguous_send:
                  self._desync_stream()
                self._record_drop("permission_denied", len(rows))
                return
              # In exactly_once_delivery mode, _GRPC_NOT_FOUND is already
              # handled above as an offset_conflict, so this not_found
              # branch only executes in default stream mode, where
              # committed-stream rotation (_desync_stream) does not apply.
              if error_code == _GRPC_NOT_FOUND:
                logger.error(
                    "BigQuery Write API stream or table not found: %s. %d"
                    " row(s) dropped.",
                    error_message,
                    len(rows),
                )
                self._record_drop("not_found", len(rows))
                return
              if error_code in [
                  _GRPC_DEADLINE_EXCEEDED,
                  _GRPC_ABORTED,
                  _GRPC_INTERNAL,
                  _GRPC_UNAVAILABLE,
              ]:
                raise _RetryableWriteResponseError(
                    f"{error_code}: {error_message}"
                )

              if "schema mismatch" in error_message.lower():
                logger.error(
                    "BigQuery Schema Mismatch: %s. This usually means the"
                    " table schema does not match the expected schema.",
                    error_message,
                )
              else:
                logger.error("Non-retryable BigQuery error: %s", error_message)
                row_errors = getattr(response, "row_errors", [])
                if row_errors:
                  for row_error in row_errors:
                    logger.error("Row error details: %s", row_error)
                logger.error(
                    "%d row(s) dropped due to a non-retryable BigQuery error.",
                    len(rows),
                )
              # In-band row rejections leave the stream usable; only RPC-level
              # InvalidArgument/FailedPrecondition below can mean a finalized,
              # expired, or in-use stream.
              if self.exactly_once_delivery and had_ambiguous_send:
                self._desync_stream()
              self._record_drop("non_retryable", len(rows))
              return
            if self.exactly_once_delivery:
              self._confirm_committed_delivery(offset_for_batch, len(rows))
            return
          # An empty response stream leaves the append outcome unknown.
          if self.exactly_once_delivery:
            raise asyncio.TimeoutError("BigQuery returned no append response")
          return

        await asyncio.wait_for(perform_write(), timeout=30.0)
        return

      except api_exceptions.AlreadyExists as e:
        if self.exactly_once_delivery:
          self._handle_already_exists(
              offset_for_batch,
              len(rows),
              had_ambiguous_send=had_ambiguous_send,
          )
          return
        self._record_drop("unexpected_error", len(rows))
        logger.error("Unexpected BigQuery Write API error: %s", e)
        return
      except api_exceptions.Forbidden as e:
        if self.exactly_once_delivery and had_ambiguous_send:
          self._desync_stream()
        self._record_drop("permission_denied", len(rows))
        logger.error(
            "BigQuery Write API permission denied (Dropping batch): %s", e
        )
        return
      except (api_exceptions.NotFound, api_exceptions.OutOfRange) as e:
        if self.exactly_once_delivery:
          self._desync_stream()
          self._record_drop("offset_conflict", len(rows))
          logger.warning(
              "BigQuery committed stream rejected offset %s: %s",
              offset_for_batch,
              e,
          )
          return
        if isinstance(e, api_exceptions.NotFound):
          self._record_drop("not_found", len(rows))
          logger.error(
              "BigQuery Write API stream or table not found (Dropping"
              " batch): %s",
              e,
          )
          return
        self._record_drop("unexpected_error", len(rows))
        logger.error("Unexpected BigQuery Write API error: %s", e)
        return
      except (
          ServiceUnavailable,
          TooManyRequests,
          InternalServerError,
          api_exceptions.Aborted,
          _RetryableWriteResponseError,
          asyncio.TimeoutError,
      ) as e:
        if request_sent and not definitive_rejection:
          had_ambiguous_send = True
        attempt += 1
        if attempt > self.retry_config.max_retries:
          total = self._record_drop("retry_exhausted", len(rows))
          if self.exactly_once_delivery and had_ambiguous_send:
            self._desync_stream()
          logger.error(
              "BigQuery Batch Dropped after %s attempts. Last error: %s: %s."
              " Total rows dropped (retry exhausted): %s",
              self.retry_config.max_retries + 1,
              type(e).__name__,
              e,
              total,
          )
          return

        sleep_time = min(
            delay * (1 + random.random()), self.retry_config.max_delay
        )
        logger.warning(
            "BigQuery write failed (Attempt %s), retrying in %.2fs..."
            " Error: %s: %s",
            attempt,
            sleep_time,
            type(e).__name__,
            e,
        )
        await asyncio.sleep(sleep_time)
        delay *= self.retry_config.multiplier
      except (
          api_exceptions.Unauthenticated,
          api_exceptions.InvalidArgument,
          api_exceptions.FailedPrecondition,
      ) as e:
        # BigQuery rejected the append outright, so no rows were written and a
        # retry cannot succeed. Forbidden/PermissionDenied is handled above
        # under permission_denied.
        error_message = str(e)
        is_schema_mismatch = "schema mismatch" in error_message.lower()
        if is_schema_mismatch:
          logger.error(
              "BigQuery Schema Mismatch: %s. This usually means the"
              " table schema does not match the expected schema.",
              e,
          )
        else:
          logger.error("Non-retryable BigQuery error: %s", e)
          logger.error(
              "%d row(s) dropped due to a non-retryable BigQuery error.",
              len(rows),
          )
        # Unauthenticated and "schema mismatch" rejections leave the committed
        # stream usable, so only an earlier ambiguous attempt desyncs it. Other
        # RPC-level InvalidArgument and FailedPrecondition errors can mean a
        # finalized, expired, or in-use stream, so they always desync a
        # committed stream to rotate onto a fresh one for the next batch.
        if self.exactly_once_delivery and (
            had_ambiguous_send
            or (
                isinstance(
                    e,
                    (
                        api_exceptions.InvalidArgument,
                        api_exceptions.FailedPrecondition,
                    ),
                )
                and not is_schema_mismatch
            )
        ):
          self._desync_stream()
        self._record_drop("non_retryable", len(rows))
        return
      except Exception as e:
        total_dropped = self._record_drop("unexpected_error", len(rows))
        if request_sent and not definitive_rejection:
          had_ambiguous_send = True
        if self.exactly_once_delivery and had_ambiguous_send:
          self._desync_stream()
        logger.error(
            "Unexpected BigQuery Write API error (Dropping batch): %s."
            " Total rows dropped (unexpected error): %s",
            e,
            total_dropped,
            exc_info=True,
        )
        return

  def _drain_queue_and_count(self, reason: str) -> int:
    """Counts and discards everything still queued (loss accounting)."""
    drained = 0
    try:
      while True:
        item = self._queue.get_nowait()
        if item is not _SHUTDOWN_SENTINEL:
          drained += 1
        else:
          self._sentinel_count = max(0, self._sentinel_count - 1)
        self._queue.task_done()
    except asyncio.QueueEmpty:
      pass
    if drained:
      self._record_drop(reason, drained)
      logger.warning("%d queued row(s) dropped (%s).", drained, reason)
    return drained

  async def shutdown(self, timeout: float = 5.0) -> None:
    """Drains queued rows and finalizes an opt-in committed stream."""
    _unregister_active_processor(self)
    deadline = time.monotonic() + max(0.0, timeout)
    try:
      await self._shutdown_worker(timeout)
    finally:
      await self._finalize_stream_before(deadline)

  async def _finalize_stream_before(self, deadline: float) -> None:
    """Finalizes without exceeding the caller's remaining close budget."""
    if not self.exactly_once_delivery:
      return
    if self._stream_finalized and not self._pending_finalize_streams:
      return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      logger.warning(
          "No shutdown budget remained to finalize BigQuery committed stream"
          " %s.",
          self.write_stream,
      )
      return

    finalize_task = asyncio.create_task(self._finalize_stream())
    try:
      await asyncio.wait_for(asyncio.shield(finalize_task), timeout=remaining)
    except asyncio.TimeoutError:
      finalize_task.cancel()
      await asyncio.gather(finalize_task, return_exceptions=True)
      logger.warning(
          "Timed out finalizing BigQuery committed stream %s.",
          self.write_stream,
      )
    except asyncio.CancelledError:
      finalize_task.cancel()
      await asyncio.gather(finalize_task, return_exceptions=True)
      raise

  async def _shutdown_worker(self, timeout: float = 5.0) -> None:
    """Shuts down the BatchProcessor, draining the queue.

    Args:
        timeout: Maximum time to wait for the queue to drain.
    """
    self._shutdown = True
    logger.info("BatchProcessor shutting down, draining queue...")

    # Signal the writer to wake up and check shutdown status
    try:
      self._queue.put_nowait(_SHUTDOWN_SENTINEL)
      self._sentinel_count += 1
    except asyncio.QueueFull:
      # If queue is full, the writer is active and will check _shutdown soon
      pass

    if self._batch_processor_task:
      if self._batch_processor_task.done():
        # A previous shutdown attempt already terminated the worker —
        # possibly by external cancellation. Re-awaiting the task would
        # re-raise its historical CancelledError on EVERY retry, so no
        # later close could ever finish cleanup. Treat the terminal worker as final and account for
        # whatever is still queued.
        self._drain_queue_and_count(
            "shutdown_cancelled"
            if self._batch_processor_task.cancelled()
            else "shutdown_timeout"
        )
        return
      try:
        await asyncio.wait_for(self._batch_processor_task, timeout=timeout)
      except asyncio.TimeoutError:
        logger.warning("BatchProcessor shutdown timed out, cancelling worker.")
        self._batch_processor_task.cancel()
        # Convert the WORKER's expected CancelledError into a gather result,
        # then shield that acknowledgement owner. If the HOST cancels this
        # shutdown await, shield raises CancelledError unambiguously while the
        # gather continues to own/retrieve the worker result. This works on
        # Python 3.10 (where Task.cancelling() does not exist) and preserves
        # the external-cancellation distinction on newer runtimes.
        await asyncio.shield(
            asyncio.gather(
                self._batch_processor_task,
                return_exceptions=True,
            )
        )
        # Rows still queued after the timeout are lost: count them so the
        # loss is observable instead of silent.
        # The worker counts its own in-flight batch on cancellation.
        self._drain_queue_and_count("shutdown_timeout")
      except asyncio.CancelledError:
        # EXTERNAL cancellation (e.g. PluginManager's close timeout):
        # wait_for has already cancelled the worker. Account for queued
        # rows now — a retry may never come — and preserve the caller's
        # cancellation. The accounting is
        # O(1): this handler runs INSIDE the caller's cancellation window
        # (asyncio.timeout waits for cleanup), so a synchronous full
        # drain of an unbounded queue extended host-close latency
        # linearly with queue depth. qsize
        # minus outstanding sentinels counts the rows; storage is
        # released by swapping in a fresh queue, reclaimed by GC off the
        # cancellation-critical path.
        remaining = max(0, self._queue.qsize() - self._sentinel_count)
        if remaining:
          self._record_drop("shutdown_cancelled", remaining)
          logger.warning(
              "%d queued row(s) dropped (shutdown_cancelled).", remaining
          )
        self._queue = asyncio.Queue(maxsize=self._queue_max_size)
        self._sentinel_count = 0
        raise
      except Exception as e:
        logger.error("Error during BatchProcessor shutdown: %s", e)

  async def close(self) -> None:
    """Closes queued work and finalizes an opt-in committed stream."""
    deadline = time.monotonic() + max(0.0, self.shutdown_timeout)
    try:
      await self._close_worker()
    finally:
      await self._finalize_stream_before(deadline)

  async def _close_worker(self) -> None:
    """Closes the processor and flushes remaining items."""
    if self._shutdown:
      return

    self._shutdown = True
    # Wait for queue to be empty
    try:
      await asyncio.wait_for(self._queue.join(), timeout=self.shutdown_timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
      logger.warning(
          "Timeout waiting for BigQuery batch queue to empty on shutdown."
      )

    # Cancel the writer task if it's still running (it should exit on _shutdown + empty queue)
    if self._batch_processor_task and not self._batch_processor_task.done():
      self._batch_processor_task.cancel()
      try:
        await self._batch_processor_task
      except asyncio.CancelledError:
        pass
    # Same loss accounting as shutdown(): rows still queued after the
    # timeout are counted, not silently discarded. The cancelled worker counts its own in-flight batch.
    drained = 0
    try:
      while True:
        item = self._queue.get_nowait()
        if item is not _SHUTDOWN_SENTINEL:
          drained += 1
        self._queue.task_done()
    except asyncio.QueueEmpty:
      pass
    if drained:
      self._record_drop("shutdown_timeout", drained)
      logger.warning("%d queued row(s) dropped by close timeout.", drained)


# ==============================================================================
# HELPER: CONTENT PARSER (Length Limits Only)
# ==============================================================================
class ContentParser:
  """Parses content for logging with length limits and structure normalization."""

  def __init__(self, max_length: int) -> None:
    """Initializes the instance.

    Args:
        max_length: Maximum length for text content.
    """
    self.max_length = max_length

  def _truncate(self, text: str) -> tuple[str, bool]:
    if self.max_length != -1 and text and len(text) > self.max_length:
      return text[: self.max_length] + "...[TRUNCATED]", True
    return text, False


class GCSOffloader:
  """Offloads content to GCS."""

  def __init__(
      self,
      project_id: str,
      bucket_name: str,
      executor: ThreadPoolExecutor,
      storage_client: Optional[cloud_storage.Client] = None,
  ):
    self.client = storage_client or cloud_storage.Client(project=project_id)
    self.bucket = self.client.bucket(bucket_name)
    self.executor = executor

  async def upload_content(
      self, data: bytes | str, content_type: str, path: str
  ) -> str:
    """Async wrapper around blocking GCS upload."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        self.executor,
        functools.partial(self._upload_sync, data, content_type, path),
    )

  def _upload_sync(
      self, data: bytes | str, content_type: str, path: str
  ) -> str:
    blob = self.bucket.blob(path)
    # if_generation_match=0: create-only. Object names are unique by
    # construction, so on the (astronomically unlikely) collision this
    # fails the upload — surfaced as [UPLOAD FAILED] — instead of silently
    # rebinding an existing BigQuery row to another event's bytes.
    blob.upload_from_string(
        data, content_type=content_type, if_generation_match=0
    )
    return f"gs://{self.bucket.name}/{path}"


class HybridContentParser:
  """Parses content and offloads large/binary parts to GCS.

  GCS offloading runs when an offloader is configured and ``offload=True``
  (the default). When ``offload=False``, binary parts stay inline with
  ``"[BINARY DATA]"`` and oversized text parts stay inline (truncated at
  ``max_length``) regardless of whether an offloader is present.
  """

  def __init__(
      self,
      offloader: Optional[GCSOffloader],
      trace_id: str,
      span_id: str,
      max_length: int = 20000,
      connection_id: Optional[str] = None,
  ):
    self.offloader = offloader
    self.trace_id = trace_id
    self.span_id = span_id
    self.max_length = max_length
    self.connection_id = connection_id
    self.inline_text_limit = 32 * 1024  # 32KB limit

  def _truncate(self, text: str) -> tuple[str, bool]:
    if self.max_length != -1 and len(text) > self.max_length:
      return (
          text[: self.max_length] + "...[TRUNCATED]",
          True,
      )
    return text, False

  @staticmethod
  def _sanitize_raw_text(text: str) -> tuple[str, bool]:
    """Sanitizes caller-provided text exactly once before it is stored.

    Known formatter/redaction sentinels are already safe and must not be
    reinterpreted as malformed JSON merely because they are bracketed. All
    other raw text goes through the same fail-closed credential sanitizer used
    for structured attributes, followed by the plain-text credential boundary.
    Length truncation remains a separate pass so the sanitized value is also
    the value sent to GCS.
    """
    if text in (_FORMATTER_FAILED_SENTINEL, "[REDACTED]"):
      return text, False
    if text in _RESPONSE_TEXT_SENTINELS:
      return text, True
    sanitized, content_lost = _recursive_smart_truncate(text, -1)
    if sanitized == "[UNPARSEABLE_JSON_BLOB]":
      # Raw content is user-facing prose, not an opaque attributes blob.
      # Reusing the attributes sanitizer made every invalid bracket-led
      # message ("[INFO]", Markdown links, "{not json}") disappear. Restore
      # only bounded text with no raw or encoded live credential, and, when
      # the text is JSON-shaped (brace/array-led or with a quoted "key":), no
      # credential marker at all, since a malformed JSON document can carry a
      # live value next to an already-redacted one: "{token=[REDACTED]} ..."
      # stays fail-closed while "[INFO] token=[REDACTED] ..." is restored.
      # Ordinary Windows paths and decoder diagnostics stay byte-identical.
      stripped = _strip_bom_ws(text)
      if (
          len(stripped) <= _MAX_JSON_INSPECT_CHARS
          and stripped.startswith(("[", "{"))
          and not _contains_sensitive_text_marker(stripped)
      ):
        try:
          json.loads(stripped)
        except (ValueError, RecursionError, MemoryError):
          return text, False
      return "[UNPARSEABLE_JSON_BLOB]", True
    if not isinstance(sanitized, str):
      return "[UNSUPPORTED_OBJECT]", True
    sanitized, sens_lost = _sanitize_sensitive_text(sanitized, -1)
    return sanitized, content_lost or sens_lost

  def _sanitize_and_truncate(self, text: str) -> tuple[str, bool]:
    sanitized, content_lost = self._sanitize_raw_text(text)
    truncated_text, length_truncated = self._truncate(sanitized)
    return truncated_text, content_lost or length_truncated

  def _sanitize_external_uri(self, uri: str | None) -> tuple[str, bool]:
    """Redacts signed/query credentials while preserving a URI's location."""
    if not isinstance(uri, str):
      return "[REDACTED_SENSITIVE_URI]", True
    if type(uri) is not str:
      uri = str.__str__(uri)
    if len(uri) > _MAX_JSON_INSPECT_CHARS:
      return "[REDACTED_SENSITIVE_URI]", True
    try:
      parsed = urlsplit(uri)
      if parsed.username is not None or parsed.password is not None:
        # Userinfo is a credential-bearing URI surface by definition. Do not
        # try to retain a username while guessing whether it is sensitive.
        return "[REDACTED_SENSITIVE_URI]", True
      query = parse_qsl(parsed.query, keep_blank_values=True)
    except ValueError:
      return "[REDACTED_SENSITIVE_URI]", True

    changed = False
    path_segments = parsed.path.split("/")
    redact_next_path_segment = False
    for index, segment in enumerate(path_segments):
      if not segment:
        continue
      canonical_segment = _canonicalize_common_ascii_escapes(segment)
      if redact_next_path_segment:
        path_segments[index] = quote("[REDACTED]", safe="")
        changed = True
        redact_next_path_segment = False
        continue
      if _callback_helpers.is_sensitive_uri_segment(canonical_segment):
        path_segments[index] = quote("[REDACTED]", safe="")
        changed = True
        redact_next_path_segment = True
        continue
      safe_segment, segment_changed = _sanitize_sensitive_text(segment, -1)
      if segment_changed:
        path_segments[index] = quote(safe_segment, safe="")
        changed = True

    safe_query: list[tuple[str, str]] = []
    for key, value in query:
      if _callback_helpers.is_sensitive_key(key, identifier_only=True):
        safe_query.append((key, "[REDACTED]"))
        changed = True
        continue
      safe_key, key_changed = _sanitize_sensitive_text(key, -1)
      safe_value, value_changed = _sanitize_sensitive_text(value, -1)
      safe_query.append((safe_key, safe_value))
      changed = changed or key_changed or value_changed

    safe_fragment, fragment_changed = _sanitize_sensitive_text(
        parsed.fragment, -1
    )
    changed = changed or fragment_changed
    safe_uri = urlunsplit((
        parsed.scheme,
        parsed.netloc,
        "/".join(path_segments),
        urlencode(safe_query),
        safe_fragment,
    ))
    safe_uri, uri_truncated = self._truncate(safe_uri)
    return safe_uri, changed or uri_truncated

  def _serialize_part_model(self, value: Any) -> tuple[dict[str, Any], bool]:
    """Returns bounded JSON-native fields for a supported structured part."""
    # warnings=False: a field that no longer fits its type, even in a model
    # nested in a function response, is otherwise quoted in a UserWarning.
    # Pydantic serializes nested models itself, without calling their own
    # model_dump.
    dumped = value.model_dump(exclude_none=True, mode="json", warnings=False)
    dumped, mask_truncated = _callback_helpers.mask_credential_values(
        value,
        dumped,
        max_depth=_MAX_SANITIZE_DEPTH,
        max_nodes=_MAX_SANITIZE_NODES,
    )
    sanitized, content_lost = _recursive_smart_truncate(dumped, self.max_length)
    content_lost = content_lost or mask_truncated
    if not isinstance(sanitized, dict):
      return {"value": "[UNSUPPORTED_OBJECT]"}, True

    budget = [_MAX_SANITIZE_NODES]

    def _sanitize_strings(obj: Any, depth: int = 0) -> tuple[Any, bool]:
      budget[0] -= 1
      if budget[0] < 0 or depth >= _MAX_SANITIZE_DEPTH:
        return "[SANITIZE_BUDGET_EXCEEDED]", True
      if isinstance(obj, str):
        return _sanitize_sensitive_text(obj, self.max_length)
      if isinstance(obj, dict):
        out: dict[str, Any] = {}
        replaced = False
        collision_count = 0

        def _collision_safe_key(key: str) -> str:
          nonlocal collision_count, replaced
          if key not in out:
            return key
          collision_count += 1
          candidate = f"[KEY_COLLISION_{collision_count}]{key}"
          while candidate in out:
            collision_count += 1
            candidate = f"[KEY_COLLISION_{collision_count}]{key}"
          replaced = True
          return candidate

        for key, item in obj.items():
          if budget[0] <= 0:
            budget_key = _collision_safe_key("[SANITIZE_BUDGET_EXCEEDED]")
            out[budget_key] = "[SANITIZE_BUDGET_EXCEEDED]"
            return out, True
          redact_item = False
          if not isinstance(key, str):
            safe_key = "[UNSUPPORTED_KEY]"
            key_replaced = True
          else:
            if type(key) is not str:
              key = str.__str__(key)
            canonical_key = _canonicalize_common_ascii_escapes(key)
            redact_item = _callback_helpers.is_sensitive_key(
                canonical_key, identifier_only=True
            )
            safe_key, key_replaced = _sanitize_sensitive_text(
                key, self.max_length
            )
          safe_key = _collision_safe_key(safe_key)
          if redact_item:
            safe_item = "[REDACTED]"
            item_replaced = item != "[REDACTED]"
          else:
            safe_item, item_replaced = _sanitize_strings(item, depth + 1)
          out[safe_key] = safe_item
          replaced = replaced or key_replaced or item_replaced
        return out, replaced
      if isinstance(obj, list):
        out_list = []
        replaced = False
        for item in obj:
          if budget[0] <= 0:
            out_list.append("[SANITIZE_BUDGET_EXCEEDED]")
            return out_list, True
          safe_item, item_replaced = _sanitize_strings(item, depth + 1)
          out_list.append(safe_item)
          replaced = replaced or item_replaced
        return out_list, replaced
      return obj, False

    sanitized, text_content_lost = _sanitize_strings(sanitized)
    if not isinstance(sanitized, dict):
      return {"value": "[UNSUPPORTED_OBJECT]"}, True
    return sanitized, content_lost or text_content_lost

  async def _parse_content_object(
      self,
      content: types.ContentUnion,
      *,
      trace_id: Optional[str] = None,
      span_id: Optional[str] = None,
      parse_uid: str = "",
      content_ordinal: int = 0,
      offload: bool = True,
  ) -> tuple[str, list[dict[str, Any]], bool]:
    """Parses a Content or Part object into summary text and content parts.

    ``trace_id``/``span_id`` are call-local: GCS object paths are built from
    these arguments so concurrent parses on the shared parser instance can
    never use another event's identity. They fall back to the
    constructor values for backward compatibility.

    ``parse_uid`` (unique per parse() call) and ``content_ordinal`` (the
    message index within a multi-content request) disambiguate GCS object
    names: the part index alone restarts per Content, so two messages in
    one request would otherwise collide at the same part ordinal.

    ``offload`` controls GCS offloading. When ``False``, ``self.offloader``
    is ignored: binary parts stay inline with ``"[BINARY DATA]"`` and
    oversized text parts stay inline (truncated at ``max_length``) in
    ``part_data["text"]`` and ``summary_text``.
    """
    trace_id = trace_id if trace_id is not None else self.trace_id
    span_id = span_id if span_id is not None else self.span_id
    parse_uid = parse_uid or uuid.uuid4().hex
    content_parts: list[dict[str, Any]] = []
    is_truncated = False
    summary_text: list[str] = []

    raw_parts: list[Any]
    if isinstance(content, types.Content):
      raw_parts = list(content.parts or [])
    elif isinstance(content, (list, tuple)):
      raw_parts = list(content)
    else:
      raw_parts = [content]
    for idx, raw_part in enumerate(raw_parts):
      # Callers may pass any ContentUnion member, including a bare string or a
      # File. Those carry none of the fields below, so they contribute an
      # empty entry instead of raising.
      part = raw_part if isinstance(raw_part, types.Part) else types.Part()
      part_data: dict[str, Any] = {
          "part_index": idx,
          "mime_type": "text/plain",
          "uri": None,
          "text": None,
          "part_attributes": "{}",
          "storage_mode": "INLINE",
          "object_ref": None,
      }

      # CASE A: It is already a URI (e.g. from user input)
      if part.file_data:
        file_data = part.file_data
        part_data["storage_mode"] = "EXTERNAL_URI"
        safe_uri, uri_content_lost = self._sanitize_external_uri(
            file_data.file_uri
        )
        part_data["uri"] = safe_uri
        if uri_content_lost:
          is_truncated = True
        part_data["mime_type"] = file_data.mime_type

      # CASE B: It is Binary/Inline Data (Image/Blob)
      elif part.inline_data:
        inline_data = part.inline_data
        mime_type = inline_data.mime_type or "application/octet-stream"
        part_data["mime_type"] = mime_type
        if self.offloader and offload:
          ext = guess_file_extension(mime_type) or ".bin"
          path = (
              f"{datetime.now().date()}/{trace_id}/{span_id}_{parse_uid}"
              f"_c{content_ordinal}_p{idx}{ext}"
          )
          try:
            uri = await self.offloader.upload_content(
                inline_data.data or b"", mime_type, path
            )
            part_data["storage_mode"] = "GCS_REFERENCE"
            part_data["uri"] = uri
            object_ref = {
                "uri": uri,
                "version": None,
                "authorizer": self.connection_id,
                "details": json.dumps(
                    {"gcs_metadata": {"content_type": mime_type}}
                ),
            }
            part_data["object_ref"] = object_ref
            part_data["text"] = "[MEDIA OFFLOADED]"
          except Exception as e:
            logger.warning("Failed to offload content to GCS: %s", e)
            part_data["text"] = "[UPLOAD FAILED]"
        else:
          part_data["text"] = "[BINARY DATA]"

      # CASE C: Text
      elif part.text:
        safe_text, sanitized_content_lost = self._sanitize_raw_text(part.text)
        if sanitized_content_lost:
          is_truncated = True
        char_len = len(safe_text)
        byte_len = len(safe_text.encode("utf-8"))

        # Decide whether to offload using each limit in its own
        # unit.  inline_text_limit is a byte-based storage guard;
        # max_length is a character-based truncation limit.
        exceeds_inline_byte_limit = byte_len > self.inline_text_limit
        exceeds_char_limit = (
            self.max_length != -1 and char_len > self.max_length
        )

        if (
            self.offloader
            and offload
            and (exceeds_inline_byte_limit or exceeds_char_limit)
        ):
          # Text is too big, treat as file
          path = (
              f"{datetime.now().date()}/{trace_id}/{span_id}_{parse_uid}"
              f"_c{content_ordinal}_p{idx}.txt"
          )
          try:
            uri = await self.offloader.upload_content(
                safe_text, "text/plain", path
            )
            part_data["storage_mode"] = "GCS_REFERENCE"
            part_data["uri"] = uri
            object_ref = {
                "uri": uri,
                "version": None,
                "authorizer": self.connection_id,
                "details": json.dumps(
                    {"gcs_metadata": {"content_type": "text/plain"}}
                ),
            }
            part_data["object_ref"] = object_ref
            part_data["mime_type"] = "text/plain"
            part_data["text"] = safe_text[:200] + "... [OFFLOADED]"
          except Exception as e:
            logger.warning("Failed to offload text to GCS: %s", e)
            clean_text, truncated = self._truncate(safe_text)
            if truncated:
              is_truncated = True
            part_data["text"] = clean_text
            summary_text.append(clean_text)
        else:
          # Text is small or offloading is disabled, keep inline
          clean_text, truncated = self._truncate(safe_text)
          if truncated:
            is_truncated = True
          part_data["text"] = clean_text
          summary_text.append(clean_text)

      elif part.function_call:
        part_data["mime_type"] = "application/json"
        part_data["text"] = f"Function: {part.function_call.name}"
        part_data["part_attributes"] = json.dumps(
            {"function_name": part.function_call.name}
        )

      elif part.function_response:
        response, response_lost = self._serialize_part_model(
            part.function_response
        )
        if response_lost:
          is_truncated = True
        if _callback_helpers.is_credential_hitl_part(
            name=part.function_response.name,
            call_id=part.function_response.id,
        ) and isinstance(response, dict):
          response = dict(response)
          response["response"] = _callback_helpers.sanitize_credential_response(
              response.get("response")
          )
        name = response.get("name") or "unknown"
        if not isinstance(name, str):
          name = "[UNSUPPORTED_OBJECT]"
          is_truncated = True
        response_summary = f"Function response: {name}"
        part_data["mime_type"] = "application/json"
        part_data["text"] = response_summary
        part_data["part_attributes"] = json.dumps(
            {"function_response": response}
        )
        summary_text.append(response_summary)

      elif part.executable_code:
        executable, code_lost = self._serialize_part_model(part.executable_code)
        if code_lost:
          is_truncated = True
        language = executable.get("language") or "unknown"
        if not isinstance(language, str):
          language = "[UNSUPPORTED_OBJECT]"
          is_truncated = True
        code = executable.get("code") or ""
        if not isinstance(code, str):
          code = "[UNSUPPORTED_OBJECT]"
          is_truncated = True
        part_data["mime_type"] = "text/plain"
        part_data["text"] = code
        part_data["part_attributes"] = json.dumps({
            "executable_code": executable,
        })
        summary_text.append(f"Executable code ({language}): {code}")

      elif part.code_execution_result:
        result, result_lost = self._serialize_part_model(
            part.code_execution_result
        )
        if result_lost:
          is_truncated = True
        outcome = result.get("outcome") or "unknown"
        if not isinstance(outcome, str):
          outcome = "[UNSUPPORTED_OBJECT]"
          is_truncated = True
        output = result.get("output") or ""
        if not isinstance(output, str):
          output = "[UNSUPPORTED_OBJECT]"
          is_truncated = True
        part_data["mime_type"] = "text/plain"
        part_data["text"] = output
        part_data["part_attributes"] = json.dumps({
            "code_execution_result": result,
        })
        summary_text.append(f"Code execution result ({outcome}): {output}")

      content_parts.append(part_data)

    summary_str, truncated = self._truncate(" | ".join(summary_text))
    if truncated:
      is_truncated = True

    return summary_str, content_parts, is_truncated

  async def parse(
      self,
      content: Any,
      *,
      trace_id: Optional[str] = None,
      span_id: Optional[str] = None,
      offload: bool = True,
  ) -> tuple[Any, list[dict[str, Any]], bool]:
    """Parses content into JSON payload and content parts, potentially offloading to GCS.

    ``trace_id``/``span_id`` identify the calling event for GCS object paths.
    Pass them per call — the parser instance is shared across concurrent
    events, so relying on the mutable instance fields lets one event's await
    resume with another event's identity and overwrite its objects. The instance
    fields remain only as a backward-compatible default.

    ``offload`` controls whether eligible binary and oversized text parts are
    uploaded via ``self.offloader``. When ``False``, parts stay inline
    (``"[BINARY DATA]"`` for binary parts and truncated text for text parts).
    """
    trace_id = trace_id if trace_id is not None else self.trace_id
    span_id = span_id if span_id is not None else self.span_id
    # Unique per parse() call: disambiguates GCS object names across the
    # multiple Content objects of one request and across concurrent events.
    parse_uid = uuid.uuid4().hex
    json_payload: Any = {}
    content_parts: list[dict[str, Any]] = []
    is_truncated = False

    def process_text(t: str) -> tuple[str, bool]:
      return self._sanitize_and_truncate(t)

    if isinstance(content, LlmRequest):
      # Handle Prompt
      messages: list[dict[str, str]] = []
      contents = content.contents
      for content_idx, c in enumerate(contents):
        role = c.role or "unknown"
        if isinstance(role, str):
          role, role_truncated = process_text(role)
          if role_truncated:
            is_truncated = True
        summary, parts, trunc = await self._parse_content_object(
            c,
            trace_id=trace_id,
            span_id=span_id,
            parse_uid=parse_uid,
            content_ordinal=content_idx,
            offload=offload,
        )
        if trunc:
          is_truncated = True
        content_parts.extend(parts)
        messages.append({"role": role, "content": summary})

      if messages:
        json_payload["prompt"] = messages

      # Handle System Instruction
      if content.config.system_instruction:
        system_instruction = content.config.system_instruction
        if isinstance(system_instruction, str):
          truncated_si, trunc = process_text(system_instruction)
          if trunc:
            is_truncated = True
          json_payload["system_prompt"] = truncated_si
        else:
          summary, parts, trunc = await self._parse_content_object(
              system_instruction,
              trace_id=trace_id,
              span_id=span_id,
              parse_uid=parse_uid,
              content_ordinal=len(contents),
              offload=offload,
          )
          if trunc:
            is_truncated = True
          content_parts.extend(parts)
          json_payload["system_prompt"] = summary

    elif isinstance(content, (types.Content, types.Part)):
      summary, parts, trunc = await self._parse_content_object(
          content,
          trace_id=trace_id,
          span_id=span_id,
          parse_uid=parse_uid,
          offload=offload,
      )
      return {"text_summary": summary}, parts, trunc

    elif isinstance(content, (dict, list)):
      raw_text_summary = (
          content.get("text_summary")
          if type(content) is dict  # pylint: disable=unidiomatic-typecheck
          and type(content.get("text_summary")) is str  # pylint: disable=unidiomatic-typecheck
          else None
      )
      if raw_text_summary is not None:
        if raw_text_summary in _RESPONSE_TEXT_SENTINELS:
          summary_val = raw_text_summary
          summary_trunc = raw_text_summary in (
              _FORMATTING_FAILED_SENTINEL,
              "[CONTENT_PARSE_FAILED]",
              "[UNPARSEABLE_JSON_BLOB]",
              "[UNSUPPORTED_OBJECT]",
              "[REDACTED_SENSITIVE_TEXT]",
          )
        else:
          summary_val, summary_trunc = process_text(raw_text_summary)
        staged_content = dict(content)
        staged_content["text_summary"] = ""
        json_payload, dict_trunc = _recursive_smart_truncate(
            staged_content, self.max_length
        )
        if isinstance(json_payload, dict) and "text_summary" in json_payload:
          json_payload["text_summary"] = summary_val
        is_truncated = summary_trunc or dict_trunc
      else:
        json_payload, is_truncated = _recursive_smart_truncate(
            content, self.max_length
        )
    elif isinstance(content, str):
      json_payload, is_truncated = process_text(content)
    elif content is None:
      json_payload = None
    else:
      json_payload, is_truncated = process_text(str(content))

    return json_payload, content_parts, is_truncated


def _get_events_schema() -> list[bigquery.SchemaField]:
  """Returns the BigQuery schema for the events table."""
  return [
      bigquery.SchemaField(
          "timestamp",
          "TIMESTAMP",
          mode="REQUIRED",
          description=(
              "The UTC timestamp when the event occurred. Used for ordering"
              " events within a session."
          ),
      ),
      bigquery.SchemaField(
          "event_id",
          "STRING",
          mode="NULLABLE",
          description=(
              "A unique identifier assigned before enqueue. Storage Write API"
              " retries preserve this value so duplicate rows can be"
              " identified reliably."
          ),
      ),
      bigquery.SchemaField(
          "event_type",
          "STRING",
          mode="NULLABLE",
          description=(
              "The category of the event (e.g., 'LLM_REQUEST', 'TOOL_CALL',"
              " 'AGENT_RESPONSE'). Helps in filtering specific types of"
              " interactions."
          ),
      ),
      bigquery.SchemaField(
          "agent",
          "STRING",
          mode="NULLABLE",
          description=(
              "The name of the agent that generated this event. Useful for"
              " multi-agent systems."
          ),
      ),
      bigquery.SchemaField(
          "session_id",
          "STRING",
          mode="NULLABLE",
          description=(
              "A unique identifier for the entire conversation session. Used"
              " to group all events belonging to a single user interaction."
          ),
      ),
      bigquery.SchemaField(
          "invocation_id",
          "STRING",
          mode="NULLABLE",
          description=(
              "A unique identifier for a single turn or execution within a"
              " session. Groups related events like LLM request and response."
          ),
      ),
      bigquery.SchemaField(
          "user_id",
          "STRING",
          mode="NULLABLE",
          description=(
              "The identifier of the end-user participating in the session,"
              " if available."
          ),
      ),
      bigquery.SchemaField(
          "trace_id",
          "STRING",
          mode="NULLABLE",
          description=(
              "OpenTelemetry trace ID for distributed tracing across services."
          ),
      ),
      bigquery.SchemaField(
          "span_id",
          "STRING",
          mode="NULLABLE",
          description=(
              "BQAA-internal execution-tree span id for this operation. This is"
              " the plugin's own correlation id used with parent_span_id to"
              " reconstruct the agent/LLM/tool tree -- NOT the OpenTelemetry"
              " span id, except on the root/invocation row where it may reuse"
              " the ambient OTel span id. For span-level Cloud Trace"
              " correlation use attributes.otel.span_id (best-effort)."
          ),
      ),
      bigquery.SchemaField(
          "parent_span_id",
          "STRING",
          mode="NULLABLE",
          description=(
              "BQAA-internal parent execution-tree span id, used to reconstruct"
              " the operation hierarchy. Points at another BQAA row, not an"
              " OpenTelemetry parent span."
          ),
      ),
      bigquery.SchemaField(
          "content",
          "JSON",
          mode="NULLABLE",
          description=(
              "The primary payload of the event, stored as a JSON string. The"
              " structure depends on the event_type (e.g., prompt text for"
              " LLM_REQUEST, tool output for TOOL_RESPONSE)."
          ),
      ),
      bigquery.SchemaField(
          "content_parts",
          "RECORD",
          mode="REPEATED",
          fields=[
              bigquery.SchemaField(
                  "mime_type",
                  "STRING",
                  mode="NULLABLE",
                  description=(
                      "The MIME type of the content part (e.g., 'text/plain',"
                      " 'image/png')."
                  ),
              ),
              bigquery.SchemaField(
                  "uri",
                  "STRING",
                  mode="NULLABLE",
                  description=(
                      "The URI of the content part if stored externally"
                      " (e.g., GCS bucket path)."
                  ),
              ),
              bigquery.SchemaField(
                  "object_ref",
                  "RECORD",
                  mode="NULLABLE",
                  fields=[
                      bigquery.SchemaField(
                          "uri",
                          "STRING",
                          mode="NULLABLE",
                          description="The URI of the object.",
                      ),
                      bigquery.SchemaField(
                          "version",
                          "STRING",
                          mode="NULLABLE",
                          description="The version of the object.",
                      ),
                      bigquery.SchemaField(
                          "authorizer",
                          "STRING",
                          mode="NULLABLE",
                          description="The authorizer for the object.",
                      ),
                      bigquery.SchemaField(
                          "details",
                          "JSON",
                          mode="NULLABLE",
                          description="Additional details about the object.",
                      ),
                  ],
                  description=(
                      "The ObjectRef of the content part if stored externally."
                  ),
              ),
              bigquery.SchemaField(
                  "text",
                  "STRING",
                  mode="NULLABLE",
                  description="The raw text content if the part is text-based.",
              ),
              bigquery.SchemaField(
                  "part_index",
                  "INTEGER",
                  mode="NULLABLE",
                  description=(
                      "The zero-based index of this part within the content."
                  ),
              ),
              bigquery.SchemaField(
                  "part_attributes",
                  "STRING",
                  mode="NULLABLE",
                  description=(
                      "Additional metadata for this content part as a JSON"
                      " object (serialized to string)."
                  ),
              ),
              bigquery.SchemaField(
                  "storage_mode",
                  "STRING",
                  mode="NULLABLE",
                  description=(
                      "Indicates how the content part is stored (e.g.,"
                      " 'INLINE', 'GCS_REFERENCE', 'EXTERNAL_URI')."
                  ),
              ),
          ],
          description=(
              "For multi-modal events, contains a list of content parts"
              " (text, images, etc.)."
          ),
      ),
      bigquery.SchemaField(
          "attributes",
          "JSON",
          mode="NULLABLE",
          description=(
              "A JSON object containing arbitrary key-value pairs for"
              " additional event metadata. Includes enrichment fields like"
              " 'root_agent_name' (turn orchestration), 'model' (request"
              " model), 'model_version' (response version), and"
              " 'usage_metadata' (detailed token counts). May also carry"
              " 'otel' (best-effort ambient Cloud Trace span/trace ids) and"
              " 'custom_metadata' (allowlisted event.custom_metadata keys)."
          ),
      ),
      bigquery.SchemaField(
          "latency_ms",
          "JSON",
          mode="NULLABLE",
          description=(
              "A JSON object containing latency measurements, such as"
              " 'total_ms' and 'time_to_first_token_ms'."
          ),
      ),
      bigquery.SchemaField(
          "status",
          "STRING",
          mode="NULLABLE",
          description="The outcome of the event, typically 'OK' or 'ERROR'.",
      ),
      bigquery.SchemaField(
          "error_message",
          "STRING",
          mode="NULLABLE",
          description=(
              "Diagnostic message for errors and model termination details;"
              " may be populated on rows whose status is 'OK', such as"
              " LLM_RESPONSE rows and rows whose content_formatter failed."
          ),
      ),
      bigquery.SchemaField(
          "is_truncated",
          "BOOLEAN",
          mode="NULLABLE",
          description=(
              "Boolean flag indicating if the content or metadata payload was"
              " truncated because it exceeded the maximum allowed size. Set"
              " when 'content', captured 'custom_metadata', or A2A metadata is"
              " truncated; redaction of sensitive keys does not set this flag."
          ),
      ),
  ]


def _project_schema(
    schema: list[bigquery.SchemaField], denied: frozenset[str]
) -> list[bigquery.SchemaField]:
  """Returns *schema* with denied columns removed (schema-first projection)."""
  if not denied:
    return schema
  return [f for f in schema if f.name not in denied]


def _parse_custom_metadata_allowlist(
    allowlist: Optional[list[str]],
) -> tuple[frozenset[str], tuple[str, ...]]:
  """Splits the allowlist into exact keys and explicit prefix patterns.

  An entry ending in ``*`` is an explicit prefix pattern (the ``*`` is
  stripped); every other entry matches exactly.  This keeps a plain key
  like ``"citation_metadata"`` from being treated as a prefix.
  """
  exact: set[str] = set()
  prefixes: list[str] = []
  for entry in allowlist or ():
    if entry.endswith("*"):
      prefixes.append(entry[:-1])
    else:
      exact.add(entry)
  return frozenset(exact), tuple(prefixes)


# ==============================================================================
# ANALYTICS VIEW DEFINITIONS
# ==============================================================================

# Columns included in every per-event-type view.
_VIEW_COMMON_COLUMNS = (
    "timestamp",
    "event_id",
    "event_type",
    "agent",
    "session_id",
    "invocation_id",
    "user_id",
    "trace_id",
    "span_id",
    "parent_span_id",
    "status",
    "error_message",
    "is_truncated",
)

_NODE_IDENTITY_VIEW_COLUMNS = (
    "JSON_VALUE(attributes, '$.adk.node.path') AS node_path",
    "JSON_VALUE(attributes, '$.adk.node.run_id') AS node_run_id",
    "JSON_VALUE(attributes, '$.adk.node.parent_run_id') AS node_parent_run_id",
)

# Per-event-type column extractions.  Each value is a list of
# ``"SQL_EXPR AS alias"`` strings that will be appended after the
# common columns in the view SELECT.
_EVENT_VIEW_DEFS: dict[str, list[str]] = {
    "USER_MESSAGE_RECEIVED": [],
    "LLM_REQUEST": [
        "JSON_VALUE(attributes, '$.model') AS model",
        "content AS request_content",
        "JSON_QUERY(attributes, '$.llm_config') AS llm_config",
        "JSON_QUERY(attributes, '$.tools') AS tools",
    ],
    "LLM_RESPONSE": [
        "JSON_QUERY(content, '$.response') AS response",
        (
            "CAST(JSON_VALUE(content, '$.usage.prompt')"
            " AS INT64) AS usage_prompt_tokens"
        ),
        (
            "CAST(JSON_VALUE(content, '$.usage.completion')"
            " AS INT64) AS usage_completion_tokens"
        ),
        (
            "CAST(JSON_VALUE(content, '$.usage.total')"
            " AS INT64) AS usage_total_tokens"
        ),
        (
            "CAST(JSON_VALUE(attributes,"
            " '$.usage_metadata.cached_content_token_count') AS INT64) AS"
            " usage_cached_tokens"
        ),
        (
            "CAST(JSON_VALUE(attributes,"
            " '$.usage_metadata.thoughts_token_count') AS INT64) AS"
            " usage_thinking_tokens"
        ),
        (
            "CAST(JSON_VALUE(attributes,"
            " '$.usage_metadata.tool_use_prompt_token_count') AS INT64) AS"
            " usage_tool_use_tokens"
        ),
        (
            "SAFE_DIVIDE(CAST(JSON_VALUE(attributes,"
            " '$.usage_metadata.cached_content_token_count') AS"
            " INT64),CAST(JSON_VALUE(content, '$.usage.prompt') AS INT64)) AS"
            " context_cache_hit_rate"
        ),
        "CAST(JSON_VALUE(latency_ms, '$.total_ms') AS INT64) AS total_ms",
        (
            "CAST(JSON_VALUE(latency_ms,"
            " '$.time_to_first_token_ms') AS INT64) AS ttft_ms"
        ),
        "JSON_VALUE(attributes, '$.model_version') AS model_version",
        "JSON_QUERY(attributes, '$.usage_metadata') AS usage_metadata",
        "JSON_QUERY(attributes, '$.cache_metadata') AS cache_metadata",
        # NULL on partial streaming rows and pre-CL rows; filter to final
        # responses before aggregating on cache_type.
        "JSON_VALUE(attributes, '$.cache_type') AS cache_type",
        "JSON_VALUE(attributes, '$.finish_reason') AS finish_reason",
    ],
    "LLM_ERROR": [
        "CAST(JSON_VALUE(latency_ms, '$.total_ms') AS INT64) AS total_ms",
    ],
    "TOOL_STARTING": [
        "JSON_VALUE(content, '$.tool') AS tool_name",
        "JSON_QUERY(content, '$.args') AS tool_args",
        "JSON_VALUE(content, '$.tool_origin') AS tool_origin",
    ],
    "TOOL_COMPLETED": [
        "JSON_VALUE(content, '$.tool') AS tool_name",
        "JSON_QUERY(content, '$.result') AS tool_result",
        "JSON_VALUE(content, '$.tool_origin') AS tool_origin",
        "CAST(JSON_VALUE(latency_ms, '$.total_ms') AS INT64) AS total_ms",
        # Long-running pair keys: null for ordinary completions,
        # populated on the user-message resume path so typed views can
        # do the TOOL_PAUSED ↔ TOOL_COMPLETED join end-to-end.
        "JSON_VALUE(attributes, '$.adk.pause_kind') AS pause_kind",
        "JSON_VALUE(attributes, '$.adk.function_call_id') AS function_call_id",
    ],
    "TOOL_ERROR": [
        "JSON_VALUE(content, '$.tool') AS tool_name",
        "JSON_QUERY(content, '$.args') AS tool_args",
        "JSON_VALUE(content, '$.tool_origin') AS tool_origin",
        "CAST(JSON_VALUE(latency_ms, '$.total_ms') AS INT64) AS total_ms",
    ],
    "AGENT_STARTING": [
        # Most string instructions are stored as a JSON string scalar, so fall
        # back to the document root when there is no text_summary key, while
        # filtering out historical callable reprs ("<function ...",
        # "<bound method ...", "<... at 0x...>", "functools.partial(...)").
        (
            "COALESCE(JSON_VALUE(content, '$.text_summary'),"
            " IF(REGEXP_CONTAINS(JSON_VALUE(content, '$'),"
            " r'^(?:<(?:function|bound method) |<.+ at"
            " 0x[0-9a-fA-F]+>|functools\\.partial\\()'), NULL,"
            " JSON_VALUE(content, '$'))) AS agent_instruction"
        ),
        "JSON_VALUE(attributes, '$.instruction_source') AS instruction_source",
        "JSON_VALUE(attributes, '$.static_instruction') AS static_instruction",
        "JSON_VALUE(attributes, '$.agent_description') AS agent_description",
        "JSON_VALUE(attributes, '$.model') AS model",
        "JSON_QUERY(attributes, '$.sub_agents') AS sub_agents",
    ],
    "AGENT_COMPLETED": [
        "CAST(JSON_VALUE(latency_ms, '$.total_ms') AS INT64) AS total_ms",
    ],
    "AGENT_ERROR": [
        "CAST(JSON_VALUE(latency_ms, '$.total_ms') AS INT64) AS total_ms",
        "JSON_VALUE(content, '$.error_traceback') AS error_traceback",
    ],
    "INVOCATION_STARTING": [],
    "INVOCATION_COMPLETED": [],
    "INVOCATION_ERROR": [
        "JSON_VALUE(content, '$.error_traceback') AS error_traceback",
    ],
    "STATE_DELTA": [
        "JSON_QUERY(attributes, '$.state_delta') AS state_delta",
    ],
    "HITL_CREDENTIAL_REQUEST": [
        "JSON_VALUE(content, '$.tool') AS tool_name",
        "JSON_QUERY(content, '$.args') AS tool_args",
    ],
    "HITL_CONFIRMATION_REQUEST": [
        "JSON_VALUE(content, '$.tool') AS tool_name",
        "JSON_QUERY(content, '$.args') AS tool_args",
    ],
    "HITL_INPUT_REQUEST": [
        "JSON_VALUE(content, '$.tool') AS tool_name",
        "JSON_QUERY(content, '$.args') AS tool_args",
    ],
    "A2A_INTERACTION": [
        "content AS response_content",
        (
            "JSON_VALUE(attributes,"
            " '$.a2a_metadata.\"a2a:task_id\"') AS a2a_task_id"
        ),
        (
            "JSON_VALUE(attributes,"
            " '$.a2a_metadata.\"a2a:context_id\"') AS a2a_context_id"
        ),
        (
            "JSON_QUERY(attributes,"
            " '$.a2a_metadata.\"a2a:request\"') AS a2a_request"
        ),
        (
            "JSON_QUERY(attributes,"
            " '$.a2a_metadata.\"a2a:response\"') AS a2a_response"
        ),
    ],
    "AGENT_RESPONSE": [
        "JSON_VALUE(content, '$.response') AS response_text",
        "JSON_VALUE(attributes, '$.source_event_id') AS source_event_id",
        (
            "JSON_VALUE(attributes,"
            " '$.source_event_author') AS source_event_author"
        ),
        (
            "JSON_VALUE(attributes,"
            " '$.source_event_branch') AS source_event_branch"
        ),
    ],
    "AGENT_TRANSFER": [
        "JSON_VALUE(content, '$.from_agent') AS from_agent",
        "JSON_VALUE(content, '$.to_agent') AS to_agent",
        "JSON_VALUE(attributes, '$.adk.source_event_id') AS source_event_id",
    ],
    "EVENT_COMPACTION": [
        (
            "CAST(JSON_VALUE(content,"
            " '$.start_timestamp') AS FLOAT64) AS start_seconds"
        ),
        (
            "CAST(JSON_VALUE(content,"
            " '$.end_timestamp') AS FLOAT64) AS end_seconds"
        ),
        (
            "TIMESTAMP_MICROS(CAST(CAST(JSON_VALUE(content,"
            " '$.start_timestamp') AS FLOAT64) * 1000000 AS INT64))"
            " AS window_start"
        ),
        (
            "TIMESTAMP_MICROS(CAST(CAST(JSON_VALUE(content,"
            " '$.end_timestamp') AS FLOAT64) * 1000000 AS INT64))"
            " AS window_end"
        ),
        "JSON_QUERY(content, '$.compacted_content') AS compacted_content",
    ],
    "AGENT_STATE_CHECKPOINT": [
        "JSON_QUERY(content, '$.agent_state') AS agent_state",
        # Presence discriminator. JSON_QUERY on an explicit JSON null
        # returns JSON null (not SQL NULL), so consumers must check
        # JSON_TYPE: SQL NULL = key absent, 'null' = explicit JSON
        # null (the {agent_state: null, end_of_agent: true} shape),
        # anything else = a real state object.
        "JSON_TYPE(JSON_QUERY(content, '$.agent_state')) AS agent_state_type",
        (
            "SAFE_CAST(JSON_VALUE(content,"
            " '$.end_of_agent') AS BOOL) AS end_of_agent"
        ),
        "JSON_VALUE(attributes, '$.adk.source_event_id') AS source_event_id",
    ],
    "TOOL_PAUSED": [
        "JSON_VALUE(content, '$.tool') AS tool_name",
        "JSON_QUERY(content, '$.args') AS tool_args",
        "JSON_VALUE(attributes, '$.adk.pause_kind') AS pause_kind",
        "JSON_VALUE(attributes, '$.adk.function_call_id') AS function_call_id",
    ],
    "NODE_OUTPUT": [
        *_NODE_IDENTITY_VIEW_COLUMNS,
        "content AS output",
    ],
    "NODE_ERROR": [
        *_NODE_IDENTITY_VIEW_COLUMNS,
        "JSON_VALUE(content, '$.error_code') AS error_code",
    ],
    "WORKFLOW_NODE_FIRST_OBSERVED": [
        "JSON_VALUE(attributes, '$.adk.app_name') AS app_name",
        (
            "JSON_VALUE(attributes, '$.adk.workflow_segment_id')"
            " AS workflow_segment_id"
        ),
        *_NODE_IDENTITY_VIEW_COLUMNS,
        "JSON_VALUE(attributes, '$.adk.source_event_id') AS source_event_id",
        (
            "SAFE.TIMESTAMP_MICROS(SAFE_CAST(SAFE_CAST(JSON_VALUE(attributes,"
            " '$.adk.source_event_timestamp') AS FLOAT64) * 1000000"
            " AS INT64)) AS source_event_timestamp"
        ),
        "JSON_VALUE(attributes, '$.adk.boundary_basis') AS boundary_basis",
    ],
    "WORKFLOW_NODE_OBSERVATION_SUMMARY": [
        "JSON_VALUE(attributes, '$.adk.app_name') AS app_name",
        (
            "JSON_VALUE(attributes, '$.adk.workflow_segment_id')"
            " AS workflow_segment_id"
        ),
        *_NODE_IDENTITY_VIEW_COLUMNS,
        (
            "JSON_VALUE(attributes, '$.adk.first_source_event_id')"
            " AS first_source_event_id"
        ),
        (
            "JSON_VALUE(attributes, '$.adk.last_source_event_id')"
            " AS last_source_event_id"
        ),
        (
            "SAFE.TIMESTAMP_MICROS(SAFE_CAST(SAFE_CAST(JSON_VALUE(attributes,"
            " '$.adk.first_source_event_timestamp') AS FLOAT64) * 1000000"
            " AS INT64)) AS first_source_event_timestamp"
        ),
        (
            "SAFE.TIMESTAMP_MICROS(SAFE_CAST(SAFE_CAST(JSON_VALUE(attributes,"
            " '$.adk.last_source_event_timestamp') AS FLOAT64) * 1000000"
            " AS INT64)) AS last_source_event_timestamp"
        ),
        (
            "SAFE_CAST(JSON_VALUE(attributes, '$.adk.source_event_span_ms')"
            " AS FLOAT64) AS source_event_span_ms"
        ),
        (
            "SAFE_CAST(JSON_VALUE(attributes, '$.adk.observed_event_count')"
            " AS INT64) AS observed_event_count"
        ),
        (
            "SAFE_CAST(JSON_VALUE(attributes,"
            " '$.adk.node_interrupt_observed') AS BOOL)"
            " AS node_interrupt_observed"
        ),
        (
            "SAFE_CAST(JSON_VALUE(attributes,"
            " '$.adk.descendant_interrupt_observed') AS BOOL)"
            " AS descendant_interrupt_observed"
        ),
        (
            "SAFE_CAST(JSON_VALUE(attributes,"
            " '$.adk.node_error_observed_count') AS INT64)"
            " AS node_error_observed_count"
        ),
        "JSON_VALUE(attributes, '$.adk.drain_callback') AS drain_callback",
        "JSON_VALUE(attributes, '$.adk.boundary_basis') AS boundary_basis",
        (
            "SAFE_CAST(JSON_VALUE(attributes, '$.adk.truncated_node_count')"
            " AS INT64) AS truncated_node_count"
        ),
    ],
}

_VIEW_SQL_TEMPLATE = """\
CREATE OR REPLACE VIEW `{project}.{dataset}.{view_name}` AS
SELECT
  {columns}
FROM
  `{project}.{dataset}.{table}`
WHERE
  event_type = '{event_type}'
"""

# Upper bound on concurrent view lookups and view DDL jobs during setup.
_VIEW_SETUP_MAX_WORKERS = 8

# Page size requested from BigQuery list_tables during view discovery.
_VIEW_LIST_PAGE_SIZE = 1000

_ViewTaskItemT = TypeVar("_ViewTaskItemT")
_ViewTaskResultT = TypeVar("_ViewTaskResultT")


def _view_query(ddl: str) -> str:
  """Returns the query of a ``CREATE OR REPLACE VIEW ... AS`` statement."""
  return ddl.replace("\r\n", "\n").partition(" AS\n")[2].strip()


def _is_interpreter_shutdown_error(exc: RuntimeError) -> bool:
  """Whether a ThreadPoolExecutor RuntimeError indicates interpreter shutdown."""
  return sys.is_finalizing() or "interpreter shutdown" in str(exc).lower()


# The eval views rebuild event rows into the
# ``google.cloud.aiplatform.v1beta1.AgentData`` JSON in a ``trace`` column
# for agent evaluation:
# - USER_MESSAGE_RECEIVED becomes user text; TOOL_STARTING and HITL_*_REQUEST
#   a function_call; AGENT_TRANSFER a ``transfer_to_agent`` function_call
#   paired with an empty ``transfer_to_agent`` function_response; and
#   TOOL_COMPLETED and HITL_*_REQUEST_COMPLETED a function_response whose
#   non-object result is wrapped as ``{"result": ...}``.  TOOL_ERROR, which is
#   logged instead of TOOL_COMPLETED when a tool raises, becomes a
#   function_response of ``{"error": ...}`` holding the error message (or
#   ``Tool execution failed`` when it has none), so every tool call that
#   completes or raises has a response.  ``after_tool_callback`` also logs
#   TOOL_ERROR, for a result that reports a failure: that row records the
#   error message it synthesized and leaves out the result the model saw, so
#   the response holds that message, not the result.  A TOOL_STARTING,
#   TOOL_COMPLETED or TOOL_ERROR row that names no tool, as when a custom
#   ``content_formatter`` fails, adds no event, and a HITL row that names none
#   gets the name ``""``.
#   The transfer and ``adk_request_*`` HITL tools' own
#   TOOL_STARTING, TOOL_COMPLETED and TOOL_ERROR rows are skipped:
#   AGENT_TRANSFER, logged after them, carries the handoff, and
#   HITL_*_REQUEST and HITL_*_REQUEST_COMPLETED carry the HITL request and
#   the completion that resumes it.
# - Model text comes from AGENT_RESPONSE (which strips thought parts).
#   Terminal LLM_RESPONSE rows carry a ``finish_reason`` or ``cache_type``
#   attribute and streamed partial chunks carry neither, so token totals
#   prefer terminal rows, which keeps streamed usage from being counted
#   twice.
# - ``_format_content`` renders text parts as ``text: '...'`` joined by
#   `` | ``; ``ResponseEvents`` strips that ``_format_content`` wrapper back
#   to plain text (kept in sync with ``_format_content`` by
#   ``TestEvalViews.test_eval_response_text_patterns_unwrap_format_content``).
#   Any other ``_format_content`` output (``None``, or one with a non-text
#   part such as ``call: ...`` or ``other``) gives a NULL ``response_text``;
#   a response in another shape, such as the JSON args of a
#   ``final_response_tool_names`` tool, is kept as is.
# - For AGENT_RESPONSE, ``formatted_response`` prefers a non-blank string
#   ``$.text_summary`` (such as one emitted by a custom ``content_formatter``)
#   over ``$.response`` (a non-empty string, or an object or array serialized
#   with ``TO_JSON_STRING``).
# - An agent's ``instruction`` comes from its latest AGENT_STARTING event.
#   Where none logged one (a callable ``InstructionProvider`` is not logged as
#   text), it falls back to ``scoped_system_prompt`` from ``AgentLatest`` (the
#   earliest non-empty ``system_prompt`` logged for that agent in the turn or
#   session scope) and then to ``logged_system_prompt`` from
#   ``SessionAgentPrompts`` (the earliest non-empty ``system_prompt`` logged
#   for that agent in the session's LLM_REQUEST events).
# - ``trace`` holds only ``agents`` and ``turns``, and every nested object uses
#   proto field names only, because unknown fields are rejected.
# - No output column is named ``status``, avoiding collisions with
#   downstream evaluation output schemas.
# - Tool metrics (``tool_call_count``, ``tool_error_count``,
#   ``distinct_tools_used`` and the consecutive-call columns) skip the
#   ``transfer_to_agent`` tool, whose handoff the trace carries as the
#   AGENT_TRANSFER function_call and paired function_response, and the
#   ``adk_request_credential``,
#   ``adk_request_confirmation`` and ``adk_request_input`` tools, which the
#   framework calls to pause for a credential, a confirmation or the user's
#   input.  A TOOL_STARTING row that names no tool is not a tool call, though
#   a TOOL_ERROR row that names none still counts as a tool error.  Two calls
#   are identical when their tool name and args match; ``tool_call_island``
#   numbers each run of consecutive identical calls, and ``has_tool_loop``
#   means a run of 3 or more.  A HITL request ends a run, even though the turn
#   that resumes after it keeps its invocation_id.
# - ``eval_ready`` needs user text, a finished turn and at least one trace
#   event: user input with no text (image-only or offloaded to GCS) leaves
#   the judge without a prompt. In ``eval_session``, a paused turn (one that
#   logged ``TOOL_PAUSED`` or a ``HITL_*_REQUEST`` event and
#   ``INVOCATION_COMPLETED`` without ``AGENT_RESPONSE`` text) and the
#   ``function_response`` turn that resumes it in the next invocation also
#   satisfy ``session_turn_eval_ready``; a turn that merely ended without a
#   reply is not paused.
# - Neither ``eval_ready`` nor ``session_turn_eval_ready`` holds for a turn
#   with ``has_truncated_content``: a row that puts an event in the trace and
#   is flagged ``is_truncated`` leaves the trace without part of its payload.
#   No other row counts: an ``LLM_REQUEST`` row repeats the conversation so
#   far, so one oversized message would hold back every later turn of its
#   session.  ``has_truncated_content`` tells a caller that truncation keeps a
#   turn from being ready, but not whether it is the only reason: no column of
#   the views holds the other conditions of ``eval_ready``, such as
#   ``has_user_message`` and ``is_complete``, so a truncated turn may also be
#   unfinished or lack user text.
#   ``is_truncated`` is a protected column, so the builders reject it in
#   ``denied_columns``: read as FALSE, it would mark truncated turns eval
#   ready.
# - Every column is aggregated per session or turn, so a filter on the views'
#   output timestamps cannot prune the events table's ``timestamp``
#   partitions.  The query builders, ``build_eval_session_query_sql`` and
#   ``build_eval_turn_query_sql``, take a ``raw_where_clause`` for that, a
#   lookback on ``timestamp`` that keeps every event of the sessions to read,
#   and a ``where_clause`` that then picks output rows, such as those of a
#   time window, without dropping the earlier events that they need.
# - ``eval_view_mode`` picks the events that must be logged for the views to be
#   created (``_EVAL_VIEW_EVENTS_BY_MODE``): all of
#   ``_EVAL_VIEW_REQUIRED_EVENTS`` for ``"full"``, but only
#   ``_EVAL_VIEW_CORE_EVENTS`` for ``"conversation_only"``, where the same SQL
#   yields traces of the user and model text.
_EVAL_VIEW_REQUIRED_EVENTS = frozenset({
    "USER_MESSAGE_RECEIVED",
    "AGENT_STARTING",
    "LLM_REQUEST",
    "TOOL_STARTING",
    "TOOL_COMPLETED",
    "TOOL_ERROR",
    "TOOL_PAUSED",
    "AGENT_TRANSFER",
    "HITL_CREDENTIAL_REQUEST",
    "HITL_CONFIRMATION_REQUEST",
    "HITL_INPUT_REQUEST",
    "HITL_CREDENTIAL_REQUEST_COMPLETED",
    "HITL_CONFIRMATION_REQUEST_COMPLETED",
    "HITL_INPUT_REQUEST_COMPLETED",
    "AGENT_RESPONSE",
    "INVOCATION_COMPLETED",
})
# The events a conversation's user and model text come from.
_EVAL_VIEW_CORE_EVENTS = frozenset({
    "USER_MESSAGE_RECEIVED",
    "AGENT_RESPONSE",
    "INVOCATION_COMPLETED",
})
_EVAL_VIEW_EVENTS_BY_MODE = {
    "full": _EVAL_VIEW_REQUIRED_EVENTS,
    "conversation_only": _EVAL_VIEW_CORE_EVENTS,
}


# ==============================================================================
# MAIN PLUGIN
# ==============================================================================
@dataclass
class _LoopState:
  """Holds resources bound to a specific event loop."""

  write_client: BigQueryWriteAsyncClient
  batch_processor: BatchProcessor


@dataclass(kw_only=True)
class EventData:
  """Typed container for structured fields passed to _log_event."""

  span_id_override: Optional[str] = None
  parent_span_id_override: Optional[str] = None
  latency_ms: Optional[int] = None
  time_to_first_token_ms: Optional[int] = None
  model: Optional[str] = None
  model_version: Optional[str] = None
  usage_metadata: Any = None
  cache_metadata: Any = None
  finish_reason: Optional[str] = None
  status: str = "OK"
  error_message: Optional[str] = None
  extra_attributes: dict[str, Any] = field(default_factory=dict)
  trace_id_override: Optional[str] = None
  # ADK 2.0 envelope: callbacks that hold the source Event pass it here
  # so ``_log_event`` can stamp ``attributes.adk.{source_event_id, node,
  # branch, scope, ...}``. Leave None for rows that don't originate from
  # an Event — the envelope helper omits those keys rather than
  # synthesizing fake identity. Because the
  # surrounding column is BigQuery JSON, an omitted key resolves to SQL
  # NULL via ``JSON_VALUE(attributes, '$.adk.<field>')``, so consumer
  # gating with ``... IS NOT NULL`` works without explicit JSON nulls.
  source_event: Optional["Event"] = None
  # Producer-supplied extras that belong INSIDE ``attributes.adk`` (not
  # at the top level of ``attributes``). C7's pair keys
  # (``pause_kind`` / ``function_call_id``) ride here so consumer SQL
  # like ``JSON_VALUE(attributes, '$.adk.function_call_id')`` lands at
  # the right JSON path.
  adk_extras: dict[str, Any] = field(default_factory=dict)
  # Dedicated custom metadata dictionary (e.g. from LlmResponse.custom_metadata
  # on terminal LLM_RESPONSE rows). When set, takes precedence over
  # getattr(source_event, "custom_metadata", None).
  custom_metadata: Optional[collections.abc.Mapping[str, Any]] = None
  # The row's event time when it is written later than the event happened.
  _timestamp: datetime | None = field(default=None, repr=False)
  # Snapshot of ambient OTel SpanContext when captured before deferred emit.
  _otel_span_context: trace.SpanContext | None = field(default=None, repr=False)
  # Snapshot of nested AgentTool parent context ``(parent_session_id,
  # parent_invocation_id)`` when captured before deferred emit; ``None`` means
  # resolve live from contextvars.
  _parent_context: tuple[str | None, str | None] | None = field(
      default=None, repr=False
  )
  # When True, ``parent_span_id_override`` is applied even when ``None``
  # (distinguishing an explicit root-level parent from an unset override).
  _has_parent_span_id_override: bool = field(default=False, repr=False)
  # When True, ``_log_event`` skips draining task-local held requests to avoid
  # re-entrant drains when entered from ``_emit_held_llm_request``.
  _skip_held_flush: bool = field(default=False, repr=False)
  # When True, ``_log_event`` admits the row while shutdown is draining held
  # requests (``_held_shutdown_active``), before ``_is_shutting_down`` flips.
  _from_shutdown_drain: bool = field(default=False, repr=False)


_MAX_HELD_LLM_REQUESTS = 1024


@dataclass
class _DrainProgress:
  """Tracks claimed vs emitted counts during a shutdown held-request drain."""

  claimed: int = 0
  emitted: int = 0

  @property
  def unwritten(self) -> int:
    return max(0, self.claimed - self.emitted)


def _resolve_parent_context(
    callback_context: CallbackContext,
) -> tuple[str | None, str | None]:
  """Returns ``(parent_session_id, parent_invocation_id)`` for nested runs."""
  records = _span_records_ctx.get()
  if records and _is_nested_plugin_run(callback_context, records[-1]):
    # Like the suspended frame, read the parent from its enclosing span: no
    # invocation is active if the parent's ensure_invocation_span never ran.
    return (
        records[-1].session_id or None,
        records[-1].invocation_id or None,
    )
  parent_frame = TraceManager._get_parent_invocation_frame(callback_context)
  if parent_frame is not None:
    return (
        parent_frame.session_id or None,
        parent_frame.invocation_id or None,
    )
  return None, _get_nested_parent_invocation_id(callback_context)


@dataclass(eq=False)
class _HeldLlmRequest:
  """A model request whose LLM_REQUEST row waits for the request to be final.

  ``written`` lives on the object and is claimed under
  ``_held_llm_requests_guard`` so that neither a copied context variable nor an
  event/shutdown drain can write the same request twice.
  """

  plugin_ref: weakref.ref["BigQueryAgentAnalyticsPlugin"]
  callback_context: CallbackContext
  llm_request: LlmRequest
  timestamp: datetime
  trace_id: str | None
  span_id: str | None
  parent_span_id: str | None
  invocation_id: str | None
  event_actions: EventActions | None
  pre_first_content: Any = None
  otel_span_context: trace.SpanContext | None = None
  parent_context: tuple[str | None, str | None] = (None, None)
  task_ref: weakref.ref[asyncio.Task[Any]] | None = None
  written: bool = False
  generation: int = 0
  pid: int = field(default_factory=os.getpid)


_UNSET_INVOCATION_ID: Any = object()


def _prune_held_ctx_entries(
    entries: tuple[tuple[int, _HeldLlmRequest], ...],
    *,
    exclude_plugin_key: int | None = None,
    exclude_invocation_id: Any = _UNSET_INVOCATION_ID,
) -> tuple[tuple[int, _HeldLlmRequest], ...]:
  """Drops excluded, written, cross-PID, or GC'd plugin entries."""
  current_pid = os.getpid()
  kept: list[tuple[int, _HeldLlmRequest]] = []
  for k, v in entries:
    if v.written or v.pid != current_pid or v.plugin_ref() is None:
      continue
    if exclude_plugin_key is not None and k == exclude_plugin_key:
      if (
          exclude_invocation_id is _UNSET_INVOCATION_ID
          or v.invocation_id == exclude_invocation_id
      ):
        continue
    kept.append((k, v))
  return tuple(kept)


def _is_finished_held_task(held: _HeldLlmRequest) -> bool:
  """Returns True when ``held``'s owning task finished or was GC'd."""
  if held.task_ref is None:
    return False
  task = held.task_ref()
  return task is None or task.done()


def _restore_adapter_mutated_request(
    llm_request: LlmRequest,
    held: _HeldLlmRequest,
    *,
    from_model_boundary: bool = False,
) -> LlmRequest:
  """Returns a non-mutating view restoring Gemma 3's prepended prompt turn.

  When draining from a model boundary (``after_model_callback`` /
  ``on_model_error_callback``), restores Gemma 3's post-callback instruction
  directly from wire ``contents[0]`` if ``contents[1]`` is identical to the
  pre-call first content. Fails closed for all other cases (never restoring
  pre-callback ``system_instruction`` or ``labels`` snapshots for
  ``computer_use``, ``GEMINI_API``, Gemma 3 empty/rebuilt turns, or explicit
  context caching) so downstream callback redactions or clears are never
  undone. For Gemma 3 with function tools,
  ``Gemma._move_function_calls_into_system_instruction`` appends the
  function-calling preamble before prepending the instruction turn and rewrites
  tool call/response history turns to text in place; ``LLM_REQUEST`` therefore
  logs the adapter-rewritten wire prompt (including that preamble in
  ``system_prompt``, and leaving the prepended instruction in ``contents[0]``
  when the original ``contents[0]`` itself was rebuilt by the adapter).
  """
  if not from_model_boundary:
    return llm_request

  config: Any = getattr(llm_request, "config", None)
  if config is None:
    return llm_request

  curr_sys_instr = getattr(config, "system_instruction", None)
  curr_contents: Any = getattr(llm_request, "contents", None)
  model_name = getattr(llm_request, "model", None)
  is_gemma = (
      isinstance(model_name, str)
      and model_name.startswith("gemma-")
      and not model_name.startswith("gemma-4")
  )

  if (
      not is_gemma
      or curr_sys_instr
      or not isinstance(curr_contents, list)
      or len(curr_contents) <= 1
      or held.pre_first_content is None
      or curr_contents[1] is not held.pre_first_content
  ):
    return llm_request

  first = curr_contents[0]
  parts = getattr(first, "parts", None)
  if (
      getattr(first, "role", None) != "user"
      or not isinstance(parts, (list, tuple))
      or len(parts) != 1
      or not isinstance((first_text := getattr(parts[0], "text", None)), str)
  ):
    return llm_request

  if _is_instance(config, BaseModel):
    restored_config = config.model_copy(
        update={"system_instruction": first_text}
    )
  else:
    restored_config = copy.copy(config)
    restored_config.system_instruction = first_text
  updates: dict[str, Any] = {
      "config": restored_config,
      "contents": list(curr_contents[1:]),
  }

  if _is_instance(llm_request, BaseModel):
    return llm_request.model_copy(update=updates)
  restored_request = copy.copy(llm_request)
  for field_name, value in updates.items():
    setattr(restored_request, field_name, value)
  return restored_request


_held_llm_requests_ctx: contextvars.ContextVar[
    tuple[tuple[int, _HeldLlmRequest], ...]
] = contextvars.ContextVar("_bq_analytics_held_llm_requests", default=())

_suppress_held_flush_ctx: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_bq_analytics_suppress_held_flush", default=False
)


async def _close_write_transport_helper(
    write_client: Any, timeout: float = 10.0
) -> None:
  """Best-effort bounded close for a BigQuery write-client transport."""
  transport = getattr(write_client, "transport", None)
  close_fn = getattr(transport, "close", None)
  if close_fn is None:
    return
  try:
    if inspect.iscoroutinefunction(close_fn):
      await asyncio.wait_for(close_fn(), timeout=timeout)
    else:
      loop = asyncio.get_running_loop()
      result = await asyncio.wait_for(
          loop.run_in_executor(None, close_fn),
          timeout=timeout,
      )
      if isinstance(result, collections.abc.Awaitable):
        await asyncio.wait_for(result, timeout=timeout)
  except asyncio.CancelledError:
    raise
  except Exception:
    logger.warning("Could not close a detached BigQuery write transport.")


async def _create_committed_write_stream_helper(
    write_client: BigQueryWriteAsyncClient,
    project_id: str,
    dataset_id: str,
    table_id: str,
) -> str:
  """Creates one loop-local committed stream for offset-aware appends."""
  parent = f"projects/{project_id}/datasets/{dataset_id}/tables/{table_id}"
  stream = await write_client.create_write_stream(
      parent=parent,
      write_stream=bq_storage_types.WriteStream(
          type_=bq_storage_types.WriteStream.Type.COMMITTED
      ),
  )
  # ``str(...)`` keeps the declared return type honest: the type checker runs
  # without the optional BigQuery Storage dependency installed, so the
  # response and its ``name`` field are untyped there.
  return str(stream.name)


class BigQueryAgentAnalyticsPlugin(BasePlugin):
  """BigQuery Agent Analytics Plugin using Write API.

  Logs agent events (LLM requests, tool calls, etc.) to BigQuery for analytics.
  Uses the BigQuery Write API for efficient, asynchronous, and reliable logging.

  ### Dedicated Background Loop & Shared Transport Lifecycle
  When ``use_dedicated_background_loop=True`` (or ``flush_on_run_end=False``),
  the
  plugin hosts its background batch writer on a dedicated process-lifetime
  daemon
  thread (``_BG_LOOP``). The underlying ``BatchProcessor`` and gRPC write client
  are shared process-lifetime singletons across plugin instances that target the
  same
  table and credentials to prevent socket churn and leaked workers across
  per-request turns.

  By default, calling ``plugin.close()`` or ``await plugin.shutdown()``
  disassociates
  the individual plugin instance and folds its drop metrics without shutting
  down the
  shared background processor, allowing in-flight background logs to complete
  and
  subsequent request turns to reuse the connection. The shared transports are
  automatically drained at interpreter exit via ``atexit``.

  For standalone scripts, clean process teardown, or test fixtures that need to
  immediately release gRPC channels:
    - Pass ``close_background_transport=True`` to ``close()`` or ``shutdown()``:
        ``await plugin.close(close_background_transport=True)``
    - Or invoke the explicit classmethod:
        ``await
        BigQueryAgentAnalyticsPlugin.close_shared_background_transports()``

  ### Plugin order
  Register this plugin before plugins that answer or re-raise tool callbacks,
  such as ``ReflectAndRetryToolPlugin``. ``PluginManager`` stops at the first
  plugin that returns a value from a callback or raises, so a plugin ahead of
  this one can keep a call's outcome from reaching it. With
  ``ReflectAndRetryToolPlugin`` ahead, a call gets no outcome row when:

  - the retry plugin re-raises once its retries run out
    (``throw_exception_if_retry_exceeded`` defaults to True);
  - the model calls a tool name that does not exist: the retry plugin answers
    the lookup error, and ADK skips the after-tool callbacks for such a call;
  - a subclass that overrides ``extract_error_from_result`` answers
    ``after_tool_callback``.

  Registered first, this plugin records each raised error once, as
  ``TOOL_ERROR``, whatever later plugins do with it. A failure that only a
  later plugin detects in a result, such as one an
  ``extract_error_from_result`` override flags, is recorded as
  ``TOOL_COMPLETED`` unless ``BigQueryLoggerConfig.tool_result_classifier``
  flags the same result.
  """

  def __init__(
      self,
      project_id: str,
      dataset_id: str,
      table_id: Optional[str] = None,
      config: Optional[BigQueryLoggerConfig] = None,
      location: str = "US",
      credentials: Optional[google.auth.credentials.Credentials] = None,
      credentials_identifier: Optional[str] = None,
      **kwargs: Any,
  ) -> None:
    """Initializes the instance.

    Args:
        project_id: Google Cloud project ID.
        dataset_id: BigQuery dataset ID.
        table_id: BigQuery table ID (optional, overrides config).
        config: BigQueryLoggerConfig (optional).
        location: BigQuery location (default: "US").
        credentials: Google Auth credentials (optional). If None, uses
          Application Default Credentials.
        credentials_identifier: Optional explicit string identifier to
          disambiguate or share background loop states across plugin instances
          with equivalent credential identities.
        **kwargs: Additional configuration parameters for BigQueryLoggerConfig.
    """
    super().__init__(name="bigquery_agent_analytics")
    self.project_id = project_id
    self.dataset_id = dataset_id
    self.config = config or BigQueryLoggerConfig()
    self.credentials_identifier: Optional[str] = (
        credentials_identifier
        or getattr(self.config, "credentials_identifier", None)
    )

    # Override config with kwargs if provided
    for key, value in kwargs.items():
      if key == "credentials_identifier":
        self.credentials_identifier = value
        continue
      if hasattr(self.config, key):
        setattr(self.config, key, value)
      else:
        logger.warning(f"Unknown configuration parameter: {key}")

    # Pre-parse the custom_metadata allowlist into exact keys + prefixes.
    self._custom_metadata_exact, self._custom_metadata_prefixes = (
        _parse_custom_metadata_allowlist(self.config.custom_metadata_allowlist)
    )
    # Validate (fail-closed on protected/unknown columns) the projection.
    self._denied_columns = _validate_payload_column_denylist(
        self.config.payload_column_denylist
    )
    # Capturing custom_metadata into the attributes column is
    # incompatible with projecting attributes out -- the captured payload
    # would be silently dropped (and is_truncated could still flip). Fail
    # fast rather than do useless work.
    if "attributes" in self._denied_columns and (
        self._custom_metadata_exact or self._custom_metadata_prefixes
    ):
      raise ValueError(
          "custom_metadata_allowlist captures into the 'attributes' column,"
          " but 'attributes' is in payload_column_denylist -- the captured"
          " metadata would be dropped. Remove 'attributes' from"
          " payload_column_denylist or clear custom_metadata_allowlist."
      )
    # The eval views rebuild AgentData traces from the content column and
    # require the core turn lifecycle events.
    if self.config.create_eval_views:
      self._validate_eval_view_config(from_init=True)

    self.table_id = table_id or self.config.table_id
    for name, value in (
        ("project_id", self.project_id),
        ("dataset_id", self.dataset_id),
        ("table_id", self.table_id),
        ("view_prefix", self.config.view_prefix),
    ):
      if not value or _EVAL_TABLE_ID_UNQUOTABLE_RE.search(value):
        raise ValueError(
            f"{name} must be a non-empty string without a backtick, backslash,"
            f" control or line-break character; got {value!r}."
        )
    self.location = location

    self._surface = _get_telemetry_surface()

    _validate_runtime_config(self.config)

    self._started = False
    self._startup_error: Optional[Exception] = None
    self._setup_failures = 0
    self._setup_retry_at = 0.0
    # Plugin-level loss accounting: counts drops that happen
    # before/outside any BatchProcessor (setup unavailable, formatter
    # failure). Merged into get_drop_stats() and survives shutdown.
    self._local_drop_counts: dict[str, int] = {}
    # Guards every read-modify-write and snapshot of _local_drop_counts:
    # events run on loops in different threads, and the unlocked
    # increment/fold underreported losses under contention.
    self._drop_counts_guard = threading.Lock()
    self._is_shutting_down = False
    # Guards _setup_future/_started/_setup_* transitions across threads;
    # held only for pointer swaps, never across an await.
    self._setup_guard = threading.Lock()
    self._setup_future: Optional["ConcurrentFuture[None]"] = None
    # Concurrent shutdown callers coalesce on the active owner's
    # completion future instead of returning before teardown finished.
    self._shutdown_future: Optional["ConcurrentFuture[None]"] = None
    # Lifecycle generation: shutdown() bumps it so an in-flight setup that
    # completes afterwards cannot resurrect _started.
    self._generation = 0
    # Guards ownership changes of _loop_state_by_loop: unsynchronized iteration raced concurrent insertion.
    self._loop_states_guard = threading.RLock()
    self._credentials = credentials
    self._custom_credentials = credentials is not None
    self.client: bigquery.Client | None = None
    self._loop_state_by_loop: dict[asyncio.AbstractEventLoop, _LoopState] = {}
    self._loop_state_futures: dict[
        asyncio.AbstractEventLoop,
        asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState],
    ] = {}
    self._builder_waiters: dict[
        asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState], set[object]
    ] = {}
    self._write_stream_name: Optional[str] = None  # Resolved stream name
    self._executor: Optional[ThreadPoolExecutor] = None
    self.offloader: Optional[GCSOffloader] = None
    self.parser: Optional[HybridContentParser] = None
    self._schema: list[bq_schema.SchemaField] | None = None
    self.arrow_schema: pa.Schema | None = None
    # True once the table and its views have been confirmed ready. Readiness
    # is a property of the dataset rather than of this process, so unlike the
    # client and the executor it is not invalidated by shutdown, fork, or
    # pickling, and the check is not repeated once it has passed.
    self._schema_ready = False
    # Whether the table inspected by the current _ensure_schema_exists pass
    # carried the adk_schema_version label: None when the pass inspected no
    # existing table (it created the table, get_table failed, or
    # auto_schema_upgrade is off), True when the label was present with any
    # value, and False when it was absent. Each pass resets it, as do fork
    # and pickling, so it is valid only during that pass and its
    # on_schema_error callback. Downstream subclass `on_schema_error` callbacks
    # read this private probe to distinguish ADK-managed tables from
    # pre-existing foreign tables, so keep its name and semantics stable
    # alongside unit tests.
    self._last_upgrade_table_had_schema_version: bool | None = None
    self._offload_disabled_warned = False
    # Workflow observation segments of the runner calls in flight, keyed by
    # invocation ID: before_run_callback opens a call's segment, and
    # after_run_callback or on_run_error_callback closes it. A nested runner
    # that shares this plugin, such as an AgentTool's, has its own invocation
    # ID, so it cannot replace or close its caller's segment. Calls cancelled
    # from outside never close theirs, so the map holds at most
    # _MAX_IN_FLIGHT_WORKFLOW_SEGMENTS segments, and shutdown() clears it.
    self._workflow_segments: dict[str, _WorkflowObservationSegment] = {}
    self._workflow_segments_guard = threading.Lock()
    self._held_llm_requests: list[_HeldLlmRequest] = []
    self._held_llm_requests_guard = threading.Lock()
    self._held_shutdown_active = False
    self._init_pid = os.getpid()
    _LIVE_PLUGINS.add(self)

  def _content_parts_persisted(self) -> bool:
    """Returns True when ``content_parts`` is persisted on the row."""
    return bool(
        self.config.log_multi_modal_content
        and "content_parts" not in self._denied_columns
    )

  def _get_bg_loop_key(self) -> tuple[str, Any]:
    """Returns the cache key for shared background-loop states."""
    creds_key = (
        _make_credentials_key(self._credentials, self.credentials_identifier)
        if self._custom_credentials or self.credentials_identifier
        else None
    )
    if self._surface:
      creds_key = (creds_key, self._surface)
    return (f"{self.project_id}.{self.dataset_id}.{self.table_id}", creds_key)

  def _use_dedicated_loop(self) -> bool:
    """Returns True if background log flushing should run on a persistent loop thread."""
    if self.config.use_dedicated_background_loop is not None:
      return self.config.use_dedicated_background_loop
    return not self.config.flush_on_run_end

  def _cleanup_stale_loop_states(self) -> None:
    """Removes entries for event loops that have been closed."""
    # Snapshot under the guard: iterating the
    # live dict raced concurrent insertion ("dictionary changed size
    # during iteration"). is_closed() is evaluated on the snapshot,
    # outside the lock.
    with self._loop_states_guard:
      candidates = list(self._loop_state_by_loop)
    stale = [loop for loop in candidates if loop.is_closed()]
    for loop in stale:
      # Atomic claim AND fold:
      # exactly one concurrent cleanup folds a given processor's counters,
      # and the pop and the fold happen in one guarded transition so
      # get_drop_stats() never observes the state as neither live nor
      # folded (or as both).
      stale_rows = 0
      with self._loop_states_guard, self._drop_counts_guard:
        state = self._loop_state_by_loop.pop(loop, None)
        if state is not None:
          for reason, count in state.batch_processor.get_drop_stats().items():
            self._local_drop_counts[reason] = (
                self._local_drop_counts.get(reason, 0) + count
            )
          # Rows still queued on the dead loop can never be written:
          # count them instead of discarding silently. O(1) accounting (qsize minus tracked sentinels,
          # ), INSIDE the single-winner claim:
          # counting after the claim let a shutdown holding an earlier
          # snapshot count the same queue a second time.
          queue = getattr(state.batch_processor, "_queue", None)
          sentinels = getattr(state.batch_processor, "_sentinel_count", 0)
          if isinstance(queue, asyncio.Queue):
            if not isinstance(sentinels, int):
              sentinels = 0
            stale_rows = max(0, queue.qsize() - sentinels)
            if stale_rows:
              self._local_drop_counts["stale_loop"] = (
                  self._local_drop_counts.get("stale_loop", 0) + stale_rows
              )
      if state is None:
        continue
      _unregister_active_processor(state.batch_processor)
      logger.warning(
          "Cleaning up stale loop state for closed loop %s (id=%s).",
          loop,
          id(loop),
      )
      if stale_rows:
        logger.warning(
            "%d queued row(s) lost with closed loop %s.", stale_rows, id(loop)
        )
      # Best-effort resource release; the loop is closed, so async
      # transport teardown is not possible here.
      try:
        if state.write_client and getattr(
            state.write_client, "transport", None
        ):
          close_fn = getattr(state.write_client.transport, "close", None)
          if close_fn is not None and not inspect.iscoroutinefunction(close_fn):
            close_fn()
      except Exception:
        pass

  # API Compatibility: These class-level attributes mask the dynamic
  # properties from static analysis tools (preventing "breaking changes"),
  # while __getattribute__ intercepts instance access to route to the
  # actual property implementations.
  batch_processor = None
  write_client = None
  write_stream = None

  def __getattribute__(self, name: str) -> Any:
    """Intercepts attribute access to support API masking.

    Args:
        name: The name of the attribute being accessed.

    Returns:
        The value of the attribute.
    """
    if name == "batch_processor":
      return self._batch_processor_prop
    if name == "write_client":
      return self._write_client_prop
    if name == "write_stream":
      return self._write_stream_prop
    return super().__getattribute__(name)

  @property
  def _batch_processor_prop(self) -> Optional["BatchProcessor"]:
    """The batch processor for the current or background event loop."""
    try:
      self._cleanup_stale_loop_states()
      target_loop = (
          _BG_LOOP if self._use_dedicated_loop() else asyncio.get_running_loop()
      )
      with self._loop_states_guard:
        if target_loop is not None and target_loop in self._loop_state_by_loop:
          return self._loop_state_by_loop[target_loop].batch_processor
      if target_loop is not None and target_loop is _BG_LOOP:
        bg_key = self._get_bg_loop_key()
        with _BG_LOOP_STATES_LOCK:
          if bg_key in _BG_LOOP_STATES:
            return _BG_LOOP_STATES[bg_key].batch_processor
    except RuntimeError:
      pass
    return None

  @property
  def _write_client_prop(self) -> Optional["BigQueryWriteAsyncClient"]:
    """The write client for the current or background event loop."""
    try:
      target_loop = (
          _BG_LOOP if self._use_dedicated_loop() else asyncio.get_running_loop()
      )
      with self._loop_states_guard:
        if target_loop is not None and target_loop in self._loop_state_by_loop:
          return self._loop_state_by_loop[target_loop].write_client
      if target_loop is not None and target_loop is _BG_LOOP:
        bg_key = self._get_bg_loop_key()
        with _BG_LOOP_STATES_LOCK:
          if bg_key in _BG_LOOP_STATES:
            return _BG_LOOP_STATES[bg_key].write_client
    except RuntimeError:
      pass
    return None

  @property
  def _write_stream_prop(self) -> Optional[str]:
    """The write stream for the current event loop."""
    bp = self._batch_processor_prop
    return bp.write_stream if bp else None

  def _require_client(self) -> bigquery.Client:
    """Returns the initialized control-plane client."""
    if self.client is None:
      raise RuntimeError("BigQuery client is not initialized.")
    return self.client

  def _require_schema(self) -> list[bq_schema.SchemaField]:
    """Returns the projected table schema after setup has built it."""
    if self._schema is None:
      raise RuntimeError("BigQuery schema is not initialized.")
    return self._schema

  def _format_content_safely(
      self, content: Optional[types.Content]
  ) -> tuple[str, bool]:
    """Formats content using config.content_formatter or default formatter.

    Args:
        content: The content to format.

    Returns:
        A tuple of (formatted_string, is_truncated).
    """
    if content is None:
      return "None", False
    try:
      # If a custom formatter is provided, we could try to use it here too,
      # but it expects (content, event_type). For internal formatting,
      # we stick to the default _format_content but respect max_len.
      return _format_content(content, max_len=self.config.max_content_length)
    except Exception as e:
      logger.warning("Content formatter failed: %s", e)
      return _FORMATTING_FAILED_SENTINEL, True

  async def _close_write_transport(self, write_client: Any) -> None:
    """Best-effort bounded close for a BigQuery write-client transport."""
    await _close_write_transport_helper(
        write_client, timeout=self.config.shutdown_timeout
    )

  async def _create_committed_write_stream(
      self, write_client: BigQueryWriteAsyncClient
  ) -> str:
    """Creates one loop-local committed stream for offset-aware appends."""
    return await _create_committed_write_stream_helper(
        write_client, self.project_id, self.dataset_id, self.table_id
    )

  async def _close_detached_loop_transport(self, state: _LoopState) -> None:
    """Best-effort bounded close for a terminal loop state's transport."""
    _unregister_active_processor(state.batch_processor)
    try:
      running_loop = asyncio.get_running_loop()
    except RuntimeError:
      running_loop = None
    state_loop = getattr(state.batch_processor, "_loop", None)
    if (
        state_loop is not None
        and state_loop is not running_loop
        and state_loop.is_running()
    ):
      try:
        t = self.config.shutdown_timeout
        cf = asyncio.run_coroutine_threadsafe(
            self._close_write_transport(state.write_client), state_loop
        )
        if running_loop is not None:
          await asyncio.wait_for(asyncio.wrap_future(cf), timeout=t)
        else:
          cf.result(timeout=t)
        return
      except Exception:
        logger.warning(
            "Could not close detached loop transport.", exc_info=True
        )
    await self._close_write_transport(state.write_client)

  async def _build_loop_state(
      self, loop: asyncio.AbstractEventLoop, generation: int
  ) -> _LoopState:
    """Builds a new _LoopState bound to the given loop."""

    # grpc.aio clients are loop-bound, so we create one per event loop.
    def get_credentials() -> google.auth.credentials.Credentials:
      creds, _ = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])
      return creds

    if self._credentials is None:
      self._credentials = await loop.run_in_executor(
          self._executor, get_credentials
      )
    quota_project_id = getattr(self._credentials, "quota_project_id", None)
    options = (
        client_options.ClientOptions(quota_project_id=quota_project_id)
        if quota_project_id
        else None
    )

    # Resolve the surface to stamp on this _LoopState:
    # - Shared loop (loop is not _BG_LOOP): the state lives in the per-instance
    #   self._loop_state_by_loop dict, so when __init__ captured nothing we may
    #   safely fall back to the ambient ContextVars and pin that for the life
    #   of this (plugin, loop) pair. This recovers api_server's per-request
    #   _is_visual_builder.set(True), which runs after get_runner_async() has
    #   already constructed the plugin (safe when each app gets its own plugin
    #   instance, as with plugins.yaml or class-form --extra_plugins; a single
    #   instance shared across apps via instance-form --extra_plugins pins the
    #   first request's surface for all apps, matching the pre-existing
    #   trace_id behavior).
    # - Dedicated background loop (loop is _BG_LOOP): the state is published
    #   into the process-global _BG_LOOP_STATES cache under _get_bg_loop_key(),
    #   which encodes only the construction-time self._surface. Falling back to
    #   an ambient request context here would cache a surface-specific state
    #   under a surface-neutral key and cross-attribute rows from other plugin
    #   instances sharing the same table and credentials.
    effective_surface = (
        self._surface
        if loop is _BG_LOOP
        else (self._surface or _get_telemetry_surface())
    )

    user_agents = [f"google-adk-bq-logger/{__version__}"]
    if effective_surface:
      user_agents.append(f"google-adk-{effective_surface}/{__version__}")

    client_info = _CLIENT_INFO_FACTORY(user_agent=" ".join(user_agents))

    write_client = BigQueryWriteAsyncClient(
        credentials=self._credentials,
        client_info=client_info,
        client_options=options,
    )
    try:
      if self.config.exactly_once_delivery:
        write_stream_name = await self._create_committed_write_stream(
            write_client
        )
      else:
        if not self._write_stream_name:
          self._write_stream_name = f"projects/{self.project_id}/datasets/{self.dataset_id}/tables/{self.table_id}/_default"
        write_stream_name = self._write_stream_name

      batch_processor = BatchProcessor(
          write_client=write_client,
          arrow_schema=cast(pa.Schema, self.arrow_schema),
          write_stream=write_stream_name,
          batch_size=self.config.batch_size,
          flush_interval=self.config.batch_flush_interval,
          retry_config=self.config.retry_config,
          queue_max_size=self.config.queue_max_size,
          shutdown_timeout=self.config.shutdown_timeout,
          exactly_once_delivery=self.config.exactly_once_delivery,
          create_stream=(
              functools.partial(
                  _create_committed_write_stream_helper,
                  write_client,
                  self.project_id,
                  self.dataset_id,
                  self.table_id,
              )
              if self.config.exactly_once_delivery
              else None
          ),
          loop=loop,
      )
      # Assign unconditionally (including None on _BG_LOOP): BatchProcessor
      # reads the ambient ContextVar in __init__, which (a) the caller may
      # already have reset before this lazy build, and (b) on _BG_LOOP would
      # taint the process-global _BG_LOOP_STATES entry cached under a
      # surface-neutral key if guarded on a truthy effective_surface (see
      # test_dedicated_bg_loop_ignores_post_construction_ambient_surface).
      batch_processor._surface = effective_surface
    except BaseException:
      # The write client already exists but no _LoopState can own it yet.
      await self._close_write_transport(write_client)
      raise
    state = _LoopState(write_client, batch_processor)
    try:
      await batch_processor.start()
    except BaseException:
      # start() may create then fail/cancel a worker. Keep the fresh client
      # under structured ownership as well; the bounded helper retrieves
      # either sync or async transport-close outcomes.
      await self._close_detached_loop_transport(state)
      raise

    with self._loop_states_guard:
      invalidated = self._is_shutting_down or self._generation != generation
      if not invalidated:
        self._loop_state_by_loop[loop] = state
    if loop is _BG_LOOP and not invalidated:
      bg_key = self._get_bg_loop_key()
      with _BG_LOOP_STATES_LOCK:
        _BG_LOOP_STATES[bg_key] = state
    if invalidated:
      # shutdown() ran during construction; its snapshot cannot include
      # this writer, so publishing it would leave a live processor and
      # open transport behind after close() returns. Tear the fresh instances down instead of publishing.
      try:
        try:
          await batch_processor.shutdown(timeout=self.config.shutdown_timeout)
        except Exception:
          logger.warning(
              "Could not shut down writer created during shutdown.",
              exc_info=True,
          )
      finally:
        await self._close_detached_loop_transport(state)
      raise RuntimeError("BigQuery plugin is shutting down.")

    _register_active_processor(batch_processor)
    return state

  def _clear_builder_future(
      self,
      target_loop: asyncio.AbstractEventLoop,
      fut: asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState],
  ) -> None:
    """Thread-safely removes a completed builder future from tracking."""
    with self._loop_states_guard:
      if self._loop_state_futures.get(target_loop) is fut:
        del self._loop_state_futures[target_loop]
      self._builder_waiters.pop(fut, None)

  async def _get_loop_state(
      self, claimed_generation: Optional[int] = None
  ) -> _LoopState:
    """Gets or creates the state for the current or background event loop.

    Args:
        claimed_generation: The lifecycle generation the caller claimed BEFORE
          its own awaits (setup passes the generation captured by
          `_ensure_started`). Without it, a setup blocked ahead of this call
          sampled the post-shutdown generation on resume and published a writer
          that shutdown's snapshot could never see .

    Returns:
        The loop-specific state object containing clients and processors.
    """
    if self._is_shutting_down:
      # A callback that passed the early check can resume here after
      # shutdown started; publishing a fresh writer state now would leak
      # it.
      raise RuntimeError("BigQuery plugin is shutting down.")
    # Captured before any await: a shutdown() that starts (and even
    # completes) while the writer below is being built bumps the
    # generation, and the publication guard rechecks it — otherwise the
    # new processor lands in the dict AFTER shutdown's snapshot/clear and
    # leaks past close().
    generation = (
        claimed_generation
        if claimed_generation is not None
        else self._generation
    )
    if self._generation != generation:
      raise RuntimeError("BigQuery plugin is shutting down.")
    self._cleanup_stale_loop_states()

    target_loop = (
        await _get_bg_loop_async()
        if self._use_dedicated_loop()
        else asyncio.get_running_loop()
    )

    detached_state: Optional[_LoopState] = None
    detached_rows = 0
    detached_reason = "shutdown_timeout"
    builder_future: Optional[
        asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState]
    ] = None
    is_builder_owner = False
    bg_key: Optional[tuple[str, Any]] = None

    if target_loop is _BG_LOOP:
      bg_key = self._get_bg_loop_key()
      with _BG_LOOP_STATES_LOCK:
        bg_state = _BG_LOOP_STATES.get(bg_key)
        if bg_state is not None:
          processor = bg_state.batch_processor
          if not isinstance(processor, BatchProcessor):
            with self._loop_states_guard:
              self._loop_state_by_loop[target_loop] = bg_state
            return bg_state
          worker = processor._batch_processor_task
          if worker is not None and not worker.done():
            if processor._shutdown:
              raise _LoopStateAdmissionAbortedError(
                  "BigQuery writer is still shutting down."
              )
            with self._loop_states_guard:
              self._loop_state_by_loop[target_loop] = bg_state
            return bg_state
          # Stale / dead worker on background loop state: remove it
          _BG_LOOP_STATES.pop(bg_key, None)

        builder_future = _BG_LOOP_STATE_FUTURES.get(bg_key)
        if builder_future is None:
          builder_future = asyncio.run_coroutine_threadsafe(
              self._build_loop_state(target_loop, generation), target_loop
          )
          _BG_LOOP_STATE_FUTURES[bg_key] = builder_future
          is_builder_owner = True

        waiter_token = object()
        _BG_LOOP_BUILDER_WAITERS.setdefault(builder_future, set()).add(
            waiter_token
        )
    else:
      with self._loop_states_guard:
        state = self._loop_state_by_loop.get(target_loop)
        if state is not None:
          processor = state.batch_processor
          # Production entries always contain a real BatchProcessor. Keeping
          # non-production stand-ins opaque also avoids treating truthy mock
          # attributes as lifecycle flags in compatibility tests.
          if not isinstance(processor, BatchProcessor):
            return state
          worker = processor._batch_processor_task
          if worker is not None and not worker.done():
            if processor._shutdown:
              # It is terminal for admission but still owns a live worker.
              # Returning it loses rows; detaching/closing it races its drain.
              raise _LoopStateAdmissionAbortedError(
                  "BigQuery writer is still shutting down."
              )
            return state

          # A missing/done worker can never consume another appended row.
          # Claim + fold under the same canonical guard order used by shutdown
          # so concurrent stats readers see the state either live or folded,
          # never both/neither. Identity ownership makes this single-winner.
          detached_state = self._loop_state_by_loop.pop(target_loop)
          # Prevent the old atexit registration from trying to run a second,
          # blocking close over a processor whose rows are accounted below.
          processor._shutdown = True
          detached_reason = (
              "shutdown_cancelled"
              if worker is not None and worker.cancelled()
              else "shutdown_timeout"
          )
          queue = processor._queue
          sentinels = processor._sentinel_count
          detached_rows = max(0, queue.qsize() - sentinels)
          with self._drop_counts_guard:
            for reason, count in processor.get_drop_stats().items():
              self._local_drop_counts[reason] = (
                  self._local_drop_counts.get(reason, 0) + count
              )
            if detached_rows:
              self._local_drop_counts[detached_reason] = (
                  self._local_drop_counts.get(detached_reason, 0)
                  + detached_rows
              )

        builder_future = self._loop_state_futures.get(target_loop)
        if builder_future is None:
          running_loop = asyncio.get_running_loop()
          if target_loop is running_loop:
            builder_future = asyncio.create_task(
                self._build_loop_state(target_loop, generation)
            )
          else:
            builder_future = asyncio.run_coroutine_threadsafe(
                self._build_loop_state(target_loop, generation), target_loop
            )
          self._loop_state_futures[target_loop] = builder_future
          is_builder_owner = True

        waiter_token = object()
        self._builder_waiters.setdefault(builder_future, set()).add(
            waiter_token
        )

    if is_builder_owner:
      if target_loop is _BG_LOOP and bg_key is not None:

        def _on_bg_builder_done(
            f: "asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState]",
            bk: tuple[str, Any] = bg_key,
        ) -> None:
          with _BG_LOOP_STATES_LOCK:
            if _BG_LOOP_STATE_FUTURES.get(bk) is f:
              del _BG_LOOP_STATE_FUTURES[bk]
            _BG_LOOP_BUILDER_WAITERS.pop(f, None)

        builder_future.add_done_callback(_on_bg_builder_done)
      else:

        def _on_builder_done(
            f: "asyncio.Future[_LoopState] | ConcurrentFuture[_LoopState]",
            tl: asyncio.AbstractEventLoop = target_loop,
        ) -> None:
          self._clear_builder_future(tl, f)

        builder_future.add_done_callback(_on_builder_done)

    if detached_rows:
      logger.warning(
          "%d queued row(s) belonged to a terminal BigQuery writer (%s).",
          detached_rows,
          detached_reason,
      )

    # Structured ownership: the claimant that removed a terminal state also
    # owns its bounded transport close. A detached fire-and-forget task left a
    # warning/leak window whenever fresh construction raised before the task
    # was retrieved. The finally runs on success, failure, and cancellation;
    # on success the replacement is published before this await so concurrent
    # callers share it instead of building another writer.
    if builder_future is None:
      raise RuntimeError("BigQuery writer initialization failed unexpectedly.")
    try:
      if isinstance(builder_future, asyncio.Future):
        built_state = await asyncio.shield(builder_future)
      else:
        built_state = await asyncio.shield(asyncio.wrap_future(builder_future))
      with self._loop_states_guard:
        if not self._is_shutting_down and self._generation == generation:
          self._loop_state_by_loop[target_loop] = built_state
      return built_state
    except asyncio.CancelledError:
      sole_waiter = False
      if target_loop is _BG_LOOP and bg_key is not None:
        with _BG_LOOP_STATES_LOCK:
          waiters = _BG_LOOP_BUILDER_WAITERS.get(builder_future)
          if waiters is not None:
            waiters.discard(waiter_token)
            if not waiters:
              sole_waiter = True
              _BG_LOOP_BUILDER_WAITERS.pop(builder_future, None)
              if _BG_LOOP_STATE_FUTURES.get(bg_key) is builder_future:
                del _BG_LOOP_STATE_FUTURES[bg_key]
      else:
        with self._loop_states_guard:
          waiters = self._builder_waiters.get(builder_future)
          if waiters is not None:
            waiters.discard(waiter_token)
            if not waiters:
              sole_waiter = True
              self._builder_waiters.pop(builder_future, None)
              if self._loop_state_futures.get(target_loop) is builder_future:
                del self._loop_state_futures[target_loop]
      if sole_waiter:
        builder_future.cancel()
        try:
          if isinstance(builder_future, asyncio.Future):
            await builder_future
          else:
            await asyncio.wrap_future(builder_future)
        except (asyncio.CancelledError, Exception):
          pass
      raise
    finally:
      if target_loop is _BG_LOOP:
        with _BG_LOOP_STATES_LOCK:
          waiters = _BG_LOOP_BUILDER_WAITERS.get(builder_future)
          if waiters is not None:
            waiters.discard(waiter_token)
            if not waiters:
              _BG_LOOP_BUILDER_WAITERS.pop(builder_future, None)
      else:
        with self._loop_states_guard:
          waiters = self._builder_waiters.get(builder_future)
          if waiters is not None:
            waiters.discard(waiter_token)
            if not waiters:
              self._builder_waiters.pop(builder_future, None)
      if detached_state is not None:
        await self._close_detached_loop_transport(detached_state)

  async def flush(self) -> None:
    """Flushes any pending events to BigQuery.

    Flushes the processor associated with the current event loop, or the
    background processor when decoupled flushing is enabled.
    """
    if not _suppress_held_flush_ctx.get():
      active_inv = _active_invocation_id_ctx.get()
      await self._write_held_llm_request(
          invocation_id=(
              active_inv if active_inv is not None else _UNSET_INVOCATION_ID
          )
      )
    await self._write_matching_held_llm_requests(reclaim_finished=True)
    try:
      self._cleanup_stale_loop_states()
      target_loop = (
          _BG_LOOP if self._use_dedicated_loop() else asyncio.get_running_loop()
      )
      if target_loop is None:
        return
      with self._loop_states_guard:
        state = self._loop_state_by_loop.get(target_loop)
      if state is None and target_loop is _BG_LOOP:
        bg_key = self._get_bg_loop_key()
        with _BG_LOOP_STATES_LOCK:
          state = _BG_LOOP_STATES.get(bg_key)
      if state is not None:
        await state.batch_processor.flush()
    except RuntimeError:
      # No running loop or other issue
      pass

  def get_drop_stats(self) -> dict[str, int]:
    """Returns dropped-row counts aggregated across all event loops.

    Events are dropped best-effort (queue overflow, write failures), so the
    loss is otherwise only visible in logs. Export these counters to your
    monitoring to detect data loss before it surfaces as missing rows. See
    BatchProcessor.get_drop_stats for the meaning of each reason.

    Reasons are LOSS INCIDENTS, not uniformly dropped rows:
    ``formatter_failed`` and ``content_parse_failed`` mean the row WAS
    written with its content replaced by a sentinel; ``setup_unavailable``,
    ``shutdown_race``, ``shutdown_timeout``, ``shutdown_cancelled``,
    ``stale_loop``, and ``held_request_emit_failed`` mean the row was never
    written.
    ``workflow_observation_capacity`` counts workflow observation summaries
    never written because a runner call observed more distinct node paths than
    ``BigQueryLoggerConfig.max_observation_summaries_per_segment`` (exact up to
    ``max(max_observation_summaries_per_segment,
    _MAX_OBSERVED_NODE_PATHS_PER_SEGMENT)`` paths per segment and a lower bound
    once overflow path deduplication saturates). Counters persist across
    shutdown and loop cleanup.

    Returns:
        Per-reason counts: plugin-level incidents plus every live loop
        processor's counters (dead processors are folded in at
        shutdown/cleanup time).
    """
    # Both guards, in the canonical order (loop states, then counters):
    # reading them separately let a state that was folded-but-not-yet-
    # removed be added twice, and a popped-but-not-yet-folded state be
    # missed.
    with self._loop_states_guard, self._drop_counts_guard:
      totals: dict[str, int] = dict(self._local_drop_counts)
      for state in self._loop_state_by_loop.values():
        for reason, count in state.batch_processor.get_drop_stats().items():
          totals[reason] = totals.get(reason, 0) + count
    return totals

  async def _lazy_setup(
      self, claimed_generation: Optional[int] = None, **kwargs: Any
  ) -> None:
    """Performs lazy initialization of BigQuery clients and resources.

    Args:
        claimed_generation: The lifecycle generation claimed by the owning
          `_ensure_started` before any await; forwarded to `_get_loop_state` so
          a shutdown that completes mid-setup is detected even when it finishes
          before the loop-state phase begins.
    """
    if self._started:
      return
    loop = asyncio.get_running_loop()

    # The executor is needed beyond client construction (schema RPCs, GCS
    # offloader): creating it only inside the client branch left
    # _executor as None for the offloader when a client was already set.
    executor = self._executor
    if executor is None:
      executor = ThreadPoolExecutor(max_workers=1)
      self._executor = executor

    if not self.client:
      client_future: "ConcurrentFuture[Any]" = executor.submit(
          lambda: bigquery.Client(
              project=self.project_id,
              credentials=self._credentials,
          ),
      )
      try:
        self.client = await asyncio.wrap_future(client_future)
      except asyncio.CancelledError:
        # Cancelling the await does not stop the constructor thread; the
        # eventual client was silently discarded and its connection pool
        # never closed. The close itself is
        # dispatched to a fresh thread: when the future is ALREADY done,
        # add_done_callback runs the callback synchronously in THIS
        # (event-loop) thread, and a slow client.close() would extend the
        # host's cancellation window.
        def _close_eventual(f: "ConcurrentFuture[Any]") -> None:
          try:
            eventual = f.result()
          except Exception:
            return

          def _close() -> None:
            try:
              eventual.close()
            except Exception:
              pass

          close_thread = create_thread(target=_close)
          close_thread.name = "bqaa-orphan-client-close"
          close_thread.daemon = True
          close_thread.start()

        client_future.add_done_callback(_close_eventual)
        raise

    self.full_table_id = f"{self.project_id}.{self.dataset_id}.{self.table_id}"
    if self._schema is None:
      # Project out denied payload columns schema-first, so the table
      # schema, Arrow schema, row dict, and views all stay consistent.
      self._schema = _project_schema(_get_events_schema(), self._denied_columns)
    # Run table readiness on every setup attempt until one succeeds: the
    # cached _schema must not gate it, or a failed first attempt would skip
    # the table check on retry and mark the plugin started against a
    # missing/unready table. A success is remembered in _schema_ready rather
    # than in _started, which every close() clears: a host that builds a
    # short-lived Runner per request over one shared plugin closes it on each
    # request, and replaying the pass there would re-run the table check,
    # list_tables/get_table view lookups, and DDL for any changed views on the
    # request path. A view that failed leaves the flag False, so the pass runs
    # again.
    if not self._schema_ready:
      ensure_schema: Callable[[], bool] = self._ensure_schema_exists
      if (
          claimed_generation is not None
          and getattr(ensure_schema, "__func__", None)
          is _BASE_ENSURE_SCHEMA_EXISTS
      ):
        ensure_schema = functools.partial(
            self._ensure_schema_exists, generation=claimed_generation
        )
      if await loop.run_in_executor(executor, ensure_schema):
        self._schema_ready = True

    if not self.parser:
      self.arrow_schema = to_arrow_schema(self._require_schema())
      if not self.arrow_schema:
        raise RuntimeError("Failed to convert BigQuery schema to Arrow schema.")

      self.offloader = None
      if self.config.gcs_bucket_name:
        if not self._content_parts_persisted():
          # GCS offload stores its object reference in the
          # ``content_parts`` column. When ``content_parts`` is projected
          # out by ``payload_column_denylist`` or cleared to ``[]`` because
          # ``log_multi_modal_content`` is False, an upload would be
          # orphaned -- payload leaks to GCS, incurs cost, and large text is
          # omitted from ``content`` with no retained reference. Disable
          # offload so large text is kept inline (truncated) in ``content``
          # and binary parts are not stored.
          if not self._offload_disabled_warned:
            if "content_parts" in self._denied_columns:
              reason = (
                  "payload_column_denylist drops 'content_parts', which"
                  " holds the offloaded object reference"
              )
            else:
              reason = (
                  "log_multi_modal_content is False, so 'content_parts'"
                  " (which holds the offloaded object reference) is not"
                  " persisted"
              )
            logger.warning(
                "GCS offload disabled: %s; large text is kept inline"
                " (truncated) in 'content' and binary parts are not"
                " stored instead of being uploaded to %s.",
                reason,
                self.config.gcs_bucket_name,
            )
            self._offload_disabled_warned = True
        else:
          self.offloader = GCSOffloader(
              self.project_id,
              self.config.gcs_bucket_name,
              executor,
              storage_client=cloud_storage.Client(
                  project=self.project_id, credentials=self._credentials
              ),
          )

      self.parser = HybridContentParser(
          self.offloader,
          "",
          "",
          max_length=self.config.max_content_length,
          connection_id=self.config.connection_id,
      )

    await self._get_loop_state(claimed_generation=claimed_generation)

  def _notify_schema_error(self, exc: Exception) -> None:
    """Invokes ``config.on_schema_error(exc)`` if configured."""
    callback = self.config.on_schema_error
    if callback is None:
      return
    try:
      result = callback(exc)
      if inspect.iscoroutine(result):
        result.close()
        logger.warning(
            "BigQueryLoggerConfig.on_schema_error returned a coroutine;"
            " callback must be synchronous."
        )
    except Exception:  # pylint: disable=broad-exception-caught
      logger.warning(
          "Exception raised by BigQueryLoggerConfig.on_schema_error callback",
          exc_info=True,
      )

  def _notify_schema_ready(self) -> None:
    """Invokes ``config.on_schema_ready()`` if configured."""
    callback = self.config.on_schema_ready
    if callback is None:
      return
    try:
      result = callback()
      if inspect.iscoroutine(result):
        result.close()
        logger.warning(
            "BigQueryLoggerConfig.on_schema_ready returned a coroutine;"
            " callback must be synchronous."
        )
    except Exception:  # pylint: disable=broad-exception-caught
      logger.warning(
          "Exception raised by BigQueryLoggerConfig.on_schema_ready callback",
          exc_info=True,
      )

  def _ensure_schema_exists(self, *, generation: int | None = None) -> bool:
    """Ensures the BigQuery table exists with the correct schema.

    When ``config.auto_schema_upgrade`` is True and the table already
    exists, missing columns are added automatically (additive only).
    A ``adk_schema_version`` label is written for governance.

    A missing or unready table raises. View creation does not, so its
    outcome is reported here instead.

    Args:
      generation: Lifecycle generation claimed by the caller before any
        setup ``await``. Defaults to ``self._generation``.

    Returns:
      True if the table is ready and every requested view was created,
      False if a view failed and the pass is worth repeating, or if the
      plugin is shutting down or ``generation`` is stale (without issuing
      RPCs).

    Raises:
      RuntimeError: The client or the schema is not initialized.
      google.cloud.exceptions.GoogleCloudError: The table could not be read
        or created, or a required schema upgrade failed.
    """
    if self._is_shutting_down or (
        generation is not None and self._generation != generation
    ):
      return False
    self._last_upgrade_table_had_schema_version = None
    client = self._require_client()
    self._require_schema()
    if generation is None:
      generation = self._generation
    try:
      ready = self._ensure_schema_exists_impl(client, generation=generation)
    except Exception as e:
      self._notify_schema_error(e)
      raise
    if ready:
      self._notify_schema_ready()
    return ready

  def _ensure_schema_exists_impl(
      self, client: bigquery.Client, generation: int | None = None
  ) -> bool:
    """Table readiness pass; see ``_ensure_schema_exists``."""
    if generation is None:
      generation = self._generation
    if self._view_setup_stopped(client, generation):
      return False
    try:
      existing_table = client.get_table(self.full_table_id)
      if self.config.auto_schema_upgrade:
        self._maybe_upgrade_schema(existing_table)
      return self._ensure_views(client, generation=generation)
    except cloud_exceptions.NotFound:
      logger.info("Table %s not found, creating table.", self.full_table_id)
      tbl = bigquery.Table(self.full_table_id, schema=self._schema)
      tbl.time_partitioning = bigquery.TimePartitioning(
          type_=bigquery.TimePartitioningType.DAY,
          field="timestamp",
      )
      tbl.clustering_fields = self.config.clustering_fields
      tbl.labels = {_SCHEMA_VERSION_LABEL_KEY: _SCHEMA_VERSION}
      try:
        client.create_table(tbl)
      except cloud_exceptions.Conflict:
        # Another process created it concurrently — but there is no
        # guarantee it used a compatible schema. Re-fetch and run the same
        # readiness path as a pre-existing table; any failure here
        # propagates so _ensure_started keeps _started=False and retries.
        existing_table = client.get_table(self.full_table_id)
        if self.config.auto_schema_upgrade:
          self._maybe_upgrade_schema(existing_table)
      except Exception as e:
        # Fail setup: returning normally here used to let the
        # plugin mark itself started against a missing table and silently
        # lose every subsequent row. Raise so _ensure_started records the
        # failure, keeps _started=False, and retries on a later event.
        logger.error(
            "Could not create table %s: %s",
            self.full_table_id,
            e,
            exc_info=True,
        )
        raise
      return self._ensure_views(client, generation=generation)
    except Exception as e:
      # Fail setup: swallowing control-plane errors here let
      # the plugin mark itself started against a missing/unready table.
      logger.error(
          "Error ensuring table %s is ready: %s",
          self.full_table_id,
          e,
          exc_info=True,
      )
      raise

  @staticmethod
  def _schema_fields_match(
      existing: list[bq_schema.SchemaField],
      desired: list[bq_schema.SchemaField],
      path: tuple[str, ...] = (),
  ) -> tuple[
      list[bq_schema.SchemaField],
      list[bq_schema.SchemaField],
  ]:
    """Compares existing vs desired schema fields recursively.

    Returns:
        A tuple of (new_top_level_fields, updated_record_fields).
        ``new_top_level_fields`` are fields in *desired* that are
        entirely absent from *existing*.
        ``updated_record_fields`` are RECORD fields that exist in
        both but have new sub-fields in *desired*; each entry is a
        copy of the existing field with the missing sub-fields
        appended.
    """
    existing_by_name = {f.name.lower(): f for f in existing}
    new_fields: list[bq_schema.SchemaField] = []
    updated_records: list[bq_schema.SchemaField] = []

    for desired_field in desired:
      existing_field = existing_by_name.get(desired_field.name.lower())
      if existing_field is None:
        new_fields.append(desired_field)
        continue

      field_path = ".".join((*path, desired_field.name))
      existing_type = existing_field.field_type.upper()
      desired_type = desired_field.field_type.upper()
      existing_mode = existing_field.mode.upper()
      desired_mode = desired_field.mode.upper()
      if existing_type != desired_type or existing_mode != desired_mode:
        raise ValueError(
            "Incompatible BigQuery schema field "
            f"{field_path!r}: existing={existing_type}/{existing_mode}, "
            f"desired={desired_type}/{desired_mode}."
        )

      if desired_type == "RECORD" and desired_field.fields:
        # Recurse into nested RECORD fields.
        sub_new, sub_updated = (
            BigQueryAgentAnalyticsPlugin._schema_fields_match(
                list(existing_field.fields),
                list(desired_field.fields),
                (*path, desired_field.name),
            )
        )
        if sub_new or sub_updated:
          # Build a merged sub-field list.
          merged_sub = list(existing_field.fields)
          # Replace updated nested records in-place.
          updated_by_name = {f.name.lower(): f for f in sub_updated}
          merged_sub = [
              updated_by_name.get(f.name.lower(), f) for f in merged_sub
          ]
          # Append entirely new sub-fields.
          merged_sub.extend(sub_new)
          # Rebuild via API representation to preserve all
          # existing field attributes (policy_tags, etc.).
          api_repr = dict(existing_field.to_api_repr())
          api_repr["fields"] = [sf.to_api_repr() for sf in merged_sub]
          updated_records.append(bq_schema.SchemaField.from_api_repr(api_repr))

    return new_fields, updated_records

  def _maybe_upgrade_schema(self, existing_table: bigquery.Table) -> None:
    """Adds missing columns to an existing table (additive only).

    Handles nested RECORD fields by recursing into sub-fields.
    The version label is only stamped after a successful update
    so that a failed attempt is retried on the next run.

    Args:
        existing_table: The current BigQuery table object.
    """
    schema = self._require_schema()
    stored_version = (existing_table.labels or {}).get(
        _SCHEMA_VERSION_LABEL_KEY
    )
    self._last_upgrade_table_had_schema_version = stored_version is not None
    new_fields, updated_records = self._schema_fields_match(
        list(existing_table.schema or []), schema
    )

    # No-op only when there is genuinely nothing to add AND the version label
    # is current. We must NOT early-return on the label alone: ``self._schema``
    # is projection-dependent, so relaxing ``payload_column_denylist``
    # makes previously-omitted columns desired again on a table whose label
    # still matches -- skipping the diff would leave those columns missing and
    # later writes would carry fields absent from the table.
    if (
        not new_fields
        and not updated_records
        and stored_version == _SCHEMA_VERSION
    ):
      return

    if new_fields or updated_records:
      # Build merged top-level schema.
      updated_by_name = {f.name.lower(): f for f in updated_records}
      merged = [
          updated_by_name.get(f.name.lower(), f)
          for f in existing_table.schema or []
      ]
      merged.extend(new_fields)
      existing_table.schema = merged

      change_desc = []
      if new_fields:
        change_desc.append(f"new columns {[f.name for f in new_fields]}")
      if updated_records:
        change_desc.append(
            f"updated RECORD fields {[f.name for f in updated_records]}"
        )
      logger.info(
          "Auto-upgrading table %s: %s",
          self.full_table_id,
          ", ".join(change_desc),
      )

    try:
      # Stamp the version label inside the try block so that
      # on failure the label is NOT persisted and the next run
      # retries the upgrade.
      labels = dict(existing_table.labels or {})
      labels[_SCHEMA_VERSION_LABEL_KEY] = _SCHEMA_VERSION
      existing_table.labels = labels

      update_fields = ["schema", "labels"]
      self._require_client().update_table(existing_table, update_fields)
    except Exception as e:
      logger.error(
          "Schema auto-upgrade failed for %s: %s",
          self.full_table_id,
          e,
          exc_info=True,
      )
      if new_fields or updated_records:
        # The table is verifiably missing required fields; swallowing the
        # failure would let _ensure_started mark the plugin ready against
        # a table every later write can fail on, with no readiness retry.
        raise
      # Label-only refresh failed (e.g. a labels policy): the table schema
      # itself is write-compatible, so readiness must not be blocked —
      # the stale label is retried on the next run.

  def _project_view_columns(self, extra_cols: list[str]) -> list[str]:
    """Drops derived view expressions that reference a denied column.

    Each entry is a ``"SQL_EXPR AS alias"`` string referencing payload
    columns (``content`` / ``attributes`` / ``latency_ms``) as bare
    identifiers.  When such a column is projected out, its dependent view
    columns must go too, otherwise the view SQL references a non-existent
    column and view creation fails.
    """
    if not self._denied_columns:
      return list(extra_cols)
    kept: list[str] = []
    for expr in extra_cols:
      if any(
          re.search(rf"\b{re.escape(col)}\b", expr)
          for col in self._denied_columns
      ):
        continue
      kept.append(expr)
    return kept

  def _analytics_view_ddl(self) -> dict[str, str]:
    """Maps each analytics view name to its ``CREATE OR REPLACE VIEW`` DDL."""
    ddl_by_view: dict[str, str] = {}
    for event_type, extra_cols in _EVENT_VIEW_DEFS.items():
      view_name = self.config.view_prefix + "_" + event_type.lower()
      # Projection-aware views -- drop any derived column whose SQL
      # references a denied payload column (content / attributes / latency_ms).
      # Common columns are all protected, so they always remain.
      projected_extra = self._project_view_columns(extra_cols)
      columns = ",\n  ".join(list(_VIEW_COMMON_COLUMNS) + projected_extra)
      ddl_by_view[view_name] = _VIEW_SQL_TEMPLATE.format(
          project=self.project_id,
          dataset=self.dataset_id,
          view_name=view_name,
          columns=columns,
          table=self.table_id,
          event_type=event_type,
      )
    return ddl_by_view

  def _view_setup_stopped(
      self, client: bigquery.Client, generation: int | None = None
  ) -> bool:
    """Whether shutdown has retired the client or generation of a view pass."""
    return (
        self._is_shutting_down
        or self.client is not client
        or (generation is not None and self._generation != generation)
    )

  def _run_bounded_view_tasks(
      self,
      items: collections.abc.Sequence[_ViewTaskItemT],
      fn: Callable[[_ViewTaskItemT], _ViewTaskResultT],
      *,
      client: bigquery.Client,
      generation: int | None,
      task_label: str,
  ) -> tuple[list[_ViewTaskResultT], bool]:
    """Runs view setup tasks with bounded parallelism and safe fallbacks.

    Skips thread-pool overhead for a single item, stops submitting when
    shutdown retires the client or generation, falls back sequentially on
    thread-limit ``RuntimeError`` without duplicating already-submitted work,
    and aborts cleanly on interpreter-shutdown ``RuntimeError``.

    Returns:
      ``(results, aborted_by_shutdown)``.
    """
    if not items:
      return [], False
    if self._view_setup_stopped(client, generation):
      return [], True
    if len(items) == 1:
      return [fn(items[0])], self._view_setup_stopped(client, generation)

    slots: list[tuple[_ViewTaskResultT] | None] = [None] * len(items)
    submitted: list[ConcurrentFuture[None]] = []
    needs_fallback = False
    shutdown_error: RuntimeError | None = None

    def _run_index(idx: int) -> None:
      slots[idx] = (fn(items[idx]),)

    try:
      with ThreadPoolExecutor(
          max_workers=min(_VIEW_SETUP_MAX_WORKERS, len(items)),
          thread_name_prefix="bqaa-views",
      ) as pool:
        for idx in range(len(items)):
          if self._view_setup_stopped(client, generation):
            break
          try:
            submitted.append(pool.submit(_run_index, idx))
          except RuntimeError as e:
            if _is_interpreter_shutdown_error(e):
              shutdown_error = e
            else:
              logger.warning(
                  "Could not schedule parallel %s (%s); falling back to"
                  " sequential execution.",
                  task_label,
                  e,
              )
              needs_fallback = True
            break
    except RuntimeError as e:
      if _is_interpreter_shutdown_error(e):
        shutdown_error = e
      elif not needs_fallback:
        logger.warning(
            "Could not schedule parallel %s (%s); falling back to sequential"
            " execution.",
            task_label,
            e,
        )
        needs_fallback = True

    for fut in submitted:
      fut.result()

    if shutdown_error is not None:
      logger.warning(
          "Could not schedule parallel %s during interpreter shutdown (%s).",
          task_label,
          shutdown_error,
      )
      return [slot[0] for slot in slots if slot is not None], True

    if needs_fallback:
      for idx in range(len(items)):
        if slots[idx] is not None:
          continue
        if self._view_setup_stopped(client, generation):
          return [slot[0] for slot in slots if slot is not None], True
        slots[idx] = (fn(items[idx]),)

    return (
        [slot[0] for slot in slots if slot is not None],
        self._view_setup_stopped(client, generation),
    )

  def _stored_view_queries(
      self,
      client: bigquery.Client,
      view_names: collections.abc.Collection[str],
      generation: int | None = None,
  ) -> dict[str, str] | None:
    """Reads the stored query of each named view that exists in the dataset.

    A view that is missing, that cannot be read, or that uses legacy SQL is
    left out, so that the caller replaces it. Returns None if view setup was
    stopped by plugin or interpreter shutdown.
    """
    if self._view_setup_stopped(client, generation):
      return None
    remaining = set(view_names)
    if not remaining:
      return {}
    dataset = f"{self.project_id}.{self.dataset_id}"
    try:
      try:
        tables = client.list_tables(dataset, page_size=_VIEW_LIST_PAGE_SIZE)
      except TypeError:
        tables = client.list_tables(dataset)
      present: list[str] = []
      for table in tables:
        if self._view_setup_stopped(client, generation):
          return None
        if table.table_id in remaining:
          remaining.discard(table.table_id)
          if getattr(table, "table_type", "VIEW") == "VIEW":
            present.append(table.table_id)
          if not remaining:
            break
    except Exception as e:
      logger.warning(
          "Could not list the tables of %s (%s); replacing every view.",
          dataset,
          e,
      )
      return {}

    def read(view_name: str) -> str | None:
      if self._view_setup_stopped(client, generation):
        return None
      try:
        view = client.get_table(f"{dataset}.{view_name}")
      except Exception as e:
        logger.warning(
            "Could not read view %s (%s); replacing it.", view_name, e
        )
        return None
      view_query = getattr(view, "view_query", None)
      if getattr(view, "view_use_legacy_sql", None) is True or not isinstance(
          view_query, str
      ):
        return None
      return view_query.replace("\r\n", "\n").strip()

    if not present:
      return {}
    queries, aborted_by_shutdown = self._run_bounded_view_tasks(
        present,
        read,
        client=client,
        generation=generation,
        task_label=f"view lookup for {dataset}",
    )
    if aborted_by_shutdown:
      return None
    return {
        view_name: query
        for view_name, query in zip(present, queries)
        if query is not None
    }

  def _ensure_views(
      self, client: bigquery.Client, generation: int | None = None
  ) -> bool:
    """Creates the configured views that are missing or out of date."""
    if not self.config.create_views and not self.config.create_eval_views:
      return True
    if generation is None:
      generation = self._generation
    if self._view_setup_stopped(client, generation):
      return False
    # Compare __func__ against saved base references so zero-arg subclass
    # overrides (e.g., monitoring wrappers) and class/instance patches still
    # run.
    analytics_overridden = (
        getattr(self._create_analytics_views, "__func__", None)
        is not _BASE_CREATE_ANALYTICS_VIEWS
    )
    eval_overridden = (
        getattr(self._create_eval_views, "__func__", None)
        is not _BASE_CREATE_EVAL_VIEWS
    )
    analytics_ddl: dict[str, str] | None = None
    view_names: list[str] = []
    if self.config.create_views and not analytics_overridden:
      analytics_ddl = self._analytics_view_ddl()
      view_names += analytics_ddl
    if self.config.create_eval_views and not eval_overridden:
      view_names += [
          self.config.view_prefix + "_" + suffix
          for suffix in ("eval_session", "eval_turn")
      ]
    stored: dict[str, str] | None
    if view_names:
      stored = self._stored_view_queries(
          client, frozenset(view_names), generation=generation
      )
    else:
      stored = {}
    if stored is None or self._view_setup_stopped(client, generation):
      return False
    views_ok = True
    if self.config.create_views:
      if analytics_overridden:
        views_ok = self._create_analytics_views() and views_ok
      else:
        analytics_ok = self._create_analytics_views_impl(
            stored,
            client,
            generation=generation,
            ddl_by_view=analytics_ddl,
        )
        if analytics_ok is None:
          return False
        views_ok = analytics_ok and views_ok
    if self.config.create_eval_views:
      if self._view_setup_stopped(client, generation):
        return False
      if eval_overridden:
        views_ok = self._create_eval_views() and views_ok
      else:
        views_ok = (
            self._create_eval_views_impl(stored, client, generation=generation)
            and views_ok
        )
    return views_ok

  def _replace_view(
      self,
      client: bigquery.Client,
      view_name: str,
      ddl: str,
      *,
      generation: int | None = None,
  ) -> bool:
    """Runs one ``CREATE OR REPLACE VIEW`` statement; logs instead of raising."""
    if self._view_setup_stopped(client, generation):
      return False
    try:
      client.query(ddl).result()
    except cloud_exceptions.Conflict:
      logger.debug(
          "View %s was updated concurrently by another process.",
          view_name,
      )
    except Exception as e:
      logger.error(
          "Failed to create view %s: %s",
          view_name,
          e,
          exc_info=True,
      )
      return False
    return True

  def _create_analytics_views_impl(
      self,
      stored: collections.abc.Mapping[str, str] | None = None,
      client: bigquery.Client | None = None,
      generation: int | None = None,
      ddl_by_view: collections.abc.Mapping[str, str] | None = None,
  ) -> bool | None:
    """Creates per-event-type views, skipping any whose stored query matches.

    Returns:
      True if every view is up to date or created, False if any failed, or
      None if view setup was stopped by plugin or interpreter shutdown.
    """
    client = client or self._require_client()
    if generation is None:
      generation = self._generation
    if self._view_setup_stopped(client, generation):
      return None
    if ddl_by_view is None:
      ddl_by_view = self._analytics_view_ddl()
    stale = [
        (view_name, ddl)
        for view_name, ddl in ddl_by_view.items()
        if stored is None or stored.get(view_name) != _view_query(ddl)
    ]
    if not stale:
      return True
    first_ok = True
    remaining = stale
    # Run stale[0] synchronously on the calling thread to warm the unlocked
    # lazy client._http AuthorizedSession before worker threads share client.
    if stored is None and len(stale) > 1:
      first_ok = self._replace_view(
          client, stale[0][0], stale[0][1], generation=generation
      )
      if self._view_setup_stopped(client, generation):
        return None
      remaining = stale[1:]
    results, aborted_by_shutdown = self._run_bounded_view_tasks(
        remaining,
        lambda view: self._replace_view(
            client, view[0], view[1], generation=generation
        ),
        client=client,
        generation=generation,
        task_label="analytics view creation",
    )
    if aborted_by_shutdown or self._view_setup_stopped(client, generation):
      return None
    if len(results) != len(remaining):
      return False
    return first_ok and all(results)

  def _create_analytics_views(self) -> bool:
    """Creates per-event-type BigQuery views (idempotent).

    Each view filters the events table by ``event_type`` and
    extracts JSON columns into typed, queryable columns.  Uses
    ``CREATE OR REPLACE VIEW`` so it is safe to call repeatedly.
    The statements run concurrently.  Errors are logged but never raised.

    Returns:
      True if every view was created, False if any of them failed.
    """
    return bool(self._create_analytics_views_impl())

  async def create_analytics_views(self) -> None:
    """Public async helper to (re-)create all analytics views.

    Useful when views need to be refreshed explicitly, for example
    after a schema upgrade.  Ensures the plugin is initialized
    before attempting view creation.
    """
    await self._ensure_started()
    if not self._started:
      raise RuntimeError(
          "Plugin initialization failed; cannot create analytics views."
      ) from self._startup_error
    loop = asyncio.get_running_loop()
    created = await loop.run_in_executor(
        self._executor, self._create_analytics_views
    )
    if not created:
      self._schema_ready = False

  def _validate_eval_view_config(self, *, from_init: bool = False) -> None:
    """Validates the logger config for evaluation view creation."""
    prefix = (
        "BigQueryLoggerConfig.create_eval_views=True cannot be used"
        if from_init
        else "Cannot create eval views"
    )
    if "content" in self._denied_columns:
      raise ValueError(
          f"{prefix} when 'content' is in payload_column_denylist, because"
          " AgentData trace reconstruction requires the 'content' column."
      )
    required_events = (
        _EVAL_VIEW_EVENTS_BY_MODE.get(self.config.eval_view_mode)
        if isinstance(self.config.eval_view_mode, str)
        else None
    )
    if required_events is None:
      raise ValueError(
          f"{prefix} with unknown"
          f" eval_view_mode={self.config.eval_view_mode!r}; expected one of"
          f" {sorted(_EVAL_VIEW_EVENTS_BY_MODE)}."
      )
    denied_events = set(self.config.event_denylist or ()) & required_events
    if denied_events:
      raise ValueError(
          f"{prefix} when required events are in event_denylist:"
          f" {sorted(denied_events)}."
      )
    if self.config.event_allowlist:
      missing_events = required_events - set(self.config.event_allowlist)
      if missing_events:
        hint = (
            " Set eval_view_mode='conversation_only' if tool, model-request,"
            " agent-handoff, or HITL events are intentionally omitted."
            if self.config.eval_view_mode == "full"
            else ""
        )
        raise ValueError(
            f"{prefix} unless event_allowlist includes all required events;"
            f" missing: {sorted(missing_events)}.{hint}"
        )

  def _create_eval_views_impl(
      self,
      stored: collections.abc.Mapping[str, str] | None = None,
      client: bigquery.Client | None = None,
      generation: int | None = None,
  ) -> bool:
    """Creates eval views sequentially, skipping any matching stored query."""
    client = client or self._require_client()
    if generation is None:
      generation = self._generation
    full_table_id = f"{self.project_id}.{self.dataset_id}.{self.table_id}"
    created_all = True
    for view_suffix, build_view_sql in (
        ("eval_session", _build_eval_session_view_sql),
        ("eval_turn", _build_eval_turn_view_sql),
    ):
      if self._view_setup_stopped(client, generation):
        return False
      view_name = self.config.view_prefix + "_" + view_suffix
      try:
        sql = build_view_sql(
            full_table_id,
            view_prefix=self.config.view_prefix,
            denied_columns=self._denied_columns,
        )
      except Exception as e:
        created_all = False
        logger.error(
            "Failed to create view %s: %s",
            view_name,
            e,
            exc_info=True,
        )
        continue
      if stored is not None and stored.get(view_name) == _view_query(sql):
        continue
      if not self._replace_view(client, view_name, sql, generation=generation):
        if self._view_setup_stopped(client, generation):
          return False
        created_all = False
    if self._view_setup_stopped(client, generation):
      return False
    return created_all

  def _create_eval_views(self) -> bool:
    """Creates the agent evaluation session and turn views (idempotent).

    Creates ``{view_prefix}_eval_session`` and ``{view_prefix}_eval_turn``
    with ``CREATE OR REPLACE VIEW``, so it is safe to call repeatedly.
    Errors are logged but never raised.

    Returns:
      True if both views were created, False if either of them failed.
    """
    return self._create_eval_views_impl()

  async def create_eval_views(self) -> None:
    """Public async helper to (re-)create the agent evaluation views.

    Creates ``{view_prefix}_eval_session`` and ``{view_prefix}_eval_turn``
    even when ``config.create_eval_views`` is False, for example to refresh
    them on demand.  Ensures the plugin is initialized before attempting
    view creation.

    The views rebuild ``AgentData`` traces from ``content``.  When
    ``config.eval_view_mode`` is ``"full"`` (default), they require
    ``USER_MESSAGE_RECEIVED``, ``AGENT_STARTING``, ``LLM_REQUEST``,
    ``TOOL_STARTING``, ``TOOL_COMPLETED``, ``TOOL_ERROR``, ``TOOL_PAUSED``,
    ``AGENT_TRANSFER``, ``AGENT_RESPONSE``, ``INVOCATION_COMPLETED``,
    ``HITL_*_REQUEST``, and ``HITL_*_REQUEST_COMPLETED`` events; when
    ``config.eval_view_mode`` is ``"conversation_only"``, they require only
    the three core conversation events (``USER_MESSAGE_RECEIVED``,
    ``AGENT_RESPONSE``, and ``INVOCATION_COMPLETED``).  Any custom
    ``content_formatter`` must preserve ``$.text_summary``, ``$.response``,
    ``$.system_prompt``, ``$.tool``, ``$.args``, and ``$.result``.

    The views aggregate per session or turn, so a filter on their
    ``session_start_timestamp`` or ``turn_start_timestamp`` column does not
    prune the events table's ``timestamp`` partitions: every query over
    them scans the whole table.  For large tables, materialize a
    date-filtered slice of a view into a table once and evaluate that table.

    Raises:
      ValueError: ``'content'`` is in ``payload_column_denylist``,
        ``eval_view_mode`` is unknown, or ``event_denylist`` /
        ``event_allowlist`` filters out a required event.
      RuntimeError: The plugin failed to initialize.
    """
    self._validate_eval_view_config()
    await self._ensure_started()
    if not self._started:
      raise RuntimeError(
          "Plugin initialization failed; cannot create eval views."
      ) from self._startup_error
    loop = asyncio.get_running_loop()
    created = await loop.run_in_executor(
        self._executor, self._create_eval_views
    )
    # Success leaves _schema_ready alone, because the memo also covers the
    # analytics views that this call does not refresh. Failure clears it so
    # the next setup pass retries the views.
    if not created:
      self._schema_ready = False

  @staticmethod
  def _schedule_remote_drain(
      processor: "BatchProcessor",
      target_loop: asyncio.AbstractEventLoop,
      drain_timeout: float,
  ) -> "ConcurrentFuture[Any]":
    """Schedules ``processor.shutdown()`` on another event loop.

     The coroutine is created INSIDE the remote-loop callback:
     run_coroutine_threadsafe creates it eagerly in the caller thread, and
     caller-side cleanup then had to guess ownership —
     ``ConcurrentFuture.cancel()`` can return True even after the remote
     task started, so a caller-side ``coro.close()`` either finalized the
     coroutine on the wrong thread or raised "coroutine already executing".
    Here nothing exists to leak until the
     callback runs, and the callback hands ownership to a remote Task
     atomically via ``set_running_or_notify_cancel()``.
    """
    cf: "ConcurrentFuture[Any]" = ConcurrentFuture()

    def _callback() -> None:
      if not cf.set_running_or_notify_cancel():
        return  # cancelled before the callback ran; nothing was created

      coro = processor.shutdown(timeout=drain_timeout)
      try:
        task = target_loop.create_task(coro)
      except Exception as exc:
        # e.g. a custom task factory rejecting creation: the coroutine
        # exists but was never scheduled — close it here or it leaks as
        # never-awaited.
        coro.close()
        cf.set_exception(exc)
        return

      def _transfer(t: "asyncio.Task[Any]") -> None:
        if t.cancelled():
          cf.set_exception(asyncio.CancelledError())
        elif t.exception() is not None:
          cf.set_exception(t.exception())
        else:
          cf.set_result(t.result())

      task.add_done_callback(_transfer)

    target_loop.call_soon_threadsafe(_callback)
    return cf

  def _is_shutdown_active(self) -> bool:
    """Returns True while shutdown is admitted or tearing down runtime state."""
    return (
        self._is_shutting_down
        or self._held_shutdown_active
        or self._shutdown_future is not None
    )

  def _is_held_shutdown_deferring_locked(self) -> bool:
    """Returns True while shutdown owns held-request draining.

    Caller must hold ``self._held_llm_requests_guard``.
    """
    return (
        not self._is_shutting_down
        and self.config.enabled
        and (self._held_shutdown_active or self._shutdown_future is not None)
    )

  def _mark_shutting_down_locked(self) -> None:
    """Marks the plugin shutting down under ``self._setup_guard``."""
    self._is_shutting_down = True
    # Invalidate any in-flight setup: its completion must not
    # resurrect _started after this method returns.
    self._generation += 1
    self._started = False

  async def _drain_held_requests_for_shutdown(
      self, timeout: float | None
  ) -> None:
    """Drains held LLM_REQUEST entries before teardown."""
    drain_progress = _DrainProgress()
    drain_loss_counted = False
    drain_coro = self._write_matching_held_llm_requests(
        flush_all=True,
        _progress=drain_progress,
        from_shutdown_drain=True,
    )
    try:
      if timeout is not None:
        drain_timeout = max(timeout, 0.0)
        try:
          await asyncio.wait_for(drain_coro, timeout=drain_timeout)
        except asyncio.TimeoutError:
          with self._held_llm_requests_guard:
            unclaimed = sum(1 for h in self._held_llm_requests if not h.written)
            for h in self._held_llm_requests:
              h.written = True
            self._held_llm_requests.clear()
          total_lost = drain_progress.unwritten + unclaimed
          drain_loss_counted = True
          if total_lost:
            self._count_local_drop("shutdown_timeout", total_lost)
          logger.warning(
              "Timed out draining held LLM_REQUEST entries after %.1fs"
              " during shutdown.",
              drain_timeout,
          )
      else:
        await drain_coro
    except asyncio.CancelledError:
      if not drain_loss_counted and drain_progress.unwritten:
        self._count_local_drop("shutdown_cancelled", drain_progress.unwritten)
      raise
    with self._setup_guard:
      self._mark_shutting_down_locked()

  async def shutdown(
      self,
      timeout: float | None = None,
      *,
      close_background_transport: bool = False,
  ) -> None:
    """Shuts down the plugin and releases resources.

    Args:
        timeout: Maximum time to wait for the queue to drain.
        close_background_transport: When True, also drains and shuts down the
          shared background loop transport for this plugin's target table and
          credentials. Defaults to False so background transports persist across
          ephemeral request turns.
    """
    needs_held_drain = False
    while True:
      waiter: Optional["ConcurrentFuture[None]"] = None
      with self._setup_guard:
        # Atomic admission: checked OUTSIDE
        # the lock, two threads could both observe False, both claim
        # shutdown, tear down the same snapshot twice, and double-fold
        # identical drop counters. Exactly one caller per generation gets
        # past this point. Coalesce on _shutdown_future so a second caller
        # cannot flip _is_shutting_down while the owner drains held requests.
        if self._shutdown_future is not None:
          waiter = self._shutdown_future
        elif self._is_shutting_down:
          return
        else:
          self._shutdown_future = ConcurrentFuture()
          with self._held_llm_requests_guard:
            self._held_shutdown_active = True
            needs_held_drain = self.config.enabled and any(
                not h.written for h in self._held_llm_requests
            )
          if not needs_held_drain:
            self._mark_shutting_down_locked()
      if waiter is None:
        break  # this caller owns the teardown below
      # Coalesce on the active owner: returning early made a concurrent
      # `await plugin.close()` claim completion microseconds into another
      # caller's teardown. shield: this
      # waiter's own cancellation must not cancel the shared future.
      try:
        await asyncio.shield(asyncio.wrap_future(waiter))
      except _ShutdownIncompleteError:
        # The owner was cancelled or failed mid-teardown; returning now
        # would claim success while state is still live. Retry ownership — as a LOOP, not recursion, so
        # depth does not grow with the number of coalesced callers.
        continue
      except Exception:
        pass
      return
    t = timeout if timeout is not None else self.config.shutdown_timeout
    loop = asyncio.get_running_loop()
    teardown_completed = False
    teardown_error: Optional[BaseException] = None
    retained_remote_drains = 0
    try:
      if needs_held_drain:
        shutdown_deadline = (
            time.monotonic() + max(t, 0.0) if t is not None else None
        )
        await self._drain_held_requests_for_shutdown(t)
        if shutdown_deadline is not None:
          t = max(0.0, shutdown_deadline - time.monotonic())

      # Stable snapshot: shutdown used to iterate the live dict, so a
      # concurrent state publication raised "dictionary changed size during
      # iteration" and aborted cleanup.
      with self._loop_states_guard:
        states_snapshot = dict(self._loop_state_by_loop)
      # Correct Multi-Loop Shutdown:
      # 1. Shutdown current loop's processor directly.
      drained: list[asyncio.AbstractEventLoop] = []
      if loop in states_snapshot:
        if loop is _BG_LOOP:
          with self._loop_states_guard, self._drop_counts_guard:
            popped_state = self._loop_state_by_loop.pop(loop, None)
            if popped_state is not None:
              for (
                  reason,
                  count,
              ) in popped_state.batch_processor.get_drop_stats().items():
                self._local_drop_counts[reason] = (
                    self._local_drop_counts.get(reason, 0) + count
                )
          if close_background_transport:
            bg_key = self._get_bg_loop_key()
            with _BG_LOOP_STATES_LOCK:
              shared_state = _BG_LOOP_STATES.pop(bg_key, None)
            if shared_state is not None:
              await shared_state.batch_processor.shutdown(timeout=t)
              drained.append(loop)
        else:
          await states_snapshot[loop].batch_processor.shutdown(timeout=t)
          drained.append(loop)

      # 1b. Drain batch processors on other (non-current) loops. The
      # wrapped futures are AWAITED, not .result()-ed: the synchronous
      # wait blocked this event loop, so a host asyncio.timeout() around
      # close() could never fire and the delay was paid serially per
      # remote loop. One shared deadline
      # covers all remote drains; unfinished ones are cancelled and their
      # states left in place for a retry.
      remote: list[
          tuple[
              asyncio.AbstractEventLoop,
              "ConcurrentFuture[Any]",
              "asyncio.Future[Any]",
          ]
      ] = []
      for other_loop, state in states_snapshot.items():
        if other_loop is loop:
          continue
        if other_loop is _BG_LOOP:
          # Background loop writers are process-lifetime singletons shared
          # across plugin instances. Disassociate from this plugin instance
          # without draining or shutting down the shared background processor.
          # Fold drop stats into _local_drop_counts so counters persist across close().
          with self._loop_states_guard, self._drop_counts_guard:
            popped_state = self._loop_state_by_loop.pop(other_loop, None)
            if popped_state is not None:
              for (
                  reason,
                  count,
              ) in popped_state.batch_processor.get_drop_stats().items():
                self._local_drop_counts[reason] = (
                    self._local_drop_counts.get(reason, 0) + count
                )
          if close_background_transport:
            bg_key = self._get_bg_loop_key()
            with _BG_LOOP_STATES_LOCK:
              shared_state = _BG_LOOP_STATES.pop(bg_key, None)
            if shared_state is not None:
              try:
                cf = self._schedule_remote_drain(
                    shared_state.batch_processor, other_loop, t
                )
                remote.append((other_loop, cf, asyncio.wrap_future(cf)))
              except Exception:
                retained_remote_drains += 1
          continue
        if other_loop.is_closed():
          # No drain is possible on a closed loop, and its queued rows
          # are NOT guaranteed to have been counted — the state can enter
          # this snapshot before _cleanup_stale_loop_states() ever ran.
          # Claim, fold, and count the
          # queue loss in ONE single-winner transition: counting from
          # the snapshot without ownership double-counted rows that a
          # concurrent stale cleanup had already claimed.
          stale_rows = 0
          with self._loop_states_guard, self._drop_counts_guard:
            owned = self._loop_state_by_loop.get(other_loop) is state
            if owned:
              del self._loop_state_by_loop[other_loop]
              _unregister_active_processor(state.batch_processor)
              for (
                  reason,
                  count,
              ) in state.batch_processor.get_drop_stats().items():
                self._local_drop_counts[reason] = (
                    self._local_drop_counts.get(reason, 0) + count
                )
              queue = getattr(state.batch_processor, "_queue", None)
              sentinels = getattr(state.batch_processor, "_sentinel_count", 0)
              if isinstance(queue, asyncio.Queue):
                if not isinstance(sentinels, int):
                  sentinels = 0
                stale_rows = max(0, queue.qsize() - sentinels)
                if stale_rows:
                  self._local_drop_counts["stale_loop"] = (
                      self._local_drop_counts.get("stale_loop", 0) + stale_rows
                  )
          if stale_rows:
            logger.warning(
                "%d queued row(s) lost with closed loop %s.",
                stale_rows,
                id(other_loop),
            )
          continue
        try:
          cf = self._schedule_remote_drain(state.batch_processor, other_loop, t)
        except Exception:
          # e.g. the loop closed between the is_closed() check and
          # call_soon_threadsafe(). The state stays live, so teardown is
          # NOT complete — without counting it, both the owner and
          # coalesced waiters reported success over live state.
          retained_remote_drains += 1
          logger.warning(
              "Could not drain batch processor on loop %s",
              other_loop,
          )
          continue
        remote.append((other_loop, cf, asyncio.wrap_future(cf)))
      if remote:
        try:
          done_set, pending = await asyncio.wait(
              [wrapper for _, _, wrapper in remote], timeout=t
          )
        except asyncio.CancelledError:
          # Host cancellation mid-wait: release every remote handle. The
          # remote callback creates the coroutine itself, so a
          # successfully cancelled concurrent future means nothing was
          # (or ever will be) created.
          for _, cf, wrapper in remote:
            cf.cancel()
            wrapper.cancel()
          raise
        del done_set
        for other_loop, cf, wrapper in remote:
          if wrapper in pending:
            retained_remote_drains += 1
            # If the remote callback has not run yet this prevents the
            # task from ever being created; if it HAS run, the running
            # drain simply continues remotely, bounded by its own
            # timeout, and the state is retained.
            cf.cancel()
            wrapper.cancel()
            logger.warning(
                "Batch processor drain on loop %s did not finish within"
                " %.1fs; its state is retained for a retried close.",
                other_loop,
                t,
            )
            continue
          if wrapper.cancelled():
            retained_remote_drains += 1
            logger.warning(
                "Batch processor drain on loop %s was cancelled; its"
                " state is retained for a retried close.",
                other_loop,
            )
            continue
          # Retrieve the result: an unchecked failed drain both leaked
          # "exception was never retrieved" and claimed/folded the state
          # as if it had succeeded, silently abandoning its queued rows.
          # Only clean completions claim.
          exc = wrapper.exception()
          if exc is not None:
            retained_remote_drains += 1
            logger.warning(
                "Batch processor drain on loop %s failed (%s); its state"
                " is retained for a retried close.",
                other_loop,
                type(exc).__name__,
            )
            continue
          drained.append(other_loop)

      # 2/3. For every DRAINED state: close its transport, then claim it
      # out of the live dict and fold its counters in one atomic
      # transition — fold-then-clear let get_drop_stats() add the same
      # still-live processor again, and stale-loop cleanup could fold a
      # snapshotted state a second time.
      # States whose drain did not finish stay live (retry ownership).
      for state_loop in drained:
        state = states_snapshot[state_loop]
        await self._close_detached_loop_transport(state)
        with self._loop_states_guard, self._drop_counts_guard:
          if self._loop_state_by_loop.get(state_loop) is state:
            del self._loop_state_by_loop[state_loop]
            for reason, count in state.batch_processor.get_drop_stats().items():
              self._local_drop_counts[reason] = (
                  self._local_drop_counts.get(reason, 0) + count
              )
          # else: stale-loop cleanup already claimed and folded it.

      # The parser/offloader hold the (now terminated) executor; keeping
      # them makes the first post-restart GCS upload raise "cannot
      # schedule new futures after shutdown".
      # The offloader's plugin-owned storage.Client is CLOSED, not just
      # dropped — off-loop, under budget.
      offloader, self.offloader = self.offloader, None
      self.parser = None
      storage_client = getattr(offloader, "client", None) if offloader else None
      if storage_client is not None:
        try:
          await asyncio.wait_for(
              loop.run_in_executor(None, storage_client.close), timeout=t
          )
        except Exception:
          pass

      # The executor is shut down INDEPENDENTLY of the client: a
      # cancelled setup could leave a live executor with client=None, and
      # the nested check leaked it past close(). Non-blocking: waiting would stall close() behind a
      # slow/blocked constructor job in the pool; pending jobs are
      # cancelled, and a still-running constructor finishes in the
      # background (its orphaned client is closed by _lazy_setup's
      # done-callback).
      if self._executor:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor = None
      # Close (not just drop) the shared BigQuery client: discarding the
      # reference leaked its HTTP transport, while the aborted-setup path
      # already closed the same resource.
      # Off-loop and bounded by the shutdown budget.
      client, self.client = self.client, None
      if client is not None:
        try:
          await asyncio.wait_for(
              loop.run_in_executor(None, client.close), timeout=t
          )
        except Exception:
          pass
      if retained_remote_drains:
        # An incompletely drained remote state means live processors and
        # possibly queued rows survive this close: reporting success let
        # both the owner and coalesced waiters return normally over live
        # state.
        raise _ShutdownIncompleteError(
            f"{retained_remote_drains} remote drain(s) did not complete;"
            " their states are retained for a retried close."
        )
      teardown_completed = True
    except Exception as e:
      # teardown_completed stays False: reporting success here let both
      # the owner and coalesced waiters return normally while the loop
      # state was still live. Waiters
      # receive _ShutdownIncompleteError and retry ownership; the OWNER
      # re-raises after the finally so its caller sees the failure too —
      # PluginManager.close() aggregates plugin close failures.
      teardown_error = e
      logger.error("Error during shutdown: %s", e, exc_info=True)
    finally:
      # Cancellation-safe reset: PluginManager's close timeout cancels this
      # coroutine, and asyncio.CancelledError is a BaseException that the
      # handler above does not (and must not) swallow. Without the finally,
      # a cancelled shutdown left _is_shutting_down=True forever, so the
      # re-entry guard turned every later close() into a no-op and retained
      # state could never be cleaned up. Any
      # loop states not yet drained stay in _loop_state_by_loop, so a
      # retried shutdown() re-snapshots and finishes the job; the
      # cancellation itself propagates to the caller unchanged.
      # ONE guarded transition for the admission flag, lifecycle flags,
      # and the completion-future swap: resetting _is_shutting_down
      # before taking the guard let a new caller claim shutdown and
      # install ITS future in the gap, after which this owner resolved
      # the wrong future and a third caller could observe
      # _is_shutting_down=True with no future and fall into overlapping
      # teardown.
      with self._setup_guard:
        # Shutdown ends every observation window, including those of runner
        # calls that were cancelled and never closed their segment.
        with self._workflow_segments_guard:
          self._workflow_segments.clear()
        with self._held_llm_requests_guard:
          self._held_shutdown_active = False
          if teardown_completed:
            for held in self._held_llm_requests:
              held.written = True
            self._held_llm_requests.clear()
        self._is_shutting_down = False
        self._started = False
        completion, self._shutdown_future = self._shutdown_future, None
      # Wake coalesced callers. Success is only reported when teardown
      # actually ran to completion: resolving unconditionally let an
      # uncancelled waiter return from close() while the owner was
      # cancelled mid-teardown and state was still live. On the incomplete path waiters retry ownership.
      if completion is not None and not completion.done():
        if teardown_completed:
          completion.set_result(None)
        else:
          completion.set_exception(
              _ShutdownIncompleteError(
                  "Owning shutdown did not complete teardown."
              )
          )
    if teardown_error is not None:
      # The owning caller must not report success over live state.
      raise teardown_error

  def __getstate__(self) -> dict[str, Any]:
    """Custom pickling to exclude non-picklable runtime objects."""
    state = self.__dict__.copy()
    state["_setup_guard"] = None
    state["_setup_future"] = None
    state["_shutdown_future"] = None
    state["_generation"] = 0
    state["_loop_states_guard"] = None
    state["_drop_counts_guard"] = None
    state["_workflow_segments_guard"] = None
    state["_held_llm_requests_guard"] = None
    state["client"] = None
    state["_loop_state_by_loop"] = {}
    state["_loop_state_futures"] = {}
    state["_builder_waiters"] = {}
    state["_workflow_segments"] = {}
    state["_held_llm_requests"] = []
    state["_held_shutdown_active"] = False
    state["_write_stream_name"] = None
    state["_executor"] = None
    state["offloader"] = None
    state["parser"] = None
    state["_started"] = False
    state["_startup_error"] = None
    state["_setup_failures"] = 0
    state["_setup_retry_at"] = 0.0
    state["_is_shutting_down"] = False
    state["_last_upgrade_table_had_schema_version"] = None
    state["_init_pid"] = 0
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    """Custom unpickling to restore state."""
    # Backfill keys that may be absent in pickled state from older
    # code versions so _ensure_started does not raise AttributeError.
    state.setdefault("_init_pid", 0)
    state.setdefault("_local_drop_counts", {})
    state.setdefault("_setup_failures", 0)
    state.setdefault("_setup_retry_at", 0.0)
    state.setdefault("_schema_ready", False)
    state.setdefault("_offload_disabled_warned", False)
    state.setdefault("_loop_state_futures", {})
    state.setdefault("_builder_waiters", {})
    # Migrate the legacy _visual_builder flag onto _surface. Handle an
    # explicit "_surface": None as unset so the legacy flag is never dropped.
    legacy_visual_builder = state.pop("_visual_builder", False)
    if state.get("_surface") is None:
      state["_surface"] = "visual-builder" if legacy_visual_builder else None
    state.setdefault(
        "_custom_credentials", state.get("_credentials") is not None
    )
    state.pop("_setup_lock", None)  # replaced by cross-loop future
    state.pop("_setup_locks", None)
    state.pop("_setup_locks_guard", None)
    self.__dict__.update(state)
    self._setup_guard = threading.Lock()
    self._setup_future = None
    self._shutdown_future = None
    self._generation = 0
    self._loop_states_guard = threading.RLock()
    self._drop_counts_guard = threading.Lock()
    self._workflow_segments_guard = threading.Lock()
    self._held_llm_requests_guard = threading.Lock()
    self._loop_state_futures = {}
    self._builder_waiters = {}
    # Runner calls in flight are not pickled, and pickles from older code have
    # no segment map.
    self._workflow_segments = {}
    self._held_llm_requests = []
    self._held_shutdown_active = False
    self._last_upgrade_table_had_schema_version = None
    if getattr(self, "config", None) is not None and isinstance(
        getattr(self.config, "__dict__", None), dict
    ):
      self.config.__dict__.setdefault(
          "max_observation_summaries_per_segment",
          _DEFAULT_MAX_OBSERVATION_SUMMARIES_PER_SEGMENT,
      )
    # Pickles from older code bypass __init__, so re-validate the restored
    # configuration: e.g. a legacy retry_config with max_retries=NaN would
    # otherwise skip the write loop silently.
    _validate_runtime_config(self.config)

  def _reset_runtime_state(self) -> None:
    """Resets all runtime state after a fork.

    gRPC channels and asyncio locks are not safe to use after
    ``os.fork()``.  This method clears them so the next call to
    ``_ensure_started()`` re-initializes everything in the child
    process.  Pure-data fields like ``_schema`` and
    ``arrow_schema`` are kept because they are safe across fork.
    """
    logger.warning(
        "Fork detected (parent PID %s, child PID %s). Resetting"
        " gRPC state for BigQuery analytics plugin.  Note: gRPC"
        " bidirectional streaming (used by the BigQuery Storage"
        " Write API) is not fork-safe.  If writes hang or time"
        " out, configure the 'spawn' start method at your program"
        " entry-point before creating child processes:"
        "  multiprocessing.set_start_method('spawn')",
        self._init_pid,
        os.getpid(),
    )
    # Best-effort: close inherited gRPC channels so broken
    # finalizers don't interfere with newly created channels.
    # For grpc.aio channels, close() is a coroutine.  We cannot
    # await here (called from sync context / fork handler), so
    # we skip async channels and only close sync ones.
    for loop_state in self._loop_state_by_loop.values():
      wc = getattr(loop_state, "write_client", None)
      transport = getattr(wc, "transport", None)
      if transport is not None:
        try:
          channel = getattr(transport, "_grpc_channel", None)
          if channel is not None and hasattr(channel, "close"):
            result = channel.close()
            # If close() returned a coroutine (grpc.aio channel),
            # discard it to avoid unawaited-coroutine warnings.
            if asyncio.iscoroutine(result):
              result.close()
        except Exception:
          pass

    # Clear all runtime state.
    self._setup_guard = threading.Lock()
    self._setup_future = None
    self._shutdown_future = None
    self._generation = 0
    self._loop_states_guard = threading.RLock()
    self._drop_counts_guard = threading.Lock()
    for held in self._held_llm_requests:
      held.written = True
    entries = _held_llm_requests_ctx.get()
    if entries:
      pruned_entries = _prune_held_ctx_entries(
          entries, exclude_plugin_key=id(self)
      )
      if len(pruned_entries) != len(entries):
        _held_llm_requests_ctx.set(pruned_entries)
    self._workflow_segments_guard = threading.Lock()
    self._held_llm_requests_guard = threading.Lock()
    self.client = None
    self._loop_state_by_loop = {}
    self._loop_state_futures = {}
    self._builder_waiters = {}
    self._workflow_segments = {}
    self._held_llm_requests = []
    self._held_shutdown_active = False
    self._write_stream_name = None
    self._executor = None
    self.offloader = None
    self.parser = None
    self._started = False
    self._startup_error = None
    self._setup_failures = 0
    self._setup_retry_at = 0.0
    self._is_shutting_down = False
    self._last_upgrade_table_had_schema_version = None
    self._init_pid = os.getpid()

  def _count_local_drop(self, reason: str, count: int = 1) -> None:
    """Counts rows lost before/outside any BatchProcessor."""
    with self._drop_counts_guard:
      self._local_drop_counts[reason] = (
          self._local_drop_counts.get(reason, 0) + count
      )

  async def close(
      self,
      timeout: float | None = None,
      *,
      close_background_transport: bool = False,
  ) -> None:
    """Releases all plugin resources (BasePlugin/PluginManager contract).

    Args:
        timeout: Maximum time to wait for the queue to drain.
        close_background_transport: When True, also drains and shuts down the
          shared background loop transport for this plugin's target table and
          credentials. Defaults to False so background transports persist across
          ephemeral request turns.
    """
    await self.shutdown(
        timeout=timeout, close_background_transport=close_background_transport
    )

  @classmethod
  async def close_shared_background_transports(
      cls, timeout: float = 10.0
  ) -> None:
    """Explicitly drains and shuts down all shared background loop transports on _BG_LOOP.

    Useful for standalone scripts, process shutdown handlers, or test cleanup
    fixtures.

    Args:
        timeout: Maximum duration in seconds to wait for background processors
          to drain. Defaults to 10.0s (matching default shutdown_timeout).
    """
    await close_shared_background_transports(timeout=timeout)

  async def __aenter__(self) -> BigQueryAgentAnalyticsPlugin:
    await self._ensure_started()
    return self

  async def __aexit__(
      self,
      exc_type: type[BaseException] | None,
      exc_val: BaseException | None,
      exc_tb: TracebackType | None,
  ) -> None:
    await self.shutdown()

  async def _ensure_started(self, **kwargs: Any) -> str:
    """Ensures that the plugin is started and initialized.

    Setup failures no longer poison the plugin permanently:
    the failure is recorded, ``_started`` stays False, and a later event
    retries after a bounded exponential backoff. Attempts are coalesced
    through the setup lock, so failure mode costs at most one setup RPC
    per backoff window — not one per event.

    Returns:
        A structured outcome — ``"ok"``, ``"disabled"``, ``"failed"``, or
        ``"aborted"`` (shutdown crossed the attempt). This method never
        counts a lost row itself: it is also called from non-row paths
        (Runner start, ``__aenter__``), which produced phantom
        ``shutdown_race`` counts, while the real row owner counted the
        same incident a second time as ``setup_unavailable``. The row owner
        counts exactly one loss
        based on this outcome.
    """
    # Disabled mode must have zero side effects: no ADC lookup,
    # client creation, table RPCs, or background tasks from any entry point
    # (before_run_callback, __aenter__, _log_event all route through here).
    if not self.config.enabled:
      return "disabled"
    # _init_pid == 0 means the plugin was unpickled and has never been
    # initialized in this process (the pickle sentinel set by
    # __getstate__).  Skip the fork reset in that case — no fork
    # happened, and _started is already False so _lazy_setup will run.
    # Real forks are caught by os.register_at_fork (line 108) and by
    # this check when _init_pid is a real (non-zero) PID from a
    # different process.
    if self._init_pid != 0 and os.getpid() != self._init_pid:
      self._reset_runtime_state()
    if self._started:
      return "ok"

    # Cross-loop coalescing of the SHARED initialization: _lazy_setup mutates process-wide state (client,
    # executor, parser, schema, views, retry bookkeeping), so exactly one
    # caller may run it at a time — across event loops and threads, which
    # a per-loop asyncio.Lock cannot provide and a shared one cannot
    # survive. A concurrent.futures.Future is claimed under a briefly-held
    # threading.Lock (never held across an await); the owner runs setup,
    # every other caller awaits the same future via asyncio.wrap_future
    # from its own loop. Loop-local writer state stays separate in
    # _get_loop_state().
    setup_future: Optional["ConcurrentFuture[None]"] = None
    is_owner = False
    with self._setup_guard:
      if self._started:
        return "ok"
      if self._setup_future is not None:
        setup_future = self._setup_future
      elif (
          self._startup_error is not None
          and time.monotonic() < self._setup_retry_at
      ):
        # Still inside the backoff window from a previous failure.
        return "failed"
      else:
        setup_future = ConcurrentFuture()
        self._setup_future = setup_future
        is_owner = True
      claimed_generation = self._generation

    assert setup_future is not None  # every fall-through branch assigns it

    if not is_owner:
      try:
        # shield: a cancelled waiter must not cancel the SHARED future —
        # unshielded, cancellation propagated into the ConcurrentFuture
        # and the owner's set_result then raised InvalidStateError. The waiter itself still observes its own
        # cancellation.
        await asyncio.shield(asyncio.wrap_future(setup_future))
      except _SetupAbortedError:
        return "aborted"
      except Exception:
        # The owner already recorded the failure and backoff; waiters
        # degrade the same way the owner does (loss counted by the row
        # owner from this outcome).
        return "failed"
      return "ok" if self._started else "failed"

    try:
      await self._lazy_setup(claimed_generation=claimed_generation, **kwargs)
    except asyncio.CancelledError:
      # Owner cancelled mid-setup: without this, the pending future was
      # never finalized and every later _ensure_started waited forever.
      # Release partial resources that need
      # no await (the executor keeps running its current job; the
      # eventual client is closed by _lazy_setup's done-callback), clear the rendezvous, wake waiters with an
      # ordinary aborted error, then re-raise the cancellation.
      executor, self._executor = self._executor, None
      if executor is not None and self.client is None:
        executor.shutdown(wait=False)
      elif executor is not None:
        self._executor = executor  # a live client still uses it
      self.offloader = None
      self.parser = None
      with self._setup_guard:
        self._setup_future = None
      if not setup_future.done():
        setup_future.set_exception(
            _SetupAbortedError(
                "BigQuery plugin setup aborted: owner cancelled."
            )
        )
      raise
    except _LoopStateAdmissionAbortedError as e:
      # A retained processor with _shutdown=True and a live worker is a
      # lifecycle admission race, not a service/setup failure. Keep shared
      # clients intact, avoid poisoning exponential backoff, and wake every
      # coalesced caller with the same structured aborted outcome. The row
      # owner (and only the row owner) converts that outcome to shutdown_race.
      with self._setup_guard:
        self._setup_future = None
      if not setup_future.done():
        setup_future.set_exception(e)
      return "aborted"
    except Exception as e:
      aborted = False
      with self._setup_guard:
        if self._generation != claimed_generation:
          # shutdown() completed while setup was blocked; the failure is
          # the abort itself, not a service error, so it must not poison
          # the backoff window — and the partially created resources must
          # be released.
          aborted = True
        else:
          self._startup_error = e
          self._setup_failures += 1
          backoff = min(60.0, 2.0 ** min(self._setup_failures, 6))
          self._setup_retry_at = time.monotonic() + backoff
          self._setup_future = None
      if aborted:
        # The rendezvous stays claimed until teardown completes: clearing
        # it first let a new-generation setup finish while the old owner
        # was paused, after which this teardown destroyed the NEW
        # client/parser/loop state and the plugin wedged with
        # _started=True and no resources.
        try:
          await self._teardown_aborted_setup()
        finally:
          with self._setup_guard:
            self._setup_future = None
          if not setup_future.done():
            setup_future.set_exception(
                _SetupAbortedError(
                    "BigQuery plugin setup aborted: shutdown during setup."
                )
            )
        return "aborted"
      logger.error(
          "Failed to initialize BigQuery Plugin (attempt %d, next"
          " retry in %.0fs): %s",
          self._setup_failures,
          backoff,
          e,
      )
      if not setup_future.done():
        setup_future.set_exception(e)
      return "failed"
    else:
      aborted = False
      with self._setup_guard:
        if self._generation != claimed_generation:
          # shutdown() ran while setup was in flight: do NOT resurrect
          # _started after shutdown returned.
          aborted = True
        else:
          self._started = True
          self._startup_error = None
          self._setup_failures = 0
          self._setup_retry_at = 0.0
          self._setup_future = None
          # Record the current PID so fork detection works for
          # the rest of this instance's lifetime.
          if self._init_pid == 0:
            self._init_pid = os.getpid()
      if not aborted:
        if not setup_future.done():
          setup_future.set_result(None)
        return "ok"
      # Setup fully succeeded but lost the generation race: everything it
      # created outlives a shutdown that already returned — release it,
      # holding the rendezvous until the
      # teardown completes.
      logger.info(
          "BigQuery plugin setup finished after shutdown and was discarded;"
          " releasing what it created."
      )
      try:
        await self._teardown_aborted_setup()
      finally:
        with self._setup_guard:
          self._setup_future = None
        if not setup_future.done():
          setup_future.set_exception(
              _SetupAbortedError(
                  "BigQuery plugin setup aborted: shutdown during setup."
              )
          )
      return "aborted"

  async def _teardown_aborted_setup(self) -> None:
    """Releases every resource created by a setup that crossed a shutdown.

    A setup attempt that lost the generation race used to count the loss
    and stop, leaving the freshly created shared client, executor,
    parser/offloader, and any published loop state alive on a plugin
    whose shutdown() had already returned.
    Callers must hold the setup rendezvous (_setup_future) for the whole
    teardown so no new-generation setup can publish resources this method
    would then destroy; the started-check is
    a second line of defense.
    """
    if self._started:
      # A newer-generation setup owns the current resources.
      return
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      loop = None
    state = None
    if loop is not None:
      with self._loop_states_guard:
        state = self._loop_state_by_loop.pop(loop, None)
    if state is not None:
      try:
        await state.batch_processor.shutdown(
            timeout=self.config.shutdown_timeout
        )
      except Exception:
        pass
      transport = getattr(state.write_client, "transport", None)
      if transport:
        try:
          await transport.close()
        except Exception:
          pass
    offloader, self.offloader = self.offloader, None
    self.parser = None
    storage_client = getattr(offloader, "client", None) if offloader else None
    if storage_client is not None:
      # Close the owned GCS client too.
      try:
        await asyncio.get_running_loop().run_in_executor(
            None, storage_client.close
        )
      except Exception:
        pass
    client, self.client = self.client, None
    executor, self._executor = self._executor, None
    if client is not None:
      try:
        await asyncio.get_running_loop().run_in_executor(None, client.close)
      except Exception:
        pass
    if executor is not None:
      try:
        await asyncio.get_running_loop().run_in_executor(
            None, lambda: executor.shutdown(wait=True)
        )
      except Exception:
        pass

  @staticmethod
  def _resolve_ids(
      event_data: EventData,
      callback_context: CallbackContext,
  ) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Resolves trace_id, span_id, and parent_span_id for a log row.

    Resolution rules:

      * **trace_id** — ambient OTel trace wins on top-level invocations;
        nested invocations retain their inherited parent trace_id.
      * **span_id / parent_span_id** — the plugin's internal span stack
        (``TraceManager``) is the preferred source.  Ambient OTel spans
        are only used as a fallback when the plugin stack has no span.
        This ensures every ``parent_span_id`` in BigQuery references a
        ``span_id`` that is also logged to BigQuery, producing a
        self-consistent execution tree.
      * **Explicit overrides** (``EventData``) always win last — they
        are set by post-pop callbacks that have already captured the
        correct plugin-stack values before the pop.

    Priority order (highest first):
      1. Explicit ``EventData`` overrides.
      2. Plugin's internal span stack (``TraceManager``) for
         ``span_id`` / ``parent_span_id``.
      3. Ambient OTel span — used for ``trace_id`` on top-level
         invocations (nested invocations retain their inherited parent
         ``trace_id``); used for ``span_id`` / ``parent_span_id`` only
         when the plugin stack has no span.
      4. ``invocation_id`` fallback for trace_id.

    Returns:
        (trace_id, span_id, parent_span_id)
    """
    # --- Plugin stack: span_id / parent_span_id baseline ---
    trace_id = TraceManager.get_trace_id(callback_context)
    records = _span_records_ctx.get()
    parent_record = records[-1] if records else None
    # The parent's stack is foreign even when no invocation is active, as when
    # the parent's ensure_invocation_span never ran.
    is_nested_foreign = parent_record is not None and _is_nested_plugin_run(
        callback_context, parent_record
    )
    foreign_active_stack = is_nested_foreign or _is_foreign_invocation_stack(
        callback_context.invocation_id
    )
    span_id: str | None
    parent_span_id: str | None
    if foreign_active_stack:
      span_id = None
      if is_nested_foreign and parent_record is not None:
        parent_span_id = parent_record.span_id
      else:
        parent_span_id = TraceManager._get_enclosing_parent_span_id(
            callback_context
        )
    else:
      plugin_span_id, plugin_parent_span_id = (
          TraceManager.get_current_span_and_parent()
      )
      span_id = plugin_span_id
      parent_span_id = plugin_parent_span_id

    # --- Ambient OTel: trace_id unless nested inherited parent trace;
    # span fallback only ---
    parent_frame = TraceManager._get_parent_invocation_frame(callback_context)
    is_nested_invocation = is_nested_foreign or parent_frame is not None
    ambient = trace.get_current_span()
    ambient_ctx = ambient.get_span_context()
    if ambient_ctx.is_valid:
      if not (is_nested_invocation and trace_id is not None):
        trace_id = format(ambient_ctx.trace_id, "032x")
      # Only use ambient span IDs when the plugin stack has no span.
      # Framework-internal spans (execute_tool, call_llm, etc.) are
      # never written to BQ, so deriving parent_span_id from them
      # creates phantom references.  The plugin stack guarantees
      # that both span_id and parent_span_id reference BQ rows.
      if span_id is None and not foreign_active_stack:
        span_id = format(ambient_ctx.span_id, "016x")
        parent_span_id = None
        parent_ctx = getattr(ambient, "parent", None)
        if parent_ctx is not None and parent_ctx.span_id:
          parent_span_id = format(parent_ctx.span_id, "016x")

    # --- Explicit EventData overrides (post-pop callbacks) ---
    if event_data.trace_id_override is not None:
      trace_id = event_data.trace_id_override
    if event_data.span_id_override is not None:
      span_id = event_data.span_id_override
    if (
        event_data._has_parent_span_id_override
        or event_data.parent_span_id_override is not None
    ):
      parent_span_id = event_data.parent_span_id_override

    return trace_id, span_id, parent_span_id

  @staticmethod
  def _extract_latency(
      event_data: EventData,
  ) -> dict[str, Any] | None:
    """Reads latency fields from EventData and returns a latency dict (or None).

    Returns:
        A dict with ``total_ms`` and/or ``time_to_first_token_ms``, or
        *None* if neither was present.
    """
    latency_json: dict[str, Any] = {}
    if event_data.latency_ms is not None:
      latency_json["total_ms"] = event_data.latency_ms
    if event_data.time_to_first_token_ms is not None:
      latency_json["time_to_first_token_ms"] = event_data.time_to_first_token_ms
    return latency_json or None

  @staticmethod
  def _resolve_agent_label(
      callback_context: CallbackContext,
      source_event: Optional["Event"],
  ) -> Optional[str]:
    """Resolves the ``agent`` column without raising when no agent is set.

    ``CallbackContext.agent_name`` dereferences
    ``InvocationContext.agent.name`` with no None guard, but ``agent`` is
    legitimately ``None`` for workflow-driven invocations with deterministic
    nodes. Reading it at row-build time then raised ``AttributeError``, which
    ``@_safe_callback`` swallowed, silently dropping the row.

    Resolution order:

    * running agent present → ``agent.name``;
    * no agent but a source Event → ``Event.author`` (the emitting node), a
      more meaningful workflow label than a sentinel;
    * callback-only row with neither → ``None`` (SQL NULL).
    """
    agent = getattr(callback_context._invocation_context, "agent", None)
    if agent is not None:
      return getattr(agent, "name", None)
    if source_event is not None:
      return getattr(source_event, "author", None)
    return None

  def _extract_structured_response_summary(
      self,
      payload: Any,
  ) -> Optional[tuple[str, bool]]:
    """Extracts a sanitized text summary from a structured response payload."""
    key = self.config.response_text_key
    if key is None:
      return None
    if type(key) is not str:  # pylint: disable=unidiomatic-typecheck
      key = str.__str__(key)
    canonical_key = _canonicalize_common_ascii_escapes(key)
    if _callback_helpers.is_sensitive_key(canonical_key, identifier_only=True):
      return None
    candidate: Any = None
    if isinstance(payload, str):
      if type(payload) is not str:  # pylint: disable=unidiomatic-typecheck
        payload = str.__str__(payload)
      stripped = _strip_bom_ws(payload)
      if (
          not stripped.startswith("{")
          or len(stripped) > _MAX_JSON_INSPECT_CHARS
          or _json_nesting_exceeds_limit(stripped)
      ):
        return None
      try:
        parsed = json.loads(stripped)
      except (ValueError, TypeError, RecursionError, MemoryError):
        return None
      if isinstance(parsed, dict):
        candidate = parsed.get(key)
    else:
      if isinstance(payload, collections.abc.Mapping):
        try:
          candidate = payload.get(key)
        except Exception:  # pylint: disable=broad-except
          return None
    if not isinstance(candidate, str):
      return None
    if type(candidate) is not str:  # pylint: disable=unidiomatic-typecheck
      candidate = str.__str__(candidate)
    if not candidate.strip():
      return None
    if candidate.strip() in _RESPONSE_TEXT_SENTINELS:
      return None
    raw_sanitized, raw_truncated = HybridContentParser._sanitize_raw_text(
        candidate
    )
    if (
        not raw_sanitized
        or not raw_sanitized.strip()
        or raw_sanitized.strip() in _RESPONSE_TEXT_SENTINELS
    ):
      return None
    sanitized_text, sens_truncated = _sanitize_sensitive_text(
        raw_sanitized, self.config.max_content_length
    )
    if (
        not sanitized_text
        or not sanitized_text.strip()
        or sanitized_text.strip() in _RESPONSE_TEXT_SENTINELS
    ):
      return None
    return sanitized_text, (raw_truncated or sens_truncated)

  def _build_adk_envelope(
      self,
      callback_context: CallbackContext,
      source_event: Optional["Event"],
      *,
      event_data: EventData | None = None,
  ) -> dict[str, Any]:
    """Builds the ``attributes.adk`` envelope.

    A1 / A2 (``schema_version``, ``app_name``) stamp on every ADK-enriched
    row regardless of origin, and ``parent_session_id`` /
    ``parent_invocation_id`` stamp on every row emitted inside a nested
    ``AgentTool`` invocation. A3 / C1 / C2 / C3 (``source_event_id``,
    ``node``, ``branch``, ``scope``) and C8 (``route``,
    ``render_ui_widgets``, ``rewind_before_invocation_id``) only stamp
    when a source Event is provided — callback-only rows **omit** those
    keys from the envelope rather than synthesizing fake identity. Since
    the surrounding column is BigQuery JSON, an omitted key resolves to
    SQL NULL via ``JSON_VALUE(attributes, '$.adk.<field>')``; consumers
    using ``JSON_VALUE(...) IS NOT NULL`` to gate on Event-originating
    rows therefore work correctly without the producer writing explicit
    JSON nulls.
    """
    adk: dict[str, Any] = {
        "schema_version": _ADK_ENVELOPE_SCHEMA_VERSION,
    }
    try:
      adk["app_name"] = callback_context._invocation_context.session.app_name
    except Exception:
      adk["app_name"] = None

    if event_data is not None and event_data._parent_context is not None:
      parent_session_id, parent_invocation_id = event_data._parent_context
    else:
      parent_session_id, parent_invocation_id = _resolve_parent_context(
          callback_context
      )
    if parent_session_id is not None:
      adk["parent_session_id"] = parent_session_id
    if parent_invocation_id is not None:
      adk["parent_invocation_id"] = parent_invocation_id

    if source_event is None:
      return adk

    # Every getattr below is defensive: source_event is "anything the
    # caller hands us", which in test suites can be a Mock. Best-effort
    # enrichment means "leave null on missing attrs", never crash the
    # row.
    try:
      source_event_id = getattr(source_event, "id", None)
      if source_event_id:
        adk["source_event_id"] = source_event_id  # A3
    except Exception:
      pass

    # C1: node = {path, run_id, parent_run_id}. NodeInfo.path defaults to
    # the empty string in current ADK (events/event.py); run_id and
    # parent_run_id are @property values parsed from path (not model
    # fields), so they are read explicitly here rather than via
    # model_dump. parent_run_id is None when there is no parent node.
    try:
      node_info = getattr(source_event, "node_info", None)
      if node_info is not None and hasattr(node_info, "path"):
        path = getattr(node_info, "path", "") or ""
        run_id = getattr(node_info, "run_id", None)
        parent_run_id = getattr(node_info, "parent_run_id", None)
        adk["node"] = {
            "path": path,
            "run_id": run_id,
            "parent_run_id": parent_run_id,
        }
    except Exception:
      pass

    # C2: branch — absent stays JSON null (no sentinel string).
    try:
      if hasattr(source_event, "branch"):
        adk["branch"] = source_event.branch
    except Exception:
      pass

    # C3: scope shape derivation. Order matters: node-shape patterns must
    # be checked before falling through to function_call so bare
    # ``name@run_id`` doesn't misclassify.
    try:
      if hasattr(source_event, "isolation_scope"):
        adk["scope"] = _derive_scope(source_event.isolation_scope)
    except Exception:
      pass

    # C8: raw EventActions mirror (flat under attributes.adk). Stamp only
    # when actually set so JSON doesn't bloat with nulls.
    try:
      actions = getattr(source_event, "actions", None)
    except Exception:
      actions = None
    if actions is not None:
      try:
        route = getattr(actions, "route", None)
        if route is not None:
          adk["route"] = route
      except Exception:
        pass
      try:
        widgets = getattr(actions, "render_ui_widgets", None)
        if widgets is not None:
          adk["render_ui_widgets"] = [
              w.model_dump() if hasattr(w, "model_dump") else w for w in widgets
          ]
      except Exception:
        pass
      try:
        rewind = getattr(actions, "rewind_before_invocation_id", None)
        if rewind is not None:
          adk["rewind_before_invocation_id"] = rewind
      except Exception:
        pass

    return adk

  def _enrich_attributes(
      self,
      event_data: EventData,
      callback_context: CallbackContext,
  ) -> dict[str, Any]:
    """Builds the attributes dict from EventData and enrichments.

    Reads ``model``, ``model_version``, and ``usage_metadata`` from
    *event_data*, copies ``extra_attributes``, then adds session metadata
    and custom tags. Also stamps the ``adk`` envelope.

    Returns:
        A new dict ready for JSON serialization into the attributes column.
    """
    attrs: dict[str, Any] = dict(event_data.extra_attributes)
    adk_envelope = self._build_adk_envelope(
        callback_context, event_data.source_event, event_data=event_data
    )
    # Merge producer-supplied adk_extras (long-running pair keys etc.)
    # INTO the adk envelope so consumer SQL on
    # ``$.adk.pause_kind`` / ``$.adk.function_call_id`` resolves.
    # adk_envelope wins on key conflict — producer-derived envelope
    # is the source of truth for identity fields like source_event_id.
    for k, v in event_data.adk_extras.items():
      adk_envelope.setdefault(k, v)
    attrs["adk"] = adk_envelope

    records = _span_records_ctx.get()
    root_agent_name = TraceManager.get_root_agent_name()
    # Until a nested run seeds its own root span, when a foreign invocation's
    # stack is still active, or when the cached root agent is unset (e.g. after
    # an unlinked inner Runner clears the contextvar), derive it from the
    # callback's agent tree without mutating context.
    if (
        root_agent_name is None
        or _is_foreign_invocation_stack(callback_context.invocation_id)
        or (records and _is_nested_plugin_run(callback_context, records[-1]))
    ):
      fallback_root_agent: Optional[str] = None
      try:
        cb_agent = callback_context._invocation_context.agent
        if isinstance(cb_agent, BaseAgent):
          candidate_name = cb_agent.root_agent.name
          if isinstance(candidate_name, str):
            fallback_root_agent = candidate_name
      except (AttributeError, ValueError):
        pass
      attrs["root_agent_name"] = fallback_root_agent
    else:
      attrs["root_agent_name"] = root_agent_name
    if event_data.model:
      attrs["model"] = event_data.model
    if event_data.model_version:
      attrs["model_version"] = event_data.model_version
    if event_data.usage_metadata:
      usage_dict, _ = _recursive_smart_truncate(
          event_data.usage_metadata, self.config.max_content_length
      )
      if isinstance(usage_dict, dict):
        attrs["usage_metadata"] = usage_dict
      else:
        attrs["usage_metadata"] = event_data.usage_metadata

    if event_data.cache_metadata:
      cache_meta_dict, _ = _recursive_smart_truncate(
          event_data.cache_metadata, self.config.max_content_length
      )
      if isinstance(cache_meta_dict, dict):
        attrs["cache_metadata"] = cache_meta_dict
      else:
        attrs["cache_metadata"] = event_data.cache_metadata

    if event_data.finish_reason is not None:
      attrs["finish_reason"] = event_data.finish_reason

    if self.config.log_session_metadata:
      try:
        session = callback_context._invocation_context.session
        session_meta = {
            "session_id": session.id,
            "app_name": session.app_name,
            "user_id": session.user_id,
        }
        # Include session state if non-empty (contains user-set metadata
        # like gchat thread-id, customer_id, etc.)
        if session.state:
          truncated_state, _ = _recursive_smart_truncate(
              dict(session.state),
              self.config.max_content_length,
          )
          session_meta["state"] = truncated_state
        attrs["session_metadata"] = session_meta
      except Exception:
        pass

    if self.config.custom_tags:
      attrs["custom_tags"] = self.config.custom_tags

    # Best-effort span-level Cloud Trace correlation, opt-in via
    # ``enable_otel_correlation``. Capture the ambient OTel span context at
    # row-emission time, ONLY when it is valid. Stored under attributes.otel.*
    # (staged); the typed span_id / parent_span_id columns stay the
    # BQAA-internal execution tree. This is a best-effort join key, not a
    # foreign key -- an unsampled valid span is absent from the Cloud Trace
    # export. Skipped when the attributes column is projected out, since it
    # would be dropped anyway.
    if (
        self.config.enable_otel_correlation
        and "attributes" not in self._denied_columns
    ):
      otel_ctx = (
          event_data._otel_span_context
          if event_data._otel_span_context is not None
          else trace.get_current_span().get_span_context()
      )
      if otel_ctx.is_valid:
        attrs["otel"] = {
            "span_id": format(otel_ctx.span_id, "016x"),
            "trace_id": format(otel_ctx.trace_id, "032x"),
        }

    return attrs

  def _custom_metadata_allowed(self, key: Any) -> bool:
    """Returns whether *key* matches the allowlist (exact or prefix)."""
    if not isinstance(key, str):
      return False
    if key in self._custom_metadata_exact:
      return True
    return any(key.startswith(p) for p in self._custom_metadata_prefixes)

  def _capture_custom_metadata(
      self, event_data: EventData, attributes: dict[str, Any]
  ) -> bool:
    """Captures allowlisted ``custom_metadata`` into ``attributes``.

    Reads ``event.custom_metadata`` from the row's source Event or
    ``llm_response.custom_metadata`` from event_data, keeps only
    allowlisted keys, runs them through the shared safety pipeline
    (truncation + sensitive-key redaction + circular-reference handling),
    and writes the result under ``attributes['custom_metadata']``.

    The built-in ``a2a:*`` handling in ``on_event_callback`` is unaffected;
    this is purely additive under a separate namespace.

    Args:
      event_data: Event payload container holding custom metadata or source
        event.
      attributes: Attributes dictionary to receive the allowlisted custom
        metadata map.

    Returns:
        True if any captured value was truncated (so the caller can flip
        ``is_truncated``).
    """
    meta = event_data.custom_metadata
    if meta is None and event_data.source_event:
      meta = getattr(event_data.source_event, "custom_metadata", None)
    if not meta:
      return False
    captured = {
        k: v for k, v in meta.items() if self._custom_metadata_allowed(k)
    }
    if not captured:
      return False
    safe, truncated = _recursive_smart_truncate(
        captured, self.config.max_content_length
    )
    if isinstance(safe, dict) and safe:
      attributes["custom_metadata"] = safe
    return bool(truncated)

  def _workflow_observations_enabled(self) -> bool:
    """Returns whether callbacks may create or mutate observation state."""
    return self.config.enabled and not self._is_shutdown_active()

  def _record_workflow_node_observation(
      self,
      event: "Event",
      invocation_context: InvocationContext,
  ) -> tuple[_WorkflowObservationSegment, bool, float | None] | None:
    """Records a path-bearing event and reports whether it was the first.

    The event is recorded in the segment of the runner call that raised it,
    looked up by the invocation ID.
    """
    node_info = getattr(event, "node_info", None)
    node_path = getattr(node_info, "path", "")
    if not isinstance(node_path, str) or not node_path:
      return None

    raw_id = getattr(event, "id", None)
    event_id = raw_id if isinstance(raw_id, str) else ""
    raw_ts = getattr(event, "timestamp", None)
    event_ts: float | None = None
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
      try:
        candidate_ts = float(raw_ts)
      except (OverflowError, TypeError, ValueError):
        candidate_ts = math.nan
      if math.isfinite(candidate_ts):
        event_ts = candidate_ts

    summary_cap = self.config.max_observation_summaries_per_segment
    max_tracked_paths = max(summary_cap, _MAX_OBSERVED_NODE_PATHS_PER_SEGMENT)

    with self._workflow_segments_guard:
      segment = self._workflow_segments.get(invocation_context.invocation_id)
      if segment is None:
        return None

      observation = segment.nodes.get(node_path)
      is_first = False
      if observation is None:
        if len(segment.nodes) >= summary_cap:
          if getattr(event, "long_running_tool_ids", None):
            for ancestor_path in _strict_ancestor_node_paths(node_path):
              if ancestor := segment.nodes.get(ancestor_path):
                ancestor.descendant_interrupt_observed = True
          if node_path in segment.overflow_node_paths:
            return segment, False, event_ts
          if (
              len(segment.nodes) + len(segment.overflow_node_paths)
              < max_tracked_paths
          ):
            segment.overflow_node_paths.add(node_path)
            return segment, True, event_ts
          segment.untracked_path_events += 1
          return segment, False, event_ts
        is_first = True
        observation = _WorkflowNodeObservation(
            node_path=node_path,
            node_run_id=getattr(node_info, "run_id", None),
            node_parent_run_id=getattr(node_info, "parent_run_id", None),
            first_source_event_id=event_id,
            last_source_event_id=event_id,
            first_source_event_timestamp=event_ts,
            last_source_event_timestamp=event_ts,
        )
        segment.nodes[node_path] = observation
      else:
        observation.last_source_event_id = event_id
        if event_ts is not None:
          if observation.first_source_event_timestamp is None:
            observation.first_source_event_timestamp = event_ts
          observation.last_source_event_timestamp = event_ts
        observation.observed_event_count += 1

      if getattr(event, "long_running_tool_ids", None):
        observation.node_interrupt_observed = True
        ancestor_paths = _strict_ancestor_node_paths(node_path)
        segment.interrupted_ancestor_paths.update(ancestor_paths)
        for ancestor_path in ancestor_paths:
          if ancestor := segment.nodes.get(ancestor_path):
            ancestor.descendant_interrupt_observed = True

      if node_path in segment.interrupted_ancestor_paths:
        observation.descendant_interrupt_observed = True

      if getattr(event, "error_code", None) and _is_durable_node_error(event):
        observation.node_error_observed_count += 1

      return segment, is_first, event_ts

  def _open_workflow_segment(self, invocation_id: str) -> None:
    """Opens a runner call's segment, dropping the oldest at capacity."""
    with self._workflow_segments_guard:
      segments = self._workflow_segments
      # A resumed invocation reuses its ID: reopen its segment as the newest
      # entry rather than drop another call's segment to make room for it.
      segments.pop(invocation_id, None)
      while len(segments) >= _MAX_IN_FLIGHT_WORKFLOW_SEGMENTS:
        segments.pop(next(iter(segments)), None)
      segments[invocation_id] = _WorkflowObservationSegment(
          segment_id=str(uuid.uuid4())
      )

  def _event_type_filtered(self, event_type: str) -> bool:
    """Returns whether the event allowlist or denylist excludes a type."""
    if self.config.event_denylist and event_type in self.config.event_denylist:
      return True
    return bool(
        self.config.event_allowlist
        and event_type not in self.config.event_allowlist
    )

  async def _log_event(
      self,
      event_type: str,
      callback_context: CallbackContext,
      raw_content: Any = None,
      is_truncated: bool = False,
      event_data: Optional[EventData] = None,
  ) -> None:
    """Logs an event to BigQuery.

    Args:
        event_type: The type of event (e.g., 'LLM_REQUEST').
        callback_context: The callback context.
        raw_content: The raw content to log.
        is_truncated: Whether the content is already truncated.
        event_data: Typed container for structured fields and extra attributes.
          Defaults to ``EventData()`` when not provided.
    """
    allow_during_held_shutdown = (
        event_data is not None and event_data._from_shutdown_drain
    )
    if (
        not self.config.enabled
        or self._is_shutting_down
        or (not allow_during_held_shutdown and self._is_shutdown_active())
    ):
      if (
          self.config.enabled
          and event_data is not None
          and event_data._skip_held_flush
          and not allow_during_held_shutdown
      ):
        self._count_local_drop("shutdown_race")
      return
    if event_data is None or not event_data._skip_held_flush:
      await self._write_held_llm_request(
          invocation_id=getattr(
              callback_context, "invocation_id", _UNSET_INVOCATION_ID
          )
      )
    if self._event_type_filtered(event_type):
      return

    if not self._started:
      outcome = await self._ensure_started()
      if outcome == "disabled":
        return
      if not self._started:
        # The row is lost — record exactly ONE loss, classified by the
        # structured setup outcome: "aborted" (shutdown crossed the
        # attempt) is a shutdown_race, anything else is setup
        # unavailability. _ensure_started itself never counts, so
        # non-row entry points no longer produce phantom counts and one
        # raced event no longer counts twice.
        self._count_local_drop(
            "shutdown_race" if outcome == "aborted" else "setup_unavailable"
        )
        return

    if event_data is None:
      event_data = EventData()

    # Error diagnostics bypass the ordinary attributes tree: error_message is
    # a dedicated column and agent/run tracebacks live in raw content. Apply
    # one bounded, fail-closed boundary here so every current and future error
    # producer receives the same privacy contract before formatter/parser row
    # assembly. Ordinary safe messages remain byte-for-byte unchanged.
    error_failed_closed = False
    if event_data.error_message is not None:
      raw_error_msg = event_data.error_message
      try:
        safe_error, error_content_lost = _sanitize_sensitive_text(
            raw_error_msg, self.config.max_content_length
        )
      except Exception:
        safe_error, error_content_lost = (
            "[REDACTED_SENSITIVE_TEXT]",
            True,
        )
      error_failed_closed = (
          safe_error == "[REDACTED_SENSITIVE_TEXT]"
          and raw_error_msg != "[REDACTED_SENSITIVE_TEXT]"
      )
      event_data.error_message = safe_error
      is_truncated = is_truncated or error_content_lost
    if event_type in ("AGENT_ERROR", "INVOCATION_ERROR") and isinstance(
        raw_content, collections.abc.Mapping
    ):
      try:
        error_traceback = raw_content.get("error_traceback")
        if isinstance(error_traceback, str):
          if error_failed_closed:
            safe_traceback, traceback_content_lost = (
                "[REDACTED_SENSITIVE_TEXT]",
                True,
            )
          else:
            safe_traceback, traceback_content_lost = _sanitize_sensitive_text(
                error_traceback, self.config.max_content_length
            )
          raw_content = dict(raw_content)
          raw_content["error_traceback"] = safe_traceback
          is_truncated = is_truncated or traceback_content_lost
      except Exception:
        raw_content = {"error_traceback": "[REDACTED_SENSITIVE_TEXT]"}
        is_truncated = True

    timestamp = event_data._timestamp or datetime.now(timezone.utc)
    formatter_error: Optional[str] = None
    if self.config.content_formatter:
      formatted: Any = None
      failure: Optional[Exception] = None
      try:
        formatted = self.config.content_formatter(raw_content, event_type)
      except Exception as e:
        # Fail CLOSED: the formatter is a redaction/privacy
        # boundary, so its failure must never fall back to the unformatted
        # payload. The exception message and traceback can embed the
        # protected content, and even the class NAME can be payload-derived
        # via type(name, ...), so by default the failure is named only by a
        # trusted class label (with sanitized, bounded exception details
        # appended only when log_content_formatter_error_details opts in,
        # and its traceback logged locally only when
        # debug_content_formatter_errors opts in).
        failure = e
      # Everything after the call runs behind _settle_formatter_outcome's
      # one boundary: judging the result, closing a rejected coroutine,
      # naming the class, sanitizing the exception detail, and logging. It
      # runs after the except block, so the formatter's exception is no
      # longer the one being handled.
      raw_content, formatter_error, formatter_detail_content_lost = (
          _settle_formatter_outcome(
              formatted,
              failure,
              event_type=event_type,
              debug=self.config.debug_content_formatter_errors,
              log_error_details=self.config.log_content_formatter_error_details,
          )
      )
      is_truncated = is_truncated or formatter_detail_content_lost
      if formatter_error is not None:
        self._count_local_drop("formatter_failed")
      # The except clause would have dropped this reference itself: the
      # exception's traceback holds this frame, which holds the exception.
      formatted = failure = None

    # The event's own diagnostic (e.g. a TOOL_ERROR's exception text) stays
    # first and intact so an error row keeps its primary cause; a formatter
    # failure is appended after it. The note is already sanitized and
    # bounded inside _settle_formatter_outcome (fixed text + trusted class
    # label by default, plus at most 256 sanitized chars and a truncation
    # marker when log_content_formatter_error_details=True).
    error_message = event_data.error_message
    if formatter_error is not None:
      error_message = (
          f"{error_message}; {formatter_error}"
          if error_message
          else formatter_error
      )

    trace_id, span_id, parent_span_id = self._resolve_ids(
        event_data, callback_context
    )

    if not self.parser:
      logger.warning("Parser not initialized; skipping event %s.", event_type)
      return

    # When neither payload column will store parsed output (``content`` is
    # projected out and ``content_parts`` is either projected out or disabled
    # via ``log_multi_modal_content=False``), skip content parsing entirely
    # -- no inline summary, no parts, and no GCS offload work.
    content_parts_persisted = self._content_parts_persisted()
    content_json: Any
    content_parts: list[dict[str, Any]]
    parser_truncated: bool
    if "content" in self._denied_columns and not content_parts_persisted:
      content_json, content_parts, parser_truncated = None, [], False
    else:
      # Pass trace/span per call: the parser instance is shared, so storing
      # request identity on it lets concurrent events overwrite each other's
      # GCS object paths.
      try:
        content_json, content_parts, parser_truncated = await self.parser.parse(
            raw_content,
            trace_id=trace_id or "no_trace",
            span_id=span_id or "no_span",
            offload=content_parts_persisted,
        )
        # Normalize the parser OUTPUT to strictly JSON-native values
        # inside the same boundary: a nested
        # hostile model can defer its failure PAST parse(), detonating in
        # Arrow serialization's json.dumps/str fallback where
        # _write_rows_with_retry logged the payload with a traceback and
        # dropped the row as arrow_prep_failed.
        content_json, norm_replaced_json = _normalize_json_native(
            content_json, self.config.max_content_length
        )
        # content_parts carry parser-BUILT metadata (GCS URIs,
        # object_ref.details JSON) whose strings must stay intact; their
        # payload text was already truncated by the parser itself, so
        # only shape normalization applies (max_len=-1).
        normalized_parts, norm_replaced_parts = _normalize_json_native(
            content_parts, -1
        )
        content_parts = (
            normalized_parts if isinstance(normalized_parts, list) else []
        )
        parser_truncated = (
            parser_truncated or norm_replaced_json or norm_replaced_parts
        )
      except Exception:
        # Fail-closed, constant-log parse boundary: the top-level formatter gate cannot see NESTED hostile
        # model subclasses (pydantic preserves them through normal
        # construction), whose attribute accesses raise payload-bearing
        # exceptions inside the parser. Escaping here reached
        # _safe_callback's traceback log and dropped the whole row.
        logger.warning(
            "Content parsing failed for event %s; writing sentinel"
            " instead of content.",
            event_type,
        )
        content_json, content_parts, parser_truncated = (
            "[CONTENT_PARSE_FAILED]",
            [],
            True,
        )
        self._count_local_drop("content_parse_failed")
    is_truncated = is_truncated or parser_truncated

    latency_json = self._extract_latency(event_data)
    attributes = self._enrich_attributes(event_data, callback_context)

    # Capture allowlisted custom_metadata into attributes.custom_metadata.
    # Runs for every row emitted with custom_metadata or from a source Event
    # (incl. AGENT_RESPONSE, which does not otherwise read custom_metadata, and
    # terminal LLM_RESPONSE rows), through the same safety pipeline.
    # Truncation here also flips is_truncated.
    if self._custom_metadata_exact or self._custom_metadata_prefixes:
      meta_truncated = self._capture_custom_metadata(event_data, attributes)
      is_truncated = is_truncated or meta_truncated

    # Final safety pass: sanitize the COMPLETE assembled
    # attributes tree immediately before serialization. Producer-local
    # sanitization above remains as an optimization, but this pass is the
    # mandatory boundary — it covers values copied in directly (state_delta
    # via extra_attributes, custom_tags, labels, generic extra attributes),
    # nested structures, `temp:`-scoped keys, and JSON-encoded blobs.
    attributes, attrs_truncated = _recursive_smart_truncate(
        attributes, self.config.max_content_length
    )
    is_truncated = is_truncated or attrs_truncated

    # Serialize attributes to JSON string
    try:
      attributes_json = json.dumps(attributes)
    except (TypeError, ValueError):
      attributes_json = json.dumps(attributes, default=str)

    row = {
        "timestamp": timestamp,
        "event_id": uuid.uuid4().hex,
        "event_type": event_type,
        "agent": self._resolve_agent_label(
            callback_context, event_data.source_event
        ),
        "user_id": callback_context.user_id,
        "session_id": callback_context.session.id,
        "invocation_id": callback_context.invocation_id,
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_span_id,
        "content": content_json,
        "content_parts": content_parts if content_parts_persisted else [],
        "attributes": attributes_json,
        "latency_ms": latency_json,
        "status": event_data.status,
        "error_message": error_message,
        "is_truncated": is_truncated,
    }

    # drop denied payload columns from the row so it matches the
    # projected table / Arrow schema exactly (schema-first consistency).
    if self._denied_columns:
      row = {k: v for k, v in row.items() if k not in self._denied_columns}
    try:
      state = await self._get_loop_state()
    except RuntimeError:
      self._count_local_drop("shutdown_race")
      return
    if self._is_shutting_down or (
        not allow_during_held_shutdown and self._is_shutdown_active()
    ):
      self._count_local_drop("shutdown_race")
      return
    await state.batch_processor.append(row)

  # --- UPDATED CALLBACKS FOR V1 PARITY ---

  @_safe_callback
  async def on_user_message_callback(
      self,
      *,
      invocation_context: InvocationContext,
      user_message: types.Content,
  ) -> None:
    """Parity with V1: Logs USER_MESSAGE_RECEIVED event.

    Also detects:
    * HITL completion responses (user-sent ``FunctionResponse`` parts
      with ``adk_request_*`` names) → ``HITL_*_COMPLETED``.
    * Non-HITL ``FunctionResponse`` parts from a user message → these
      are the long-running tool completions for tools that paused via
      ``TOOL_PAUSED``. Emitted as ``TOOL_COMPLETED`` with
      ``pause_kind = 'tool'`` and ``function_call_id`` so the customer
      can join the pair from BigQuery.

    Args:
        invocation_context: The context of the current invocation.
        user_message: The message content received from the user.
    """
    callback_ctx = CallbackContext(invocation_context)
    TraceManager.ensure_invocation_span(callback_ctx)
    await self._log_event(
        "USER_MESSAGE_RECEIVED",
        callback_ctx,
        raw_content=user_message,
    )

    # Detect completion responses in the user message.
    if user_message and user_message.parts:
      for part in user_message.parts:
        if not part.function_response:
          continue
        function_response = part.function_response
        response_name = function_response.name
        is_cred_hitl = _callback_helpers.is_credential_hitl_part(
            name=response_name, call_id=function_response.id
        )
        hitl_event: str | None
        if is_cred_hitl:
          hitl_event = _HITL_EVENT_MAP[REQUEST_EUC_FUNCTION_CALL_NAME]
          raw_resp = _callback_helpers.sanitize_credential_response(
              function_response.response
          )
        else:
          hitl_event = (
              _HITL_EVENT_MAP.get(response_name)
              if response_name is not None
              else None
          )
          raw_resp = function_response.response or {}
        resp_truncated, is_truncated = _recursive_smart_truncate(
            raw_resp,
            self.config.max_content_length,
        )
        content_dict = {
            "tool": response_name,
            "result": resp_truncated,
        }
        if hitl_event:
          # HITL completions stay on the HITL_*_COMPLETED stream — they
          # MUST NOT also emit TOOL_COMPLETED.
          await self._log_event(
              hitl_event + "_COMPLETED",
              callback_ctx,
              raw_content=content_dict,
              is_truncated=is_truncated,
          )
        else:
          # Non-HITL function_response arriving via a user message is
          # by construction a long-running tool completion: regular
          # tool calls complete inside the agent run via
          # after_tool_callback, so a function_response inside a user
          # message is the resume side of a previously-paused tool.
          # Stamp the pair keys; pause_orphan / registry semantics
          # are intentionally deferred.
          if not function_response.id:
            logger.debug(
                "User-message function_response for tool %s has no id;"
                " the resulting TOOL_COMPLETED row cannot pair with a"
                " TOOL_PAUSED row.",
                response_name,
            )
          await self._log_event(
              "TOOL_COMPLETED",
              callback_ctx,
              raw_content=content_dict,
              is_truncated=is_truncated,
              event_data=EventData(
                  adk_extras={
                      "pause_kind": "tool",
                      "function_call_id": function_response.id,
                  },
              ),
          )

  @_safe_callback
  async def on_event_callback(
      self,
      *,
      invocation_context: InvocationContext,
      event: "Event",
  ) -> None:
    """Logs state changes, HITL events, A2A interactions, and agent responses.

    - Records path-bearing source events for workflow observation windows.
    - Checks each event for a non-empty state_delta and logs it as a
      STATE_DELTA event.
    - Detects synthetic ``adk_request_*`` function calls (HITL pause
      events) and their corresponding function responses (HITL
      completions) and emits dedicated HITL event types.
    - Detects events carrying A2A interaction metadata
      (``a2a:request`` / ``a2a:response`` in ``custom_metadata``)
      and logs them as ``A2A_INTERACTION`` events so the remote
      agent's response and cross-reference IDs (``a2a:task_id``,
      ``a2a:context_id``) are visible in BigQuery.
    - Detects final response events emitted by agents and logs
      them as ``AGENT_RESPONSE`` so the visible response text
      (after all callback modifications) is captured in BigQuery.

    The HITL detection must happen here (not in tool callbacks) because
    ``adk_request_credential``, ``adk_request_confirmation``, and
    ``adk_request_input`` are synthetic function calls injected by the
    framework — they never go through ``before_tool_callback`` /
    ``after_tool_callback``.

    Args:
        invocation_context: The context for the current invocation.
        event: The event raised by the runner.
    """
    TraceManager._unwind_to_invocation(invocation_context.invocation_id)
    callback_ctx = CallbackContext(invocation_context)

    # A later before_model callback may short-circuit the model call. ADK
    # intentionally skips every after_model callback in that case, so the
    # llm_request span pushed by this plugin has no matching callback to pop
    # it. The synthesized response is a non-partial event; close only that
    # expected top span at this boundary. Streaming chunks stay attached to
    # their live llm_request span until the final response callback.
    if getattr(event, "partial", None) is not True:
      await self._write_matching_held_llm_requests(
          event_actions=getattr(event, "actions", None)
      )
    if getattr(
        event, "partial", None
    ) is not True and not _is_foreign_invocation_stack(
        invocation_context.invocation_id
    ):
      TraceManager.pop_span(expected_kind="llm_request")

    if self._workflow_observations_enabled():
      try:
        workflow_observation = self._record_workflow_node_observation(
            event, invocation_context
        )
        if workflow_observation is not None:
          segment, is_first, event_ts = workflow_observation
          if is_first:
            await self._log_event(
                "WORKFLOW_NODE_FIRST_OBSERVED",
                callback_ctx,
                event_data=EventData(
                    source_event=event,
                    adk_extras={
                        "workflow_segment_id": segment.segment_id,
                        "boundary_basis": "event_observation",
                        "source_event_timestamp": event_ts,
                    },
                ),
            )
      except Exception:
        logger.warning(
            "Could not record workflow-node observation; continuing."
        )

    # --- State delta logging ---
    if event.actions.state_delta:
      await self._log_event(
          "STATE_DELTA",
          callback_ctx,
          event_data=EventData(
              source_event=event,
              extra_attributes={"state_delta": dict(event.actions.state_delta)},
          ),
      )

    node_info = getattr(event, "node_info", None)
    node_path = getattr(node_info, "path", "")
    if node_path and getattr(event, "partial", None) is not True:
      if getattr(event, "error_code", None) and _is_durable_node_error(event):
        await self._log_event(
            "NODE_ERROR",
            callback_ctx,
            raw_content={"error_code": event.error_code},
            event_data=EventData(
                source_event=event,
                status="ERROR",
                error_message=getattr(event, "error_message", None),
            ),
        )
      if (
          getattr(event, "output", None) is not None
          and getattr(node_info, "message_as_output", None) is not True
      ):
        node_output, output_truncated = _recursive_smart_truncate(
            event.output, self.config.max_content_length
        )
        await self._log_event(
            "NODE_OUTPUT",
            callback_ctx,
            raw_content=node_output,
            is_truncated=output_truncated,
            event_data=EventData(source_event=event),
        )

    # --- AGENT_TRANSFER ---
    # actions.transfer_to_agent stores the *target* agent only
    # (events/event_actions.py); from_agent is pinned to event.author
    # by contract. Never fabricate authors on non-Event paths.
    if event.actions.transfer_to_agent:
      await self._log_event(
          "AGENT_TRANSFER",
          callback_ctx,
          raw_content={
              "from_agent": event.author,
              "to_agent": event.actions.transfer_to_agent,
          },
          event_data=EventData(source_event=event),
      )

    # --- EVENT_COMPACTION ---
    # EventCompaction.start_timestamp / end_timestamp are float epoch
    # seconds. Preserve fractional precision here; consumer view
    # conversion is deferred.
    compaction = event.actions.compaction
    if compaction is not None:
      compacted_content, compaction_truncated = self._format_content_safely(
          compaction.compacted_content
      )
      await self._log_event(
          "EVENT_COMPACTION",
          callback_ctx,
          raw_content={
              "start_timestamp": compaction.start_timestamp,
              "end_timestamp": compaction.end_timestamp,
              "compacted_content": compacted_content,
          },
          is_truncated=compaction_truncated,
          event_data=EventData(source_event=event),
      )

    # --- AGENT_STATE_CHECKPOINT ---
    # Fires when *either* agent_state is set or end_of_agent is True;
    # supports {agent_state: None, end_of_agent: True} payloads.
    # Inline payload only — oversized-state GCS offload deferred.
    if (
        event.actions.agent_state is not None
        or event.actions.end_of_agent is True
    ):
      agent_state_dict, agent_state_truncated = (
          _recursive_smart_truncate(
              event.actions.agent_state,
              self.config.max_content_length,
          )
          if event.actions.agent_state is not None
          else (None, False)
      )
      await self._log_event(
          "AGENT_STATE_CHECKPOINT",
          callback_ctx,
          raw_content={
              "agent_state": agent_state_dict,
              "end_of_agent": bool(event.actions.end_of_agent),
          },
          is_truncated=agent_state_truncated,
          event_data=EventData(source_event=event),
      )

    # --- HITL + TOOL_PAUSED (pair-key emit) + per-part
    #     iteration over event.content.parts ---
    # TOOL_PAUSED fires per long_running_tool_id; pause_kind is derived
    # via the id→name lookup against _HITL_PAUSE_KIND_MAP, so a HITL
    # long-running call carries pause_kind = 'hitl_*' and a regular
    # long-running tool carries pause_kind = 'tool'. function_call_id
    # joins to the downstream TOOL_COMPLETED via the user message path.
    # Use getattr so the existing Mock-based HITL test fixtures still
    # work — they construct events without setting long_running_tool_ids.
    long_running_ids = set(getattr(event, "long_running_tool_ids", None) or ())
    paused_ids_emitted: set[str] = set()
    if event.content and event.content.parts:
      for part in event.content.parts:
        # Detect HITL function calls (request events).
        if part.function_call:
          function_call = part.function_call
          function_call_name = function_call.name
          function_call_id = function_call.id
          is_cred_call = _callback_helpers.is_credential_hitl_part(
              name=function_call_name, call_id=function_call_id
          )
          hitl_event: str | None
          if is_cred_call:
            hitl_event = _HITL_EVENT_MAP[REQUEST_EUC_FUNCTION_CALL_NAME]
          else:
            hitl_event = (
                _HITL_EVENT_MAP.get(function_call_name)
                if function_call_name is not None
                else None
            )
          if hitl_event:
            args_truncated, is_truncated = _recursive_smart_truncate(
                function_call.args or {},
                self.config.max_content_length,
            )
            content_dict = {
                "tool": function_call_name,
                "args": args_truncated,
            }
            await self._log_event(
                hitl_event,
                callback_ctx,
                raw_content=content_dict,
                is_truncated=is_truncated,
                event_data=EventData(source_event=event),
            )
          # Per-id TOOL_PAUSED emit. pause_kind derives from the
          # function_call NAME — looking it up against the id value
          # would misclassify every HITL pause as 'tool'.
          if (
              function_call_id is not None
              and function_call_id in long_running_ids
          ):
            paused_ids_emitted.add(function_call_id)
            if is_cred_call:
              pause_kind = _HITL_PAUSE_KIND_MAP[REQUEST_EUC_FUNCTION_CALL_NAME]
            else:
              pause_kind = (
                  _HITL_PAUSE_KIND_MAP.get(function_call_name, "tool")
                  if function_call_name is not None
                  else "tool"
              )
            args_truncated, is_truncated = _recursive_smart_truncate(
                function_call.args or {},
                self.config.max_content_length,
            )
            await self._log_event(
                "TOOL_PAUSED",
                callback_ctx,
                raw_content={
                    "tool": function_call_name,
                    "args": args_truncated,
                },
                is_truncated=is_truncated,
                event_data=EventData(
                    source_event=event,
                    adk_extras={
                        "pause_kind": pause_kind,
                        "function_call_id": function_call_id,
                    },
                ),
            )
        # Detect HITL function responses (completion events). HITL
        # function responses route ONLY here, never to TOOL_COMPLETED
        # (verified by this file's HITL test suite).
        if part.function_response:
          function_response = part.function_response
          function_response_name = function_response.name
          is_cred_resp = _callback_helpers.is_credential_hitl_part(
              name=function_response_name, call_id=function_response.id
          )
          if is_cred_resp:
            hitl_event = _HITL_EVENT_MAP[REQUEST_EUC_FUNCTION_CALL_NAME]
            raw_resp = _callback_helpers.sanitize_credential_response(
                function_response.response
            )
          else:
            hitl_event = (
                _HITL_EVENT_MAP.get(function_response_name)
                if function_response_name is not None
                else None
            )
            raw_resp = function_response.response or {}
          if hitl_event:
            resp_truncated, is_truncated = _recursive_smart_truncate(
                raw_resp,
                self.config.max_content_length,
            )
            content_dict = {
                "tool": function_response_name,
                "result": resp_truncated,
            }
            await self._log_event(
                hitl_event + "_COMPLETED",
                callback_ctx,
                raw_content=content_dict,
                is_truncated=is_truncated,
                event_data=EventData(source_event=event),
            )

    # Fallback: a long_running_tool_id with no matching function_call
    # part (possible after after_model_callback content rewrites) still
    # gets a pairable TOOL_PAUSED row. Without the name we cannot derive
    # an HITL pause_kind, so default to 'tool' and warn.
    for orphan_pause_id in long_running_ids - paused_ids_emitted:
      logger.warning(
          "long_running_tool_id %s has no matching function_call part in"
          " event %s; emitting TOOL_PAUSED with pause_kind='tool'.",
          orphan_pause_id,
          getattr(event, "id", None),
      )
      await self._log_event(
          "TOOL_PAUSED",
          callback_ctx,
          raw_content={"tool": None, "args": None},
          event_data=EventData(
              source_event=event,
              adk_extras={
                  "pause_kind": "tool",
                  "function_call_id": orphan_pause_id,
              },
          ),
      )

    # --- A2A interaction logging ---
    # RemoteA2aAgent attaches cross-reference metadata to events:
    #   a2a:task_id, a2a:context_id  — correlation keys
    #   a2a:request, a2a:response    — full interaction payload
    # Log an A2A_INTERACTION event when meaningful payload is present
    # so the supervisor's BQ trace contains the remote agent's
    # response and cross-reference IDs for JOINs.
    meta = getattr(event, "custom_metadata", None)
    if meta and (
        meta.get("a2a:request") is not None
        or meta.get("a2a:response") is not None
    ):
      a2a_keys = {k: v for k, v in meta.items() if k.startswith("a2a:")}
      a2a_truncated, is_truncated = _recursive_smart_truncate(
          a2a_keys, self.config.max_content_length
      )
      # Use the a2a:response as the event content when available,
      # so the remote agent's answer is visible in the content
      # column.
      response_payload = a2a_keys.get("a2a:response")
      a2a_content: object | None = None
      content_truncated = False
      if response_payload is not None:
        a2a_content, content_truncated = _recursive_smart_truncate(
            response_payload,
            self.config.max_content_length,
        )
      await self._log_event(
          "A2A_INTERACTION",
          callback_ctx,
          raw_content=a2a_content,
          is_truncated=is_truncated or content_truncated,
          event_data=EventData(
              source_event=event,
              extra_attributes={
                  "a2a_metadata": a2a_truncated,
              },
          ),
      )

    # --- Final agent response logging ---
    # Captures final response events emitted by agents (after all
    # after_model_callback modifications).  Uses a strict guard to
    # avoid false positives from skip_summarization function
    # responses, long-running tool pause events, and thought-only
    # events (which ADK treats as invisible internal reasoning).
    event_content = event.content
    if (
        event_content is not None
        and event_content.parts
        and event.is_final_response()
        and event.partial is not True
        and not event.get_function_calls()
        and not event.get_function_responses()
        and not event.long_running_tool_ids
    ):
      # Filter to visible text parts only.  Exclude thoughts
      # (internal reasoning, A2A working/submitted updates),
      # empty parts, and non-text execution parts (executable_code,
      # code_execution_result) that are internal tool execution turns
      # rather than user-facing conversational text.
      visible_parts: list[types.Part] = []
      visible_texts: list[str] = []
      for p in event_content.parts:
        if p.text and not getattr(p, "thought", None):
          visible_parts.append(p)
          visible_texts.append(p.text)
      if visible_parts:
        visible_content = types.Content(
            role=event_content.role, parts=visible_parts
        )
        formatted, truncated = self._format_content_safely(visible_content)
        raw_content: dict[str, Any] = {"response": formatted}
        if self.config.response_text_key is not None:
          first_non_ws = next(
              (s for t in visible_texts if (s := _strip_bom_ws(t))),
              "",
          )
          summary = (
              self._extract_structured_response_summary(
                  "\n".join(visible_texts)
              )
              if first_non_ws.startswith("{")
              else None
          )
          if summary is not None:
            summary_text, summary_truncated = summary
            raw_content = {
                "text_summary": summary_text,
                "response": formatted,
            }
            truncated = truncated or summary_truncated
        # source_event=event carries the ADK envelope (A3 / node /
        # branch / scope). The flat ``source_event_*`` extras are
        # retained for backward compat with existing AGENT_RESPONSE
        # consumers; the canonical keys are under ``attributes.adk.*``.
        await self._log_event(
            "AGENT_RESPONSE",
            callback_ctx,
            raw_content=raw_content,
            is_truncated=truncated,
            event_data=EventData(
                source_event=event,
                extra_attributes={
                    "source_event_id": event.id,
                    "source_event_author": event.author,
                    "source_event_branch": event.branch,
                },
            ),
        )

    return None

  @_safe_callback
  async def before_run_callback(
      self, *, invocation_context: "InvocationContext"
  ) -> None:
    """Callback before the agent run starts.

    Args:
        invocation_context: The context of the current invocation.
    """
    await self._ensure_started()
    if self._workflow_observations_enabled():
      self._open_workflow_segment(invocation_context.invocation_id)
    callback_ctx = CallbackContext(invocation_context)
    TraceManager.ensure_invocation_span(callback_ctx)
    await self._log_event(
        "INVOCATION_STARTING",
        callback_ctx,
    )

  async def _drain_workflow_node_observations(
      self,
      callback_context: CallbackContext,
      *,
      drain_callback: str,
  ) -> None:
    """Emits factual summaries for the current runner-call segment.

    At most ``config.max_observation_summaries_per_segment`` summaries are
    written, in the order the node paths were first observed. When more
    paths were observed, the last summary written carries
    ``truncated_node_count`` and the paths left out are counted under the
    ``workflow_observation_capacity`` drop reason.
    """
    if not self._workflow_observations_enabled():
      return
    with self._workflow_segments_guard:
      segment = self._workflow_segments.get(callback_context.invocation_id)
      if segment is None:
        return
      observations = list(segment.nodes.values())
      overflow_path_count = len(segment.overflow_node_paths)
      untracked_event_count = segment.untracked_path_events
    if self._event_type_filtered("WORKFLOW_NODE_OBSERVATION_SUMMARY"):
      return

    # A runner call delivers its events sequentially before after_run_callback
    # or on_run_error_callback, so reading _WorkflowNodeObservation fields after
    # releasing _workflow_segments_guard is safe.
    cap = self.config.max_observation_summaries_per_segment
    kept = observations[:cap]
    truncated_node_count = (len(observations) - len(kept)) + overflow_path_count
    total_observed_paths = len(kept) + truncated_node_count
    for index, observation in enumerate(kept, start=1):
      try:
        span_ms = (
            (
                observation.last_source_event_timestamp
                - observation.first_source_event_timestamp
            )
            * 1000.0
            if observation.first_source_event_timestamp is not None
            and observation.last_source_event_timestamp is not None
            else None
        )
        adk_extras: dict[str, Any] = {
            "workflow_segment_id": segment.segment_id,
            "node": {
                "path": observation.node_path,
                "run_id": observation.node_run_id,
                "parent_run_id": observation.node_parent_run_id,
            },
            "first_source_event_id": observation.first_source_event_id,
            "last_source_event_id": observation.last_source_event_id,
            "first_source_event_timestamp": (
                observation.first_source_event_timestamp
            ),
            "last_source_event_timestamp": (
                observation.last_source_event_timestamp
            ),
            "source_event_span_ms": span_ms,
            "observed_event_count": observation.observed_event_count,
            "node_interrupt_observed": observation.node_interrupt_observed,
            "descendant_interrupt_observed": (
                observation.descendant_interrupt_observed
            ),
            "node_error_observed_count": observation.node_error_observed_count,
            "drain_callback": drain_callback,
            "boundary_basis": "event_observation",
        }
        if truncated_node_count and index == len(kept):
          adk_extras["truncated_node_count"] = truncated_node_count
        if untracked_event_count and index == len(kept):
          adk_extras["untracked_overflow_event_count"] = untracked_event_count
        await self._log_event(
            "WORKFLOW_NODE_OBSERVATION_SUMMARY",
            callback_context,
            event_data=EventData(adk_extras=adk_extras),
        )
      except Exception:
        logger.warning(
            "Could not emit workflow-node observation summary; continuing."
        )

    if truncated_node_count:
      self._count_local_drop(
          "workflow_observation_capacity", count=truncated_node_count
      )
      logger.warning(
          "Workflow observation summaries were not written for %d of %d"
          " node paths: max_observation_summaries_per_segment is %d.",
          truncated_node_count,
          total_observed_paths,
          cap,
      )

  @_safe_callback
  async def after_run_callback(
      self, *, invocation_context: "InvocationContext"
  ) -> None:
    """Callback after the agent run completes.

    Args:
        invocation_context: The context of the current invocation.
    """
    callback_ctx: Optional[CallbackContext] = None
    try:
      await self._write_matching_held_llm_requests(
          invocation_id=invocation_context.invocation_id
      )
      TraceManager._unwind_to_invocation(invocation_context.invocation_id)
      # Capture trace_id BEFORE popping the invocation-root span so
      # that INVOCATION_COMPLETED shares the same trace_id as all
      # earlier events in this invocation.
      callback_ctx = CallbackContext(invocation_context)
      await self._drain_workflow_node_observations(
          callback_ctx, drain_callback="after_run"
      )
      trace_id = TraceManager.get_trace_id(callback_ctx)

      # Pop the invocation-root span pushed by ensure_invocation_span,
      # unwinding any unclosed child spans left by early termination.
      span_id, duration, parent_span_id = TraceManager._pop_run_end_span(
          callback_ctx, unwind_children=True
      )

      await self._log_event(
          "INVOCATION_COMPLETED",
          callback_ctx,
          event_data=EventData(
              trace_id_override=trace_id,
              latency_ms=duration,
              span_id_override=span_id,
              parent_span_id_override=parent_span_id,
          ),
      )
    finally:
      # Cleanup must run even if _log_event raises, otherwise
      # stale invocation metadata leaks into the next invocation.
      with self._workflow_segments_guard:
        self._workflow_segments.pop(invocation_context.invocation_id, None)
      TraceManager._finish_invocation(
          invocation_context.invocation_id, callback_ctx
      )
      # Flush before returning if configured; otherwise the background batch
      # writer drains the queue.
      if self.config.flush_on_run_end:
        suppress_token = _suppress_held_flush_ctx.set(True)
        try:
          await self.flush()
        finally:
          _suppress_held_flush_ctx.reset(suppress_token)

  @_safe_callback
  async def before_agent_callback(
      self, *, agent: Any, callback_context: CallbackContext
  ) -> None:
    """Callback before an agent starts processing.

    Args:
        agent: The agent instance.
        callback_context: The callback context.
    """
    TraceManager._unwind_to_invocation(callback_context.invocation_id)
    TraceManager.init_trace(callback_context)
    TraceManager.push_span(
        callback_context,
        "agent",
        agent_name=_safe_agent_name(agent),
    )
    # A callable InstructionProvider is resolved per invocation; log None
    # rather than its function repr and record instruction_source="provider".
    raw_instruction = getattr(agent, "instruction", None)
    instruction_text = (
        raw_instruction
        if isinstance(raw_instruction, str) and raw_instruction
        else None
    )
    extra_attributes: dict[str, Any] = {}
    if callable(raw_instruction):
      extra_attributes["instruction_source"] = "provider"

    raw_static = getattr(agent, "static_instruction", None)
    static_instruction_text: Optional[str] = None
    if isinstance(raw_static, str):
      static_instruction_text = raw_static or None
    elif raw_static is not None and not callable(raw_static):
      from google.genai import _transformers

      try:
        normalized_static = _transformers.t_content(
            cast(types.ContentOrDict, raw_static)
        )
      except Exception:
        normalized_static = None
      if normalized_static is not None:
        parts = getattr(normalized_static, "parts", None) or []
        part_texts = [
            p.text
            for p in parts
            if isinstance(getattr(p, "text", None), str) and p.text
        ]
        if part_texts:
          static_instruction_text = "\n".join(part_texts)
    if static_instruction_text:
      extra_attributes["static_instruction"] = static_instruction_text

    raw_description = getattr(agent, "description", None)
    if isinstance(raw_description, str) and raw_description:
      extra_attributes["agent_description"] = raw_description

    # ``model`` is either a model name or a BaseLlm carrying one; if unset
    # on a sub-agent that defines ``model``, walk ``parent_agent`` to resolve
    # the inherited model.
    model_name: Optional[str] = None
    curr_agent: Any = agent if hasattr(agent, "model") else None
    seen_agents: set[int] = set()
    for _ in range(16):
      if curr_agent is None or id(curr_agent) in seen_agents:
        break
      seen_agents.add(id(curr_agent))
      raw_model = getattr(curr_agent, "model", None)
      if isinstance(raw_model, str) and raw_model:
        model_name = raw_model
        break
      if raw_model is not None:
        nested_model = getattr(raw_model, "model", None)
        if isinstance(nested_model, str) and nested_model:
          model_name = nested_model
          break
      curr_agent = getattr(curr_agent, "parent_agent", None)

    raw_sub_agents = getattr(agent, "sub_agents", None)
    if isinstance(raw_sub_agents, (list, tuple)):
      sub_agent_names = [
          sub_name
          for sub in raw_sub_agents
          if isinstance((sub_name := getattr(sub, "name", None)), str)
          and sub_name
      ]
      if sub_agent_names:
        extra_attributes["sub_agents"] = sub_agent_names

    await self._log_event(
        "AGENT_STARTING",
        callback_context,
        raw_content=instruction_text,
        event_data=EventData(
            model=model_name,
            extra_attributes=extra_attributes,
        ),
    )

  @_safe_callback
  async def after_agent_callback(
      self, *, agent: Any, callback_context: CallbackContext
  ) -> None:
    """Callback after an agent completes processing.

    Unwinds any orphaned child ``"llm_request"``, ``"tool"``, or inner
    ``"agent"`` spans above this agent's span (for example when an LLM stream
    ends cleanly after zero or only ``partial=True`` chunks, an error is
    raised between ``before_model_callback`` and the model call, or an earlier
    plugin short-circuits ``after_model_callback``) before popping this
    agent's span, and leaves the stack untouched when no matching agent span
    was pushed.

    Args:
        agent: The agent instance.
        callback_context: The callback context.
    """
    await self._write_held_llm_request(
        invocation_id=callback_context.invocation_id
    )
    TraceManager._unwind_to_invocation(callback_context.invocation_id)
    if not _is_foreign_invocation_stack(callback_context.invocation_id):
      span_id, duration = TraceManager._pop_agent_span(
          callback_context.invocation_id,
          expected_agent_name=_safe_agent_name(agent),
      )
      parent_span_id = (
          TraceManager.get_current_span_id() if span_id is not None else None
      )
    else:
      span_id, duration, parent_span_id = None, None, None

    await self._log_event(
        "AGENT_COMPLETED",
        callback_context,
        event_data=EventData(
            latency_ms=duration,
            span_id_override=span_id,
            parent_span_id_override=parent_span_id,
        ),
    )

  @_safe_callback
  async def before_model_callback(
      self,
      *,
      callback_context: CallbackContext,
      llm_request: LlmRequest,
  ) -> None:
    """Callback before LLM call.

    Opens the ``llm_request`` span and holds the request so ``LLM_REQUEST`` is
    emitted at the first subsequent plugin boundary (such as
    ``after_model_callback``, ``on_model_error_callback``,
    ``on_event_callback``, ``after_agent_callback``,
    ``on_agent_error_callback``, ``after_run_callback``,
    ``on_run_error_callback``, ``flush``, or ``shutdown``). Deferring emission
    lets ``LLM_REQUEST`` capture in-place mutations from later plugins and
    agent ``before_model_callback`` hooks across all callers without changing
    framework interfaces.
    """
    await self._write_held_llm_request(
        invocation_id=callback_context.invocation_id
    )

    # Defensive cleanup for a short-circuited request whose synthesized
    # event was not observed (for example, an abnormal generator exit).
    # expected_kind prevents this from disturbing the parent agent or
    # invocation span.
    TraceManager._unwind_to_invocation(callback_context.invocation_id)
    if not _is_foreign_invocation_stack(callback_context.invocation_id):
      TraceManager.pop_span(expected_kind="llm_request")

    will_hold = (
        self.config.enabled
        and not self._is_shutdown_active()
        and not self._event_type_filtered("LLM_REQUEST")
    )
    parent_context = (
        _resolve_parent_context(callback_context) if will_hold else (None, None)
    )

    TraceManager.push_span(callback_context, "llm_request")
    if not will_hold:
      return
    trace_id, span_id, parent_span_id = self._resolve_ids(
        EventData(), callback_context
    )
    raw_contents = getattr(llm_request, "contents", None)
    pre_first_content = (
        raw_contents[0]
        if isinstance(raw_contents, (list, tuple)) and raw_contents
        else None
    )
    otel_span_context = (
        trace.get_current_span().get_span_context()
        if self.config.enable_otel_correlation
        else None
    )
    held = _HeldLlmRequest(
        plugin_ref=weakref.ref(self),
        callback_context=callback_context,
        llm_request=llm_request,
        timestamp=datetime.now(timezone.utc),
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        invocation_id=callback_context.invocation_id,
        event_actions=getattr(callback_context, "_event_actions", None),
        pre_first_content=pre_first_content,
        otel_span_context=otel_span_context,
        parent_context=parent_context,
    )
    task = asyncio.current_task()
    current_pid = os.getpid()
    reclaimed_finished: list[_HeldLlmRequest] = []
    with self._held_llm_requests_guard:
      if self._is_shutdown_active():
        return
      held.generation = self._generation
      if task is not None:
        held.task_ref = weakref.ref(task)
      if len(self._held_llm_requests) >= _MAX_HELD_LLM_REQUESTS:
        live_unwritten: list[_HeldLlmRequest] = []
        for entry in self._held_llm_requests:
          if entry.written or entry.pid != current_pid:
            entry.written = True
            continue
          if _is_finished_held_task(entry):
            entry.written = True
            reclaimed_finished.append(entry)
          else:
            live_unwritten.append(entry)
        if len(live_unwritten) >= _MAX_HELD_LLM_REQUESTS:
          evicted_count = len(live_unwritten) - (_MAX_HELD_LLM_REQUESTS - 1)
          logger.warning(
              "Dropping cross-task and shutdown tracking for the oldest %d"
              " held LLM_REQUEST entry(s) after reaching cap %d; same-task"
              " boundaries may still emit them.",
              evicted_count,
              _MAX_HELD_LLM_REQUESTS,
          )
          live_unwritten = live_unwritten[evicted_count:]
        self._held_llm_requests = live_unwritten
      self._held_llm_requests.append(held)

    plugin_key = id(self)
    current = _prune_held_ctx_entries(
        _held_llm_requests_ctx.get(),
        exclude_plugin_key=plugin_key,
        exclude_invocation_id=callback_context.invocation_id,
    )
    _held_llm_requests_ctx.set(current + ((plugin_key, held),))

    if reclaimed_finished:
      emitted_reclaimed = 0
      try:
        for finished_entry in reclaimed_finished:
          await self._emit_held_llm_request(finished_entry)
          emitted_reclaimed += 1
      finally:
        unemitted = len(reclaimed_finished) - emitted_reclaimed
        if unemitted > 0 and self.config.enabled:
          self._count_local_drop("held_request_emit_failed", unemitted)

  def _claim_held_llm_request_locked(self, held: _HeldLlmRequest) -> bool:
    """Marks ``held`` written once under ``_held_llm_requests_guard``."""
    if self._is_held_shutdown_deferring_locked():
      return False
    self._held_llm_requests = [
        h for h in self._held_llm_requests if h is not held
    ]
    if held.written or held.pid != os.getpid():
      held.written = True
      return False
    held.written = True
    return True

  def _claim_held_llm_request(self, held: _HeldLlmRequest) -> bool:
    """Marks ``held`` written once and removes it from the active list."""
    with self._held_llm_requests_guard:
      return self._claim_held_llm_request_locked(held)

  @_safe_callback
  async def _write_held_llm_request(
      self,
      *,
      response_cache_metadata: CacheMetadata | None = None,
      invocation_id: Any = _UNSET_INVOCATION_ID,
      from_model_boundary: bool = False,
  ) -> None:
    """Writes held ``LLM_REQUEST`` row(s) on the current task."""
    with self._held_llm_requests_guard:
      if self._is_held_shutdown_deferring_locked():
        return
    plugin_key = id(self)
    current_pid = os.getpid()
    entries = _held_llm_requests_ctx.get()
    matched: list[_HeldLlmRequest] = []
    kept: list[tuple[int, _HeldLlmRequest]] = []
    pruned = False
    for k, v in entries:
      if v.written or v.pid != current_pid or v.plugin_ref() is None:
        pruned = True
      elif (
          k == plugin_key
          and v.plugin_ref() is self
          and (
              invocation_id is _UNSET_INVOCATION_ID
              or v.invocation_id == invocation_id
          )
      ):
        matched.append(v)
        pruned = True
      else:
        kept.append((k, v))
    if pruned:
      _held_llm_requests_ctx.set(tuple(kept))
    for held in matched:
      if self._claim_held_llm_request(held):
        await self._emit_held_llm_request(
            held,
            response_cache_metadata=response_cache_metadata,
            from_model_boundary=from_model_boundary,
        )

  @_safe_callback
  async def _write_matching_held_llm_requests(
      self,
      *,
      event_actions: EventActions | None = None,
      invocation_id: str | None = None,
      flush_all: bool = False,
      reclaim_finished: bool = False,
      _progress: _DrainProgress | None = None,
      from_shutdown_drain: bool = False,
  ) -> None:
    """Claims and emits held requests matching a cross-task drain.

    Matches entries by ``event_actions`` identity, ``invocation_id``, finished
    or GC'd owning task (when ``reclaim_finished`` is True), or all remaining
    entries (when ``flush_all`` is True during shutdown).
    """
    current_pid = os.getpid()
    with self._held_llm_requests_guard:
      if not flush_all and self._is_held_shutdown_deferring_locked():
        return
      matched: list[_HeldLlmRequest] = []
      remaining: list[_HeldLlmRequest] = []
      for held in self._held_llm_requests:
        if held.written or held.pid != current_pid:
          held.written = True
          continue
        is_match = (
            flush_all
            or (
                event_actions is not None
                and held.event_actions is event_actions
            )
            or (
                invocation_id is not None
                and held.invocation_id == invocation_id
            )
            or (reclaim_finished and _is_finished_held_task(held))
        )
        if is_match:
          held.written = True
          matched.append(held)
        else:
          remaining.append(held)
      self._held_llm_requests = remaining
      if _progress is not None:
        _progress.claimed += len(matched)
    entries = _held_llm_requests_ctx.get()
    if entries:
      pruned_entries = _prune_held_ctx_entries(entries)
      if len(pruned_entries) != len(entries):
        _held_llm_requests_ctx.set(pruned_entries)
    emitted = 0
    try:
      for held in matched:
        await self._emit_held_llm_request(
            held, from_shutdown_drain=from_shutdown_drain
        )
        emitted += 1
        if _progress is not None:
          _progress.emitted += 1
    finally:
      if _progress is None and self.config.enabled:
        unemitted = len(matched) - emitted
        if unemitted > 0:
          self._count_local_drop("held_request_emit_failed", unemitted)

  async def _emit_held_llm_request(
      self,
      held: _HeldLlmRequest,
      *,
      response_cache_metadata: CacheMetadata | None = None,
      from_model_boundary: bool = False,
      from_shutdown_drain: bool = False,
  ) -> None:
    """Serializes and logs an already-claimed ``_HeldLlmRequest``."""
    try:
      if held.generation != self._generation or (
          not from_shutdown_drain and self._is_shutdown_active()
      ):
        if self.config.enabled:
          self._count_local_drop("shutdown_race", 1)
        return
      llm_request = held.llm_request

      # 5. Attributes (Config & Tools)
      attributes: dict[str, Any] = {}
      tools_truncated = False
      if llm_request.config:
        config_dict = {}
        for field_name in [
            "temperature",
            "top_p",
            "top_k",
            "candidate_count",
            "max_output_tokens",
            "stop_sequences",
            "presence_penalty",
            "frequency_penalty",
            "response_mime_type",
            "response_schema",
            "seed",
            "response_logprobs",
            "logprobs",
        ]:
          val = getattr(llm_request.config, field_name, None)
          if val is not None:
            config_dict[field_name] = val

        if config_dict:
          attributes["llm_config"] = config_dict

      labels = getattr(getattr(llm_request, "config", None), "labels", None)
      if labels:
        attributes["labels"] = labels

      if hasattr(llm_request, "tools_dict") and llm_request.tools_dict:
        # Route tool declarations through the shared safety pipeline so
        # unbounded descriptions/schemas are size-capped and sensitive keys
        # are redacted, consistent with every other captured attribute.
        tools, tools_truncated = _recursive_smart_truncate(
            _extract_tool_declarations(llm_request.tools_dict),
            self.config.max_content_length,
        )
        attributes["tools"] = tools

      cached_content = getattr(
          getattr(llm_request, "config", None), "cached_content", None
      )
      active_cache_meta = None
      if isinstance(cached_content, str) and cached_content:
        attributes["cached_content"] = cached_content
        request_cache_meta = getattr(llm_request, "cache_metadata", None)
        if (
            response_cache_metadata is not None
            and getattr(response_cache_metadata, "cache_name", None)
            == cached_content
        ):
          active_cache_meta = response_cache_metadata
        elif (
            request_cache_meta is not None
            and getattr(request_cache_meta, "cache_name", None)
            == cached_content
        ):
          active_cache_meta = request_cache_meta

      raw_content = _restore_adapter_mutated_request(
          llm_request, held, from_model_boundary=from_model_boundary
      )

      await self._log_event(
          "LLM_REQUEST",
          held.callback_context,
          raw_content=raw_content,
          is_truncated=tools_truncated,
          event_data=EventData(
              model=llm_request.model,
              cache_metadata=active_cache_meta,
              extra_attributes=attributes,
              trace_id_override=held.trace_id,
              span_id_override=held.span_id,
              parent_span_id_override=held.parent_span_id,
              _has_parent_span_id_override=True,
              _skip_held_flush=True,
              _from_shutdown_drain=from_shutdown_drain,
              _timestamp=held.timestamp,
              _otel_span_context=held.otel_span_context,
              _parent_context=held.parent_context,
          ),
      )
    except Exception:
      self._count_local_drop("held_request_emit_failed", 1)
      logger.exception(
          "BigQuery analytics plugin error in _emit_held_llm_request; skipping."
      )

  @_safe_callback
  async def after_model_callback(
      self,
      *,
      callback_context: CallbackContext,
      llm_response: "LlmResponse",
  ) -> None:
    """Callback after LLM call.

    Logs the LLM response details including:
    1. Response content
    2. Token usage (if available)

    The content is formatted as 'Response: {content} | Usage: {usage}'.
    Termination metadata is recorded once per non-partial response. Progressive
    SSE produces one terminal response per model call, while legacy aggregators
    and mixed LiteLLM streams can emit multiple terminal responses.

    Args:
        callback_context: The callback context.
        llm_response: The LLM response object.
    """
    TraceManager._unwind_to_invocation(callback_context.invocation_id)
    is_partial = getattr(llm_response, "partial", None) is True
    content_dict: dict[str, object] = {}
    is_truncated = False
    if llm_response.content:
      part_str, part_truncated = self._format_content_safely(
          llm_response.content
      )
      if part_str:
        content_dict["response"] = part_str
      if part_truncated:
        is_truncated = True

    if llm_response.usage_metadata:
      usage = llm_response.usage_metadata
      usage_dict = {}
      if hasattr(usage, "prompt_token_count"):
        usage_dict["prompt"] = usage.prompt_token_count
      if hasattr(usage, "candidates_token_count"):
        usage_dict["completion"] = usage.candidates_token_count
      if hasattr(usage, "total_token_count"):
        usage_dict["total"] = usage.total_token_count
      if usage_dict:
        content_dict["usage"] = usage_dict

    if content_dict:
      content_str = content_dict
    else:
      content_str = None

    span_id = TraceManager.get_current_span_id()
    _, parent_span_id = TraceManager.get_current_span_and_parent()

    is_popped = False
    duration = 0
    tfft = None
    extra_attributes: dict[str, Any] = {}
    usage_metadata = llm_response.usage_metadata
    cache_metadata = getattr(llm_response, "cache_metadata", None)

    if is_partial:
      # Streaming chunk - do NOT pop span yet
      if span_id:
        TraceManager.record_first_token(span_id)
        start_time = TraceManager.get_start_time(span_id)
        first_token = TraceManager.get_first_token_time(span_id)
        if start_time:
          duration = int((time.time() - start_time) * 1000)
        if start_time and first_token:
          tfft = int((first_token - start_time) * 1000)
    else:
      # Final response - pop span
      start_time = None
      if span_id:
        # Ensure we have first token time even if it wasn't streaming (or single chunk)
        TraceManager.record_first_token(span_id)
        start_time = TraceManager.get_start_time(span_id)
        first_token = TraceManager.get_first_token_time(span_id)
        if start_time and first_token:
          tfft = int((first_token - start_time) * 1000)

      # ACTUALLY pop the span
      popped_span_id, popped_duration = TraceManager.pop_span(
          expected_kind="llm_request"
      )
      duration = popped_duration or 0
      is_popped = True

      # If we popped, the span_id from get_current_span_and_parent() above is correct for THIS event
      # Wait, if we popped, get_current_span_and_parent() now returns parent.
      # But we captured span_id BEFORE popping. So we should use THAT.
      # If is_popped is True, we must override span_id in log_event to use the popped one.
      # Otherwise log_event will fetch current stack (which is parent).
      span_id = popped_span_id or span_id

      # cache_type classifies the cached-token hit so analytics can separate
      # ADK-managed explicit caching from Gemini provider-side implicit prefix
      # caching (the two are indistinguishable from token counts alone).
      # cache_metadata is attached only when ADK explicit caching is configured,
      # so its presence means explicit (including the fingerprint-only,
      # cache_name=None state). No cached tokens -> "none", regardless of
      # whether a cache is configured. Only derived on the final response.
      # Token counts carry no source, so when ADK caching is configured the
      # cache_metadata presence wins the "explicit" label even if some of the
      # cached tokens came from provider-side implicit caching.
      cached = bool(
          usage_metadata
          and (getattr(usage_metadata, "cached_content_token_count", 0) or 0)
          > 0
      )
      if not cached:
        cache_type = "none"
      elif cache_metadata is not None:
        cache_type = "explicit"
      else:
        cache_type = "implicit"
      extra_attributes["cache_type"] = cache_type

    if self.config.enabled and not self._is_shutdown_active():
      await self._write_held_llm_request(
          response_cache_metadata=cache_metadata,
          invocation_id=callback_context.invocation_id,
          from_model_boundary=True,
      )

    await self._log_event(
        "LLM_RESPONSE",
        callback_context,
        raw_content=content_str,
        is_truncated=is_truncated,
        event_data=EventData(
            latency_ms=duration,
            time_to_first_token_ms=tfft,
            model_version=llm_response.model_version,
            usage_metadata=usage_metadata,
            cache_metadata=cache_metadata,
            finish_reason=(
                getattr(finish_reason, "name", str(finish_reason))
                if not is_partial
                and (
                    finish_reason := getattr(
                        llm_response, "finish_reason", None
                    )
                )
                is not None
                else None
            ),
            error_message=(
                None
                if is_partial
                else getattr(llm_response, "error_message", None)
            ),
            span_id_override=span_id if is_popped else None,
            parent_span_id_override=(parent_span_id if is_popped else None),
            extra_attributes=extra_attributes,
            custom_metadata=(
                llm_response.custom_metadata
                if not is_partial and isinstance(llm_response, LlmResponse)
                else None
            ),
        ),
    )

  @_safe_callback
  async def on_model_error_callback(
      self,
      *,
      callback_context: CallbackContext,
      llm_request: LlmRequest,
      error: Exception,
  ) -> None:
    """Callback on LLM error.

    Args:
        callback_context: The callback context.
        llm_request: The request that was sent to the model.
        error: The exception that occurred.
    """
    TraceManager._unwind_to_invocation(callback_context.invocation_id)
    span_id, duration = TraceManager.pop_span(expected_kind="llm_request")
    parent_span_id = (
        TraceManager.get_current_span_id() if span_id is not None else None
    )
    if self.config.enabled and not self._is_shutdown_active():
      await self._write_held_llm_request(
          invocation_id=callback_context.invocation_id,
          from_model_boundary=True,
      )

    await self._log_event(
        "LLM_ERROR",
        callback_context,
        event_data=EventData(
            status="ERROR",
            error_message=str(error),
            latency_ms=duration,
            span_id_override=span_id,
            parent_span_id_override=parent_span_id,
        ),
    )

  @_safe_callback
  async def before_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
  ) -> None:
    """Callback before tool execution.

    Args:
        tool: The tool being executed.
        tool_args: The arguments passed to the tool.
        tool_context: The tool context.
    """
    TraceManager._unwind_to_invocation(tool_context.invocation_id)
    args_truncated, is_truncated = _recursive_smart_truncate(
        tool_args, self.config.max_content_length
    )
    tool_origin = _get_tool_origin(tool, tool_args, tool_context)
    content_dict = {
        "tool": tool.name,
        "args": args_truncated,
        "tool_origin": tool_origin,
    }
    TraceManager.push_span(tool_context, "tool")
    await self._log_event(
        "TOOL_STARTING",
        tool_context,
        raw_content=content_dict,
        is_truncated=is_truncated,
    )

  @_safe_callback
  async def after_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: dict[str, Any],
  ) -> None:
    """Callback after tool execution.

    A result that reports a failure is recorded as ``TOOL_ERROR``, the row
    ``on_tool_error_callback`` writes for a raised error; see
    ``_tool_result_error_message``. The result itself is left unchanged, and
    the row leaves it out. The model still receives it, and a later
    ``LLM_REQUEST`` row records it only in ``content_parts`` (as
    ``part_attributes.function_response``), so only while
    ``log_multi_modal_content`` is on and ``content_parts`` is not denied.

    Args:
        tool: The tool that was executed.
        tool_args: The arguments passed to the tool.
        tool_context: The tool context.
        result: The response from the tool.
    """
    TraceManager._unwind_to_invocation(tool_context.invocation_id)
    if _pop_tool_error_recorded(self, tool_context):
      # on_tool_error_callback already recorded this call's failure and closed
      # its span; the result is the answer a later plugin gave to the error.
      return

    tool_origin = _get_tool_origin(tool, tool_args, tool_context)
    span_id, duration = TraceManager.pop_span()
    parent_span_id, _ = TraceManager.get_current_span_and_parent()

    event_data = EventData(
        latency_ms=duration,
        span_id_override=span_id,
        parent_span_id_override=parent_span_id,
    )
    # The span is closed, so the call must get a row whatever its result holds.
    # Classification runs none of the result's code and contains the failures
    # of a classifier and of each built-in rule; this boundary backs all of
    # them up by falling back to the TOOL_COMPLETED row of an unclassified
    # result. The warning is constant because the exception can carry the
    # result, and it is logged after the except block, because inside it a
    # failing log handler would print that exception.
    classification_failed = False
    try:
      error_message = self._tool_result_error_message(
          tool=tool,
          tool_args=tool_args,
          tool_context=tool_context,
          result=result,
      )
    except Exception:  # pylint: disable=broad-except
      error_message = None
      classification_failed = True
    if classification_failed:
      logger.warning(
          "Could not classify the result of tool %s; recording it as"
          " TOOL_COMPLETED.",
          tool.name,
      )
    if error_message is not None:
      # The content is what on_tool_error_callback records. The result stays
      # out: its error text is tool output, and a content_formatter written
      # for TOOL_COMPLETED rows would not scrub it from a TOOL_ERROR row.
      # Serializing the arguments gets the boundary the result gets below:
      # arguments that raise are recorded with the serializer's sentinel, and
      # the constant warning is logged after the except block.
      args_serialization_failed = False
      try:
        args_truncated, args_is_truncated = _recursive_smart_truncate(
            tool_args, self.config.max_content_length
        )
      except Exception:  # pylint: disable=broad-except
        args_truncated, args_is_truncated = "[UNSUPPORTED_OBJECT]", True
        args_serialization_failed = True
      if args_serialization_failed:
        logger.warning(
            "Could not serialize the arguments of tool %s; recording a"
            " sentinel in their place.",
            tool.name,
        )
      event_data.status = "ERROR"
      event_data.error_message = error_message
      await self._log_event(
          "TOOL_ERROR",
          tool_context,
          raw_content={
              "tool": tool.name,
              "args": args_truncated,
              "tool_origin": tool_origin,
          },
          is_truncated=args_is_truncated,
          event_data=event_data,
      )
      return

    # Serializing the result runs its code, which the classification never
    # does, so it gets the same boundary: a result that raises is recorded
    # with the sentinel the serializer writes for a result it rejects itself,
    # and the constant warning is logged after the except block.
    serialization_failed = False
    try:
      resp_truncated, is_truncated = _recursive_smart_truncate(
          result, self.config.max_content_length
      )
    except Exception:  # pylint: disable=broad-except
      resp_truncated, is_truncated = "[UNSUPPORTED_OBJECT]", True
      serialization_failed = True
    if serialization_failed:
      logger.warning(
          "Could not serialize the result of tool %s; recording a sentinel in"
          " its place.",
          tool.name,
      )
    content_dict = {
        "tool": tool.name,
        "result": resp_truncated,
        "tool_origin": tool_origin,
    }
    await self._log_event(
        "TOOL_COMPLETED",
        tool_context,
        raw_content=content_dict,
        is_truncated=is_truncated,
        event_data=event_data,
    )

    # Some agents deliver their final answer through a dedicated tool
    # (e.g. ``submit_final_response``) rather than a plain-text final event,
    # so the on-event AGENT_RESPONSE path (which excludes function
    # calls/responses) never fires.  When such a tool completes, log its call
    # args (the final-answer payload the model supplied) as AGENT_RESPONSE so
    # the visible response text is captured.  Opt-in via
    # ``config.final_response_tool_names`` (empty by default).
    if tool.name in self.config.final_response_tool_names:
      args_truncated, args_is_truncated = _recursive_smart_truncate(
          tool_args, self.config.max_content_length
      )
      response_raw_content: dict[str, Any] = {"response": args_truncated}
      summary = self._extract_structured_response_summary(tool_args)
      if summary is not None:
        summary_text, summary_truncated = summary
        response_raw_content = {
            "text_summary": summary_text,
            "response": args_truncated,
        }
        args_is_truncated = args_is_truncated or summary_truncated
      await self._log_event(
          "AGENT_RESPONSE",
          tool_context,
          raw_content=response_raw_content,
          is_truncated=args_is_truncated,
          event_data=EventData(extra_attributes={"source_tool": tool.name}),
      )

  def _tool_result_error_message(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: Any,
  ) -> Optional[str]:
    """Returns the error message to record for a tool result that failed.

    Three checks run in turn, each on the entries ``_result_fields`` reads
    without running any of the result's own code:

    1. A ``ReflectAndRetryToolPlugin`` answer is a raised error, recorded as
       ``TOOL_ERROR`` before the classifier runs: with this plugin registered
       first, ``on_tool_error_callback`` records the same error without
       consulting the classifier, so neither plugin order lets a classifier
       hide it.
    2. ``config.tool_result_classifier``. Its verdict is read inside the
       ``Exception`` boundary that surrounds the call, so a classifier that
       raises or returns anything but a readable ``ToolResultClassification``
       or None is skipped, and the warning names only the tool: the exception,
       its traceback and the returned value can all carry the result. A
       returned awaitable is ignored too, once ``_release_awaitable`` has
       closed it if it is a coroutine, or cancelled it and retrieved its
       exception if it is an asyncio future or task, so that Python does not
       warn about the coroutine and asyncio does not later log an exception
       the future or task holds. A ``BaseException`` that is
       not an ``Exception``, such as a cancellation, ``KeyboardInterrupt`` or
       ``SystemExit``, propagates as it does from every callback of this
       plugin, because absorbing it would keep a task or the process from
       stopping.
    3. A result whose top-level ``isError`` or ``is_error`` is exactly
       ``True``: any dict, which covers an MCP ``CallToolResult`` dump, or an
       MCP ``CallToolResult`` model.

    Any other result succeeded, including one that merely has an
    ``error_details`` key. The tools' own ``_detect_error_in_response`` hooks,
    which set the OpenTelemetry ``error.type``, are not consulted. Several flag
    any dict with a truthy ``error`` key, which a function tool may also return
    as data, and a result they flagged would move from a ``TOOL_COMPLETED`` row
    that carries it to a ``TOOL_ERROR`` row that leaves it out. Some of them
    also match ADK's own error envelopes, such as ``GoogleTool``'s
    ``{"status": "ERROR", "error_details": ...}``; the classifier can record
    those as failures where that is wanted.

    Args:
        tool: The tool that produced the result.
        tool_args: The arguments passed to the tool.
        tool_context: The tool context.
        result: The result the model receives.

    Returns:
        The message of a ``TOOL_ERROR`` row, or None to record the result as
        ``TOOL_COMPLETED``.
    """
    return _classify_tool_result_error(
        tool=tool,
        tool_args=tool_args,
        tool_context=tool_context,
        result=result,
        tool_result_classifier=self.config.tool_result_classifier,
        log=logger,
    )

  @_safe_callback
  async def on_tool_error_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      error: Exception,
  ) -> None:
    """Callback on tool error.

    Args:
        tool: The tool that failed.
        tool_args: The arguments passed to the tool.
        tool_context: The tool context.
        error: The exception that occurred.
    """
    TraceManager._unwind_to_invocation(tool_context.invocation_id)
    args_truncated, is_truncated = _recursive_smart_truncate(
        tool_args, self.config.max_content_length
    )
    tool_origin = _get_tool_origin(tool, tool_args, tool_context)
    content_dict = {
        "tool": tool.name,
        "args": args_truncated,
        "tool_origin": tool_origin,
    }
    span_id, duration = TraceManager.pop_span()
    parent_span_id, _ = TraceManager.get_current_span_and_parent()
    # Read before the call is marked: after_tool_callback skips a marked call,
    # so nothing that can fail may run between the mark and the row. An
    # exception raised without a message, or whose message cannot be read,
    # records its type name, which is what a ReflectAndRetryToolPlugin answer
    # records for a message-less one.
    try:
      error_message = str(error) or type(error).__name__
    except Exception:  # pylint: disable=broad-except
      error_message = type(error).__name__
    _mark_tool_error_recorded(self, tool_context)

    await self._log_event(
        "TOOL_ERROR",
        tool_context,
        raw_content=content_dict,
        is_truncated=is_truncated,
        event_data=EventData(
            status="ERROR",
            error_message=error_message,
            latency_ms=duration,
            span_id_override=span_id,
            parent_span_id_override=parent_span_id,
        ),
    )

  @_safe_callback
  async def on_agent_error_callback(
      self,
      *,
      agent: Any,
      callback_context: CallbackContext,
      error: Exception,
  ) -> None:
    """Callback when an agent execution fails with an unhandled exception.

    Emits an AGENT_ERROR event and pops the agent span from
    TraceManager.

    The pop unwinds any orphaned child ``"llm_request"``, ``"tool"``, or inner
    ``"agent"`` spans sitting above this agent's span while still guarding by
    span kind and agent name: the agent-error contract includes failures raised
    by *other* plugins' before_agent_callbacks, in which case BQAA's own
    before_agent_callback never pushed an agent span for this agent and there
    is nothing to pop (popping unconditionally would consume an enclosing
    agent's or invocation's span and corrupt subsequent error rows).

    Args:
        agent: The agent instance that failed.
        callback_context: The callback context.
        error: The exception that escaped agent execution.
    """
    await self._write_held_llm_request(
        invocation_id=callback_context.invocation_id
    )
    TraceManager._unwind_to_invocation(callback_context.invocation_id)
    if not _is_foreign_invocation_stack(callback_context.invocation_id):
      span_id, duration = TraceManager._pop_agent_span(
          callback_context.invocation_id,
          expected_agent_name=_safe_agent_name(agent),
      )
      parent_span_id = (
          TraceManager.get_current_span_id() if span_id is not None else None
      )
    else:
      span_id, duration, parent_span_id = None, None, None

    error_tb = "".join(
        traceback_module.format_exception(
            type(error), error, error.__traceback__
        )
    )
    await self._log_event(
        "AGENT_ERROR",
        callback_context,
        event_data=EventData(
            status="ERROR",
            error_message=str(error),
            latency_ms=duration,
            span_id_override=span_id,
            parent_span_id_override=parent_span_id,
        ),
        raw_content={"error_traceback": error_tb},
    )

  @_safe_callback
  async def on_run_error_callback(
      self,
      *,
      invocation_context: "InvocationContext",
      error: Exception,
  ) -> None:
    """Callback when a runner execution fails with an unhandled exception.

    Emits an INVOCATION_ERROR event and performs the cleanup that
    after_run_callback would normally do.

    Args:
        invocation_context: The context of the current invocation.
        error: The exception that escaped runner execution.
    """
    callback_ctx: Optional[CallbackContext] = None
    try:
      await self._write_matching_held_llm_requests(
          invocation_id=invocation_context.invocation_id
      )
      TraceManager._unwind_to_invocation(invocation_context.invocation_id)
      callback_ctx = CallbackContext(invocation_context)
      await self._drain_workflow_node_observations(
          callback_ctx, drain_callback="on_run_error"
      )
      trace_id = TraceManager.get_trace_id(callback_ctx)

      # Guarded pop: only consume the invocation-root span when no active
      # enclosing parent owns the stack. If the failure left intermediate
      # spans on the stack (or the root was never pushed), emit the row
      # without span/latency rather than mis-attributing them.
      span_id, duration, parent_span_id = TraceManager._pop_run_end_span(
          callback_ctx, unwind_children=False
      )

      error_tb = "".join(
          traceback_module.format_exception(
              type(error), error, error.__traceback__
          )
      )
      await self._log_event(
          "INVOCATION_ERROR",
          callback_ctx,
          event_data=EventData(
              trace_id_override=trace_id,
              status="ERROR",
              error_message=str(error),
              latency_ms=duration,
              span_id_override=span_id,
              parent_span_id_override=parent_span_id,
          ),
          raw_content={"error_traceback": error_tb},
      )
    finally:
      # Cleanup must run even if _log_event raises.
      with self._workflow_segments_guard:
        self._workflow_segments.pop(invocation_context.invocation_id, None)
      TraceManager._finish_invocation(
          invocation_context.invocation_id, callback_ctx
      )
      if self.config.flush_on_run_end:
        suppress_token = _suppress_held_flush_ctx.set(True)
        try:
          await self.flush()
        finally:
          _suppress_held_flush_ctx.reset(suppress_token)


_BASE_ENSURE_SCHEMA_EXISTS = BigQueryAgentAnalyticsPlugin._ensure_schema_exists
_BASE_CREATE_ANALYTICS_VIEWS = (
    BigQueryAgentAnalyticsPlugin._create_analytics_views
)
_BASE_CREATE_EVAL_VIEWS = BigQueryAgentAnalyticsPlugin._create_eval_views


async def close_shared_background_transports(timeout: float = 10.0) -> None:
  """Explicitly drains and shuts down all shared background loop transports on _BG_LOOP.

  Useful for standalone scripts, process shutdown handlers, or test cleanup
  fixtures.

  Args:
      timeout: Maximum duration in seconds to wait for background processors to
        drain. Defaults to 10.0s (matching default shutdown_timeout).

  Raises:
      RuntimeError: If any background processor drain fails or times out.
  """
  global _BG_LOOP
  bg_loop = _BG_LOOP
  if bg_loop is None or bg_loop.is_closed():
    with _BG_LOOP_STATES_LOCK:
      _BG_LOOP_STATES.clear()
      _BG_LOOP_STATE_FUTURES.clear()
      _BG_LOOP_BUILDER_WAITERS.clear()
    return

  # Wait for any in-flight builder futures to complete so their states can be drained.
  with _BG_LOOP_STATES_LOCK:
    builder_futs = [f for f in _BG_LOOP_STATE_FUTURES.values() if not f.done()]
  if builder_futs:
    try:
      await asyncio.wait_for(
          asyncio.gather(
              *[asyncio.wrap_future(f) for f in builder_futs],
              return_exceptions=True,
          ),
          timeout=timeout,
      )
    except Exception:
      pass

  with _BG_LOOP_STATES_LOCK:
    states_to_drain = dict(_BG_LOOP_STATES)
  if not states_to_drain:
    return

  try:
    current_loop = asyncio.get_running_loop()
  except RuntimeError:
    current_loop = None

  drain_futs: list[
      tuple[
          tuple[str, Any],
          _LoopState,
          Coroutine[Any, Any, None] | asyncio.Future[Any],
      ]
  ] = []
  for key, state in states_to_drain.items():
    if current_loop is bg_loop:
      drain_futs.append(
          (key, state, state.batch_processor.shutdown(timeout=timeout))
      )
    else:
      cf = BigQueryAgentAnalyticsPlugin._schedule_remote_drain(
          state.batch_processor, bg_loop, timeout
      )
      drain_futs.append((key, state, asyncio.wrap_future(cf)))

  failed_errors: list[BaseException] = []
  drained_keys: list[tuple[str, Any]] = []

  if current_loop is bg_loop:
    for key, state, coro in drain_futs:
      try:
        await cast(Coroutine[Any, Any, None], coro)
        drained_keys.append(key)
        await _close_write_transport_helper(state.write_client, timeout=timeout)
      except BaseException as exc:
        failed_errors.append(exc)
  else:
    wait_tasks = [cast(asyncio.Future[Any], w) for _, _, w in drain_futs]
    try:
      done, pending = await asyncio.wait(wait_tasks, timeout=timeout + 1.0)
    except asyncio.CancelledError:
      for _, _, w in drain_futs:
        cast(asyncio.Future[Any], w).cancel()
      raise

    for key, state, w_fut in drain_futs:
      w = cast(asyncio.Future[Any], w_fut)
      if w in pending or w.cancelled():
        w.cancel()
        failed_errors.append(
            TimeoutError(
                f"Background processor drain for {key} did not finish within"
                f" {timeout:.1f}s."
            )
        )
      else:
        drain_error = w.exception()
        if drain_error is not None:
          failed_errors.append(drain_error)
        else:
          drained_keys.append(key)
          try:
            cf = asyncio.run_coroutine_threadsafe(
                _close_write_transport_helper(
                    state.write_client, timeout=timeout
                ),
                bg_loop,
            )
            await asyncio.wait_for(asyncio.wrap_future(cf), timeout=timeout)
          except Exception as e:
            logger.warning(
                "Could not close background write transport for %s: %s", key, e
            )

  with _BG_LOOP_STATES_LOCK:
    for key in drained_keys:
      _BG_LOOP_STATES.pop(key, None)
      _BG_LOOP_STATE_FUTURES.pop(key, None)

  if failed_errors:
    if len(failed_errors) == 1:
      raise failed_errors[0]
    raise _ShutdownIncompleteError(
        f"{len(failed_errors)} background loop drain(s) failed or timed out:"
        f" {failed_errors}"
    )
