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

"""Callback contracts shared by the observability plugins.

The built-in observability plugins (``LoggingPlugin``, ``DebugLoggingPlugin``
and ``BigQueryAgentAnalyticsPlugin``) read the same callbacks, and each must
reach the same verdict on the same inputs:

* A tool result that reports a failure without raising, such as a
  ``ReflectAndRetryToolPlugin`` answer or an MCP ``CallToolResult`` with
  ``isError`` set, is a tool error. An application can classify its own tools'
  results with a ``ToolResultClassifier``.
* A call whose failure ``on_tool_error_callback`` recorded is not recorded
  again when a later plugin's answer to that failure reaches
  ``after_tool_callback`` as the call's result.
* An ``Event.error_code`` that is a model finish or block reason is a model
  termination, not a workflow node failure.

None of the tool result checks run code of the result, its keys or its
values, so a hostile or malformed result cannot raise into a callback or leak
its content into a log.
"""

from __future__ import annotations

import asyncio
import collections.abc
import contextvars
from dataclasses import dataclass
from dataclasses import fields as _dataclass_fields
from dataclasses import is_dataclass as _is_dataclass
import enum
import functools
import inspect
import logging
import re
import sys
from types import MappingProxyType
from typing import Any
from typing import Callable
from typing import Literal
from typing import Protocol
from typing import TYPE_CHECKING
import weakref

from google.genai import types

from ..utils._function_call_names import OAUTH_CREDENTIAL_STATE_PREFIX
from ..utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from ..utils._function_call_names import WORKFLOW_AUTH_INTERRUPT_PREFIX
from ._reflect_retry_utils import REFLECT_AND_RETRY_RESPONSE_TYPE

if TYPE_CHECKING:

  from ..events.event import Event
  from ..tools.base_tool import BaseTool
  from ..tools.tool_context import ToolContext

logger = logging.getLogger("google_adk." + __name__)

# The values an ``LlmResponse`` copies into ``Event.error_code`` when the
# model stops or is blocked. They report a model termination, not a node
# failure.
_LLM_RESPONSE_ERROR_CODES = frozenset(
    reason.value
    for reason_type in (types.FinishReason, types.BlockedReason)
    for reason in reason_type
)

_MCP_TOOL_ERROR_MESSAGE = "Tool returned an MCP result with isError=true."
_REFLECT_AND_RETRY_TOOL_ERROR_MESSAGE = (
    "Tool raised an error that ReflectAndRetryToolPlugin handled."
)
_CLASSIFIED_TOOL_ERROR_MESSAGE = (
    "tool_result_classifier classified the tool result as an error."
)
# MCP SDK 1.x defines CallToolResult in mcp.types. 2.x defines it in the
# mcp_types package, which mcp.types re-exports, so a program can hold one
# without having imported mcp.types.
_MCP_TYPES_MODULES = ("mcp.types", "mcp_types")
# The only entries of a tool result that the built-in rules read.
_RESULT_FIELD_NAMES = frozenset(
    {"response_type", "error_details", "error_type", "isError", "is_error"}
)


def _is_durable_node_error(event: Event) -> bool:
  """Returns whether an event reports that a workflow node failed.

  A partial event is not final. An ``error_code`` that is a model finish or
  block reason was copied from an ``LlmResponse`` and reports why the model
  stopped, so it is not a node failure either.
  """
  return (
      event.partial is not True
      and bool(event.error_code)
      and event.error_code not in _LLM_RESPONSE_ERROR_CODES
  )


def _imported_types(
    module_name: str, *type_names: str
) -> tuple[type[object], ...]:
  """Returns the named classes of a module the process has already imported.

  Looking the module up in ``sys.modules`` never imports it: ``toolbox_adk`` is
  an optional dependency, and importing a module the application does not use
  would slow down its first tool call. No tool can be an instance of a class
  whose module was never imported, so an empty result is still exact.

  Args:
      module_name: The module that defines the classes.
      *type_names: The names of the classes.

  Returns:
      The classes found, or an empty tuple if the module is not imported.
  """
  module = sys.modules.get(module_name)
  return tuple(
      candidate
      for name in type_names
      if isinstance(candidate := getattr(module, name, None), type)
  )


def _is_instance(value: Any, cls: type[Any]) -> bool:
  """Reports whether ``value`` is an instance of ``cls``, running no hooks.

  ``isinstance`` falls back to the value's ``__class__``, which the value can
  override to run code or raise. ``type.__subclasscheck__`` walks the MRO of
  the value's actual type instead, which only ``type`` maintains, so it runs
  no code of the value, its class or its metaclass, and cannot raise.
  """
  return type.__subclasscheck__(cls, type(value))


def _exact_str(value: Any) -> str | None:
  """Returns ``value`` as an exact ``str``, or None if it is not a string.

  A ``str`` subclass can override comparison and truth testing, so it is
  copied into a plain ``str`` with ``str.__str__``, which runs none of the
  subclass's own methods.
  """
  if _is_instance(value, str):
    return str.__str__(value)
  return None


def _instance_dict(obj: Any, cls: type[Any]) -> dict[str, Any] | None:
  """Returns the ``__dict__`` of ``obj``, an instance of ``cls``.

  It's read through the ``__dict__`` descriptor that ``cls`` inherits rather
  than through ``obj``, so a ``__getattribute__`` or a ``__dict__`` property
  defined by a subclass of ``cls`` cannot intercept the read.
  """
  for base in cls.__mro__:
    descriptor = base.__dict__.get("__dict__")
    if descriptor is not None:
      fields = descriptor.__get__(obj, type(obj))
      return fields if type(fields) is dict else None
  return None


def _mcp_model_fields(result: Any) -> dict[str, Any] | None:
  """Returns the fields of an MCP ``CallToolResult`` model, or None."""
  for module_name in _MCP_TYPES_MODULES:
    for model_type in _imported_types(module_name, "CallToolResult"):
      if _is_instance(result, model_type):
        return _instance_dict(result, model_type)
  return None


def _result_fields(result: Any) -> dict[str, Any]:
  """Returns the entries of a tool result that the built-in rules read.

  A dict result, or the fields of an MCP ``CallToolResult`` model, is scanned
  for the entries named in ``_RESULT_FIELD_NAMES`` whose key is an exact
  ``str``. Scanning, instead of looking keys up, never hashes or compares one
  of the result's own keys, so a key that collides with a wanted one and
  raises when compared is simply skipped. Any other result has no entries.

  No method of the result, of its keys or of its values runs here, and no
  entry is interpreted yet, so a malformed entry cannot hide another.
  """
  entries = result if _is_instance(result, dict) else _mcp_model_fields(result)
  if entries is None:
    return {}
  return {
      key: value
      for key, value in dict.items(entries)
      if type(key) is str and key in _RESULT_FIELD_NAMES
  }


def _retry_answer_error_message(fields: dict[str, Any]) -> str | None:
  """Returns the message of a ``ReflectAndRetryToolPlugin`` answer, or None.

  The answer, identified by its ``response_type``, means the tool raised and
  the retry plugin answered the error before the reading plugin's
  ``on_tool_error_callback`` saw it. Its ``error_details`` is ``str(error)``,
  the text ``on_tool_error_callback`` records for the same exception; an
  exception without a message leaves it empty, and the exception's type name
  is recorded instead.
  """
  if _exact_str(fields.get("response_type")) != REFLECT_AND_RETRY_RESPONSE_TYPE:
    return None
  for key in ("error_details", "error_type"):
    message = _exact_str(fields.get(key))
    if message:
      return message
  return _REFLECT_AND_RETRY_TOOL_ERROR_MESSAGE


def _mcp_error_message(fields: dict[str, Any]) -> str | None:
  """Returns the message of a result with an MCP error flag set, or None.

  The flag is the top-level ``isError`` (``is_error`` in MCP SDK 2.x) of any
  dict result, which covers an MCP ``CallToolResult`` dump, or of a
  ``CallToolResult`` model, and it must be exactly ``True``. The result's text
  is tool output, which a plugin's content controls may govern where an error
  message bypasses them, so the message is fixed.
  """
  if fields.get("isError") is True or fields.get("is_error") is True:
    return _MCP_TOOL_ERROR_MESSAGE
  return None


def _apply_rule(
    rule: Callable[[dict[str, Any]], str | None],
    fields: dict[str, Any],
    *,
    log: logging.Logger = logger,
) -> str | None:
  """Applies one built-in rule on its own.

  The rules read separate entries, so one that fails on its entry must not
  keep another from reporting its signal. The warning is constant, and is
  logged after the except block: inside it, a failing log handler would print
  the caught exception, which can carry the result.

  Args:
      rule: The rule to apply.
      fields: The entries ``_result_fields`` read from the result.
      log: The logger of the plugin that applies the rule.

  Returns:
      The rule's error message, or None if the rule found no error or failed.
  """
  try:
    return rule(fields)
  except Exception:  # pylint: disable=broad-except
    pass
  log.warning(
      "Built-in tool result rule %s failed; skipping it.", rule.__name__
  )
  return None


@dataclass(frozen=True)
class ToolResultClassification:
  """A ``tool_result_classifier`` verdict on a tool result.

  For example, to record a tool that reports failure in a ``status`` field:

  ```python
  def classify(*, tool, tool_args, tool_context, result):
    if isinstance(result, dict) and result.get("status") == "ERROR":
      return ToolResultClassification(status="ERROR", error_message="failed")
    return None  # Leave every other result to the built-in rule.

  config = BigQueryLoggerConfig(tool_result_classifier=classify)
  plugin = LoggingPlugin(tool_result_classifier=classify)
  ```

  Attributes:
      status: ``"ERROR"`` records the call as a tool error, for example a
        ``TOOL_ERROR`` row with status ``ERROR`` in
        ``BigQueryAgentAnalyticsPlugin``. ``"OK"`` records it as a completed
        call, even when the built-in MCP rule would have recorded a failure.
      error_message: The error message recorded for ``"ERROR"``, ignored for
        ``"OK"``. A fixed message is recorded when it is empty. A plugin's
        content controls, such as the ``content_formatter`` and
        ``payload_column_denylist`` of ``BigQueryAgentAnalyticsPlugin``, do not
        apply to it, so copy tool output into it only where storing that
        output is acceptable.

  Raises:
      ValueError: If ``status`` is not ``"OK"`` or ``"ERROR"``, or
        ``error_message`` is neither a ``str`` nor None.
  """

  status: Literal["OK", "ERROR"]
  error_message: str | None = None

  def __post_init__(self) -> None:
    if _exact_str(self.status) not in ("OK", "ERROR"):
      raise ValueError("status must be 'OK' or 'ERROR'.")
    if self.error_message is not None and not _is_instance(
        self.error_message, str
    ):
      raise ValueError("error_message must be a str or None.")


class ToolResultClassifier(Protocol):
  """The signature of a plugin's ``tool_result_classifier``.

  The classifier receives, by keyword, the arguments ``after_tool_callback``
  receives, and returns a ``ToolResultClassification``, or None to leave the
  result to the built-in rule. It must be synchronous, with a signature that
  ``inspect`` can read, and must not modify its arguments: the model and the
  agent use them next. It is not called for a ``ReflectAndRetryToolPlugin``
  answer, which is always recorded as the raised error it stands for.
  """

  def __call__(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
      result: Any,
  ) -> ToolResultClassification | None:
    ...


def _classification_error_message(classification: Any) -> str | None:
  """Returns the error message a ``tool_result_classifier`` verdict asks for.

  Only exact ``str`` values are compared or tested, so a verdict whose fields
  override comparison or truth testing cannot run code of its own here. Its
  validation can be bypassed, for example with ``object.__setattr__``, so the
  fields are checked again.

  Args:
      classification: A value the classifier returned, other than None.

  Returns:
      The error message to record, or None for status ``"OK"``.

  Raises:
      TypeError: If ``classification`` is not a ``ToolResultClassification``
        or its ``error_message`` is not a str or None.
      ValueError: If its status is not ``"OK"`` or ``"ERROR"``.
  """
  if not isinstance(classification, ToolResultClassification):
    raise TypeError("tool_result_classifier returned an unsupported value.")
  status = _exact_str(classification.status)
  if status == "OK":
    return None
  if status != "ERROR":
    raise ValueError("ToolResultClassification.status is not OK or ERROR.")
  message = classification.error_message
  if message is None:
    return _CLASSIFIED_TOOL_ERROR_MESSAGE
  text = _exact_str(message)
  if text is None:
    raise TypeError("ToolResultClassification.error_message is not a str.")
  return text or _CLASSIFIED_TOOL_ERROR_MESSAGE


def _retrieve_exception(future: asyncio.Future[Any]) -> None:
  """Marks the exception of a done future as retrieved.

  asyncio logs an exception that nobody retrieved, with its traceback, when
  the future is collected, and the exception of a future a classifier returns
  can carry the tool result.
  """
  if not future.cancelled():
    future.exception()


def _release_awaitable(awaitable: Any) -> None:
  """Releases an awaitable a classifier returned, without awaiting it.

  A coroutine, native or generator-based, is closed, so that Python does not
  warn it was never awaited. An asyncio future or task that is still pending
  is cancelled, so a task that has not started never runs, and the exception
  it ends with is retrieved, as is the exception of one already done. A task
  that ignores the cancellation and never ends is still reported by asyncio
  when it is destroyed. Any other awaitable only runs code when it is awaited,
  so it is left as it is, along with any future it wraps.
  """
  if inspect.iscoroutine(awaitable) or inspect.isgenerator(awaitable):
    awaitable.close()
  elif asyncio.isfuture(awaitable):
    if awaitable.done():
      _retrieve_exception(awaitable)
    else:
      awaitable.add_done_callback(_retrieve_exception)
      awaitable.cancel()


def _signature_without_annotations(function: Any) -> inspect.Signature:
  """Returns the signature of ``function`` without evaluating its annotations.

  From Python 3.14, annotations are evaluated only when they are read, so a
  function may annotate its parameters with names it imports only for type
  checking, and reading those annotations as values raises NameError. Only the
  parameters matter here, so on 3.14 the annotations are read as source
  strings, which evaluates none of them.
  """
  if sys.version_info >= (3, 14):
    import annotationlib  # pylint: disable=g-import-not-at-top

    return inspect.signature(
        function, annotation_format=annotationlib.Format.STRING
    )
  return inspect.signature(function)


def _validate_tool_result_classifier(classifier: Any) -> None:
  """Validates a plugin's ``tool_result_classifier``.

  The classifier runs synchronously inside ``after_tool_callback``, so an
  asynchronous one would only return a coroutine that is never awaited, or an
  async generator that is never iterated. Its signature is checked so that a
  classifier that could never be called as the plugin calls it fails here
  rather than on every tool call. The check binds the keyword arguments to the
  signature, so a callable whose signature takes any arguments, as ``**kwargs``
  does, passes it even if its body then rejects them; such a failure is handled
  at run time like any other.

  Raises:
      ValueError: If the classifier is not callable, is a coroutine or async
        generator function (or its ``__call__`` is, or that of the callable
        a ``functools.partial`` wraps), has no signature that ``inspect`` can
        read, or cannot take the keyword arguments ``tool``, ``tool_args``,
        ``tool_context`` and ``result``.
  """
  if classifier is None:
    return
  if not callable(classifier):
    raise ValueError(
        "tool_result_classifier must be callable, got"
        f" {type(classifier).__name__}."
    )
  # A functools.partial calls the callable it wraps, whose own __call__ may be
  # asynchronous even though the partial's is not.
  wrapped = classifier
  while isinstance(wrapped, functools.partial):
    wrapped = wrapped.func
  if any(
      inspect.iscoroutinefunction(function)
      or inspect.isasyncgenfunction(function)
      for function in (
          classifier,
          getattr(classifier, "__call__", None),
          getattr(wrapped, "__call__", None),
      )
  ):
    raise ValueError(
        "tool_result_classifier must be synchronous; after_tool_callback"
        " calls it without awaiting or iterating the result."
    )
  try:
    signature = _signature_without_annotations(classifier)
  except Exception as e:  # pylint: disable=broad-except
    raise ValueError(
        "tool_result_classifier must have a signature that inspect can read,"
        " so that the plugin can check it takes the keyword arguments tool,"
        " tool_args, tool_context and result. Wrap it in a function that"
        " does."
    ) from e
  try:
    signature.bind(tool=None, tool_args=None, tool_context=None, result=None)
  except TypeError as e:
    raise ValueError(
        "tool_result_classifier must accept the keyword arguments tool,"
        " tool_args, tool_context and result."
    ) from e


def _classify_tool_result_error(
    *,
    tool: BaseTool,
    tool_args: dict[str, Any],
    tool_context: ToolContext,
    result: Any,
    tool_result_classifier: ToolResultClassifier | None = None,
    log: logging.Logger = logger,
) -> str | None:
  """Returns the error message for a tool result that reports a failure.

  Three checks run in turn, each on the entries ``_result_fields`` reads
  without running any of the result's own code:

  1. A ``ReflectAndRetryToolPlugin`` answer is a raised error, recorded as a
     tool error before the classifier runs: with the reading plugin registered
     first, its ``on_tool_error_callback`` records the same error without
     consulting the classifier, so neither plugin order lets a classifier hide
     it.
  2. ``tool_result_classifier``. Its verdict is read inside the ``Exception``
     boundary that surrounds the call, so a classifier that raises or returns
     anything but a readable ``ToolResultClassification`` or None is skipped,
     and the warning names only the tool: the exception, its traceback and the
     returned value can all carry the result. A returned awaitable is ignored
     too, once ``_release_awaitable`` has closed it if it is a coroutine, or
     cancelled it and retrieved its exception if it is an asyncio future or
     task, so that Python does not warn about the coroutine and asyncio does
     not later log an exception the future or task holds. A ``BaseException``
     that is not an ``Exception``, such as a cancellation,
     ``KeyboardInterrupt`` or ``SystemExit``, propagates, because absorbing it
     would keep a task or the process from stopping.
  3. A result whose top-level ``isError`` or ``is_error`` is exactly ``True``:
     any dict, which covers an MCP ``CallToolResult`` dump, or an MCP
     ``CallToolResult`` model.

  Any other result succeeded, including one that merely has an
  ``error_details`` key. The tools' own ``_detect_error_in_response`` hooks,
  which set the OpenTelemetry ``error.type``, are not consulted: several flag
  any dict with a truthy ``error`` key, which a function tool may also return
  as data.

  An exception that escapes, which none of the checks lets through, is left
  to the calling plugin's own boundary.

  Args:
      tool: The tool that produced the result.
      tool_args: The arguments passed to the tool.
      tool_context: The tool context.
      result: The result the model receives.
      tool_result_classifier: The plugin's classifier, if it has one.
      log: The logger of the calling plugin, which the warnings go to.

  Returns:
      The error message to record, or None to record the result as a
      completed call.
  """
  fields = _result_fields(result)
  retry_answer_message = _apply_rule(
      _retry_answer_error_message, fields, log=log
  )
  if retry_answer_message is not None:
    return retry_answer_message
  if tool_result_classifier is not None:
    classifier_failed = False
    try:
      classification = tool_result_classifier(
          tool=tool,
          tool_args=tool_args,
          tool_context=tool_context,
          result=result,
      )
      if inspect.isawaitable(classification):
        _release_awaitable(classification)
        log.warning(
            "tool_result_classifier returned an awaitable for tool %s; it"
            " must be synchronous. Applying the built-in rule instead.",
            tool.name,
        )
      elif classification is not None:
        return _classification_error_message(classification)
    except Exception:  # pylint: disable=broad-except
      classifier_failed = True
    # Logged after the except block: inside it, a failing log handler would
    # print the caught exception, which can carry the result.
    if classifier_failed:
      log.warning(
          "tool_result_classifier failed or returned an unusable verdict for"
          " tool %s; applying the built-in rule instead.",
          tool.name,
      )
  return _apply_rule(_mcp_error_message, fields, log=log)


# For each plugin instance, keyed by id(), the tool call whose failure its
# on_tool_error_callback recorded last. When a plugin registered after it
# answers that error (ReflectAndRetryToolPlugin, for example), the answer
# reaches after_tool_callback as the call's result, and that callback must not
# record the failure again. The key keeps two plugins in one runner from
# consuming each other's entry: one registered after the answering plugin
# never saw the error and must still record the answer. The mapping is replaced
# rather than mutated, so a sibling task holding a copy of this context never
# sees the change. The references are weak, so a call that ends without
# after_tool_callback does not keep its context alive.
_tool_errors_recorded_ctx: contextvars.ContextVar[
    collections.abc.Mapping[int, weakref.ref[object]]
] = contextvars.ContextVar(
    "_adk_tool_errors_recorded", default=MappingProxyType({})
)


def _mark_tool_error_recorded(plugin: object, tool_context: object) -> None:
  """Marks that ``plugin`` recorded the failure of this tool call.

  Called from ``on_tool_error_callback`` once nothing that can fail remains
  between the mark and the record, because ``after_tool_callback`` skips a
  marked call.

  Args:
      plugin: The plugin that recorded the failure.
      tool_context: The context of the failed call.
  """
  try:
    recorded_call = weakref.ref(tool_context)
  except TypeError:
    # No ADK flow passes a context that cannot take a weak reference. Such a
    # call goes unmarked: a later plugin's answer to this error may then be
    # recorded again, but the error's own record is not lost.
    return
  _tool_errors_recorded_ctx.set({
      **_tool_errors_recorded_ctx.get(),
      id(plugin): recorded_call,
  })


def _pop_tool_error_recorded(plugin: object, tool_context: object) -> bool:
  """Reports, and forgets, whether ``plugin`` recorded this call's failure.

  ``after_tool_callback`` calls it first: when it returns True, the result is
  the answer a later plugin gave to an error that ``on_tool_error_callback``
  already recorded, and the call must not be recorded again.

  Args:
      plugin: The plugin whose ``after_tool_callback`` runs.
      tool_context: The context of the call.

  Returns:
      Whether ``plugin`` marked this call with ``_mark_tool_error_recorded``.
  """
  recorded = _tool_errors_recorded_ctx.get()
  recorded_call = recorded.get(id(plugin))
  if recorded_call is None or recorded_call() is not tool_context:
    return False
  _tool_errors_recorded_ctx.set(
      {key: call for key, call in recorded.items() if key != id(plugin)}
  )
  return True


REDACTED = "[REDACTED]"

# Bounds credential walks, which are otherwise unterminated on self-referential
# objects. Deeper than any credential model nests.
MAX_CREDENTIAL_WALK_DEPTH = 20
_MAX_CREDENTIAL_WALK_NODES = 10_000

# Session state keys are namespaced by scope. The scope says nothing about
# whether the value is a secret, so it is stripped before matching; otherwise
# `api_key` is redacted while `user:api_key` is written out.
_STATE_PREFIXES = ("app:", "user:")

# ADK stores exchanged OAuth/auth credentials under `temp:` and
# `adk_oauth_credential:` state keys.
_SENSITIVE_STATE_PREFIXES = ("temp:", OAUTH_CREDENTIAL_STATE_PREFIX)

# Models that exist to carry a secret; an instance is replaced wholesale rather
# than dumped field by field.
_CREDENTIAL_MODEL_NAMES = (
    "AuthCredential",
    "HttpAuth",
    "HttpCredentials",
    "OAuth2Auth",
    "ServiceAccount",
    "ServiceAccountCredential",
)
_SAFE_CREDENTIAL_RESPONSE_KEYS = frozenset({
    "auth_scheme",
    "authScheme",
    "auth_type",
    "authType",
    "credential_key",
    "credentialKey",
})

# Mapping keys whose value is a secret, for credentials that reach the plugins
# as plain dicts rather than as models: session state rehydrated from a session
# service, OpenAPI tool auth state, OAuth2 authorization-code/PKCE fields, and
# HTTP auth/cookie headers.
SENSITIVE_KEYS = frozenset({
    "access_token",
    "additional_headers",
    "api_key",
    "auth_code",
    "auth_response_uri",
    "authorization",
    "client_secret",
    "code_verifier",
    "cookie",
    "cookies",
    "exchanged_auth_credential",
    "google_access_id",
    "id_token",
    "password",
    "private_key",
    "private_key_id",
    "proxy_authorization",
    "raw_auth_credential",
    "refresh_token",
    "secret",
    "set_cookie",
    "sig",
    "signature",
    "token",
    "x_amz_credential",
    "x_amz_signature",
    "x_api_key",
    "x_goog_credential",
    "x_goog_security_token",
    "x_goog_signature",
})
_UNSEPARATED_SENSITIVE_KEYS = frozenset(
    key.replace("_", "") for key in SENSITIVE_KEYS
)

# Substrings that name a secret wherever they sit in a key, covering spellings
# the exact set above cannot enumerate (`openai_api_key`, `secret_key`,
# `service_account_credentials`).
SENSITIVE_SUBSTRINGS = (
    "api_key",
    "credentials",
    "passwd",
    "password",
    "private_key",
    "secret",
)

# Keys ending in one of these name a secret (`bearer_token`, `session_cookie`).
# Matched as a suffix rather than a substring so usage counters
# (`prompt_token_count` and siblings) keep their values.
SENSITIVE_SUFFIXES = ("_cookie", "_cookies", "_token")

# Splits a camel-cased key so `apiKey` and `XApiKey` normalize to `api_key`.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NAMESPACED_IDENTIFIER_KEY_RE = re.compile(
    r"[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.-]+)*"
)

# Only an armored private key block is matched in free text: it is unambiguous
# where a general secret scan would be slow and blank ordinary prose. Only the
# block itself is replaced, and a truncated block whose footer never arrives is
# redacted to `\Z` rather than left in place.
_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY( BLOCK)?-----"
    r".*?"
    r"(-----END [A-Z0-9 ]*PRIVATE KEY( BLOCK)?-----|\Z)",
    re.DOTALL,
)


def is_credential_model(value: Any) -> bool:
  """Returns whether ``value`` is an ADK credential model instance."""
  return any(
      _is_instance(value, cls)
      for cls in _imported_types(
          "google.adk.auth.auth_credential", *_CREDENTIAL_MODEL_NAMES
      )
  )


def _computed_field_names(obj: Any) -> tuple[str, ...]:
  """Returns Pydantic ``@computed_field`` names declared on ``type(obj)``."""
  decorators = getattr(type(obj), "__pydantic_decorators__", None)
  if decorators is None:
    return ()
  return tuple(getattr(decorators, "computed_fields", ()))


def model_items(model: Any) -> list[tuple[str, Any]]:
  """Returns ``(name, value)`` pairs held by a Pydantic model or dataclass."""
  model_type = type(model)
  model_fields = getattr(model_type, "__pydantic_fields__", None)
  if model_fields is None:
    model_fields = getattr(model_type, "model_fields", {})
  if _is_dataclass(model) and not isinstance(model, type):
    raw_items = [
        (f.name, getattr(model, f.name)) for f in _dataclass_fields(model)
    ]
  else:
    raw_items = [
        *model.__dict__.items(),
        *(model.__pydantic_extra__ or {}).items(),
    ]
  items: list[tuple[str, Any]] = [
      (name, val)
      for name, val in raw_items
      if not (name in model_fields and model_fields[name].exclude)
  ]
  for name in _computed_field_names(model):
    try:
      items.append((name, getattr(model, name)))
    except Exception:  # pylint: disable=broad-except
      items.append((name, REDACTED))
  return items


def holds_credential(
    obj: Any,
    depth: int = 0,
    *,
    max_depth: int = MAX_CREDENTIAL_WALK_DEPTH,
    max_nodes: int = _MAX_CREDENTIAL_WALK_NODES,
    fail_closed_on_depth: bool = False,
    budget: list[int] | None = None,
    safe_min_depth: dict[int, tuple[int, Any]] | None = None,
) -> bool:
  """Returns whether an ADK credential model is reachable from ``obj``.

  Inspects Pydantic ``exclude=True`` fields and ``@computed_field`` properties
  as well as regular fields so custom serializers emitting excluded fields
  cannot bypass redaction.

  Args:
    obj: The Python value to inspect.
    depth: Starting nesting depth for the walk.
    max_depth: Maximum container nesting depth before stopping.
    max_nodes: Maximum nodes to visit when ``budget`` is omitted.
    fail_closed_on_depth: Value returned when traversal exceeds ``max_depth``.
      Exhausting the node budget always fails closed (returns ``True``).
    budget: Optional shared single-element mutable node budget ``[remaining]``
      decremented in place across calls.
    safe_min_depth: Optional shared cache mapping ``id(container)`` to
      ``(depth, container)`` for containers previously proven credential-free.

  Returns:
    ``True`` if an ADK credential model is reachable, if the node budget is
    exhausted, or if ``max_depth`` is exceeded with
    ``fail_closed_on_depth=True``; otherwise ``False``.
  """
  active: set[int] = set()
  # Maps id(container) -> (shallowest depth fully explored as safe, ref).
  # Keeping the reference prevents Python from reusing an id mid-walk, and
  # comparing depths avoids skipping a shared object pruned at max_depth that
  # is later reached shallower. Entries are staged locally and merged into a
  # shared cache only when the whole call returns False, so a node that saw an
  # active cyclic ancestor later found to hold a credential never taints it.
  local_safe: dict[int, tuple[int, Any]] = {}
  remaining = budget if budget is not None else [max_nodes]
  base_model_types = _imported_types("pydantic", "BaseModel")

  def _walk(cur: Any, cur_depth: int) -> bool:
    if cur_depth > max_depth:
      return fail_closed_on_depth
    if is_credential_model(cur):
      return True
    if remaining[0] <= 0:
      return True
    remaining[0] -= 1
    if cur is None or isinstance(
        cur, (str, int, float, bool, bytes, bytearray, memoryview, range)
    ):
      return False

    is_model = any(_is_instance(cur, cls) for cls in base_model_types)
    is_dc = not is_model and _is_dataclass(cur) and not isinstance(cur, type)
    is_mapping = (
        not is_model and not is_dc and isinstance(cur, collections.abc.Mapping)
    )
    is_seq = (
        not is_model
        and not is_dc
        and not is_mapping
        and isinstance(cur, (collections.abc.Sequence, collections.abc.Set))
        and not isinstance(cur, (str, bytes, bytearray, memoryview, range))
    )
    if not (is_model or is_dc or is_mapping or is_seq):
      return False

    obj_id = id(cur)
    if obj_id in active:
      return False
    prev = safe_min_depth.get(obj_id) if safe_min_depth is not None else None
    if prev is not None and prev[0] <= cur_depth:
      return False
    prev_local = local_safe.get(obj_id)
    if prev_local is not None and prev_local[0] <= cur_depth:
      return False

    active.add(obj_id)
    child_depth = cur_depth + 1
    try:
      if is_model:
        for _, val in [
            *cur.__dict__.items(),
            *(cur.__pydantic_extra__ or {}).items(),
        ]:
          if _walk(val, child_depth):
            return True
        for name in _computed_field_names(cur):
          try:
            val = getattr(cur, name)
          except Exception:  # pylint: disable=broad-except
            return True
          if _walk(val, child_depth):
            return True
      elif is_dc:
        for f in _dataclass_fields(cur):
          if _walk(getattr(cur, f.name), child_depth):
            return True
        for name in _computed_field_names(cur):
          try:
            val = getattr(cur, name)
          except Exception:  # pylint: disable=broad-except
            return True
          if _walk(val, child_depth):
            return True
      elif is_mapping:
        for child in cur.values():
          if _walk(child, child_depth):
            return True
      else:
        for child in cur:
          if _walk(child, child_depth):
            return True
    finally:
      active.discard(obj_id)
    local_safe[obj_id] = (0 if fail_closed_on_depth else cur_depth, cur)
    return False

  result = _walk(obj, depth)
  if not result and safe_min_depth is not None:
    for cached_id, entry in local_safe.items():
      existing = safe_min_depth.get(cached_id)
      if existing is None or entry[0] < existing[0]:
        safe_min_depth[cached_id] = entry
  return result


@dataclass(frozen=True)
class _ModelFieldMeta:
  infos: dict[str, Any]
  computed_names: set[str]
  use_alias: bool
  has_model_serializer: bool
  has_field_serializer: bool
  serialized_fields: set[str]
  has_wildcard_field_serializer: bool
  has_extra_serializer: bool


_CUSTOM_SERIALIZER_TYPES = frozenset({"function-plain", "function-wrap"})
_NON_SCHEMA_KEYS = frozenset({
    "metadata",
    "default",
    "config",
    "custom_error_context",
    "expected",
    "members",
    "definitions",
})
_MODEL_FIELD_META_CACHE: weakref.WeakKeyDictionary[
    type[Any], tuple[Any, _ModelFieldMeta]
] = weakref.WeakKeyDictionary()


def _schema_has_custom_serializer(
    schema: Any,
    defs: collections.abc.Mapping[str, Any],
) -> bool:
  """Returns whether a function serializer is reachable from ``schema``."""
  seen_ids: set[int] = set()
  stack: list[Any] = [schema]
  while stack:
    cur = stack.pop()
    if isinstance(cur, (list, tuple)):
      stack.extend(cur)
      continue
    if not isinstance(cur, collections.abc.Mapping):
      continue
    cur_id = id(cur)
    if cur_id in seen_ids:
      continue
    seen_ids.add(cur_id)
    serialization = cur.get("serialization")
    if (
        isinstance(serialization, collections.abc.Mapping)
        and serialization.get("type") in _CUSTOM_SERIALIZER_TYPES
    ):
      return True
    if cur.get("type") == "definition-ref":
      ref = cur.get("schema_ref")
      if isinstance(ref, str) and ref in defs:
        stack.append(defs[ref])
      continue
    for key, val in cur.items():
      if key in _NON_SCHEMA_KEYS:
        continue
      if key in ("fields", "choices") and isinstance(
          val, collections.abc.Mapping
      ):
        stack.extend(val.values())
      else:
        stack.append(val)
  return False


def _core_schema_serializers(
    core_schema: Any,
) -> tuple[bool, set[str], bool]:
  """Extracts model, per-field, and extra serializer flags from a schema."""
  if not isinstance(core_schema, collections.abc.Mapping):
    return False, set(), False
  defs: dict[str, collections.abc.Mapping[str, Any]] = {}
  cur: Any = core_schema
  has_model_serializer = False
  while isinstance(cur, collections.abc.Mapping):
    serialization = cur.get("serialization")
    if (
        isinstance(serialization, collections.abc.Mapping)
        and serialization.get("type") in _CUSTOM_SERIALIZER_TYPES
    ):
      has_model_serializer = True
    cur_type = cur.get("type")
    if cur_type == "definitions":
      for d in cur.get("definitions") or ():
        if isinstance(d, collections.abc.Mapping) and isinstance(
            d.get("ref"), str
        ):
          defs[d["ref"]] = d
      cur = cur.get("schema")
      continue
    if cur_type == "definition-ref":
      ref = cur.get("schema_ref")
      cur = defs.get(ref) if isinstance(ref, str) else None
      continue
    if cur_type in ("model", "dataclass"):
      break
    cur = cur.get("schema")

  if not isinstance(cur, collections.abc.Mapping):
    return has_model_serializer, set(), False

  serialized_fields: set[str] = set()
  has_extra_serializer = False
  inner = cur.get("schema")
  if cur.get("root_model"):
    if _schema_has_custom_serializer(inner, defs):
      serialized_fields.add("root")
    return has_model_serializer, serialized_fields, False

  if isinstance(inner, collections.abc.Mapping):
    inner_type = inner.get("type")
    if inner_type == "model-fields":
      for name, fschema in (inner.get("fields") or {}).items():
        if _schema_has_custom_serializer(fschema, defs):
          serialized_fields.add(name)
      if _schema_has_custom_serializer(inner.get("extras_schema"), defs):
        has_extra_serializer = True
    elif inner_type == "dataclass-args":
      for fschema in inner.get("fields") or ():
        if (
            isinstance(fschema, collections.abc.Mapping)
            and isinstance(fschema.get("name"), str)
            and _schema_has_custom_serializer(fschema, defs)
        ):
          serialized_fields.add(fschema["name"])
    for cf in inner.get("computed_fields") or ():
      if (
          isinstance(cf, collections.abc.Mapping)
          and isinstance(cf.get("property_name"), str)
          and _schema_has_custom_serializer(cf.get("return_schema"), defs)
      ):
        serialized_fields.add(cf["property_name"])
  return has_model_serializer, serialized_fields, has_extra_serializer


def _model_field_infos(model: Any) -> _ModelFieldMeta:
  """Returns field metadata, computed names, alias, and serializer flags."""
  model_type = type(model)
  core_schema = getattr(model_type, "__pydantic_core_schema__", None)
  cached = _MODEL_FIELD_META_CACHE.get(model_type)
  if cached is not None and cached[0] is core_schema:
    return cached[1]

  pydantic_fields = getattr(model_type, "__pydantic_fields__", None)
  if pydantic_fields is None:
    pydantic_fields = getattr(model_type, "model_fields", None)
  if pydantic_fields is not None:
    infos: dict[str, Any] = dict(pydantic_fields)
  else:
    infos = {f.name: None for f in _dataclass_fields(model)}
  computed_names: set[str] = set()
  decorators = getattr(model_type, "__pydantic_decorators__", None)
  has_field_serializer = False
  has_wildcard_field_serializer = False
  if decorators is not None:
    for name, dec in getattr(decorators, "computed_fields", {}).items():
      infos[name] = dec.info
      computed_names.add(name)
    field_serializers = getattr(decorators, "field_serializers", None)
    if field_serializers:
      has_field_serializer = True
      for dec in field_serializers.values():
        if "*" in getattr(getattr(dec, "info", None), "fields", ()):
          has_wildcard_field_serializer = True
          break
  has_model_serializer, serialized_fields, has_extra_serializer = (
      _core_schema_serializers(core_schema)
  )
  config = getattr(model_type, "model_config", None)
  if config is None:
    config = getattr(model_type, "__pydantic_config__", None)
  use_alias = bool(config and config.get("serialize_by_alias"))
  meta = _ModelFieldMeta(
      infos=infos,
      computed_names=computed_names,
      use_alias=use_alias,
      has_model_serializer=has_model_serializer,
      has_field_serializer=has_field_serializer,
      serialized_fields=serialized_fields,
      has_wildcard_field_serializer=has_wildcard_field_serializer,
      has_extra_serializer=has_extra_serializer,
  )
  _MODEL_FIELD_META_CACHE[model_type] = (core_schema, meta)
  return meta


def _json_dict_key(key: Any) -> str | None:
  """Returns the JSON-mode string key Pydantic produces for a non-str key."""
  if isinstance(key, bool):
    return "true" if key else "false"
  if isinstance(key, enum.Enum):
    val = key.value
    if isinstance(val, str):
      return str.__str__(val)
    return _json_dict_key(val)
  if isinstance(key, int):
    return int.__str__(key)
  if isinstance(key, float):
    return float.__str__(key)
  if key is None:
    return "None"
  return None


def mask_credential_values(
    value: Any,
    dumped: Any,
    *,
    max_depth: int,
    max_nodes: int = _MAX_CREDENTIAL_WALK_NODES,
    seen: set[int] | None = None,
    budget: list[int] | None = None,
) -> tuple[Any, bool]:
  """Masks ADK credential models in ``dumped`` while keeping serializers.

  Walks the live ``value`` alongside its ``model_dump`` result so nested
  credential models are replaced with ``REDACTED`` without bypassing Pydantic
  field/model serializers or computed fields on sibling values.

  Args:
    value: The live Python value passed to ``model_dump``.
    dumped: The serialized output produced by ``model_dump``.
    max_depth: Maximum container nesting depth to walk before failing closed.
    max_nodes: Maximum number of nodes to visit when ``budget`` is omitted.
    seen: Optional ancestor container IDs already active in the caller's walk.
    budget: Optional shared single-element mutable node budget ``[remaining]``
      decremented in place across this walk and nested ``holds_credential``
      checks.

  Returns:
    A ``(masked_value, truncated)`` tuple where ``truncated`` is true only when
    a depth or node-budget sentinel replaced payload data.
  """
  active: set[int] = set(seen) if seen is not None else set()
  active.discard(id(value))
  remaining = budget if budget is not None else [max_nodes]
  safe_min_depth: dict[int, tuple[int, Any]] = {}
  root_holds_cred: list[bool | None] = [None]
  base_model_types = _imported_types("pydantic", "BaseModel")
  root_model_types = _imported_types("pydantic", "RootModel")

  def _value_holds_cred(cur: Any, cur_depth: int) -> bool:
    return holds_credential(
        cur,
        depth=cur_depth,
        max_depth=max_depth,
        fail_closed_on_depth=True,
        budget=remaining,
        safe_min_depth=safe_min_depth,
    )

  def _root_holds_cred() -> bool:
    if root_holds_cred[0] is None:
      root_holds_cred[0] = _value_holds_cred(value, 0)
    return bool(root_holds_cred[0])

  def _is_primitive(val: Any) -> bool:
    return val is None or isinstance(
        val, (str, int, float, bool, bytes, bytearray, memoryview)
    )

  def _is_container(val: Any) -> bool:
    return isinstance(
        val,
        (
            collections.abc.Mapping,
            collections.abc.Sequence,
            collections.abc.Set,
        ),
    ) and not isinstance(val, (str, bytes, bytearray, memoryview, range))

  def _is_primitive_collection(val: Any) -> bool:
    if not isinstance(val, (list, tuple, set, frozenset)):
      return False
    if len(val) > remaining[0]:
      return False
    for item in val:
      remaining[0] -= 1
      if not _is_primitive(item):
        return False
    return True

  def _mask_unaligned(
      cur: Any, cur_dumped: Any, cur_depth: int, *, check_cur: bool = True
  ) -> tuple[Any, bool]:
    if check_cur and _value_holds_cred(cur, cur_depth):
      return REDACTED, False
    if (
        _is_container(cur_dumped)
        and not _is_primitive_collection(cur_dumped)
        and _root_holds_cred()
    ):
      return REDACTED, False
    return cur_dumped, False

  def _walk(
      cur: Any,
      cur_dumped: Any,
      cur_depth: int,
      *,
      under_serializer: bool = False,
  ) -> tuple[Any, bool]:
    if is_credential_model(cur):
      return REDACTED, False
    if remaining[0] <= 0:
      return "[SANITIZE_BUDGET_EXCEEDED]", True
    remaining[0] -= 1
    if cur is None or isinstance(
        cur, (str, int, float, bool, bytes, bytearray, memoryview, range)
    ):
      return _mask_unaligned(cur, cur_dumped, cur_depth, check_cur=False)
    if cur_depth > max_depth:
      return "[MAX_DEPTH_EXCEEDED]", True

    is_root = any(_is_instance(cur, cls) for cls in root_model_types)
    is_model = is_root or any(
        _is_instance(cur, cls) for cls in base_model_types
    )
    is_dc = not is_model and _is_dataclass(cur) and not isinstance(cur, type)
    is_mapping = (
        not is_model and not is_dc and isinstance(cur, collections.abc.Mapping)
    )
    is_seq = (
        not is_model
        and not is_dc
        and not is_mapping
        and isinstance(cur, collections.abc.Sequence)
        and not isinstance(cur, (str, bytes, bytearray, memoryview, range))
    )
    is_set = (
        not is_model
        and not is_dc
        and not is_mapping
        and not is_seq
        and isinstance(cur, collections.abc.Set)
    )
    if not (is_model or is_dc or is_mapping or is_seq or is_set):
      return _mask_unaligned(cur, cur_dumped, cur_depth, check_cur=False)

    obj_id = id(cur)
    if obj_id in active:
      return "[CIRCULAR_REFERENCE]", False
    active.add(obj_id)
    try:
      if is_root:
        meta = _model_field_infos(cur)
        return _walk(
            cur.root,
            cur_dumped,
            cur_depth + 1,
            under_serializer=(
                under_serializer
                or meta.has_model_serializer
                or meta.has_wildcard_field_serializer
                or "root" in meta.serialized_fields
            ),
        )

      if is_model or is_dc:
        if not isinstance(cur_dumped, dict):
          return _mask_unaligned(cur, cur_dumped, cur_depth)
        meta = _model_field_infos(cur)
        masked = dict(cur_dumped)
        matched: set[Any] = set()
        unmatched_names: list[str] = []
        truncated = False
        primary_keys: dict[str, Any] = {}
        alt_keys: dict[str, Any] = {}
        for name, info in meta.infos.items():
          alias = None
          if info is not None:
            alias = getattr(info, "serialization_alias", None) or getattr(
                info, "alias", None
            )
          if meta.use_alias and alias is not None:
            primary_keys[name] = alias if isinstance(alias, str) else None
            alt_keys[name] = name
          else:
            primary_keys[name] = name
            alt_keys[name] = alias if isinstance(alias, str) else None
        all_primary = {k for k in primary_keys.values() if k is not None}

        for name in meta.infos:
          if remaining[0] <= 0:
            return "[SANITIZE_BUDGET_EXCEEDED]", True
          key = primary_keys[name]
          if key is None or key not in masked:
            alt = alt_keys[name]
            if (
                meta.has_model_serializer
                and alt is not None
                and alt in masked
                and alt not in all_primary
            ):
              key = alt
            else:
              key = None
          if key is not None:
            matched.add(key)
            if name in meta.computed_names:
              try:
                field_val = getattr(cur, name)
              except Exception:  # pylint: disable=broad-except
                masked[key] = REDACTED
                continue
            elif is_model:
              field_val = cur.__dict__.get(name)
            else:
              field_val = getattr(cur, name, None)
            child_under_ser = (
                under_serializer
                or meta.has_model_serializer
                or meta.has_wildcard_field_serializer
                or name in meta.serialized_fields
            )
            val_masked, val_trunc = _walk(
                field_val,
                masked[key],
                cur_depth + 1,
                under_serializer=child_under_ser,
            )
            masked[key] = val_masked
            truncated = truncated or val_trunc
          else:
            unmatched_names.append(name)

        unmatched_extras: list[Any] = []
        extras = getattr(cur, "__pydantic_extra__", None) or {}
        extra_under_ser = (
            under_serializer
            or meta.has_model_serializer
            or meta.has_wildcard_field_serializer
            or meta.has_extra_serializer
        )
        for extra_key, extra_val in extras.items():
          if remaining[0] <= 0:
            return "[SANITIZE_BUDGET_EXCEEDED]", True
          if extra_key in masked:
            matched.add(extra_key)
            val_masked, val_trunc = _walk(
                extra_val,
                masked[extra_key],
                cur_depth + 1,
                under_serializer=extra_under_ser,
            )
            masked[extra_key] = val_masked
            truncated = truncated or val_trunc
          else:
            unmatched_extras.append(extra_val)

        skip_excluded = (
            not meta.has_model_serializer
            and not meta.has_field_serializer
            and not meta.computed_names
            and not under_serializer
        )
        for name in unmatched_names:
          if remaining[0] <= 0:
            return "[SANITIZE_BUDGET_EXCEEDED]", True
          info = meta.infos.get(name)
          if (
              skip_excluded
              and info is not None
              and getattr(info, "exclude", False)
          ):
            continue
          if name in meta.computed_names:
            try:
              val = getattr(cur, name)
            except Exception:  # pylint: disable=broad-except
              return REDACTED, False
          elif is_model:
            if name not in cur.__dict__:
              continue
            val = cur.__dict__[name]
          else:
            if not hasattr(cur, name):
              continue
            val = getattr(cur, name)
          if _value_holds_cred(val, cur_depth + 1):
            return REDACTED, False
        for extra_val in unmatched_extras:
          if remaining[0] <= 0:
            return "[SANITIZE_BUDGET_EXCEEDED]", True
          if _value_holds_cred(extra_val, cur_depth + 1):
            return REDACTED, False
        if len(matched) < len(masked):
          if remaining[0] <= 0:
            return "[SANITIZE_BUDGET_EXCEEDED]", True
          if _root_holds_cred():
            return REDACTED, False
        return masked, truncated

      if is_mapping:
        if not isinstance(cur_dumped, collections.abc.Mapping):
          return _mask_unaligned(cur, cur_dumped, cur_depth)
        masked = dict(cur_dumped)
        if not masked:
          return masked, False
        matched = set()
        unmatched_vals: list[Any] = []
        unmatched_non_str_vals: list[Any] = []
        truncated = False
        has_container_val = False
        for k, v in cur.items():
          if remaining[0] <= 0:
            return "[SANITIZE_BUDGET_EXCEEDED]", True
          dk = k if k in masked else None
          if dk is None and not isinstance(k, str):
            json_k = _json_dict_key(k)
            if json_k is not None and json_k in masked:
              dk = json_k
          if dk is not None:
            if dk in matched:
              if _value_holds_cred(v, cur_depth + 1):
                masked[dk] = REDACTED
              continue
            matched.add(dk)
            val_masked, val_trunc = _walk(
                v, masked[dk], cur_depth + 1, under_serializer=under_serializer
            )
            masked[dk] = val_masked
            truncated = truncated or val_trunc
            if _is_container(val_masked):
              has_container_val = True
          else:
            remaining[0] -= 1
            if not isinstance(k, str):
              unmatched_non_str_vals.append(v)
            else:
              unmatched_vals.append(v)
        if len(matched) < len(masked):
          if remaining[0] <= 0:
            return "[SANITIZE_BUDGET_EXCEEDED]", True
          if _root_holds_cred():
            return REDACTED, False
        else:
          vals_to_check = (
              [*unmatched_non_str_vals, *unmatched_vals]
              if has_container_val
              else unmatched_non_str_vals
          )
          for v in vals_to_check:
            if remaining[0] <= 0:
              return "[SANITIZE_BUDGET_EXCEEDED]", True
            if _value_holds_cred(v, cur_depth + 1):
              return REDACTED, False
        return masked, truncated

      if is_seq:
        if isinstance(cur_dumped, (list, tuple)) and len(cur) == len(
            cur_dumped
        ):
          truncated = False
          out: list[Any] = []
          for item, dumped_item in zip(cur, cur_dumped):
            if remaining[0] <= 0:
              out.append("[SANITIZE_BUDGET_EXCEEDED]")
              truncated = True
              break
            item_masked, item_trunc = _walk(
                item,
                dumped_item,
                cur_depth + 1,
                under_serializer=under_serializer,
            )
            out.append(item_masked)
            truncated = truncated or item_trunc
          # pylint: disable=unidiomatic-typecheck
          return (
              (tuple(out) if type(cur_dumped) is tuple else out),
              truncated,
          )
          # pylint: enable=unidiomatic-typecheck
        return _mask_unaligned(cur, cur_dumped, cur_depth)

      return _mask_unaligned(cur, cur_dumped, cur_depth)
    finally:
      active.discard(obj_id)

  return _walk(value, dumped, 0)


def _is_sensitive_key_part(part: str) -> bool:
  """Returns whether a single key or namespace segment names a secret."""
  normalized = _CAMEL_BOUNDARY.sub("_", part).lower().replace("-", "_")
  folded = part.lower().replace("-", "_")
  if folded.replace("_", "") in _UNSEPARATED_SENSITIVE_KEYS:
    return True
  for candidate in (normalized, folded):
    if candidate in SENSITIVE_KEYS or candidate.endswith(SENSITIVE_SUFFIXES):
      return True
    if any(marker in candidate for marker in SENSITIVE_SUBSTRINGS):
      return True
  return False


def is_sensitive_key(key: Any, *, identifier_only: bool = False) -> bool:
  """Returns whether mapping ``key`` names a credential or secret state key.

  Args:
    key: Mapping key to inspect.
    identifier_only: When true, only identifier-shaped keys (including
      colon-namespaced keys such as ``a2a:access_token``) are matched.
  """
  raw = _exact_str(key)
  if raw is None:
    return False
  raw_lower = raw.lower()
  if raw_lower.startswith(_SENSITIVE_STATE_PREFIXES):
    return True
  if _NAMESPACED_IDENTIFIER_KEY_RE.fullmatch(raw):
    parts = raw.split(":")
  elif identifier_only:
    return False
  else:
    stripped = raw
    for prefix in _STATE_PREFIXES:
      if raw_lower.startswith(prefix):
        stripped = raw[len(prefix) :]
        break
    parts = [stripped]
  return any(_is_sensitive_key_part(part) for part in parts)


def is_sensitive_uri_segment(segment: str) -> bool:
  """Returns whether a URI path segment names an exact credential key.

  Checks only the trailing colon segment so REST custom-method segments such
  as ``token:usage`` do not trigger false-positive redaction.
  """
  raw = _exact_str(segment)
  if raw is None:
    return False
  if raw.lower().startswith(_SENSITIVE_STATE_PREFIXES):
    return True
  if not _NAMESPACED_IDENTIFIER_KEY_RE.fullmatch(raw):
    return False
  stripped = raw.rsplit(":", 1)[-1] if ":" in raw else raw
  normalized = _CAMEL_BOUNDARY.sub("_", stripped).lower().replace("-", "_")
  folded = stripped.lower().replace("-", "_")
  return (
      normalized in SENSITIVE_KEYS
      or folded in SENSITIVE_KEYS
      or folded.replace("_", "") in _UNSEPARATED_SENSITIVE_KEYS
  )


def redact_private_keys(value: str) -> str:
  """Replaces armored private key blocks in ``value`` with ``[REDACTED]``."""
  text = str.__str__(value)
  if "-----BEGIN " not in text or "PRIVATE KEY" not in text:
    return text
  return _PRIVATE_KEY_BLOCK_RE.sub(REDACTED, text)


def is_credential_hitl_part(*, name: str | None, call_id: str | None) -> bool:
  """Returns whether a function call or response carries an EUC payload."""
  return name == REQUEST_EUC_FUNCTION_CALL_NAME or (
      isinstance(call_id, str)
      and call_id.startswith(WORKFLOW_AUTH_INTERRUPT_PREFIX)
  )


def sanitize_credential_response(
    payload: Any, depth: int = 0
) -> dict[Any, Any] | str:
  """Redacts secret values inside an EUC function response payload."""
  if payload is None:
    return {}
  if depth > MAX_CREDENTIAL_WALK_DEPTH:
    return REDACTED
  if isinstance(payload, collections.abc.Mapping):
    if not payload:
      return {}
    sanitized: dict[Any, Any] = {}
    for k, v in payload.items():
      key_str = _exact_str(k)
      if key_str in _SAFE_CREDENTIAL_RESPONSE_KEYS:
        sanitized[key_str] = v
      elif key_str in ("auth_config", "authConfig", "result") and isinstance(
          v, collections.abc.Mapping
      ):
        sanitized[key_str] = sanitize_credential_response(v, depth + 1)
      else:
        sanitized[key_str if key_str is not None else k] = REDACTED
    return sanitized
  return REDACTED
