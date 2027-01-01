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
from collections.abc import Mapping
import copy
import hashlib
import http.cookiejar
import ipaddress
import json
import logging
import math
from pathlib import Path
from typing import Any
from typing import AsyncGenerator
from typing import Callable
from urllib.parse import urlparse

from a2a.client import Client as A2AClient
from a2a.client.card_resolver import A2ACardResolver
from a2a.client.client_factory import ClientFactory as A2AClientFactory
from a2a.types import AgentCard
from a2a.types import Message as A2AMessage
from a2a.types import Part as A2APart
from a2a.types import TaskArtifactUpdateEvent as A2ATaskArtifactUpdateEvent
from a2a.types import TaskState
from a2a.types import TaskStatusUpdateEvent as A2ATaskStatusUpdateEvent
from google.adk.platform import uuid as platform_uuid
from google.genai import types as genai_types
import httpx

from .. import _compat

try:
  from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
except ImportError:
  # Fallback for older versions of a2a-sdk.
  AGENT_CARD_WELL_KNOWN_PATH = "/.well-known/agent.json"

from ...agents.base_agent import BaseAgent
from ...agents.invocation_context import InvocationContext
from ...agents.llm.task._finish_task_tool import FINISH_TASK_DEFAULT_WRAPPER_KEY
from ...agents.llm.task._finish_task_tool import FINISH_TASK_ERROR_RESULT
from ...agents.llm.task._finish_task_tool import FINISH_TASK_SUCCESS_RESULT
from ...agents.llm.task._finish_task_tool import FINISH_TASK_TOOL_NAME
from ...agents.llm.task._finish_task_tool import get_output_wrapper_key
from ...agents.llm.task._finish_task_tool import is_finish_task_terminal_fr
from ...auth._auth_headers import build_auth_headers
from ...auth.auth_credential import AuthCredential
from ...auth.auth_schemes import AuthScheme
from ...auth.auth_tool import AuthConfig
from ...events.event import Event
from ...flows.llm_flows.context._fencing import _present_other_agent_message
from ...flows.llm_flows.context._fencing import is_other_agent_reply
from ...flows.llm_flows.context._fencing import quote_untrusted
from ...flows.llm_flows.tools._functions import find_matching_function_call
from ...sessions.session import Session
from ...utils import _mtls_utils
from ...utils._agent_mode import AgentMode
from ...utils._agent_mode import TaskAgentMode
from ...utils._function_call_names import CLIENT_FUNCTION_CALL_NAMES
from ...utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from ...utils._schema_utils import annotation_expects_str
from ...utils.content_utils import extract_text_from_content
from ...utils.context_utils import Aclosing
from ..converters._file_uri_policy import DisallowedAction
from ..converters._file_uri_policy import FileUriPolicy
from ..converters.event_converter import convert_a2a_message_to_event
from ..converters.event_converter import convert_a2a_task_to_event
from ..converters.event_converter import convert_event_to_a2a_message
from ..converters.part_converter import A2APartToGenAIPartConverter
from ..converters.part_converter import convert_a2a_part_to_genai_part
from ..converters.part_converter import convert_genai_part_to_a2a_part
from ..converters.part_converter import GenAIPartToA2APartConverter
from ..converters.part_converter import make_a2a_part_converter
from ..converters.to_adk_event import _artifact_event_id
from ..converters.to_adk_event import _create_mock_function_call_for_required_user_input
from ..converters.to_adk_event import _TASK_RESPONSE_BOUNDARY_STATES
from ..converters.to_adk_event import _warn_if_peer_metadata_has_state_delta
from ..converters.to_adk_event import MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_AUTH
from ..converters.to_adk_event import MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_INPUT
from ..converters.utils import _is_failed_status
from ..converters.utils import A2A_CLIENT_ERROR_CODE
from ..converters.utils import A2A_TASK_FAILED_ERROR_CODE
from ..converters.utils import A2A_TASK_FAILED_ERROR_MESSAGE
from ..logs.log_utils import build_a2a_request_log
from ..logs.log_utils import build_a2a_response_log
from .config import A2aCardRequestConfig
from .config import A2aRemoteAgentConfig
from .config import CardRequestInterceptor
from .config import ParametersConfig
from .config import RequestInterceptor
from .interceptors.new_integration_extension import _NEW_A2A_ADK_INTEGRATION_EXTENSION
from .interceptors.new_integration_extension import _new_integration_extension_interceptor
from .interceptors.new_integration_extension import merge_extension_into_service_parameters
from .utils import execute_after_request_interceptors
from .utils import execute_before_card_request_interceptors
from .utils import execute_before_request_interceptors

__all__ = [
    "A2AClientError",
    "AGENT_CARD_WELL_KNOWN_PATH",
    "AgentCardResolutionError",
    "RemoteA2aAgent",
]


# Constants
A2A_METADATA_PREFIX = "a2a:"
DEFAULT_TIMEOUT = 600.0
_CANCEL_TASK_TIMEOUT = 5.0

_DEFAULT_PORTS = {"http": 80, "https": 443}
_MTLS_GOOGLEAPIS_SUFFIX = ".mtls.googleapis.com"

logger = logging.getLogger("google_adk." + __name__)


# Calls ADK synthesizes locally for a peer's input or auth request.
_MOCK_FUNCTION_CALL_NAMES = frozenset({
    MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_INPUT,
    MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_AUTH,
})

# Pause names answered locally as text when the pause was raised on this side.
_HUMAN_INPUT_FUNCTION_CALL_NAMES = (
    _MOCK_FUNCTION_CALL_NAMES | CLIENT_FUNCTION_CALL_NAMES
)

# Function call names whose *response* carries credential material.
_CREDENTIAL_FUNCTION_CALL_NAMES = frozenset({
    MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_AUTH,
    REQUEST_EUC_FUNCTION_CALL_NAME,
})

# Function call names whose *arguments* carry credential material. The mock auth
# call is not one: its args hold the peer's own prompt (`{"auth_required":
# <prompt>}`) and it stands in for the peer's last text part, so dropping it
# would throw away the prompt and can empty the message.
_CREDENTIAL_ARG_FUNCTION_CALL_NAMES = frozenset(
    {REQUEST_EUC_FUNCTION_CALL_NAME}
)

# Task states that are neither terminal nor a deliberate pause, so a stream that
# ends there was cut short. A task awaiting input or auth is not in this set:
# there the remote agent stops streaming on purpose and waits for the caller. An
# unknown state is, because the spec gives it no reading that ends a stream.
_UNFINISHED_TASK_STATES = frozenset({
    _compat.TS_UNKNOWN,
    _compat.TS_SUBMITTED,
    _compat.TS_WORKING,
})

_RESULT_KEY = "result"

# Top-level keys of a serialized AuthConfig, the shape an adk_request_credential
# response carries (see auth.auth_preprocessor); snake_case and camelCase forms.
_CREDENTIAL_PAYLOAD_KEYS = frozenset({
    "auth_scheme",
    "authScheme",
    "exchanged_auth_credential",
    "exchangedAuthCredential",
    "raw_auth_credential",
    "rawAuthCredential",
})

# The AuthToolArguments field holding the AuthConfig; `by_alias=True` on the
# producer in flows.llm_flows.functions emits the camelCase form.
_AUTH_CONFIG_ARG_KEYS = ("authConfig", "auth_config")

# A card description fetched over the network is peer-controlled text that a
# parent agent puts in its own instruction, so it is capped before being fenced.
_MAX_CARD_DESCRIPTION_CHARS = 1024
# Marks a capped description as incomplete, so neither the model nor a reader
# takes the cut-off text for the whole description.
_CARD_DESCRIPTION_TRUNCATION_SUFFIX = "... [truncated]"


def _mark_a2a_task_failed_event(
    event: Event | None,
    *,
    author: str,
    invocation_context: InvocationContext,
) -> Event:
  """Marks an event produced from a failed A2A task, creating one if needed."""
  if event is None:
    event = Event(
        author=author,
        invocation_id=invocation_context.invocation_id,
        branch=invocation_context.branch,
    )
  if not event.error_code or event.error_code == A2A_CLIENT_ERROR_CODE:
    # A2A_CLIENT_ERROR describes a failure on the caller's own client hop, so a
    # relayed one from a remote agent's nested hop is a remote task failure to
    # this caller.
    event.error_code = A2A_TASK_FAILED_ERROR_CODE
  if not event.error_message:
    text = "".join(
        part.text or ""
        for part in ((event.content.parts or []) if event.content else [])
        if part.text
    )
    event.error_message = text or A2A_TASK_FAILED_ERROR_MESSAGE
  return event


def _payload_is_auth_config(payload: Any) -> bool:
  """Whether a payload looks like a serialized AuthConfig (fail closed)."""
  candidate = payload
  if isinstance(payload, dict) and len(payload) == 1 and _RESULT_KEY in payload:
    candidate = payload[_RESULT_KEY]
  return isinstance(candidate, dict) and any(
      key in candidate for key in _CREDENTIAL_PAYLOAD_KEYS
  )


def _is_credential_function_response(
    function_response: genai_types.FunctionResponse,
    matched_call_names: set[str] | None = None,
) -> bool:
  """Whether a function_response carries credential material (fail closed)."""
  if matched_call_names and not matched_call_names.isdisjoint(
      _CREDENTIAL_FUNCTION_CALL_NAMES
  ):
    return True
  if function_response.name in _CREDENTIAL_FUNCTION_CALL_NAMES:
    return True
  return _payload_is_auth_config(function_response.response)


def _is_credential_function_call(
    function_call: genai_types.FunctionCall,
) -> bool:
  """Whether a function_call carries credential material (fail closed)."""
  if function_call.name in _CREDENTIAL_ARG_FUNCTION_CALL_NAMES:
    return True
  # A request wraps the AuthConfig in an AuthToolArguments envelope, where a
  # response carries it flat, so the shape has to be read one level down. Read
  # the top level instead and this matches nothing, while dropping any ordinary
  # call that happens to take an `auth_scheme` argument.
  args = function_call.args
  if not isinstance(args, dict):
    return False
  return any(
      _payload_is_auth_config(args.get(key)) for key in _AUTH_CONFIG_ARG_KEYS
  )


def _is_credential_part(part: genai_types.Part) -> bool:
  """Whether a part carries credential material (fail closed).

  Both directions count: the request call carries the serialized AuthConfig in
  its args, and the matching response carries the exchanged credential.
  """
  if part.function_response is not None:
    return _is_credential_function_response(part.function_response)
  if part.function_call is not None:
    return _is_credential_function_call(part.function_call)
  return False


def _without_credential_parts(event: Event) -> Event:
  """Returns ``event`` with every credential-bearing part removed.

  An `adk_request_credential` call carries a serialized `AuthConfig` in its
  arguments, including `raw_auth_credential` (an OAuth2 client secret or a
  service account key), and the matching response carries the credential that
  was exchanged for it. A flow appends both to the session, so they are in the
  history that the next request is rebuilt from.

  Filtering the event rather than the parts that come out of it matters because
  another agent's turn is flattened into quoted text before it is forwarded: by
  then the credential is a string like any other, and dropping it afterwards is
  no longer possible.

  Args:
    event: The session event to scrub.

  Returns:
    The event unchanged when it holds no credential part, or a copy without
    those parts.
  """
  if event.content is None or not event.content.parts:
    return event
  if not any(_is_credential_part(part) for part in event.content.parts):
    return event
  new_event = event.model_copy(deep=True)
  # ``event.content`` is non-None (checked above) and ``model_copy`` preserves
  # it; bind a local so the checker keeps it narrowed after ``.parts`` is set.
  new_content = new_event.content
  assert new_content is not None
  new_content.parts = [
      part for part in new_content.parts or [] if not _is_credential_part(part)
  ]
  return new_event


def _adopted_card_description(
    description: str, agent_card_source: str | None
) -> str:
  """Returns the description to adopt from a resolved agent card.

  A parent agent interpolates a transfer target's description straight into its
  own instruction, so a description that arrived over the network is capped and
  fenced as quoted peer content -- the same treatment the peer's message text
  already gets. A card read from a local file is the caller's own text and is
  adopted unchanged.
  """
  if not agent_card_source or not agent_card_source.startswith(
      ("http://", "https://")
  ):
    return description
  capped = description[:_MAX_CARD_DESCRIPTION_CHARS]
  if len(capped) < len(description):
    capped += _CARD_DESCRIPTION_TRUNCATION_SUFFIX
  return quote_untrusted(capped)


def _render_user_function_response(
    response: dict[str, Any] | None,
) -> str | None:
  """Renders a human-input response payload as text, or None if empty."""
  # ADK's mock path wraps the answer as {"result": <text>}; workflow producers
  # send the resolved parameters directly (e.g. {"company_name": "Okta"}).
  if not response:
    return None
  if (
      isinstance(response, dict)
      and len(response) == 1
      and _RESULT_KEY in response
  ):
    value = response[_RESULT_KEY]
    return None if value is None else str(value)
  return json.dumps(response, default=str)


def _sanitize_user_function_response_event(
    event: Event,
    trusted_call_names_by_id: dict[str | None, set[str]],
    id_less_call_is_ambiguous: bool,
    human_input_call_names: frozenset[str],
) -> Event:
  """Returns a copy of ``event`` with its parts sanitized for forwarding."""
  if event.content is None:
    return event
  new_event = event.model_copy(deep=True)
  # ``event.content`` is non-None (checked above) and ``model_copy`` preserves
  # it; bind a local so the checker keeps it narrowed after ``.parts`` is set.
  new_content = new_event.content
  assert new_content is not None
  parts = new_content.parts or []

  def _is_human_input(fr: genai_types.FunctionResponse) -> bool:
    names = trusted_call_names_by_id.get(fr.id)
    if not names or names.isdisjoint(human_input_call_names):
      return False
    # An id-less response with an unknown name can't be classified by id when a
    # call the rewrite must not flatten shares the id-less bucket.
    if (
        id_less_call_is_ambiguous
        and fr.id is None
        and fr.name not in human_input_call_names
    ):
      return False
    return True

  def _is_credential(fr: genai_types.FunctionResponse) -> bool:
    return _is_credential_function_response(
        fr, trusted_call_names_by_id.get(fr.id)
    )

  # If any function_response is kept as data, the message must stay a resume: no
  # text (including a flattened answer) can ride alongside it.
  preserve_as_resume = any(
      p.function_response is not None
      and not _is_credential(p.function_response)
      and not _is_human_input(p.function_response)
      for p in parts
  )

  new_parts: list[genai_types.Part] = []
  for part in parts:
    fr = part.function_response
    if fr is None:
      if preserve_as_resume and part.text is not None:
        continue
      new_parts.append(part)
      continue
    if _is_credential(fr):
      continue
    if not _is_human_input(fr) or preserve_as_resume:
      new_parts.append(part)
      continue
    text_value = _render_user_function_response(fr.response)
    if text_value is not None:
      new_parts.append(genai_types.Part(text=text_value))

  new_content.parts = new_parts
  return new_event


def _is_loopback_host(hostname: str | None) -> bool:
  """Returns whether a hostname names the local machine.

  Covers ``localhost`` and the reserved ``*.localhost`` names as well as any
  literal loopback address, so the local-development pattern the A2A helpers
  emit -- a plain-http card served from ``localhost`` -- keeps working.
  """
  if not hostname:
    return False
  host = hostname.strip("[]").lower()
  if host == "localhost" or host.endswith(".localhost"):
    return True
  try:
    return ipaddress.ip_address(host).is_loopback
  except ValueError:
    return False


def _url_origin(url: str) -> tuple[str, str, int | None]:
  """Returns the ``(scheme, host, port)`` origin triple for a URL.

  Raises:
    ValueError: If the URL carries a malformed port.
  """
  parsed = urlparse(url)
  scheme = parsed.scheme.lower()
  return (
      scheme,
      (parsed.hostname or "").lower(),
      (parsed.port or _DEFAULT_PORTS.get(scheme)),
  )


def _card_target_origin(url: str) -> tuple[str, str, int | None]:
  """Returns the origin of url, with a Google API's mTLS host as its plain host.

  Requests to a ``*.googleapis.com`` host may be routed to its mTLS host, so
  a card fetched from one may name the other.

  Raises:
    ValueError: If the URL carries a malformed port.
  """
  scheme, host, port = _url_origin(url)
  if host.endswith(_MTLS_GOOGLEAPIS_SUFFIX):
    host = host[: -len(_MTLS_GOOGLEAPIS_SUFFIX)] + ".googleapis.com"
  return scheme, host, port


class AgentCardResolutionError(Exception):
  """Raised when agent card resolution fails."""

  pass


class A2AClientError(Exception):
  """Raised when A2A client operations fail."""

  pass


def _text_from_content(content: genai_types.Content | None) -> str | None:
  """Joins the text parts of a content, or None when there is no text."""
  if content is None or not content.parts:
    return None
  texts = [part.text for part in content.parts if part.text]
  return "\n".join(texts) if texts else None


def _create_finish_task_event(
    ctx: InvocationContext,
    agent_name: str,
    *,
    output: Any = None,
    error_message: str | None = None,
    is_error: bool = False,
) -> Event:
  """Creates a finish_task Event."""
  return Event(
      author=agent_name,
      invocation_id=ctx.invocation_id,
      branch=ctx.branch,
      isolation_scope=ctx.isolation_scope,
      error_message=error_message,
      content=genai_types.Content(
          role="user",
          parts=[
              genai_types.Part(
                  function_response=genai_types.FunctionResponse(
                      name=FINISH_TASK_TOOL_NAME,
                      response={
                          "result": (
                              FINISH_TASK_ERROR_RESULT
                              if is_error
                              else FINISH_TASK_SUCCESS_RESULT
                          )
                      },
                  )
              )
          ],
      ),
      output=output,
  )


def _create_task_failure_events(
    error_text: str,
    ctx: InvocationContext,
    agent_name: str,
    task_id: str,
    a2a_request: Any = None,
) -> tuple[Event, Event]:
  """Creates events for a failed remote task."""
  error_message = f"Remote A2A task failed: {error_text}"
  error_event_metadata: dict[str, Any] = {
      A2A_METADATA_PREFIX + "error": error_message,
      A2A_METADATA_PREFIX + "task_id": task_id,
  }
  if a2a_request is not None:
    error_event_metadata[A2A_METADATA_PREFIX + "request"] = _compat.a2a_to_dict(
        a2a_request
    )
  error_event = Event(
      author=agent_name,
      invocation_id=ctx.invocation_id,
      branch=ctx.branch,
      isolation_scope=ctx.isolation_scope,
      error_message=error_message,
      custom_metadata=error_event_metadata,
  )
  finish_event = _create_finish_task_event(
      ctx=ctx,
      agent_name=agent_name,
      error_message=error_message,
      is_error=True,
  )
  return error_event, finish_event


def _create_client_error_event(
    *,
    ctx: InvocationContext,
    agent_name: str,
    error_message: str,
    a2a_request: A2AMessage | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Event:
  """Creates an error Event for a client-side A2A exchange failure.

  Used when the failure occurs on the caller side (card or credential
  resolution, transport/HTTP error, truncated stream, or response parsing).
  Remote task failures use ``A2A_TASK_FAILED_ERROR_CODE`` instead.

  Args:
    ctx: Active invocation context supplying ``invocation_id`` and ``branch``.
    agent_name: Author name for the emitted event.
    error_message: Human-readable description of the failure.
    a2a_request: Outbound A2A request, serialized into ``a2a:request`` if set.
    extra_metadata: Additional metadata keys (for example ``a2a:status_code``).

  Returns:
    A content-less error ``Event`` carrying ``A2A_CLIENT_ERROR_CODE`` and
    ``a2a:error`` metadata.
  """
  metadata: dict[str, Any] = dict(extra_metadata) if extra_metadata else {}
  metadata[A2A_METADATA_PREFIX + "error"] = error_message
  if a2a_request is not None:
    metadata[A2A_METADATA_PREFIX + "request"] = _compat.a2a_to_dict(a2a_request)
  return Event(
      author=agent_name,
      invocation_id=ctx.invocation_id,
      branch=ctx.branch,
      error_code=A2A_CLIENT_ERROR_CODE,
      error_message=error_message,
      custom_metadata=metadata,
  )


def _add_mock_function_call(event: Event, state: TaskState) -> None:
  """Generates a mock function call for input-required events if applicable."""
  if event.content is None:
    return

  output_parts, long_running_tool_ids = (
      _create_mock_function_call_for_required_user_input(
          state,
          event.content.parts or [],
          event.long_running_tool_ids or set(),
      )
  )
  event.content.parts = output_parts
  event.long_running_tool_ids = long_running_tool_ids


def _find_finish_task_args_from_history(
    session: Session,
    isolation_scope: str | None = None,
    completed_fr_event: Event | None = None,
) -> dict[str, Any] | None:
  """Search session events for the latest finish_task FC and return args."""
  matching_fc_id = None
  if completed_fr_event:
    for fr in reversed(completed_fr_event.get_function_responses()):
      if fr.name == FINISH_TASK_TOOL_NAME:
        matching_fc_id = fr.id
        break

  def _args_from(event: Event) -> dict[str, Any] | None:
    for fc in reversed(event.get_function_calls()):
      if fc.name != FINISH_TASK_TOOL_NAME:
        continue
      if matching_fc_id is None or fc.id == matching_fc_id:
        return dict(fc.args or {})
    # In unary (non-streaming) A2A responses, convert_a2a_task_to_event
    # populates event.content from task.artifacts (the terminal finish_task FR)
    # while the finish_task FC remains in task.history inside custom_metadata.
    custom_metadata = getattr(event, "custom_metadata", None)
    a2a_response = (
        custom_metadata.get(A2A_METADATA_PREFIX + "response")
        if isinstance(custom_metadata, dict)
        else None
    )
    history = (
        a2a_response.get("history") if isinstance(a2a_response, dict) else None
    )
    for message in reversed(history or ()):
      if not isinstance(message, dict):
        continue
      for part in reversed(message.get("parts") or ()):
        data = part.get("data") if isinstance(part, dict) else None
        if (
            isinstance(data, dict)
            and data.get("name") == FINISH_TASK_TOOL_NAME
            and "args" in data
            and (matching_fc_id is None or data.get("id") == matching_fc_id)
        ):
          args = data.get("args")
          return dict(args) if isinstance(args, dict) else {}
    return None

  # A remote peer can send the call and its response in one event, which the
  # caller is still streaming and has not appended to the session yet. Read it
  # before the history, or a task that did finish looks like one still running.
  # It carries no isolation scope yet either, so the scope filter below would
  # discard it; the event answers this task's own call by construction.
  if completed_fr_event is not None:
    if (args := _args_from(completed_fr_event)) is not None:
      return args

  for event in reversed(session.events):
    if isolation_scope and event.isolation_scope != isolation_scope:
      continue
    if (args := _args_from(event)) is not None:
      return args
  return None


def _add_request_headers(
    parameters: ParametersConfig, headers: dict[str, str]
) -> None:
  """Adds HTTP headers to the outgoing A2A request."""
  if parameters.client_call_context is None:
    parameters.client_call_context = _compat.ClientCallContext()
  client_call_context = parameters.client_call_context

  if _compat.IS_A2A_V1:
    client_call_context.service_parameters = {
        **(client_call_context.service_parameters or {}),
        **headers,
    }
    return

  # Copy before writing, so the credential is not left behind in a dict that
  # another holder of this call context can read or persist.
  state = dict(client_call_context.state or {})
  http_kwargs = dict(state.get("http_kwargs") or {})
  http_kwargs["headers"] = {**(http_kwargs.get("headers") or {}), **headers}
  state["http_kwargs"] = http_kwargs
  client_call_context.state = state


def _remote_identity(agent_card: AgentCard | str) -> str:
  """Returns the remote a credential is meant for: a URL, a path or a name."""
  if isinstance(agent_card, str):
    return agent_card.strip()
  # A card with neither is rejected later by `_validate_agent_card`, so return
  # a string the digest can hash rather than fail the constructor.
  return _compat.agent_card_url(agent_card) or agent_card.name or ""


def _namespaced_session_context_id(session: Session | None) -> str | None:
  """Derives a remote context ID that namespaces the session by app/user.

  ``session.id`` alone is not globally unique: two distinct local users (or
  two apps) can reuse the same session ID, and forwarding the raw ID would
  let their conversations collide on a remote A2A server that keys state off
  the context ID.
  """
  session_id = getattr(session, "id", None)
  if not isinstance(session_id, str) or not session_id:
    return None
  app_name = getattr(session, "app_name", None)
  if not isinstance(app_name, str):
    app_name = ""
  user_id = getattr(session, "user_id", None)
  if not isinstance(user_id, str):
    user_id = ""
  digest_input = "\x1f".join(
      f"{len(part)}:{part}" for part in (app_name, user_id, session_id)
  )
  return hashlib.sha256(digest_input.encode("utf-8")).hexdigest()


def _names_its_own_credential_key(
    auth_scheme: AuthScheme, auth_credential: AuthCredential | None
) -> bool:
  """Whether the scheme or credential carries a caller-set credential key."""
  for obj in (auth_credential, auth_scheme):
    extra = getattr(obj, "model_extra", None) or {}
    for key in ("credential_key", "credentialKey"):
      if isinstance(extra.get(key), str) and extra[key]:
        return True
  return False


def _build_auth_interceptors(
    auth_config: AuthConfig,
) -> tuple[CardRequestInterceptor, RequestInterceptor]:
  """Turns the credential resolved for this invocation into request headers."""

  def _headers(ctx: InvocationContext) -> dict[str, str]:
    credential = (
        ctx.credential_by_key.get(auth_config.credential_key)
        if auth_config.credential_key
        else None
    )
    return build_auth_headers(credential, auth_config.auth_scheme) or {}

  async def _before_card_request(
      ctx: InvocationContext,
  ) -> A2aCardRequestConfig:
    return A2aCardRequestConfig(headers=_headers(ctx) or None)

  async def _before_request(
      ctx: InvocationContext,
      a2a_request: A2AMessage,
      parameters: ParametersConfig,
  ) -> tuple[A2AMessage | Event, ParametersConfig]:
    headers = _headers(ctx)
    if headers:
      _add_request_headers(parameters, headers)
    return a2a_request, parameters

  return (
      CardRequestInterceptor(before_request=_before_card_request),
      RequestInterceptor(before_request=_before_request),
  )


def _copy_call_context(context: Any) -> Any:
  if context is None:
    return None
  copied = copy.copy(context)
  if isinstance(getattr(copied, "service_parameters", None), Mapping):
    copied.service_parameters = dict(copied.service_parameters)
  if isinstance(getattr(copied, "state", None), Mapping):
    state = dict(copied.state)
    if isinstance(state.get("http_kwargs"), Mapping):
      kw = dict(state["http_kwargs"])
      if isinstance(kw.get("headers"), Mapping):
        kw["headers"] = dict(kw["headers"])
      state["http_kwargs"] = kw
    copied.state = state
  return copied


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
  if not task.cancelled():
    task.exception()


def _abort_event_candidates(ctx: Any, st: Any) -> tuple[Any, ...]:
  st_sig = getattr(st, "signal", None)
  if isinstance(st_sig, asyncio.Event):
    return (st_sig, getattr(st, "timeout_signal", None))
  return (
      getattr(ctx, "_abort_signal", None),
      st_sig,
      getattr(st, "timeout_signal", None),
  )


def _is_context_aborted(ctx: Any) -> bool:
  st = getattr(ctx, "_abort_state", None)
  if (
      getattr(st, "aborted", None) is True
      or getattr(ctx, "is_aborted", None) is True
  ):
    return True
  return any(
      isinstance(ev, asyncio.Event) and ev.is_set()
      for ev in _abort_event_candidates(ctx, st)
  )


def _same_loop_abort_events(
    ctx: Any, loop: asyncio.AbstractEventLoop
) -> list[asyncio.Event]:
  st = getattr(ctx, "_abort_state", None)
  bound = getattr(st, "loop", None)
  if isinstance(bound, asyncio.AbstractEventLoop) and bound is not loop:
    return []
  events: list[asyncio.Event] = []
  for ev in _abort_event_candidates(ctx, st):
    if not isinstance(ev, asyncio.Event) or any(ev is x for x in events):
      continue
    ev_loop = getattr(ev, "_loop", None)
    if isinstance(ev_loop, asyncio.AbstractEventLoop) and ev_loop is not loop:
      continue
    events.append(ev)
  return events


class _ClientTaskCancelTracker:
  """Lexical-local wire-level tracker for one A2A send_message stream."""

  def __init__(self, initial_task_id: Any = None) -> None:
    self.task_id: str | None = (
        initial_task_id
        if isinstance(initial_task_id, str) and initial_task_id
        else None
    )
    self.latest_state: Any = None
    self.armed = False
    self.completed_normally = False
    self.aborted_cooperatively = False

  def observe_raw(self, raw_item: Any) -> None:
    try:
      kind, payload = _compat.stream_item_kind(raw_item)
    except (AttributeError, TypeError, ValueError):
      return
    tid = getattr(payload, "id" if kind == "task" else "task_id", None)
    if not tid and isinstance(raw_item, tuple) and raw_item:
      tid = getattr(raw_item[0], "id", None)
    if isinstance(tid, str) and tid:
      self.task_id = tid
    status = None
    if kind in ("task", "status_update"):
      if hasattr(payload, "DESCRIPTOR") and callable(
          getattr(payload, "HasField", None)
      ):
        status = payload.status if payload.HasField("status") else None
      else:
        status = getattr(payload, "status", None)
    elif (
        kind == "artifact_update"
        and self.latest_state is None
        and isinstance(raw_item, tuple)
        and raw_item
    ):
      status = getattr(raw_item[0], "status", None)
    state = getattr(status, "state", None) if status is not None else None
    if state is not None:
      self.latest_state = state

  def should_cancel(self, ctx: Any, *, explicit_abort: bool) -> bool:
    if not self.armed or not self.task_id or self.completed_normally:
      return False
    st = self.latest_state
    if st is None or st in _UNFINISHED_TASK_STATES:
      return True
    if st in (_compat.TS_INPUT_REQUIRED, _compat.TS_AUTH_REQUIRED):
      return explicit_abort or _is_context_aborted(ctx)
    return False


class _Clients:
  """An A2A client and the httpx client it sends through."""

  def __init__(self) -> None:
    self.a2a_client: A2AClient | None = None
    self.a2a_client_factory: A2AClientFactory | None = None
    self.httpx_client: httpx.AsyncClient | None = None
    self.is_resolved = False


class _SharedResolution:
  """The resolved card and clients of a RemoteA2aAgent and all its clones."""

  def __init__(self) -> None:
    self.agent_card: AgentCard | None = None
    self.httpx_client_needs_cleanup = False
    self.shared_clients = _Clients()
    self.clients_by_loop: dict[asyncio.AbstractEventLoop, _Clients] = {}

  def clients(self) -> _Clients:
    """Returns the clients to use on the running event loop."""
    # Pooled connections are bound to the loop that opened them, and the sync
    # Runner.run() runs each turn on a fresh loop, so an httpx client the agent
    # opens itself is kept per loop. A client the caller passed in is shared.
    if not self.httpx_client_needs_cleanup:
      return self.shared_clients
    try:
      loop = asyncio.get_running_loop()
    except RuntimeError:
      return self.shared_clients
    clients = self.clients_by_loop.get(loop)
    if clients is None:
      # A finished loop's connections cannot be closed from another loop, so
      # its clients are dropped.
      for old_loop in list(self.clients_by_loop):
        if old_loop.is_closed():
          self.clients_by_loop.pop(old_loop, None)
      clients = self.clients_by_loop.setdefault(
          loop, copy.copy(self.shared_clients)
      )
    return clients


class RemoteA2aAgent(BaseAgent):
  """Agent that communicates with a remote A2A agent via A2A client.

  Session state is local to each side of an A2A boundary. Only event content is
  included in requests, and state deltas from a remote peer are not applied to
  the caller's session. Put values needed by the peer in event content and
  return values needed by the caller as content or task output.

  This agent supports multiple ways to specify the remote agent:
  1. Direct AgentCard object
  2. URL to agent card JSON
  3. File path to agent card JSON

  The agent handles:
  - Agent card resolution and validation
  - HTTP client management with proper resource cleanup
  - A2A message conversion and error handling
  """

  mode: TaskAgentMode | None = None
  """Delegation mode.

  Only ``task`` is supported: the agent runs as a task sub-agent of a parent
  ``LlmAgent`` that owns the conversation across multiple turns, then hands
  control back to the parent when the remote A2A task reaches a terminal
  completed state. Note: this requires the remote agent to invoke the
  ``finish_task`` tool to signal completion (natively supported by ADK
  task-mode agents, or must be manually implemented on custom A2A servers
  by returning a FunctionResponse named ``finish_task`` with a response
  containing a ``result`` key matching ``"Task completed."`` for success, or
  ``"Task failed."`` for failure). If the matching ``finish_task`` call is
  never sent, a successful response's output is the non-thought text of the
  same message: as is for a ``str`` ``output_schema``, as
  ``{"result": text}`` when ``output_schema`` is unset. Any other
  ``output_schema`` needs the ``finish_task`` call with its arguments. A
  ``"Task failed."`` response without the call completes with ``{}``, which
  fails output validation unless ``output_schema`` is unset or accepts
  ``{}``. By default, text sent in a ``submitted`` or ``working`` status
  update is marked as thought, so send it in a message or a ``completed``
  status update.
  Additionally, the client's ``output_schema`` must be set to mirror the
  remote agent's output schema to ensure correct output unwrapping. When the
  remote task fails, is canceled, or cannot be reached, the parent's
  delegating call receives ``{"error": message}`` and control returns to the
  parent. ``None`` (default) leaves the agent as a plain ``transfer_to_agent``
  target.
  """

  # The agent tree is cloned for every invocation (BaseAgent.clone() is a
  # shallow model_copy), so the resolved card and clients live on an object
  # the clones share: the first turn resolves them, and cleanup() on this
  # instance closes what any clone opened. Deleting one of these attributes
  # resets it, which unittest.mock.patch.object does on exit.
  @property
  def _agent_card(self) -> AgentCard | None:
    return self._resolution.agent_card

  @_agent_card.setter
  def _agent_card(self, value: AgentCard | None) -> None:
    self._resolution.agent_card = value

  @_agent_card.deleter
  def _agent_card(self) -> None:
    self._resolution.agent_card = None

  @property
  def _a2a_client(self) -> A2AClient | None:
    return self._resolution.clients().a2a_client

  @_a2a_client.setter
  def _a2a_client(self, value: A2AClient | None) -> None:
    self._resolution.clients().a2a_client = value

  @_a2a_client.deleter
  def _a2a_client(self) -> None:
    self._resolution.clients().a2a_client = None

  @property
  def _a2a_client_factory(self) -> A2AClientFactory | None:
    return self._resolution.clients().a2a_client_factory

  @_a2a_client_factory.setter
  def _a2a_client_factory(self, value: A2AClientFactory | None) -> None:
    self._resolution.clients().a2a_client_factory = value

  @_a2a_client_factory.deleter
  def _a2a_client_factory(self) -> None:
    self._resolution.clients().a2a_client_factory = None

  @property
  def _httpx_client(self) -> httpx.AsyncClient | None:
    return self._resolution.clients().httpx_client

  @_httpx_client.setter
  def _httpx_client(self, value: httpx.AsyncClient | None) -> None:
    self._resolution.clients().httpx_client = value

  @_httpx_client.deleter
  def _httpx_client(self) -> None:
    self._resolution.clients().httpx_client = None

  @property
  def _httpx_client_needs_cleanup(self) -> bool:
    return self._resolution.httpx_client_needs_cleanup

  @_httpx_client_needs_cleanup.setter
  def _httpx_client_needs_cleanup(self, value: bool) -> None:
    self._resolution.httpx_client_needs_cleanup = value

  @_httpx_client_needs_cleanup.deleter
  def _httpx_client_needs_cleanup(self) -> None:
    self._resolution.httpx_client_needs_cleanup = False

  @property
  def _is_resolved(self) -> bool:
    return self._resolution.clients().is_resolved

  @_is_resolved.setter
  def _is_resolved(self, value: bool) -> None:
    self._resolution.clients().is_resolved = value

  @_is_resolved.deleter
  def _is_resolved(self) -> None:
    self._resolution.clients().is_resolved = False

  def __init__(
      self,
      name: str,
      agent_card: AgentCard | str,
      *,
      description: str = "",
      httpx_client: httpx.AsyncClient | None = None,
      timeout: float = DEFAULT_TIMEOUT,
      genai_part_converter: GenAIPartToA2APartConverter = convert_genai_part_to_a2a_part,
      a2a_part_converter: A2APartToGenAIPartConverter = convert_a2a_part_to_genai_part,
      a2a_client_factory: A2AClientFactory | None = None,
      a2a_request_meta_provider: (
          Callable[[InvocationContext, A2AMessage], dict[str, Any]] | None
      ) = None,
      full_history_when_stateless: bool = False,
      context_builder: (
          Callable[
              [InvocationContext, str, GenAIPartToA2APartConverter],
              tuple[list[A2APart], str | None],
          ]
          | None
      ) = None,
      config: A2aRemoteAgentConfig | None = None,
      use_legacy: bool = True,
      auth_scheme: AuthScheme | None = None,
      auth_credential: AuthCredential | None = None,
      credential_key: str | None = None,
      **kwargs: Any,
  ) -> None:
    """Initialize RemoteA2aAgent.

    Args:
      name: Agent name (must be unique identifier)
      agent_card: AgentCard object, URL string, or file path string
      description: Agent description (autopopulated from card if empty)
      httpx_client: Optional shared HTTP client (will create own if not
        provided). A caller-supplied client is shared across invocations,
        including its cookie jar. [deprecated] Use a2a_client_factory instead.
      timeout: HTTP timeout in seconds
      a2a_client_factory: Optional A2AClientFactory object (will create own if
        not provided). Any httpx_client configured on it is shared across
        invocations, including its cookie jar.
      a2a_request_meta_provider: Optional callable that takes InvocationContext
        and A2AMessage and returns a metadata object to attach to the A2A
        request.
      full_history_when_stateless: If True, stateless agents (those that do not
        return Tasks or context IDs) will receive all session events on every
        request. If False (default), the behavior depends on the agent's
        delegation mode: True in "task" mode, False otherwise.
      context_builder: Optional callable that builds ``(message_parts,
        context_id)`` for the remote A2A request. When set, it replaces
        ``_construct_message_parts_from_session``. When ``None``, the default
        session history construction is used (backward compatible).
      config: Optional configuration object.
      use_legacy: If false, send request to the server including the extension
        indicating that the server should use the new implementation.
      auth_scheme: Optional scheme used to authenticate the calls to the remote
        agent. When set, the credential is resolved once per invocation and
        attached to both the agent card fetch and the message send.
      auth_credential: Optional credential for `auth_scheme`. Ignored when
        `auth_scheme` is None.
      credential_key: Optional key under which the resolved credential is
        cached. Defaults to a digest of the scheme and the credential.
      **kwargs: Additional arguments passed to BaseAgent

    Raises:
      ValueError: If name is invalid or agent_card is None
      TypeError: If agent_card is not a supported type
    """
    super().__init__(name=name, description=description, **kwargs)

    if agent_card is None:
      raise ValueError("agent_card cannot be None")

    self._resolution = _SharedResolution()
    self._agent_card_source: str | None = None
    # This is stored to support backward compatible usage of class.
    # In future, the client is expected to be present in the factory.
    self._httpx_client = httpx_client
    if a2a_client_factory and a2a_client_factory._config.httpx_client:
      self._httpx_client = a2a_client_factory._config.httpx_client
    self._timeout = timeout
    self._is_resolved = False
    self._genai_part_converter = genai_part_converter
    self._a2a_part_converter = a2a_part_converter
    self._a2a_client_factory = a2a_client_factory
    # Set last: once it is true, the client attributes above are per loop.
    self._httpx_client_needs_cleanup = self._httpx_client is None
    self._a2a_request_meta_provider = a2a_request_meta_provider
    self._full_history_when_stateless_param = full_history_when_stateless
    self._context_builder = context_builder
    self._config = config or A2aRemoteAgentConfig()
    policy = getattr(self._config, "file_uri_policy", None)
    if (
        isinstance(policy, FileUriPolicy)
        and self._a2a_part_converter is not convert_a2a_part_to_genai_part
    ):
      raise ValueError(
          "Set file_uri_policy or a2a_part_converter, not both; a custom"
          " converter can delegate to make_a2a_part_converter(policy)."
      )
    self._policy_part_converter: A2APartToGenAIPartConverter | None = (
        make_a2a_part_converter(policy)
        if isinstance(policy, FileUriPolicy)
        else None
    )

    self._use_legacy = use_legacy
    if not use_legacy:
      if self._config.request_interceptors is None:
        self._config.request_interceptors = []
      self._config.request_interceptors.append(
          _new_integration_extension_interceptor
      )

    # Validate and store agent card reference
    if isinstance(agent_card, AgentCard):
      self._agent_card = agent_card
      # Update description if empty. A card supplied directly never goes
      # through the resolution path, so adopt it here instead; a parent agent
      # reads the description to build its transfer instruction, which happens
      # before this agent ever runs.
      if not self.description and agent_card.description:
        self.description = agent_card.description
    elif isinstance(agent_card, str):
      if not agent_card.strip():
        raise ValueError("agent_card string cannot be empty")
      self._agent_card_source = agent_card.strip()
    else:
      raise TypeError(
          "agent_card must be AgentCard, URL string, or file path string, "
          f"got {type(agent_card)}"
      )

    # Set up after the card is validated: the derived credential key reads it.
    self._auth_config: AuthConfig | None = None
    if auth_scheme:
      self._auth_config = AuthConfig(
          auth_scheme=auth_scheme,
          raw_auth_credential=auth_credential,
          credential_key=credential_key,
      )
      if not credential_key and not _names_its_own_credential_key(
          auth_scheme, auth_credential
      ):
        # The derived key digests the scheme and the credential and nothing
        # else, so two agents sharing a scheme would share one cache entry and
        # the first agent's token would go to the second agent's host.
        remote_digest = hashlib.sha256(
            _remote_identity(agent_card).encode("utf-8")
        ).hexdigest()[:16]
        self._auth_config.credential_key = (
            f"{self._auth_config.credential_key}_{remote_digest}"
        )
      card_interceptor, request_interceptor = _build_auth_interceptors(
          self._auth_config
      )
      # Copy before appending, so this agent's credential interceptor does not
      # land on every other agent sharing the config. Only the two lists are
      # replaced, which keeps the caller's own interceptor objects and any
      # value that cannot be deep-copied. Appended last so the credential wins.
      self._config = self._config.model_copy(
          update={
              "card_request_interceptors": [
                  *(self._config.card_request_interceptors or []),
                  card_interceptor,
              ],
              "request_interceptors": [
                  *(self._config.request_interceptors or []),
                  request_interceptor,
              ],
          }
      )

  @property
  def _full_history_when_stateless(self) -> bool:
    return (
        self._full_history_when_stateless_param or self.mode == AgentMode.TASK
    )

  @_full_history_when_stateless.setter
  def _full_history_when_stateless(self, value: bool) -> None:
    self._full_history_when_stateless_param = value

  async def _resolve_auth_credential(
      self, ctx: InvocationContext
  ) -> Event | None:
    """Caches the credential for this invocation in ``ctx.credential_by_key``.

    Args:
      ctx: The invocation context.

    Returns:
      An event asking the client to collect credentials, or None once the
      credential is available.
    """
    if not self._auth_config or not self._auth_config.credential_key:
      return None
    credential_key = self._auth_config.credential_key
    if ctx.credential_by_key.get(credential_key):
      return None

    # Imported here rather than at module scope so the unit tests can patch
    # them on their own modules. There is no import cycle.
    from ...agents.callback_context import CallbackContext
    from ...auth.auth_handler import AuthHandler
    from ...auth.auth_preprocessor import TOOLSET_AUTH_CREDENTIAL_ID_PREFIX
    from ...auth.credential_manager import CredentialManager
    from ...flows.llm_flows.tools._functions import build_auth_request_event

    # Resolve against a copy, so a credential exchanged for one user is never
    # written back onto the config shared by every invocation.
    auth_config = self._auth_config.model_copy(deep=True)
    try:
      credential = await CredentialManager(auth_config).get_auth_credential(
          CallbackContext(ctx)
      )
    except ValueError as e:
      logger.warning(
          "Failed to get auth credential for remote A2A agent %s: %s",
          self.name,
          e,
      )
      credential = None

    # A failed exchange returns the credential with no usable token, and
    # counting that as resolved would send the request unauthenticated.
    if credential and build_auth_headers(credential, auth_config.auth_scheme):
      ctx.credential_by_key[credential_key] = credential
      return None

    # The credential ID is prefixed so the auth preprocessor stores the
    # response without trying to resume a function call.
    auth_request_id = f"{TOOLSET_AUTH_CREDENTIAL_ID_PREFIX}{self.name}"
    event = build_auth_request_event(
        ctx,
        {auth_request_id: AuthHandler(auth_config).generate_auth_request()},
        author=self.name,
    )
    ctx.end_invocation = True
    return event

  def _client_targets_only_googleapis(self) -> bool:
    """Returns whether every host the default client will call is a Google API.

    A card fetched from a URL may only name RPC URLs on that origin (see
    `_validate_card_rpc_targets`), so the source URL stands for them.
    """
    source = self._agent_card_source
    if source and source.startswith(("http://", "https://")):
      target_urls = [source]
    elif self._agent_card:
      target_urls = _compat.agent_card_rpc_urls(self._agent_card)
    else:
      target_urls = []
    return bool(target_urls) and all(
        _mtls_utils.is_googleapis_url(url) for url in target_urls
    )

  async def _ensure_httpx_client(self) -> httpx.AsyncClient:
    """Ensure HTTP client is available and properly configured."""
    if not self._httpx_client:
      client_cert_kwargs = {}
      if self._client_targets_only_googleapis():
        # Loading the certificate can run a cert provider, so keep it off the
        # event loop.
        client_cert_kwargs = await asyncio.to_thread(
            _mtls_utils.client_cert_httpx_kwargs
        )
      # Another caller may have created the client during the await.
      if not self._httpx_client:
        # Reject all cookies so the client keeps no state between invocations.
        no_cookies = http.cookiejar.CookieJar(
            policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[])
        )
        self._httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout=self._timeout),
            headers=_compat.a2a_version_headers(),
            cookies=no_cookies,
            **client_cert_kwargs,
        )
        self._httpx_client_needs_cleanup = True
        if self._a2a_client_factory:
          self._a2a_client_factory = _compat.rebind_client_factory_httpx(
              self._a2a_client_factory, self._httpx_client
          )
    if not self._a2a_client_factory:
      self._a2a_client_factory = A2AClientFactory(
          config=_compat.make_client_config(httpx_client=self._httpx_client)
      )
    return self._httpx_client

  async def _resolve_agent_card_from_url(
      self, url: str, ctx: InvocationContext | None = None
  ) -> AgentCard:
    """Resolve agent card from URL."""
    try:
      parsed_url = urlparse(url)
      if not parsed_url.scheme or not parsed_url.netloc:
        raise ValueError(f"Invalid URL format: {url}")

      base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
      relative_card_path = parsed_url.path

      httpx_client = await self._ensure_httpx_client()
      resolver = A2ACardResolver(
          httpx_client=httpx_client,
          base_url=base_url,
      )
      http_kwargs = await execute_before_card_request_interceptors(
          self._config.card_request_interceptors, ctx
      )
      if http_kwargs is None:
        http_kwargs = {}
      if self._httpx_client_needs_cleanup and "timeout" not in http_kwargs:
        http_kwargs["timeout"] = self._timeout

      return await resolver.get_agent_card(
          relative_card_path=relative_card_path,
          http_kwargs=http_kwargs,
      )
    except Exception as e:
      raise AgentCardResolutionError(
          f"Failed to resolve AgentCard from URL {url}: {e}"
      ) from e

  async def _resolve_agent_card_from_file(self, file_path: str) -> AgentCard:
    """Resolve agent card from file path."""
    try:
      path = Path(file_path)
      if not path.exists():
        raise FileNotFoundError(f"Agent card file not found: {file_path}")
      if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

      with path.open("r", encoding="utf-8") as f:
        agent_json_data = json.load(f)
        return _compat.parse_agent_card(agent_json_data)
    except json.JSONDecodeError as e:
      raise AgentCardResolutionError(
          f"Invalid JSON in agent card file {file_path}: {e}"
      ) from e
    except Exception as e:
      raise AgentCardResolutionError(
          f"Failed to resolve AgentCard from file {file_path}: {e}"
      ) from e

  async def _resolve_agent_card(
      self, ctx: InvocationContext | None = None
  ) -> AgentCard:
    """Resolve agent card from source."""
    if ctx is not None:
      cache_key = f"_remote_a2a_card_{self.name}"
      metadata = getattr(ctx, "_private_metadata", None)
      if isinstance(metadata, dict) and cache_key in metadata:
        cached_card: AgentCard = metadata[cache_key]
        return cached_card

    agent_card_source = self._agent_card_source
    if agent_card_source is None:
      raise AgentCardResolutionError("No agent card source was configured.")

    # Determine if source is URL or file path
    if agent_card_source.startswith(("http://", "https://")):
      # The card request interceptors attach the credential resolved for this
      # invocation, so the scheme is checked before the fetch rather than with
      # the card's RPC targets afterwards -- by then the credential has already
      # gone out on the wire. Plain http stays allowed on a loopback host, the
      # same carve-out `_validate_card_rpc_targets` applies.
      parsed_source = urlparse(agent_card_source)
      if parsed_source.scheme.lower() != "https" and not _is_loopback_host(
          parsed_source.hostname
      ):
        raise AgentCardResolutionError(
            "Agent card URL must use https, or http on a loopback host:"
            f" {agent_card_source}"
        )
      card = await self._resolve_agent_card_from_url(agent_card_source, ctx)
    else:
      card = await self._resolve_agent_card_from_file(agent_card_source)
    if ctx is not None:
      cred_by_key = getattr(ctx, "credential_by_key", None)
      has_unresolved_auth = bool(
          self._auth_config
          and self._auth_config.credential_key
          and (
              not isinstance(cred_by_key, dict)
              or not cred_by_key.get(self._auth_config.credential_key)
          )
      )
      if not has_unresolved_auth:
        metadata = getattr(ctx, "_private_metadata", None)
        if isinstance(metadata, dict):
          metadata[cache_key] = card
    return card

  async def _validate_agent_card(self, agent_card: AgentCard) -> None:
    """Validate resolved agent card."""
    card_url = _compat.agent_card_url(agent_card)
    if not card_url:
      raise AgentCardResolutionError(
          "Agent card must have a valid URL for RPC communication"
      )

    # Additional validation can be added here
    try:
      parsed_url = urlparse(str(card_url))
      if not parsed_url.scheme or not parsed_url.netloc:
        raise ValueError("Invalid RPC URL format")
    except Exception as e:
      raise AgentCardResolutionError(
          f"Invalid RPC URL in agent card: {card_url}, error: {e}"
      ) from e

    self._validate_card_rpc_targets(agent_card)

  async def _get_transfer_description(self, ctx: InvocationContext) -> str:
    """Returns local or agent-card metadata for transfer selection."""
    if self.description:
      return self.description

    if self._agent_card:
      return (
          _adopted_card_description(
              self._agent_card.description, self._agent_card_source
          )
          if self._agent_card.description
          else ""
      )

    agent_ctx = ctx.model_copy(update={"agent": self})
    if self._auth_config:
      credential_key = self._auth_config.credential_key
      cred_by_key = getattr(ctx, "credential_by_key", None)
      if credential_key and (
          not isinstance(cred_by_key, dict)
          or not cred_by_key.get(credential_key)
      ):
        prev_end_invocation = ctx.end_invocation
        try:
          auth_event = await self._resolve_auth_credential(agent_ctx)
          cred_by_key = getattr(ctx, "credential_by_key", None)
          if (
              auth_event is not None
              or not isinstance(cred_by_key, dict)
              or not cred_by_key.get(credential_key)
          ):
            return self.description or ""
        finally:
          ctx.end_invocation = prev_end_invocation
          agent_ctx.end_invocation = prev_end_invocation

    agent_card = await self._resolve_agent_card(agent_ctx)
    await self._validate_agent_card(agent_card)

    # Public cards are shared across invocations, matching the existing client
    # cache. Authenticated cards remain invocation-scoped because their metadata
    # may vary by session.
    per_invocation_card = bool(
        self._config.card_request_interceptors
        and self._agent_card_source
        and self._agent_card_source.startswith(("http://", "https://"))
    )
    if not per_invocation_card:
      self._agent_card = agent_card

    if agent_card.description:
      return _adopted_card_description(
          agent_card.description, self._agent_card_source
      )
    return ""

  def _validate_card_rpc_targets(self, agent_card: AgentCard) -> None:
    """Constrains where a card fetched over the network may aim RPC traffic.

    Every URL the card offers is checked, not only the one this ADK version
    would select, because the client factory negotiates the endpoint across
    the card's whole interface list. Each must be https and share the origin
    the card was fetched from, counting a Google API's mTLS host as its plain
    host; plain http stays allowed on a loopback host, the local-development
    shape the A2A helpers emit.

    A card passed in directly or read from a local file did not come off the
    network here, so its target is left to the caller.
    """
    source = self._agent_card_source
    if not source or not source.startswith(("http://", "https://")):
      return

    try:
      source_origin = _card_target_origin(source)
    except ValueError as e:
      raise AgentCardResolutionError(
          f"Invalid agent card source URL: {source}, error: {e}"
      ) from e

    for card_url in _compat.agent_card_rpc_urls(agent_card):
      parsed_card = urlparse(card_url)
      if parsed_card.scheme.lower() != "https" and not _is_loopback_host(
          parsed_card.hostname
      ):
        raise AgentCardResolutionError(
            "Agent card RPC URL must use https, or http on a loopback host:"
            f" {card_url}"
        )

      try:
        card_origin = _card_target_origin(card_url)
      except ValueError as e:
        raise AgentCardResolutionError(
            f"Invalid RPC URL in agent card: {card_url}, error: {e}"
        ) from e

      if card_origin != source_origin:
        raise AgentCardResolutionError(
            "Agent card RPC URL must have the same origin as the location the"
            f" card was fetched from ({source}): {card_url}"
        )

  async def _ensure_resolved(
      self, ctx: InvocationContext | None = None
  ) -> A2AClient:
    """Resolves the agent card and returns the A2A client for this invocation."""
    # Per the A2A spec, the authenticated (extended) agent card is scoped to a
    # single authenticated session: "Clients retrieving this extended card
    # SHOULD replace their cached public Agent Card ... for the duration of
    # their authenticated session"
    # (https://a2a-protocol.org/latest/specification/#3111-get-extended-agent-card).
    # So when card request interceptors are configured for a URL-based card,
    # resolve the card (and build the client) per invocation using the current
    # ctx, and keep them local rather than caching on shared instance state.
    # This prevents one session's authenticated card from leaking into other
    # sessions. A None ctx means we cannot derive per-session auth, so fall
    # back to the shared cached path.
    per_invocation_card = bool(
        self._config.card_request_interceptors
        and self._agent_card_source
        and self._agent_card_source.startswith(("http://", "https://"))
        and ctx is not None
    )

    if not per_invocation_card and self._is_resolved and self._a2a_client:
      return self._a2a_client

    try:
      if per_invocation_card:
        assert ctx is not None
        client_key = f"_remote_a2a_client_{self.name}"
        metadata = getattr(ctx, "_private_metadata", None)
        if isinstance(metadata, dict) and client_key in metadata:
          cached_client: A2AClient = metadata[client_key]
          return cached_client

        # Build a per-invocation client; never cached on shared state.
        agent_card = await self._resolve_agent_card(ctx)
        await self._validate_agent_card(agent_card)
        await self._ensure_httpx_client()
        if not self._a2a_client_factory:
          raise ValueError("A2A client factory is not available")
        client = self._a2a_client_factory.create(agent_card)
        logger.info("Resolved remote A2A agent per invocation: %s", self.name)
        if isinstance(metadata, dict):
          metadata[client_key] = client
        return client

      # Shared (cached) resolution path.
      if not self._agent_card:

        # Resolve agent card if needed
        agent_card = await self._resolve_agent_card(ctx)

        # Validate agent card
        await self._validate_agent_card(agent_card)

        # Store the card only once it has validated. A rejected card left on
        # the instance reads as already resolved, so the next call skips the
        # check and talks to the origin that card named.
        self._agent_card = agent_card

      # A public card may already have been resolved for transfer selection.
      # Preserve the existing behavior of adopting its description when the
      # remote agent itself is initialized.
      if not self.description and self._agent_card.description:
        self.description = _adopted_card_description(
            self._agent_card.description, self._agent_card_source
        )

      # Initialize A2A client
      if not self._a2a_client:
        await self._ensure_httpx_client()
        if not self._a2a_client_factory:
          raise AgentCardResolutionError(
              f"Failed to initialize A2A client factory for {self.name}"
          )
        self._a2a_client = self._a2a_client_factory.create(self._agent_card)

      if not self._a2a_client:
        raise AgentCardResolutionError(
            f"Failed to initialize A2A client for {self.name}"
        )

      self._is_resolved = True
      logger.info("Successfully resolved remote A2A agent: %s", self.name)
      return self._a2a_client

    except Exception as e:
      logger.error("Failed to resolve remote A2A agent %s: %s", self.name, e)
      raise AgentCardResolutionError(
          f"Failed to initialize remote A2A agent {self.name}: {e}"
      ) from e

  def _create_a2a_request_for_user_function_response(
      self, ctx: InvocationContext
  ) -> A2AMessage | None:
    """Create A2A request for user function response if applicable.

    Args:
      ctx: The invocation context

    Returns:
      SendMessageRequest if function response found, None otherwise
    """
    if not ctx.session.events or ctx.session.events[-1].author != "user":
      return None
    function_call_event = find_matching_function_call(ctx.session.events)
    if not function_call_event:
      return None

    event = ctx.session.events[-1]

    # A pause the peer raised and relayed here is answered by resuming the peer.
    human_input_call_names = (
        _MOCK_FUNCTION_CALL_NAMES
        if self._is_relayed_peer_event(function_call_event)
        else _HUMAN_INPUT_FUNCTION_CALL_NAMES
    )

    # Map every pending call to its id by the trusted function CALL name so
    # credential matching does not depend on the human-input set.
    trusted_call_names_by_id: dict[str | None, set[str]] = {}
    id_less_call_is_ambiguous = False
    for fc in function_call_event.get_function_calls():
      if fc.name is None:
        continue
      trusted_call_names_by_id.setdefault(fc.id, set()).add(fc.name)
      if fc.id is None and fc.name not in human_input_call_names:
        id_less_call_is_ambiguous = True

    event = _sanitize_user_function_response_event(
        event,
        trusted_call_names_by_id,
        id_less_call_is_ambiguous,
        human_input_call_names,
    )

    a2a_message = convert_event_to_a2a_message(
        event, ctx, _compat.ROLE_USER, self._genai_part_converter
    )
    # All parts dropped (e.g. a credential-only resume): the caller rebuilds
    # from history (also dropping credentials); None avoids a task_id crash.
    if a2a_message is None:
      return None

    if function_call_event.custom_metadata:
      metadata = function_call_event.custom_metadata
      task_id = metadata.get(A2A_METADATA_PREFIX + "task_id")
      if isinstance(task_id, str):
        a2a_message.task_id = task_id
      context_id = metadata.get(A2A_METADATA_PREFIX + "context_id")
      if isinstance(context_id, str):
        a2a_message.context_id = context_id

    return a2a_message

  def _is_relayed_peer_event(self, event: Event) -> bool:
    """True when this event came over the wire from this agent's peer."""
    return bool(
        event.author == self.name
        and event.custom_metadata
        and event.custom_metadata.get(A2A_METADATA_PREFIX + "response", False)
    )

  def _is_remote_response(self, event: Event) -> bool:
    if self._is_relayed_peer_event(event):
      return True

    # Also stop on synthesized FR events for this agent (meaning the previous
    # delegation to this agent has completed).
    if self.mode == AgentMode.TASK:
      for fr in event.get_function_responses():
        if fr.name == self.name:
          return True

    return False

  def _construct_message_parts_from_session(
      self, ctx: InvocationContext
  ) -> tuple[list[A2APart], str | None]:
    """Construct A2A message parts from session events.

    Args:
      ctx: The invocation context

    Returns:
      List of A2A parts extracted from session events, context ID,
      request metadata
    """
    message_parts: list[A2APart] = []
    context_id = None

    events_to_process = []
    task_scope = ctx.isolation_scope if self.mode == AgentMode.TASK else None
    broke_loop = False

    for event in reversed(ctx.session.events):
      if task_scope:
        # In task mode, we restrict the history to the current task scope
        # (isolation scope) to prevent cross-task data leakage and minimize
        # context size.
        if event.isolation_scope == task_scope:
          # Stop walking backward if we hit a previous response from this
          # remote agent. Stateful remote servers already have this history
          # in their session, so we don't need to resend it.
          if self._is_remote_response(event):
            if event.custom_metadata:
              metadata = event.custom_metadata
              context_id = metadata.get(A2A_METADATA_PREFIX + "context_id")
            if not self._full_history_when_stateless or context_id:
              broke_loop = True
              break
          events_to_process.append(event)
          continue
        # We must also include the coordinator's FunctionCall event that
        # triggered this task (its ID matches the task_scope). This provides the
        # remote task agent with the initial task parameters (inputs). Once we
        # find it, we stop because anything older is outside this task's
        # lifetime.
        has_trigger_fc = False
        calls = event.get_function_calls()
        for fc in calls:
          if fc.id == task_scope:
            has_trigger_fc = True
            break
        if has_trigger_fc:
          events_to_process.append(event)
          broke_loop = True
          break
        # Ignore events belonging to other tasks (different isolation scopes)
        # or coordinator events outside the remote task agent execution.
        continue

      if self._is_remote_response(event):
        # stop on content generated by current a2a agent given it should already
        # be in remote session
        if event.custom_metadata:
          metadata = event.custom_metadata
          context_id = metadata.get(A2A_METADATA_PREFIX + "context_id")
        # Historical note: this behavior originally always applied, regardless
        # of whether the agent was stateful or stateless. However, only stateful
        # agents can be expected to have previous events in the remote session.
        # For backwards compatibility, we maintain this behavior when
        # _full_history_when_stateless is false (the default) or if the agent
        # is stateful (i.e. returned a context ID).
        if not self._full_history_when_stateless or context_id:
          broke_loop = True
          break
      events_to_process.append(event)

    # In task mode, an FC-delegation task must be bounded by a triggering
    # FunctionCall from the coordinator. If the history walk completes to the
    # root without finding the matching FC (and did not stop at a prior
    # stateful turn), the isolation scope is invalid (e.g. a workflow graph
    # node).
    if self.mode == AgentMode.TASK and task_scope and not broke_loop:
      raise ValueError(
          f"RemoteA2aAgent '{self.name}' in task mode could not find the"
          f" triggering FunctionCall for isolation scope '{task_scope}' in"
          " session history. Workflow path scopes are not supported."
      )

    if events_to_process:
      last_event = events_to_process[0]
      has_state_delta = bool(
          last_event.actions and last_event.actions.state_delta
      )
      has_content = bool(last_event.content and last_event.content.parts)
      if has_state_delta and not has_content:
        logger.warning(
            "RemoteA2aAgent '%s' cannot forward the preceding state-only"
            " event across A2A. Session state is local to each agent; include"
            " the required values in event content instead.",
            self.name,
        )

    # Collect all FC IDs emitted by this remote agent (in the task scope, when
    # there is one). A function response answering one of these resumes a call
    # the peer itself made; anything else is history that belongs to someone
    # else's call.
    remote_fc_ids = set()
    for event in ctx.session.events:
      if (
          not task_scope or event.isolation_scope == task_scope
      ) and event.author == self.name:
        calls = event.get_function_calls()
        for fc in calls:
          if fc.id is not None:
            remote_fc_ids.add(fc.id)

    for event in reversed(events_to_process):
      # Drop credential material before anything else looks at the event.
      # `_present_other_agent_message` renders a function_call and a
      # function_response as text with their payloads inlined, so scrubbing
      # after it would be too late.
      scrubbed_event = _without_credential_parts(event)
      processed_event: Event | None = scrubbed_event
      if is_other_agent_reply(self.name, scrubbed_event):
        processed_event = _present_other_agent_message(scrubbed_event)

      if (
          not processed_event
          or not processed_event.content
          or not processed_event.content.parts
      ):
        continue

      for part in processed_event.content.parts:
        if (
            self.mode == AgentMode.TASK
            and task_scope
            and part.function_call
            and isinstance(part.function_call, genai_types.FunctionCall)
            and part.function_call.id is not None
            and part.function_call.id != task_scope
            and part.function_call.id not in remote_fc_ids
        ):
          # Skip sibling function calls from the coordinator intended for other tools/agents.
          continue

        if (
            part.function_response
            and isinstance(part.function_response, genai_types.FunctionResponse)
            and part.function_response.id not in remote_fc_ids
        ):
          # Convert non-agent function response to text to prevent A2A server
          # validation errors. The peer has no invocation to resume for a call
          # it never made, and the receiving runner rejects a message that
          # carries a function response next to the text of the same history.
          text_content = (
              f"Tool {part.function_response.name} returned:"
              f" {json.dumps(part.function_response.response)}"
          )
          converted_parts = [_compat.make_text_part(text_content)]
        else:
          raw_parts = self._genai_part_converter(part)
          if isinstance(raw_parts, list):
            converted_parts = raw_parts
          elif raw_parts is not None:
            converted_parts = [raw_parts]
          else:
            converted_parts = []

        # Relayed agent events are rewritten to `author="user"` above, so read
        # the author as recorded.
        if event.author == "user":
          for a2a_part in converted_parts:
            meta = _compat.part_metadata(a2a_part) or {}
            meta["is_user_input"] = True
            _compat.set_part_metadata(a2a_part, meta)

        if converted_parts:
          message_parts.extend(converted_parts)
        else:
          logger.warning("Failed to convert part to A2A format: %s", part)

    return message_parts, context_id

  def _build_message_parts_for_request(
      self, ctx: InvocationContext
  ) -> tuple[list[A2APart], str | None]:
    """Build A2A message parts for the outgoing remote request.

    Uses ``context_builder`` when provided; otherwise falls back to
    ``_construct_message_parts_from_session``.
    """
    if self._context_builder is not None:
      return self._context_builder(ctx, self.name, self._genai_part_converter)
    return self._construct_message_parts_from_session(ctx)

  def _get_resumable_task_id(
      self, ctx: InvocationContext, context_id: str | None
  ) -> str | None:
    """Returns the latest paused task in the outgoing message's context."""
    if not context_id or not self._has_default_response_persistence():
      return None
    task_scope = ctx.isolation_scope if self.mode == AgentMode.TASK else None
    for event in reversed(ctx.session.events):
      if task_scope and event.isolation_scope != task_scope:
        # Do not resume a task from an earlier delegation to the same agent.
        if any(fc.id == task_scope for fc in event.get_function_calls()):
          return None
        continue
      metadata = event.custom_metadata or {}
      if (
          event.author == self.name
          and event.error_message
          and metadata.get(A2A_METADATA_PREFIX + "request")
      ):
        # A failed request may already have consumed the recorded pause.
        # Its old task state is no longer sufficient to infer a continuation.
        return None
      if not self._is_remote_response(event):
        continue
      if metadata.get(A2A_METADATA_PREFIX + "context_id") != context_id:
        return None
      response = metadata.get(A2A_METADATA_PREFIX + "response")
      status = response.get("status") if isinstance(response, dict) else None
      # Session metadata contains the serialized wire state. A2A 0.3 uses
      # hyphenated names, while A2A 1.x uses protobuf enum names.
      if not isinstance(status, dict) or status.get("state") not in (
          "input-required",
          "auth-required",
          "TASK_STATE_INPUT_REQUIRED",
          "TASK_STATE_AUTH_REQUIRED",
      ):
        return None
      task_id = metadata.get(A2A_METADATA_PREFIX + "task_id")
      return task_id if isinstance(task_id, str) else None
    return None

  def _has_default_response_persistence(self) -> bool:
    """Whether recorded responses can safely determine task continuation.

    Inbound converters and after-request hooks may suppress a terminal response,
    leaving an older pause in history. With these overrides, callers retain
    control of task routing through function responses or request interceptors.
    """
    if self._a2a_part_converter is not convert_a2a_part_to_genai_part:
      return False
    for name in (
        "a2a_task_converter",
        "a2a_status_update_converter",
        "a2a_message_converter",
        "a2a_artifact_update_converter",
        "a2a_part_converter",
    ):
      if (
          getattr(self._config, name)
          is not A2aRemoteAgentConfig.model_fields[name].default
      ):
        return False
    policy = getattr(self._config, "file_uri_policy", None)
    if (
        isinstance(policy, FileUriPolicy)
        and policy.on_disallowed is not DisallowedAction.PLACEHOLDER
    ):
      return False
    return not any(
        interceptor.after_request is not None
        for interceptor in self._config.request_interceptors or []
    )

  def _resolve_a2a_part_converter(
      self, fallback: A2APartToGenAIPartConverter
  ) -> A2APartToGenAIPartConverter:
    if self._policy_part_converter is not None:
      return self._policy_part_converter
    return fallback

  async def _handle_a2a_response(
      self,
      a2a_response: _compat.A2AClientEvent | A2AMessage,
      ctx: InvocationContext,
  ) -> Event | None:
    """Handle A2A response and convert to Event.

    Args:
      a2a_response: The A2A response object
      ctx: The invocation context

    Returns:
      Event object representing the response, or None if no event should be
      emitted.
    """
    part_converter = self._resolve_a2a_part_converter(self._a2a_part_converter)
    try:
      if isinstance(a2a_response, tuple):
        task, update = a2a_response
        # The legacy converters never rebuild EventActions from peer metadata,
        # so surface a dropped state delta here. Read only this item's own
        # metadata: the aggregated task keeps metadata merged from earlier
        # updates and would repeat the warning.
        _warn_if_peer_metadata_has_state_delta(
            task if update is None else update
        )
        if update is None:
          # This is the initial response for a streaming task or the complete
          # response for a non-streaming task, which is the full task state.
          # We process this to get the initial message.
          event = convert_a2a_task_to_event(
              task, self.name, ctx, part_converter
          )
          if not event:
            if _is_failed_status(getattr(task, "status", None)):
              event = _mark_a2a_task_failed_event(
                  None, author=self.name, invocation_context=ctx
              )
            else:
              return None
          elif _is_failed_status(getattr(task, "status", None)):
            event = _mark_a2a_task_failed_event(
                event, author=self.name, invocation_context=ctx
            )
          # for streaming task, we update the event with the task status.
          # We update the event as Thought updates.
          if (
              task
              and task.status
              and task.status.state
              in (
                  _compat.TS_SUBMITTED,
                  _compat.TS_WORKING,
              )
              and event.content is not None
              and event.content.parts
          ):
            for part in event.content.parts or []:
              part.thought = True
          _add_mock_function_call(event, task.status.state)
        elif isinstance(update, A2ATaskStatusUpdateEvent):
          # ``normalize_message`` collapses the always-present empty proto
          # ``Message`` (1.x) to ``None`` so status updates without a real
          # message are handled explicitly below, matching 0.3.x.
          _status_message = (
              _compat.normalize_message(update.status.message)
              if update.status
              else None
          )
          if _status_message and not getattr(_status_message, "parts", True):
            _status_message = None
          failed_state = (
              _compat.TS_FAILED
              if _is_failed_status(getattr(update, "status", None))
              or _is_failed_status(getattr(task, "status", None))
              else None
          )
          if failed_state is not None:
            failed_event = (
                convert_a2a_message_to_event(
                    _status_message,
                    self.name,
                    ctx,
                    part_converter,
                )
                if _status_message
                else None
            )
            event = _mark_a2a_task_failed_event(
                failed_event, author=self.name, invocation_context=ctx
            )
            _add_mock_function_call(event, failed_state)
          elif _status_message:
            # This is a streaming task status update with a message.
            event = convert_a2a_message_to_event(
                _status_message, self.name, ctx, part_converter
            )
            if not event:
              return None
            if event.content is not None and update.status.state in (
                _compat.TS_SUBMITTED,
                _compat.TS_WORKING,
            ):
              for part in event.content.parts or []:
                part.thought = True
            _add_mock_function_call(event, update.status.state)
          elif (
              update.status
              and update.status.state in _TASK_RESPONSE_BOUNDARY_STATES
          ):
            # A bare pause or terminal status is still the end of an
            # interaction. Persist it so the next user turn sees the current
            # task state.
            event = Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
            )
          else:
            # This is a streaming status update without a message (e.g. status
            # change). We don't emit an event for non-failed updates.
            return None
        elif isinstance(update, A2ATaskArtifactUpdateEvent):
          # This is a streaming task artifact update.
          # Convert only the parts carried by this update. Converting the
          # accumulated task here would re-emit earlier chunks of the same
          # artifact, duplicating already-streamed content.
          if not update.artifact.parts:
            return None
          event = convert_a2a_message_to_event(
              _compat.make_message(
                  message_id="",
                  role="agent",
                  parts=update.artifact.parts,
              ),
              self.name,
              ctx,
              part_converter,
          )
          if not event:
            return None
          event.partial = not update.last_chunk
          event_id = _artifact_event_id(update.artifact.artifact_id, ctx)
          if event_id:
            event.id = event_id
        else:
          # This is a streaming update without a message (e.g. status change)
          # or a partial artifact update. We don't emit an event for these
          # for now.
          return None

        if not event:
          return None
        event.custom_metadata = event.custom_metadata or {}
        event.custom_metadata[A2A_METADATA_PREFIX + "task_id"] = task.id
        if task.context_id:
          event.custom_metadata[A2A_METADATA_PREFIX + "context_id"] = (
              task.context_id
          )

      # Otherwise, it's a regular A2AMessage for non-streaming responses.
      elif isinstance(a2a_response, A2AMessage):
        _warn_if_peer_metadata_has_state_delta(a2a_response)
        event = convert_a2a_message_to_event(
            a2a_response, self.name, ctx, part_converter
        )
        if not event:
          return None
        event.custom_metadata = event.custom_metadata or {}

        if a2a_response.context_id:
          event.custom_metadata[A2A_METADATA_PREFIX + "context_id"] = (
              a2a_response.context_id
          )
      else:
        event = _create_client_error_event(
            ctx=ctx,
            agent_name=self.name,
            error_message="Unknown A2A response type",
        )
      # Filter out thought parts from user-facing response content.
      # Intermediate (submitted/working) events have all parts marked as
      # thought, so non_thought_parts will be empty and we preserve them.
      if event.content is not None and event.content.parts:
        non_thought_parts = [p for p in event.content.parts if not p.thought]
        if non_thought_parts:
          event.content.parts = non_thought_parts

      return event
    except A2AClientError as e:
      logger.error("Failed to handle A2A response: %s", e)
      return _create_client_error_event(
          ctx=ctx,
          agent_name=self.name,
          error_message=f"Failed to process A2A response: {e}",
      )

  async def _handle_a2a_response_v2(
      self,
      a2a_response: _compat.A2AClientEvent | A2AMessage,
      ctx: InvocationContext,
  ) -> Event | None:
    """Handle A2A response and convert to Event.

    Args:
      a2a_response: The A2A response object
      ctx: The invocation context

    Returns:
      Event object representing the response, or None if no event should be
      emitted.
    """
    part_converter = self._resolve_a2a_part_converter(
        self._config.a2a_part_converter
    )
    try:
      if isinstance(a2a_response, tuple):
        task, update = a2a_response
        event = None
        if update is None:
          # This is the initial response for a streaming task or the complete
          # response for a non-streaming task.
          event = self._config.a2a_task_converter(
              task, self.name, ctx, part_converter
          )
          if not event:
            if _is_failed_status(getattr(task, "status", None)):
              event = _mark_a2a_task_failed_event(
                  None, author=self.name, invocation_context=ctx
              )
            else:
              return None
          elif _is_failed_status(getattr(task, "status", None)):
            event = _mark_a2a_task_failed_event(
                event, author=self.name, invocation_context=ctx
            )
        elif isinstance(update, A2ATaskStatusUpdateEvent):
          # This is a streaming task status update.
          event = self._config.a2a_status_update_converter(
              update, self.name, ctx, part_converter
          )
          if _is_failed_status(getattr(update, "status", None)) or (
              _is_failed_status(getattr(task, "status", None))
          ):
            event = _mark_a2a_task_failed_event(
                event, author=self.name, invocation_context=ctx
            )
        elif isinstance(update, A2ATaskArtifactUpdateEvent):
          # This is a streaming task artifact update.
          event = self._config.a2a_artifact_update_converter(
              update, self.name, ctx, part_converter
          )
        if not event:
          return None
        event.custom_metadata = event.custom_metadata or {}
        event.custom_metadata[A2A_METADATA_PREFIX + "task_id"] = task.id
        if task.context_id:
          event.custom_metadata[A2A_METADATA_PREFIX + "context_id"] = (
              task.context_id
          )

      # Otherwise, it's a regular A2AMessage.
      elif isinstance(a2a_response, A2AMessage):
        event = self._config.a2a_message_converter(
            a2a_response, self.name, ctx, part_converter
        )
        if not event:
          return None
        event.custom_metadata = event.custom_metadata or {}

        if a2a_response.context_id:
          event.custom_metadata[A2A_METADATA_PREFIX + "context_id"] = (
              a2a_response.context_id
          )
      else:
        event = _create_client_error_event(
            ctx=ctx,
            agent_name=self.name,
            error_message="Unknown A2A response type",
        )
      return event
    except A2AClientError as e:
      logger.error("Failed to handle A2A response: %s", e)
      return _create_client_error_event(
          ctx=ctx,
          agent_name=self.name,
          error_message=f"Failed to process A2A response: {e}",
      )

  async def _cancel_remote_task(
      self,
      a2a_client: A2AClient,
      task_id: str,
      metadata: dict[str, Any] | None,
      call_context: Any,
  ) -> None:
    t = self._timeout
    budget = _CANCEL_TASK_TIMEOUT
    if isinstance(t, (int, float)) and not isinstance(t, bool):
      if math.isfinite(t) and t > 0:
        budget = min(float(t), _CANCEL_TASK_TIMEOUT)

    async def _run_cancel() -> None:
      try:
        async with asyncio.timeout(budget):
          await _compat.cancel_task(
              a2a_client,
              task_id=task_id,
              request_metadata=metadata,
              context=call_context,
          )
      except Exception as exc:  # pylint: disable=broad-except
        detail: Any = (
            f"timed out after {budget:.1f}s"
            if isinstance(exc, TimeoutError)
            else exc
        )
        logger.warning(
            "Failed to cancel remote A2A task %s for %s: %s",
            task_id,
            self.name,
            detail,
        )

    rpc_task = asyncio.create_task(_run_cancel())
    rpc_task.add_done_callback(_consume_task_exception)
    await asyncio.shield(rpc_task)

  async def _stream_a2a_responses(
      self,
      a2a_client: A2AClient,
      a2a_request: A2AMessage,
      parameters: ParametersConfig,
      ctx: InvocationContext,
      tracker: _ClientTaskCancelTracker,
  ) -> AsyncGenerator[Any, None]:
    if _is_context_aborted(ctx):
      tracker.aborted_cooperatively = True
      return
    cancel_ctx = _copy_call_context(parameters.client_call_context)
    cancel_meta = (
        dict(parameters.request_metadata)
        if parameters.request_metadata
        else None
    )
    abort_events = _same_loop_abort_events(ctx, asyncio.get_running_loop())
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    pull_next = asyncio.Event()

    async def _drive() -> None:
      try:
        tracker.armed = True
        async with Aclosing(
            _compat.send_message(
                a2a_client,
                request=a2a_request,
                request_metadata=parameters.request_metadata,
                context=parameters.client_call_context,
            )
        ) as agen:
          async for raw_item in agen:
            tracker.observe_raw(raw_item)
            pull_next.clear()
            queue.put_nowait(("item", raw_item))
            await pull_next.wait()
        queue.put_nowait(("eof", None))
      except Exception as exc:  # pylint: disable=broad-except
        queue.put_nowait(("error", exc))

    drive_task = asyncio.create_task(_drive())
    drive_task.add_done_callback(_consume_task_exception)
    unwound = False
    try:
      while True:
        if not abort_events:
          kind, payload = await queue.get()
        else:
          get_t = asyncio.create_task(queue.get())
          waiters = [asyncio.create_task(ev.wait()) for ev in abort_events]
          try:
            done, _ = await asyncio.wait(
                {get_t, *waiters}, return_when=asyncio.FIRST_COMPLETED
            )
            if _is_context_aborted(ctx) or any(w in done for w in waiters):
              tracker.aborted_cooperatively = True
              break
            kind, payload = get_t.result()
          finally:
            for task in (get_t, *waiters):
              if not task.done():
                task.cancel()
            await asyncio.gather(get_t, *waiters, return_exceptions=True)
        if _is_context_aborted(ctx):
          tracker.aborted_cooperatively = True
          break
        if kind == "eof":
          tracker.completed_normally = True
          break
        if kind == "error":
          raise payload
        yield payload
        if _is_context_aborted(ctx):
          tracker.aborted_cooperatively = True
          break
        pull_next.set()
    except (asyncio.CancelledError, GeneratorExit):
      unwound = True
      raise
    finally:
      try:
        if not drive_task.done():
          drive_task.cancel()
        await asyncio.gather(drive_task, return_exceptions=True)
      finally:
        explicit = tracker.aborted_cooperatively or _is_context_aborted(ctx)
        should_attempt = unwound or tracker.aborted_cooperatively
        if should_attempt and tracker.should_cancel(
            ctx, explicit_abort=explicit
        ):
          assert tracker.task_id is not None
          await self._cancel_remote_task(
              a2a_client, tracker.task_id, cancel_meta, cancel_ctx
          )

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    """Core implementation for async agent execution."""
    # Tracks whether task control should be released back to the parent
    # coordinator and any error output to emit on early termination.
    should_release_task_control = False
    task_error_message: str | None = None
    a2a_request = None

    try:
      if self._auth_config:
        try:
          auth_request_event = await self._resolve_auth_credential(ctx)
        except Exception as e:  # pylint: disable=broad-except
          task_error_message = f"Failed to authenticate remote A2A agent: {e}"
          should_release_task_control = True
          yield _create_client_error_event(
              ctx=ctx, agent_name=self.name, error_message=task_error_message
          )
          return
        if auth_request_event:
          # A pause, not a failure: the invocation resumes once the client
          # supplies the credential, so a task keeps its control here.
          yield auth_request_event
          return

      try:
        a2a_client = await self._ensure_resolved(ctx)
      except Exception as e:
        task_error_message = f"Failed to initialize remote A2A agent: {e}"
        should_release_task_control = True
        yield _create_client_error_event(
            ctx=ctx, agent_name=self.name, error_message=task_error_message
        )
        return

      # Create A2A request for function response or regular message
      a2a_request = self._create_a2a_request_for_user_function_response(ctx)
      if not a2a_request:
        message_parts, context_id = self._build_message_parts_for_request(ctx)

        if not message_parts:
          logger.warning(
              "No parts to send to remote A2A agent. Emitting empty event."
          )
          task_error_message = "No parts to send to remote A2A agent."
          should_release_task_control = True
          yield Event(
              author=self.name,
              content=genai_types.Content(),
              invocation_id=ctx.invocation_id,
              branch=ctx.branch,
          )
          return
        session = getattr(ctx, "session", None)
        if self._config.forward_session_id_as_context_id == "namespaced":
          session_id = _namespaced_session_context_id(session)
        elif self._config.forward_session_id_as_context_id:
          session_id = getattr(session, "id", None)
        else:
          session_id = None
        a2a_request = A2AMessage(
            message_id=platform_uuid.new_uuid(),
            parts=message_parts,
            role=_compat.ROLE_USER,
            context_id=context_id or session_id,
            task_id=self._get_resumable_task_id(ctx, context_id),
        )

      # The builders walk the whole message: only pay for them when logging.
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(build_a2a_request_log(a2a_request))

      try:
        intercepted_request, parameters = (
            await execute_before_request_interceptors(
                self._config.request_interceptors, ctx, a2a_request
            )
        )

        if isinstance(intercepted_request, Event):
          task_error_message = "Request intercepted"
          should_release_task_control = True
          yield intercepted_request
          return
        a2a_request = intercepted_request

        # Backward compatibility
        if self._a2a_request_meta_provider:
          parameters.request_metadata = self._a2a_request_meta_provider(
              ctx, a2a_request
          )

        # The 1.x transports only send `service_parameters`. Merged here rather
        # than in the interceptor so later interceptors cannot be overridden.
        if _compat.IS_A2A_V1 and not self._use_legacy:
          if parameters.client_call_context is None:
            parameters.client_call_context = _compat.ClientCallContext()
          merge_extension_into_service_parameters(
              parameters.client_call_context,
              default_headers=getattr(self._httpx_client, "headers", None),
          )

        # TODO: Add support for requested_extension and
        # message_send_configuration once they are supported by the A2A client.
        # A single stateful normalizer per stream so incremental
        # status/artifact updates are aggregated into a running task (matching the
        # 0.3.x client behavior).
        cancel_tracker = _ClientTaskCancelTracker(
            getattr(a2a_request, "task_id", None)
        )
        normalize_stream_item = _compat.make_stream_normalizer()
        last_task = None
        async with Aclosing(
            self._stream_a2a_responses(
                a2a_client, a2a_request, parameters, ctx, cancel_tracker
            )
        ) as agen:
          async for raw_a2a_response in agen:
            a2a_response = normalize_stream_item(raw_a2a_response)
            # Walks the whole aggregated task, so it is built once per streamed
            # item: only pay for it when logging.
            if logger.isEnabledFor(logging.DEBUG):
              logger.debug(build_a2a_response_log(a2a_response))

            task = None
            metadata = None
            if isinstance(a2a_response, tuple):
              task = a2a_response[0]
              if task:
                metadata = task.metadata
                last_task = task
            else:
              metadata = a2a_response.metadata

            if metadata and _compat.metadata_get(
                metadata, _NEW_A2A_ADK_INTEGRATION_EXTENSION
            ):
              event = await self._handle_a2a_response_v2(a2a_response, ctx)
            else:
              event = await self._handle_a2a_response(a2a_response, ctx)
            if not event:
              continue

            event = await execute_after_request_interceptors(
                self._config.request_interceptors, ctx, a2a_response, event
            )
            if not event:
              continue

            # Add metadata about the request and response
            event.custom_metadata = event.custom_metadata or {}
            if a2a_request:
              event.custom_metadata[A2A_METADATA_PREFIX + "request"] = (
                  _compat.a2a_to_dict(a2a_request)
              )
            # If the response is a ClientEvent, record the task state; otherwise,
            # record the message object.
            if isinstance(a2a_response, tuple):
              event.custom_metadata[A2A_METADATA_PREFIX + "response"] = (
                  _compat.a2a_to_dict(a2a_response[0])
              )
            else:
              event.custom_metadata[A2A_METADATA_PREFIX + "response"] = (
                  _compat.a2a_to_dict(a2a_response)
              )

            if self.mode == AgentMode.TASK and is_finish_task_terminal_fr(
                event
            ):
              args = _find_finish_task_args_from_history(
                  ctx.session, ctx.isolation_scope, completed_fr_event=event
              )
              if args is not None:
                wrapper_key = get_output_wrapper_key(self.output_schema)
                if wrapper_key and wrapper_key in args:
                  event.output = args[wrapper_key]
                else:
                  event.output = args
              else:
                # Without the call, use the text unless the task failed.
                text_out = ""
                if any(
                    fr.name == FINISH_TASK_TOOL_NAME
                    and (fr.response or {}).get("result")
                    == FINISH_TASK_SUCCESS_RESULT
                    for fr in event.get_function_responses()
                ):
                  text_out = extract_text_from_content(event.content)
                if text_out and self.output_schema is None:
                  event.output = {FINISH_TASK_DEFAULT_WRAPPER_KEY: text_out}
                elif text_out and annotation_expects_str(self.output_schema):
                  event.output = text_out
                else:
                  # An unset output would strand the delegation.
                  event.output = {}
                  logger.warning(
                      "Could not find finish_task arguments for isolation"
                      " scope '%s'. Completing the task with an empty"
                      " output.",
                      ctx.isolation_scope,
                  )
              # Yield the semantic output event so the parent runner can capture
              # the final task output and record the tool response in history.
              cancel_tracker.completed_normally = True
              yield event
              # Mark the agent as finished so parent coordinator regains control.
              # Returning early terminates the stream reader, ignoring any legacy
              # duplicate FRs sent by the server at the end of the run.
              should_release_task_control = True
              return

            yield event

            if self.mode == AgentMode.TASK and task:
              if task.status and task.status.state in (
                  _compat.TS_FAILED,
                  _compat.TS_CANCELED,
              ):
                is_cancel = task.status.state == _compat.TS_CANCELED
                logger.warning(
                    "Remote task reported %s state. Yielding error event and "
                    "releasing control.",
                    "canceled" if is_cancel else "failure",
                )
                error_text = "Unknown error"
                if is_cancel:
                  error_text = "Task canceled"
                elif event:
                  error_text = (
                      _text_from_content(event.content) or "Unknown error"
                  )

                error_event, failure_event = _create_task_failure_events(
                    error_text=error_text,
                    ctx=ctx,
                    agent_name=self.name,
                    task_id=task.id,
                    a2a_request=a2a_request,
                )
                yield error_event
                yield failure_event
                should_release_task_control = True
                return

        if cancel_tracker.aborted_cooperatively:
          return

        if (
            last_task
            and last_task.status
            and last_task.status.state in _UNFINISHED_TASK_STATES
        ):
          task_error_message = (
              "A2A response stream ended before task"
              f" {last_task.id} reached a terminal state."
          )
          logger.error(task_error_message)
          should_release_task_control = True
          yield _create_client_error_event(
              ctx=ctx,
              agent_name=self.name,
              error_message=task_error_message,
              a2a_request=a2a_request,
          )

      except _compat.A2A_HTTP_ERRORS as e:
        error_message = f"A2A request failed: {e}"
        task_error_message = error_message
        should_release_task_control = True
        logger.error(error_message)
        status_code: object = getattr(e, "status_code", None)
        yield _create_client_error_event(
            ctx=ctx,
            agent_name=self.name,
            error_message=error_message,
            a2a_request=a2a_request,
            extra_metadata={
                A2A_METADATA_PREFIX + "status_code": str(status_code)
            },
        )

      except Exception as e:
        error_message = f"A2A request failed: {e}"
        task_error_message = error_message
        should_release_task_control = True
        logger.error(error_message)
        yield _create_client_error_event(
            ctx=ctx,
            agent_name=self.name,
            error_message=error_message,
            a2a_request=a2a_request,
        )

    except BaseException:
      # Every release path leaves the try normally. Unwinding on close,
      # cancellation or an error must not yield, so skip the release events.
      should_release_task_control = False
      raise
    finally:
      if self.mode == AgentMode.TASK and should_release_task_control:
        if task_error_message is not None:
          yield _create_finish_task_event(
              ctx=ctx,
              agent_name=self.name,
              error_message=task_error_message,
              is_error=True,
          )
        ctx.set_agent_state(self.name, end_of_agent=True)
        yield self._create_agent_state_event(ctx)

  async def _run_live_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    """Core implementation for live agent execution (not implemented)."""
    raise NotImplementedError(
        f"_run_live_impl for {type(self)} via A2A is not implemented."
    )
    # This makes the function into an async generator but the yield is still unreachable
    yield

  # Task states that represent in-progress or input-awaiting work.
  # Events stamped with one of these states carry intermediate or
  # waiting-for-input content, never the final answer, so they must
  # not be promoted to the workflow node's output. A2A 0.3 serializes the
  # state with hyphenated names, A2A 1.x with the proto enum names.
  _NON_FINAL_TASK_STATES = frozenset({
      "submitted",
      "working",
      "input-required",
      "auth-required",
      "unknown",
      "TASK_STATE_SUBMITTED",
      "TASK_STATE_WORKING",
      "TASK_STATE_INPUT_REQUIRED",
      "TASK_STATE_AUTH_REQUIRED",
      "TASK_STATE_UNSPECIFIED",
  })
  _FAILED_TASK_STATES = frozenset({"failed", "TASK_STATE_FAILED"})

  async def _run_impl(
      self,
      *,
      ctx: Any,
      node_input: Any,
  ) -> AsyncGenerator[Any, None]:
    """Runs the agent as a workflow node.

    Promotes textual response content to ``event.output`` so the
    workflow scheduler propagates it downstream. Without this, a
    ``JoinNode`` that aggregates parallel ``RemoteA2aAgent`` predecessors
    sees ``None`` for each predecessor because ``BaseAgent._run_impl``
    never sets ``event.output`` and ``RemoteA2aAgent`` carries its
    response only in ``event.content``.

    A node may produce at most one output (``Context.output`` raises
    ``ValueError`` on a second assignment), so promotion is gated to
    the first terminal A2A event of the run. Non-final task states and
    later events are passed through untouched.

    In task mode, a task that fails sets the output to
    ``{"error": message}``, so the parent's delegating call gets a response.
    It is set on ``ctx`` rather than yielded, because a failure is not a
    result and must not be validated against ``output_schema``.
    """
    promoted = False
    async with Aclosing(
        super()._run_impl(ctx=ctx, node_input=node_input)
    ) as agen:
      async for event in agen:
        if (
            self.mode != AgentMode.TASK
            and not promoted
            and self._promote_response_to_output(event, ctx.node_path)
        ):
          promoted = True
        if (
            self.mode == "task"
            and event.error_message
            and is_finish_task_terminal_fr(event)
        ):
          ctx.output = {"error": event.error_message}
        yield event

  def _promote_response_to_output(self, event: Event, node_path: str) -> bool:
    """Sets ``event.output`` from non-thought text parts, if eligible.

    Returns True iff this call assigned ``event.output``. Skips:

    * partial events and events whose ``event.output`` is already set;
    * error events from a failed A2A task. An error code on a completed
      task (e.g. a ``MAX_TOKENS`` finish reason) still yields the answer;
    * events that do not belong to this node. ``BaseAgent._run_impl``
      stamps ``event.node_info.path`` with this node's path only for the
      agent's own events, so matching on the path uniquely identifies the
      node in the workflow hierarchy even when agent names collide across
      branches;
    * events whose content carries only thoughts, function calls, or
      function responses (e.g. ``input_required`` mock function calls);
    * events whose A2A task state is non-final (``submitted``,
      ``working``, ``input-required``, ``auth-required``, ``unknown``).
      Streaming converters do not always mark ``working`` text as
      ``thought=True``, so the task-state check guards against
      promoting an intermediate streaming chunk and then raising on the
      true final event.
    """
    if event.partial or event.output is not None:
      return False
    if event.node_info.path != node_path:
      return False
    if not event.content or not event.content.parts:
      return False

    response_meta = (event.custom_metadata or {}).get(
        A2A_METADATA_PREFIX + "response"
    )
    if isinstance(response_meta, dict):
      status = response_meta.get("status")
      # A2A 1.x MessageToDict omits the default TASK_STATE_UNSPECIFIED.
      state = (
          status.get("state", "TASK_STATE_UNSPECIFIED")
          if isinstance(status, dict)
          else None
      )
      if state in self._NON_FINAL_TASK_STATES:
        return False
      if event.error_code is not None and state in self._FAILED_TASK_STATES:
        return False

    text = extract_text_from_content(event.content)
    if not text:
      return False
    event.output = text
    event.node_info.message_as_output = True
    return True

  async def cleanup(self) -> None:
    """Clean up resources, especially the HTTP client if owned by this agent."""
    if not self._httpx_client_needs_cleanup:
      return
    resolution = self._resolution
    current_loop = asyncio.get_running_loop()
    owned = [(current_loop, resolution.shared_clients)]
    owned += list(resolution.clients_by_loop.items())
    resolution.clients_by_loop.clear()
    closed: set[int] = set()
    for loop, clients in owned:
      client = clients.httpx_client
      if client is None:
        continue
      clients.httpx_client = None
      # The A2A client sends through the closed transport, so the next turn
      # builds a new one.
      clients.a2a_client = None
      clients.is_resolved = False
      if id(client) in closed:
        continue
      closed.add(id(client))
      if loop is not current_loop:
        if loop.is_running():
          # Its loop is running in another thread, so close it there.
          asyncio.run_coroutine_threadsafe(client.aclose(), loop)
        else:
          # A stopped or closed loop would never run a scheduled close, and
          # its connections cannot be closed from this loop, so it is dropped.
          logger.debug(
              "Dropped HTTP client of agent %s opened on a loop that is not"
              " running",
              self.name,
          )
        continue
      try:
        await client.aclose()
        logger.debug("Closed HTTP client for agent %s", self.name)
      except Exception as e:
        logger.warning(
            "Failed to close HTTP client for agent %s: %s",
            self.name,
            e,
        )
