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

# NOTE:
#
#    We expect that the underlying GenAI SDK will provide a certain
#    level of tracing and logging telemetry aligned with Open Telemetry
#    Semantic Conventions (such as logging prompts, responses,
#    request properties, etc.) and so the information that is recorded by the
#    Agent Development Kit should be focused on the higher-level
#    constructs of the framework that are not observable by the SDK.

from __future__ import annotations

from collections.abc import AsyncIterator
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import asynccontextmanager
from contextlib import contextmanager
from contextlib import ExitStack
import logging
import os
import re
from typing import Any
from typing import Final
from typing import TYPE_CHECKING

from google.genai import types
from opentelemetry import _logs
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry._logs import LogRecord
from opentelemetry._logs import SeverityNumber
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_AGENT_DESCRIPTION
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_AGENT_NAME
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_CONVERSATION_ID
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_OPERATION_NAME
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_PROVIDER_NAME
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_REQUEST_MAX_TOKENS
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_REQUEST_MODEL
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_REQUEST_TOP_P
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_RESPONSE_FINISH_REASONS
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_RESPONSE_MODEL
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_SYSTEM
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_TOOL_CALL_ARGUMENTS
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_TOOL_CALL_ID
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_TOOL_CALL_RESULT
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_TOOL_DESCRIPTION
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_TOOL_NAME
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_TOOL_TYPE
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GenAiProviderNameValues
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GenAiSystemValues
from opentelemetry.semconv._incubating.attributes.process_attributes import PROCESS_EXIT_CODE
from opentelemetry.semconv._incubating.attributes.user_attributes import USER_ID
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv.attributes.http_attributes import HTTP_REQUEST_METHOD
from opentelemetry.semconv.attributes.http_attributes import HTTP_RESPONSE_STATUS_CODE
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS
from opentelemetry.semconv.attributes.server_attributes import SERVER_PORT
from opentelemetry.semconv.attributes.url_attributes import URL_FULL
from opentelemetry.semconv.schemas import Schemas
from opentelemetry.trace import Span
from opentelemetry.trace import Status
from opentelemetry.trace import StatusCode
from opentelemetry.util.types import AttributeValue
from pydantic_core import to_jsonable_python
from typing_extensions import deprecated

from . import _genai_instrumentor
from .. import version
from ..auth.auth_credential import _redact_credential_secrets
from ..utils.env_utils import is_enterprise_mode_enabled
from ..utils.model_name_utils import extract_model_name
from ..utils.model_name_utils import is_gemini_model
from ._adk_attributes import ADK_EXPERIMENTAL_CONTEXT_CACHE_CONTENTS_COUNT
from ._adk_attributes import ADK_EXPERIMENTAL_CONTEXT_CACHE_FINGERPRINT
from ._adk_attributes import ADK_EXPERIMENTAL_CONTEXT_CACHE_HIT
from ._adk_attributes import ADK_EXPERIMENTAL_CONTEXT_CACHE_INVOCATIONS_USED
from ._adk_attributes import ADK_EXPERIMENTAL_GROUNDING_CHUNK_COUNT
from ._adk_attributes import ADK_EXPERIMENTAL_GROUNDING_QUERY_COUNT
from ._adk_attributes import ADK_EXPERIMENTAL_GROUNDING_SOURCE_URIS
from ._adk_attributes import ADK_EXPERIMENTAL_GROUNDING_WEB_SEARCH_QUERIES
from ._adk_attributes import ADK_SKILL_ADDITIONAL_TOOLS
from ._decorators import experimental_telemetry
from ._experimental_semconv import maybe_log_completion_details
from ._experimental_semconv import set_operation_details_attributes_from_request
from ._experimental_semconv import set_operation_details_attributes_from_response
from ._experimental_semconv import set_operation_details_common_attributes
from ._finish_reason import is_reported_finish_reason
from ._schema_version import resolve_schema_version
from ._schema_version import SCHEMA_VERSION_SEMCONV_ALIGNED
from ._serialization import _mask_credential_values
from ._serialization import safe_json_serialize
from ._stable_semconv import choice_body
from ._stable_semconv import GEN_AI_CHOICE_EVENT
from ._stable_semconv import GEN_AI_SYSTEM_MESSAGE_EVENT
from ._stable_semconv import GEN_AI_USER_MESSAGE_EVENT
from ._stable_semconv import OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT
from ._stable_semconv import system_message_body
from ._stable_semconv import USER_CONTENT_ELIDED
from ._stable_semconv import user_message_body
from ._token_usage import TokenUsage
from .context import _TRUTHY_ENV_VALUES
from .context import ContentCapturingMode
from .context import TelemetryConfig

# Use the import symbols once the minimum OpenTelemetry SDK version is updated to 1.40.0
# from opentelemetry.semconv._incubating.attributes.mcp_attributes import MCP_PROTOCOL_VERSION
# from opentelemetry.semconv._incubating.attributes.mcp_attributes import MCP_SESSION_ID
MCP_PROTOCOL_VERSION: Final[str] = "mcp.protocol.version"
MCP_SESSION_ID: Final[str] = "mcp.session.id"

# By default some ADK spans include attributes with potential PII data.
# This env, when set to false, allows to disable populating those attributes.
ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"

# Used to associate a span with a destination resource for AppHub. Tools with
# this key in their BaseTool.custom_metadata will have the mapping added as a
# span attribute
GCP_MCP_SERVER_DESTINATION_ID = "gcp.mcp.server.destination.id"

# Event name for the log record of one HTTP exchange with an MCP server. OTel's
# MCP conventions define attributes but no event for the transport hop, so this
# one is ADK's own, and lives in the `adk.experimental.*` namespace: emitted
# only under `ADK_EXPERIMENTAL_TELEMETRY`, and free to be renamed or dropped
# the moment a standard covers it -- either a generic HTTP client
# response-end event, or body capture in
# `opentelemetry-instrumentation-httpx`. The attributes on it are the
# semconv-defined ones.
_ADK_EXPERIMENTAL_MCP_HTTP_RESPONSE_END_EVENT: Final[str] = (
    "adk.experimental.mcp.http.client.response.end"
)

# Payload attribute names from the HTTP body conventions
# (open-telemetry/semantic-conventions#3521), merged but not in any released
# `opentelemetry-semconv`. Named here rather than imported until one has them.
_HTTP_REQUEST_BODY_CONTENT: Final[str] = "http.request.body.content"
_HTTP_RESPONSE_BODY_CONTENT: Final[str] = "http.response.body.content"
_HTTP_REQUEST_HEADER_TEMPLATE: Final[str] = "http.request.header.{}"
_HTTP_RESPONSE_HEADER_TEMPLATE: Final[str] = "http.response.header.{}"

# Opt-in for the payload on the record above. That semconv PR requires body
# capture to be off by default and leaves the switch to the instrumentation, so
# this is ADK's own and defaults off. Deliberately not the GenAI content knob:
# agreeing to record prompt content is not the same decision as agreeing to
# export raw HTTP payloads.
_ADK_CAPTURE_MCP_HTTP_BODIES: Final[str] = "ADK_CAPTURE_MCP_HTTP_BODIES"

# Which headers to record. Nothing is recorded that these do not name: the
# semconv default is to capture no header, because any of them can carry a
# credential the redaction list has not heard of yet. They are the same env
# vars `opentelemetry-instrumentation-httpx` reads, so one setting configures
# the HTTP client span and this record alike. Comma-separated names or regexes,
# matched case-insensitively against the whole header name.
_OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST: Final[str] = (
    "OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST"
)
_OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_RESPONSE: Final[str] = (
    "OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_RESPONSE"
)

# Skill telemetry attributes.
GEN_AI_SKILL_NAME = "gen_ai.skill.name"
GEN_AI_SKILL_DESCRIPTION = "gen_ai.skill.description"
GEN_AI_SKILL_SOURCE_URI = "gen_ai.skill.source.uri"
GEN_AI_SKILL_RESOURCE_NAME = "gen_ai.skill.resource.name"

# Silence unused warnings, but keep the public interface the same.
_ = OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT

_warned_missing_event_only_key = False

# Needed to avoid circular imports
if TYPE_CHECKING:
  from opentelemetry.util.types import AnyValue

  from ..agents.base_agent import BaseAgent
  from ..agents.invocation_context import InvocationContext
  from ..events.event import Event
  from ..models.cache_metadata import CacheMetadata
  from ..models.llm_request import LlmRequest
  from ..models.llm_response import LlmResponse
  from ..tools.base_tool import BaseTool
  from ..workflow._base_node import BaseNode
  from ._instrumentation import SkillLoadTelemetry
  from ._instrumentation import SkillResourceLoadTelemetry
  from ._instrumentation import SkillScriptExecutionTelemetry

tracer = trace.get_tracer(
    instrumenting_module_name="gcp.vertex.agent",
    instrumenting_library_version=version.__version__,
    schema_url=Schemas.V1_36_0.value,
)

otel_logger = _logs.get_logger(
    instrumenting_module_name="gcp.vertex.agent",
    instrumenting_library_version=version.__version__,
    schema_url=Schemas.V1_36_0.value,
)

logger = logging.getLogger("google_adk." + __name__)


def resolve_error_type(error: BaseException) -> str:
  """Derives a higher-resolution ``error.type`` label for a failure.

  Prefers, in order: a pre-classified ``error_type`` carried by ADK errors; the
  HTTP status code for ``google.genai`` ``APIError``s (e.g. ``429``, since the
  SDK collapses every 4xx into ``ClientError`` and every 5xx into
  ``ServerError``); finally the class name.
  """
  from google.genai import errors as genai_errors

  custom_error_type = getattr(error, "error_type", None)
  if custom_error_type is not None:
    return str(custom_error_type)
  if isinstance(error, genai_errors.APIError):
    return str(error.code)
  return type(error).__name__


@contextmanager
def _start_as_current_span(name: str, **kwargs: Any) -> Iterator[Span]:
  """Opens a span with ``tracer`` that names the error escaping it, if any.

  OpenTelemetry marks such a span ERROR on its own, but only ``error.type``
  says which error it was, and the metric for the same operation records it.
  """
  with tracer.start_as_current_span(name, **kwargs) as span:
    try:
      yield span
    except Exception as e:
      span.set_attribute(ERROR_TYPE, resolve_error_type(e))
      raise


@contextmanager
def _start_inference_span(llm_request: LlmRequest) -> Iterator[Span]:
  """Opens ADK's own inference span, which OTel GenAI instrumentations defer to.

  opentelemetry-util-genai >= 1.3b0 records nothing for an inference started
  under a context that marks an enclosing inference, so the google-genai
  instrumentor does not record the call this span already records, wherever
  it sits among the SDK's wrappers. Older util-genai releases lack this, so for
  them ADK unwraps the instrumentor instead.
  """
  with _start_as_current_span(
      f"generate_content {llm_request.model or ''}".strip()
  ) as span:
    try:
      from opentelemetry.util.genai.invocation import CLIENT_INFERENCE_CONTEXT_KEY
      from opentelemetry.util.genai.invocation import InferenceData
    except ImportError:
      yield span
      return
    token = otel_context.attach(
        otel_context.set_value(CLIENT_INFERENCE_CONTEXT_KEY, InferenceData())
    )
    try:
      yield span
    finally:
      otel_context.detach(token)


def trace_agent_invocation(
    span: trace.Span, agent: BaseAgent, ctx: InvocationContext
) -> None:
  """Sets span attributes immediately available on agent invocation according to OTEL semconv version 1.37.

  Args:
    span: Span on which attributes are set.
    agent: Agent from which attributes are gathered.
    ctx: InvocationContext from which attributes are gathered.

  Inference related fields are not set, because the OpenTelemetry semantic
    conventions plan to remove them from the invoke_agent span.

  `gen_ai.agent.id` is not set because currently it's unclear what attributes
    this field should have, specifically:
  - In which scope should it be unique (globally, given project, given agentic
    flow, given deployment).
  - Should it be unchanging between deployments, and how this should this be
    achieved.

  `gen_ai.data_source.id` is not set because it's not available.
  Closest type which could contain this information is types.GroundingMetadata,
    which does not have an ID.

  `server.*` attributes are not set pending confirmation from aabmass.
  """

  # Required
  span.set_attribute(GEN_AI_OPERATION_NAME, "invoke_agent")

  # Conditionally Required
  span.set_attribute(GEN_AI_AGENT_DESCRIPTION, agent.description)

  span.set_attribute(GEN_AI_AGENT_NAME, agent.name)
  span.set_attribute(GEN_AI_CONVERSATION_ID, ctx.session.id)


def trace_tool_call(
    tool: BaseTool,
    args: dict[str, object],
    function_response_event: Event | None,
    error: Exception | None = None,
    span: Span | None = None,
    error_type: str | None = None,
    invocation_context: InvocationContext | None = None,
) -> None:
  """Traces tool call.

  Args:
    tool: The tool that was called.
    args: The arguments to the tool call.
    function_response_event: The event with the function response details.
    error: The exception raised during tool execution, if any.
    span: The span to record attributes on. If None, uses current span.
    error_type: An error type string detected from the tool's response dict
      (e.g., "HTTP_ERROR", "MCP_TOOL_ERROR"). Used when the tool returned an
      error as a dict rather than raising an exception. Ignored if `error` is
      also set (exception takes precedence).
    invocation_context: Optional invocation context. Forwarded so its
      ``run_config.telemetry`` overrides the env-var content toggle.
  """
  span = span or trace.get_current_span()
  if not span.is_recording():
    return

  telemetry_config = _telemetry_config_from_invocation_context(
      invocation_context
  )

  span.set_attribute(GEN_AI_OPERATION_NAME, "execute_tool")

  span.set_attribute(GEN_AI_TOOL_DESCRIPTION, tool.description)
  span.set_attribute(GEN_AI_TOOL_NAME, tool.name)

  # e.g. FunctionTool
  span.set_attribute(GEN_AI_TOOL_TYPE, tool.__class__.__name__)

  if (
      invocation_context is not None
      and (agent := invocation_context.agent) is not None
  ):
    span.set_attribute(GEN_AI_AGENT_NAME, agent.name)

  failure_type: str | None = None
  if error is not None:
    failure_type = resolve_error_type(error)
    span.record_exception(error)
  elif error_type is not None:
    failure_type = error_type
  if failure_type is not None:
    span.set_attribute(ERROR_TYPE, failure_type)
    # Without an explicit error status the span renders as successful, which
    # hides tools that reported a failure as a response dict instead of
    # raising. The description repeats the type rather than the error message
    # so no tool content lands in an attribute the content toggle cannot gate.
    span.set_status(Status(StatusCode.ERROR, failure_type))

  # Special case for client side association with a remote tool call
  if (
      tool.custom_metadata
      and GCP_MCP_SERVER_DESTINATION_ID in tool.custom_metadata
  ):
    destination_id = tool.custom_metadata[GCP_MCP_SERVER_DESTINATION_ID]
    span.set_attribute(GCP_MCP_SERVER_DESTINATION_ID, destination_id)

  legacy = resolve_schema_version() < SCHEMA_VERSION_SEMCONV_ALIGNED
  if legacy:
    # Setting empty llm request and response (as UI expect these) while not
    # applicable for tool_response.
    span.set_attribute("gcp.vertex.agent.llm_request", "{}")
    span.set_attribute("gcp.vertex.agent.llm_response", "{}")

    if telemetry_config.should_add_content_to_legacy_spans:
      span.set_attribute(
          "gcp.vertex.agent.tool_call_args",
          safe_json_serialize(args),
      )
    else:
      span.set_attribute("gcp.vertex.agent.tool_call_args", "{}")

  # Tracing tool response
  tool_call_id = "<not specified>"
  tool_response: str | dict[str, object] = "<not specified>"
  has_response = False
  if (
      function_response_event is not None
      and function_response_event.content is not None
      and function_response_event.content.parts
  ):
    response_parts = function_response_event.content.parts
    function_response = response_parts[0].function_response
    if function_response is not None:
      if function_response.id is not None:
        tool_call_id = function_response.id
      if function_response.response is not None:
        tool_response = function_response.response
        has_response = True

  span.set_attribute(GEN_AI_TOOL_CALL_ID, tool_call_id)

  if not isinstance(tool_response, dict):
    tool_response = {"result": tool_response}
  if function_response_event is not None:
    span.set_attribute("gcp.vertex.agent.event_id", function_response_event.id)
  if legacy:
    if telemetry_config.should_add_content_to_legacy_spans:
      span.set_attribute(
          "gcp.vertex.agent.tool_response",
          _serialize_tool_response(tool_response),
      )
    else:
      span.set_attribute("gcp.vertex.agent.tool_response", "{}")
  elif telemetry_config.should_add_content_to_experimental_spans:
    span.set_attribute(GEN_AI_TOOL_CALL_ARGUMENTS, safe_json_serialize(args))
    if has_response:
      span.set_attribute(
          GEN_AI_TOOL_CALL_RESULT, _serialize_tool_response(tool_response)
      )


def _serialize_tool_response(tool_response: object) -> str:
  """Serializes a tool response with credential secrets redacted."""
  try:
    return safe_json_serialize(
        _mask_credential_values(
            tool_response,
            to_jsonable_python(
                tool_response, fallback=lambda _: "<not serializable>"
            ),
            by_alias=True,
        )
    )
  except Exception:  # pylint: disable=broad-exception-caught
    return "<not serializable>"


def _should_report_mcp_http_exchanges() -> bool:
  """Whether MCP HTTP exchanges are reported to OTel. Off unless asked for.

  The record is experimental (`adk.experimental.*`), so it rides on the
  experimental telemetry opt-in for the `mcp` feature. Resolved from the env
  rather than from `RunConfig.telemetry`, because the httpx response hook that
  reports an exchange has no invocation context to read a per-request override
  from.
  """
  return TelemetryConfig()._experimental_feature_enabled("mcp")


def _should_capture_mcp_http_bodies() -> bool:
  """Whether MCP HTTP payloads may be recorded. Off unless asked for."""
  return (
      os.getenv(_ADK_CAPTURE_MCP_HTTP_BODIES, "").strip().lower()
      in _TRUTHY_ENV_VALUES
  )


def _header_patterns(env_var: str) -> list[re.Pattern[str]]:
  """Compiles the header allowlist `env_var` holds, one regex per entry."""
  patterns = []
  for entry in os.getenv(env_var, "").split(","):
    entry = entry.strip()
    if not entry:
      continue
    try:
      patterns.append(re.compile(entry, re.IGNORECASE))
    except re.error:
      logger.warning(
          "Ignoring malformed header pattern %r in %s.", entry, env_var
      )
  return patterns


def _captured_headers(
    headers: Mapping[str, str], template: str, env_var: str
) -> dict[str, AttributeValue]:
  """Allowlisted headers, in the semconv `http.*.header.<key>` shape.

  Values arrive already redacted, so allowlisting a credential header yields
  the redaction marker rather than the secret.

  Args:
    headers: Headers of one side of the exchange, already redacted.
    template: Attribute name to format the lowercased header name into.
    env_var: Env var naming the headers to record.

  Returns:
    One `string[]` attribute per header the env var names.
  """
  allowlist = _header_patterns(env_var)
  captured: dict[str, AttributeValue] = {}
  for name, value in headers.items():
    lowered = name.lower()
    if any(pattern.fullmatch(lowered) for pattern in allowlist):
      captured[template.format(lowered)] = [value]
  return captured


def _trace_mcp_http_exchange(
    *,
    method: str,
    url: str,
    server_address: str | None,
    server_port: int | None,
    status_code: int,
    mcp_session_id: str | None,
    mcp_protocol_version: str | None,
    request_headers: Mapping[str, str],
    request_body: str | None,
    response_headers: Mapping[str, str],
    response_body: str | None,
) -> None:
  """Emits one DEBUG log record for an MCP server HTTP request/response pair.

  The record picks up the trace context active on the calling task: the
  enclosing `execute_tool` span for an inline tool call, or the session-creating
  invocation for exchanges the MCP client drives from a background task (notably
  the SSE message POST).

  Callers own the opt-in check (`_should_report_mcp_http_exchanges`), redaction
  and truncation. Headers named in the OTel capture env vars become semconv
  attributes; the bodies go in the record body and appear only when
  `ADK_CAPTURE_MCP_HTTP_BODIES` asks for them, because MCP payloads routinely
  carry user data.

  Args:
    method: HTTP method of the request.
    url: Request URL, already sanitized.
    server_address: Host the request was sent to, if known.
    server_port: Port the request was sent to, if known.
    status_code: HTTP status code of the response.
    mcp_session_id: MCP session this exchange belongs to, if known.
    mcp_protocol_version: MCP protocol version the exchange ran under, if known.
    request_headers: Request headers, already redacted.
    request_body: Request body, already truncated, or None if unread.
    response_headers: Response headers, already redacted.
    response_body: Response body, already truncated, `<SSE stream>` for a body
      that must not be read, or None if unread.
  """
  attributes: dict[str, AttributeValue] = {
      HTTP_REQUEST_METHOD: method,
      URL_FULL: url,
      HTTP_RESPONSE_STATUS_CODE: status_code,
  }
  if server_address:
    attributes[SERVER_ADDRESS] = server_address
  if server_port:
    attributes[SERVER_PORT] = server_port
  # The two facts a reader of an MCP exchange always wants are recorded as the
  # semconv attributes for them, so that reading them costs no header capture.
  if mcp_session_id:
    attributes[MCP_SESSION_ID] = mcp_session_id
  if mcp_protocol_version:
    attributes[MCP_PROTOCOL_VERSION] = mcp_protocol_version
  # HTTP semconv records `error.type` as the status code string.
  if status_code >= 400:
    attributes[ERROR_TYPE] = str(status_code)
  attributes.update(
      _captured_headers(
          request_headers,
          _HTTP_REQUEST_HEADER_TEMPLATE,
          _OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST,
      )
  )
  attributes.update(
      _captured_headers(
          response_headers,
          _HTTP_RESPONSE_HEADER_TEMPLATE,
          _OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_RESPONSE,
      )
  )

  if _should_capture_mcp_http_bodies():
    body = {
        _HTTP_REQUEST_BODY_CONTENT: request_body,
        _HTTP_RESPONSE_BODY_CONTENT: response_body,
    }
  else:
    body = {
        _HTTP_REQUEST_BODY_CONTENT: USER_CONTENT_ELIDED,
        _HTTP_RESPONSE_BODY_CONTENT: USER_CONTENT_ELIDED,
    }

  otel_logger.emit(
      LogRecord(
          event_name=_ADK_EXPERIMENTAL_MCP_HTTP_RESPONSE_END_EVENT,
          severity_number=SeverityNumber.DEBUG,
          body=body,
          attributes=attributes,
      )
  )


def trace_merged_tool_calls(
    response_event_id: str,
    function_response_event: Event,
    invocation_context: InvocationContext | None = None,
) -> None:
  """Traces merged tool call events.

  Calling this function is not needed for telemetry purposes. This is provided
  for preventing /debug/trace requests (typically sent by web UI).

  Args:
    response_event_id: The ID of the response event.
    function_response_event: The merged response event.
    invocation_context: Optional invocation context. Forwarded so its
      ``run_config.telemetry`` overrides the env-var content toggle.
  """
  span = trace.get_current_span()
  if not span.is_recording():
    return

  telemetry_config = _telemetry_config_from_invocation_context(
      invocation_context
  )

  span.set_attribute(GEN_AI_OPERATION_NAME, "execute_tool")
  span.set_attribute(GEN_AI_TOOL_NAME, "(merged tools)")
  span.set_attribute(GEN_AI_TOOL_DESCRIPTION, "(merged tools)")
  span.set_attribute(GEN_AI_TOOL_CALL_ID, response_event_id)

  if resolve_schema_version() >= SCHEMA_VERSION_SEMCONV_ALIGNED:
    # Each merged call has its own `execute_tool` span carrying its content.
    span.set_attribute("gcp.vertex.agent.event_id", response_event_id)
    return

  # Pending cleanup: drop these placeholder attributes once no downstream
  # consumer reads them.
  span.set_attribute("gcp.vertex.agent.tool_call_args", "N/A")
  span.set_attribute("gcp.vertex.agent.event_id", response_event_id)
  if telemetry_config.should_add_content_to_legacy_spans:
    # Only the responses: actions carry session state, credentials included.
    content = function_response_event.content
    parts = (content.parts or []) if content else []
    try:
      tool_response_json = safe_json_serialize([
          _redact_credential_secrets(
              _mask_credential_values(
                  part.function_response,
                  part.function_response.model_dump(
                      exclude_none=True, mode="json"
                  ),
                  by_alias=None,
              )
          )
          for part in parts
          if part.function_response is not None
      ])
    except Exception:  # pylint: disable=broad-exception-caught
      tool_response_json = "<not serializable>"

    span.set_attribute(
        "gcp.vertex.agent.tool_response",
        tool_response_json,
    )
  else:
    span.set_attribute("gcp.vertex.agent.tool_response", "{}")
  # Setting empty llm request and response (as UI expect these) while not
  # applicable for tool_response.
  span.set_attribute("gcp.vertex.agent.llm_request", "{}")
  span.set_attribute(
      "gcp.vertex.agent.llm_response",
      "{}",
  )


def _set_usage_metadata_attributes(
    span: Span,
    usage_metadata: types.GenerateContentResponseUsageMetadata | None,
) -> None:
  """Records usage metadata attributes on the given span."""
  if usage_metadata is None:
    return
  span.set_attributes(
      TokenUsage.from_usage_metadata(usage_metadata).to_attributes()
  )


@experimental_telemetry(gate="context_cache")
def _set_context_cache_attributes(
    span: Span,
    cache_metadata: CacheMetadata | None,
) -> None:
  """Records context cache state on the given span."""
  if cache_metadata is None:
    return
  attributes: dict[str, AttributeValue] = {
      ADK_EXPERIMENTAL_CONTEXT_CACHE_HIT: cache_metadata.cache_name is not None,
      ADK_EXPERIMENTAL_CONTEXT_CACHE_FINGERPRINT: cache_metadata.fingerprint,
      ADK_EXPERIMENTAL_CONTEXT_CACHE_CONTENTS_COUNT: (
          cache_metadata.contents_count
      ),
  }
  if cache_metadata.invocations_used is not None:
    attributes[ADK_EXPERIMENTAL_CONTEXT_CACHE_INVOCATIONS_USED] = (
        cache_metadata.invocations_used
    )
  span.set_attributes(attributes)


def _grounding_source_uris(
    grounding_chunks: Sequence[types.GroundingChunk],
) -> list[str]:
  """Returns the distinct source URIs of the chunks, in first-seen order."""
  uris: dict[str, None] = {}
  for chunk in grounding_chunks:
    candidates = (
        chunk.web and chunk.web.uri,
        chunk.retrieved_context and chunk.retrieved_context.uri,
        chunk.maps and chunk.maps.uri,
        # An image result's source is the page it came from, not the image.
        chunk.image and chunk.image.source_uri,
    )
    for uri in candidates:
      if uri:
        uris[uri] = None
  return list(uris)


@experimental_telemetry(gate="grounding")
def _set_grounding_attributes(
    span: Span,
    grounding_metadata: types.GroundingMetadata | None,
    capture_content: bool,
) -> None:
  """Records what a built-in grounding tool did on the given span.

  A built-in tool such as `google_search` runs inside the model call, so it
  has no tool span of its own and the grounding metadata on the response is
  the only record that it ran. The counts are always recorded. The queries
  and the source URIs reveal what the user asked about, so they are recorded
  only when `capture_content` is set.
  """
  if grounding_metadata is None:
    return
  web_search_queries = [
      query for query in grounding_metadata.web_search_queries or () if query
  ]
  grounding_chunks = grounding_metadata.grounding_chunks or []
  attributes: dict[str, AttributeValue] = {
      ADK_EXPERIMENTAL_GROUNDING_QUERY_COUNT: len(set(web_search_queries)),
      ADK_EXPERIMENTAL_GROUNDING_CHUNK_COUNT: len(grounding_chunks),
  }
  if capture_content:
    if web_search_queries:
      attributes[ADK_EXPERIMENTAL_GROUNDING_WEB_SEARCH_QUERIES] = (
          web_search_queries
      )
    if source_uris := _grounding_source_uris(grounding_chunks):
      attributes[ADK_EXPERIMENTAL_GROUNDING_SOURCE_URIS] = source_uris
  span.set_attributes(attributes)


def _start_call_llm_span(
    caller_context: otel_context.Context,
) -> Span | None:
  """Starts the `call_llm` span; None under schema v2, which has no such span."""
  if resolve_schema_version() >= SCHEMA_VERSION_SEMCONV_ALIGNED:
    return None
  return tracer.start_span("call_llm", context=caller_context)


def trace_call_llm(
    invocation_context: InvocationContext,
    event_id: str,
    llm_request: LlmRequest,
    llm_response: LlmResponse,
    span: Span | None = None,
) -> None:
  """Records the `call_llm` attributes. A no-op under schema v2.

  Args:
    invocation_context: The invocation context for the current agent run.
    event_id: The ID of the event.
    llm_request: The LLM request object.
    llm_response: The LLM response object.
    span: The `call_llm` span to record on. Defaults to the current span.
  """
  if resolve_schema_version() >= SCHEMA_VERSION_SEMCONV_ALIGNED:
    # No `call_llm` span under v2; `span` is some other span.
    return
  if span is None:
    span = trace.get_current_span()
  if not span.is_recording():
    return

  telemetry_config = _telemetry_config_from_invocation_context(
      invocation_context
  )
  # Special standard Open Telemetry GenaI attributes that indicate
  # that this is a span related to a Generative AI system.
  span.set_attribute("gen_ai.system", "gcp.vertex.agent")
  if llm_request.model is not None:
    span.set_attribute("gen_ai.request.model", llm_request.model)
  span.set_attribute(
      "gcp.vertex.agent.invocation_id", invocation_context.invocation_id
  )
  span.set_attribute(
      "gcp.vertex.agent.session_id", invocation_context.session.id
  )
  span.set_attribute("gcp.vertex.agent.event_id", event_id)
  # Consider removing once GenAI SDK provides a way to record this info.
  if telemetry_config.should_add_content_to_legacy_spans:
    span.set_attribute(
        "gcp.vertex.agent.llm_request",
        safe_json_serialize(_build_llm_request_for_trace(llm_request)),
    )
  else:
    span.set_attribute("gcp.vertex.agent.llm_request", "{}")
  # Consider removing once GenAI SDK provides a way to record this info.
  if llm_request.config:
    if llm_request.config.top_p:
      span.set_attribute(
          "gen_ai.request.top_p",
          llm_request.config.top_p,
      )
    if llm_request.config.max_output_tokens:
      span.set_attribute(
          "gen_ai.request.max_tokens",
          llm_request.config.max_output_tokens,
      )
    try:
      if (
          llm_request.config.thinking_config
          and llm_request.config.thinking_config.thinking_budget is not None
      ):
        span.set_attribute(
            "gen_ai.usage.experimental.reasoning_tokens_limit",
            llm_request.config.thinking_config.thinking_budget,
        )
    except AttributeError:
      pass

  if telemetry_config.should_add_content_to_legacy_spans:
    try:
      response_for_trace = llm_response
      if llm_response.content is not None:
        response_for_trace = llm_response.model_copy(
            update={"content": _summarize_inline_data(llm_response.content)}
        )
      llm_response_json = response_for_trace.model_dump_json(exclude_none=True)
    except Exception:  # pylint: disable=broad-exception-caught
      llm_response_json = "<not serializable>"

    span.set_attribute(
        "gcp.vertex.agent.llm_response",
        llm_response_json,
    )
  else:
    span.set_attribute("gcp.vertex.agent.llm_response", "{}")

  _set_usage_metadata_attributes(span, llm_response.usage_metadata)
  _set_context_cache_attributes(
      telemetry_config, span, getattr(llm_response, "cache_metadata", None)
  )
  _set_grounding_attributes(
      telemetry_config,
      span,
      getattr(llm_response, "grounding_metadata", None),
      telemetry_config.should_add_content_to_legacy_spans,
  )
  if response_model := _response_model(
      invocation_context, llm_response, llm_request
  ):
    span.set_attribute(GEN_AI_RESPONSE_MODEL, response_model)
  if is_reported_finish_reason(finish_reason := llm_response.finish_reason):
    span.set_attribute(GEN_AI_RESPONSE_FINISH_REASONS, [finish_reason.lower()])


def _without_thought_signature(part: types.Part) -> types.Part:
  """Returns ``part`` with any thought signature removed.

  A thought signature is opaque bytes that the model round-trips through the
  conversation, so it stays in history and is replayed on every later request.
  Serializing a part in JSON mode base64-encodes it onto a span attribute,
  which grows with the history on each call and carries nothing a reader of
  the trace can act on.

  Args:
    part: The part to copy.

  Returns:
    ``part`` itself when it carries no signature, otherwise a copy without one.
  """
  if part.thought_signature is None:
    return part
  return part.model_copy(update={"thought_signature": None})


def _summarize_inline_data(content: types.Content) -> types.Content:
  """Returns ``content`` with inline binary parts reduced to a description.

  Serializing a part in JSON mode base64-encodes its ``inline_data``, so a
  live session's audio chunks would otherwise be copied wholesale onto a span
  attribute. Only the mime type and byte count are kept.

  Args:
    content: The content to summarize.

  Returns:
    A copy of ``content`` whose inline binary parts carry a text description
    instead of the bytes.
  """
  parts = []
  for part in content.parts or []:
    blob = part.inline_data
    if blob is None:
      parts.append(_without_thought_signature(part))
      continue
    parts.append(
        types.Part(
            text=(
                f"<inline_data: {blob.mime_type or 'unknown'},"
                f" {len(blob.data or b'')} bytes>"
            )
        )
    )
  return types.Content(role=content.role, parts=parts)


def trace_send_data(
    invocation_context: InvocationContext,
    event_id: str,
    data: list[types.Content],
) -> None:
  """Traces the sending of data to the agent.

  This function records details about the data sent to the agent as
  attributes on the current OpenTelemetry span.

  Args:
    invocation_context: The invocation context for the current agent run.
    event_id: The ID of the event.
    data: A list of content objects.
  """
  telemetry_config = _telemetry_config_from_invocation_context(
      invocation_context
  )
  span = trace.get_current_span()
  span.set_attribute(
      "gcp.vertex.agent.invocation_id", invocation_context.invocation_id
  )
  span.set_attribute("gcp.vertex.agent.event_id", event_id)
  # Once instrumentation is added to the GenAI SDK, consider whether this
  # information still needs to be recorded by the Agent Development Kit.
  if telemetry_config.should_add_content_to_legacy_spans:
    span.set_attribute(
        "gcp.vertex.agent.data",
        safe_json_serialize([
            _summarize_inline_data(content).model_dump(
                exclude_none=True, mode="json"
            )
            for content in data
        ]),
    )
  else:
    span.set_attribute("gcp.vertex.agent.data", "{}")


def _build_compaction_attributes(
    *,
    session_id: str,
    trigger: str,
    summarizer_type: str,
    event_count: int,
    token_threshold: int | None = None,
    event_retention_size: int | None = None,
    compaction_interval: int | None = None,
    overlap_size: int | None = None,
) -> dict[str, AttributeValue]:
  """Builds span attributes for event compaction tracing."""
  attributes: dict[str, AttributeValue] = {
      GEN_AI_SYSTEM: _guess_gemini_system_name(),
      GEN_AI_OPERATION_NAME: "compact_events",
      GEN_AI_CONVERSATION_ID: session_id,
      "gen_ai.compaction.trigger": trigger,
      "gen_ai.compaction.summarizer_type": summarizer_type,
      "gen_ai.compaction.event_count": event_count,
  }
  if token_threshold is not None:
    attributes["gen_ai.compaction.token_threshold"] = token_threshold
  if event_retention_size is not None:
    attributes["gen_ai.compaction.event_retention_size"] = event_retention_size
  if compaction_interval is not None:
    attributes["gen_ai.compaction.compaction_interval"] = compaction_interval
  if overlap_size is not None:
    attributes["gen_ai.compaction.overlap_size"] = overlap_size
  return attributes


def _build_compaction_result_attributes(
    compacted_event: Event | None,
) -> dict[str, AttributeValue]:
  """Builds span attributes for compaction result."""
  if (
      compacted_event is None
      or compacted_event.actions is None
      or compacted_event.actions.compaction is None
  ):
    return {}

  attributes: dict[str, AttributeValue] = {}
  compaction = compacted_event.actions.compaction
  attributes["gen_ai.compaction.result_event_id"] = compacted_event.id
  if compaction.start_timestamp is not None:
    attributes["gen_ai.compaction.start_timestamp"] = compaction.start_timestamp
  if compaction.end_timestamp is not None:
    attributes["gen_ai.compaction.end_timestamp"] = compaction.end_timestamp
  return attributes


def _build_llm_request_for_trace(llm_request: LlmRequest) -> dict[str, object]:
  """Builds a dictionary representation of the LLM request for tracing.

  This function prepares a dictionary representation of the LlmRequest
  object, suitable for inclusion in a trace. It excludes fields that cannot
  be serialized (e.g., function pointers) and avoids sending bytes data.

  Args:
    llm_request: The LlmRequest object.

  Returns:
    A dictionary representation of the LLM request.
  """
  # Some fields in LlmRequest are function pointers and cannot be serialized.
  contents: list[dict[str, object]] = []
  result: dict[str, object] = {
      "model": llm_request.model,
      "config": llm_request.config.model_dump(
          exclude_none=True,
          exclude={
              "response_schema": True,
              # `http_options` carries caller-supplied credentials: `headers`
              # commonly holds an Authorization bearer token, and
              # `extra_body` / `*client_args` are free-form passthroughs that
              # can hold auth material too. None of it may reach an exported
              # span attribute. The client fields are also unserializable.
              "http_options": {
                  "httpx_client": True,
                  "httpx_async_client": True,
                  "aiohttp_client": True,
                  "headers": True,
                  "extra_body": True,
                  "client_args": True,
                  "async_client_args": True,
              },
          },
          mode="json",
      ),
      "contents": contents,
  }
  # We do not want to send bytes data to the trace.
  for content in llm_request.contents:
    parts = [
        _without_thought_signature(part)
        for part in content.parts or []
        if not part.inline_data
    ]
    contents.append(
        types.Content(role=content.role, parts=parts).model_dump(
            exclude_none=True, mode="json"
        )
    )
  return result


def _telemetry_config_from_invocation_context(
    invocation_context: InvocationContext | None,
) -> TelemetryConfig:
  """Returns ``invocation_context.run_config.telemetry`` if reachable, else ``None``."""
  if invocation_context is None:
    return TelemetryConfig()
  try:
    if (run_config := invocation_context.run_config) is None:
      return TelemetryConfig()
    return run_config.telemetry or TelemetryConfig()
  except AttributeError:
    logger.warning(
        "Failed to access run_config from invocation_context: type is %s",
        type(invocation_context).__name__,
    )
    return TelemetryConfig()


def _build_inference_attributes(
    agent: BaseAgent | BaseNode,
    invocation_context: InvocationContext,
    model_response_event: Event,
    telemetry_config: TelemetryConfig,
) -> tuple[
    dict[str, AttributeValue],
    dict[str, AttributeValue],
    dict[str, AttributeValue],
    dict[str, AttributeValue],
]:
  """Builds common, span, log-only, and delegated log-only inference attrs."""
  common_attributes: dict[str, AttributeValue] = {
      GEN_AI_AGENT_NAME: agent.name,
      GEN_AI_CONVERSATION_ID: invocation_context.session.id,
      "gcp.vertex.agent.event_id": model_response_event.id,
      "gcp.vertex.agent.invocation_id": invocation_context.invocation_id,
  }
  user_id = invocation_context.session.user_id
  span_attributes = dict(common_attributes)
  log_only_common_attributes: dict[str, AttributeValue] = {}
  if user_id is not None:
    log_only_common_attributes[USER_ID] = user_id
    if telemetry_config.should_add_user_id_to_spans:
      span_attributes[USER_ID] = user_id

  if (
      telemetry_config.store_user_id_mode is ContentCapturingMode.NO_CONTENT
      or telemetry_config.should_add_user_id_to_spans
  ):
    delegated_log_only_attributes: dict[str, AttributeValue] = {}
  else:
    delegated_log_only_attributes = dict(log_only_common_attributes)

  return (
      common_attributes,
      span_attributes,
      log_only_common_attributes,
      delegated_log_only_attributes,
  )


@deprecated("Replaced by use_inference_span to support experimental semconv.")
@contextmanager
def use_generate_content_span(
    llm_request: LlmRequest,
    invocation_context: InvocationContext,
    model_response_event: Event,
) -> Iterator[Span | None]:
  """Context manager encompassing `generate_content {model.name}` span.

  When an external library for inference instrumentation is installed (e.g.
  opentelemetry-instrumentation-google-genai),
  span creation is delegated to said library.
  """

  telemetry_config = _telemetry_config_from_invocation_context(
      invocation_context
  )
  agent = invocation_context.agent
  if agent is None:
    raise ValueError("The invocation context must have an agent.")
  (
      _,
      span_attributes,
      log_only_common_attributes,
      delegated_log_only_attributes,
  ) = _build_inference_attributes(
      agent, invocation_context, model_response_event, telemetry_config
  )
  if _should_emit_native_telemetry(agent, telemetry_config):
    with _use_native_generate_content_span_stable_semconv(
        llm_request=llm_request,
        common_attributes=span_attributes,
        log_only_common_attributes=log_only_common_attributes,
        telemetry_config=telemetry_config,
    ) as span:
      yield span.span
  else:
    with _use_extra_generate_content_attributes(
        span_attributes,
        log_only_extra_attributes=delegated_log_only_attributes,
        telemetry_config=telemetry_config,
    ):
      yield None


@asynccontextmanager
async def use_inference_span(
    llm_request: LlmRequest,
    invocation_context: InvocationContext,
    model_response_event: Event,
) -> AsyncIterator[GenerateContentSpan | None]:
  """Context manager encompassing `generate_content {model.name}` span.

  When an external library for inference instrumentation is installed (e.g.
  opentelemetry-instrumentation-google-genai),
  span creation is delegated to said library.
  """

  telemetry_config = _telemetry_config_from_invocation_context(
      invocation_context
  )
  agent = invocation_context.agent
  if agent is None:
    raise ValueError("The invocation context must have an agent.")
  (
      common_attributes,
      span_attributes,
      log_only_common_attributes,
      delegated_log_only_attributes,
  ) = _build_inference_attributes(
      agent, invocation_context, model_response_event, telemetry_config
  )
  if _should_emit_native_telemetry(agent, telemetry_config):
    if (
        telemetry_config.should_use_experimental_genai_semconv
        and resolve_schema_version() >= SCHEMA_VERSION_SEMCONV_ALIGNED
    ):
      # Semconv >= 1.37 replaces `gen_ai.system`; both are kept for consumers.
      # Schema v1 keeps `gen_ai.system` only, as it did before the provider
      # name existed.
      provider_name = _resolve_gen_ai_provider_name(llm_request.model)
      common_attributes[GEN_AI_PROVIDER_NAME] = provider_name
      span_attributes[GEN_AI_PROVIDER_NAME] = provider_name
    with ExitStack() as stack:
      gc_span = stack.enter_context(
          _use_native_generate_content_span(
              llm_request=llm_request,
              common_attributes=span_attributes,
              log_only_common_attributes=log_only_common_attributes,
              telemetry_config=telemetry_config,
          )
      )
      gc_span._exit_stack = stack  # pylint: disable=protected-access
      if telemetry_config.should_use_experimental_genai_semconv:
        set_operation_details_common_attributes(
            gc_span.operation_details_common_attributes,
            telemetry_config,
            common_attributes,
            log_only_attributes=log_only_common_attributes,
        )

      def _log_completion_details() -> None:
        maybe_log_completion_details(
            gc_span.span,
            otel_logger,
            gc_span.operation_details_attributes,
            gc_span.operation_details_common_attributes,
            telemetry_config,
        )

      # Registered last, so it unwinds first: while the span is still open.
      _ = gc_span._exit_stack.callback(
          _log_completion_details
      )  # pylint: disable=protected-access
      yield gc_span
  else:
    with _use_extra_generate_content_attributes(
        span_attributes,
        log_only_extra_attributes=delegated_log_only_attributes,
        telemetry_config=telemetry_config,
    ):
      yield None


def _should_emit_native_telemetry(
    agent: BaseAgent | BaseNode, telemetry_config: TelemetryConfig
) -> bool:
  """Whether ADK, not the google-genai instrumentor, records this inference.

  The instrumentor records Gemini inferences in one semconv for the whole
  process, so ADK records whenever that is not the one this request wants.
  """
  if not _is_gemini_agent(agent):
    return True
  return not _genai_instrumentor.records_inference(telemetry_config)


@contextmanager
def _use_extra_generate_content_attributes(
    extra_attributes: Mapping[str, AttributeValue],
    log_only_extra_attributes: Mapping[str, AttributeValue] | None = None,
    telemetry_config: TelemetryConfig | None = None,
) -> Iterator[None]:
  global _warned_missing_event_only_key
  try:
    from opentelemetry.instrumentation.google_genai import GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY
  except (ImportError, AttributeError):
    logger.warning(
        "opentelemetry-instrumentor-google-genai is installed but has"
        " insufficient version,"
        + " so some tracing dependent features may not work properly."
        + " Please upgrade to version to 0.6b0 or above."
    )
    yield

    return

  effective_config = telemetry_config or TelemetryConfig()
  resolved_extra_attributes: dict[str, AttributeValue] = dict(extra_attributes)
  remaining_log_only = (
      dict(log_only_extra_attributes) if log_only_extra_attributes else {}
  )
  if remaining_log_only:
    if effective_config.should_add_user_id_to_spans:
      resolved_extra_attributes.update(remaining_log_only)
      remaining_log_only = {}
    elif effective_config.store_user_id_mode is ContentCapturingMode.NO_CONTENT:
      remaining_log_only = {}

  ctx = otel_context.set_value(
      GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY, resolved_extra_attributes
  )
  if remaining_log_only:
    try:
      from opentelemetry.instrumentation import google_genai

      # Only some versions of the instrumentation define this key.
      event_only_key: str = getattr(
          google_genai,
          "GENERATE_CONTENT_EVENT_ONLY_EXTRA_ATTRIBUTES_CONTEXT_KEY",
      )
      ctx = otel_context.set_value(
          event_only_key,
          remaining_log_only,
          context=ctx,
      )
    except (ImportError, AttributeError):
      if not _warned_missing_event_only_key:
        _warned_missing_event_only_key = True
        logger.warning(
            "opentelemetry-instrumentation-google-genai does not export"
            " GENERATE_CONTENT_EVENT_ONLY_EXTRA_ATTRIBUTES_CONTEXT_KEY; %s"
            " will not be attached to instrumented telemetry. Set"
            " ADK_STORE_USER_ID=SPAN_ONLY or SPAN_AND_EVENT to attach it"
            " via GENERATE_CONTENT_EXTRA_ATTRIBUTES_CONTEXT_KEY.",
            ", ".join(sorted(remaining_log_only)),
        )

  tok = otel_context.attach(ctx)
  try:
    yield
  finally:
    otel_context.detach(tok)


def _is_gemini_agent(agent: BaseAgent | BaseNode) -> bool:
  return is_gemini_model(_agent_model_name(agent))


def _set_common_generate_content_attributes(
    span: Span,
    llm_request: LlmRequest,
    common_attributes: Mapping[str, AttributeValue],
) -> None:
  span.set_attribute(GEN_AI_OPERATION_NAME, "generate_content")
  span.set_attribute(GEN_AI_REQUEST_MODEL, llm_request.model or "")
  if llm_request.config.top_p is not None:
    span.set_attribute(GEN_AI_REQUEST_TOP_P, llm_request.config.top_p)
  if llm_request.config.max_output_tokens is not None:
    span.set_attribute(
        GEN_AI_REQUEST_MAX_TOKENS, llm_request.config.max_output_tokens
    )
  span.set_attributes(common_attributes)


@contextmanager
def _use_native_generate_content_span_stable_semconv(
    llm_request: LlmRequest,
    common_attributes: Mapping[str, AttributeValue],
    log_only_common_attributes: Mapping[str, AttributeValue] | None = None,
    telemetry_config: TelemetryConfig | None = None,
) -> Iterator[GenerateContentSpan]:
  telemetry_config = telemetry_config or TelemetryConfig()
  system_name = _resolve_gen_ai_system_name(llm_request.model)
  with _start_inference_span(llm_request) as span:
    span.set_attribute(GEN_AI_SYSTEM, system_name)
    _set_common_generate_content_attributes(
        span, llm_request, common_attributes
    )
    gc_span = GenerateContentSpan(span)
    gc_span._llm_request = llm_request  # pylint: disable=protected-access

    otel_logger.emit(
        LogRecord(
            event_name=GEN_AI_SYSTEM_MESSAGE_EVENT,
            body=system_message_body(llm_request, telemetry_config),
            attributes={GEN_AI_SYSTEM: system_name},
        )
    )
    user_message_attributes: dict[str, AttributeValue] = {
        GEN_AI_SYSTEM: system_name
    }
    if (
        telemetry_config.should_add_user_id_to_logs
        and log_only_common_attributes
    ):
      user_id = log_only_common_attributes.get(USER_ID)
      if user_id is not None:
        user_message_attributes[USER_ID] = user_id

    for content in llm_request.contents:
      otel_logger.emit(
          LogRecord(
              event_name=GEN_AI_USER_MESSAGE_EVENT,
              body=user_message_body(content, telemetry_config),
              attributes=user_message_attributes,
          )
      )

    yield gc_span


@contextmanager
def _use_native_generate_content_span(
    llm_request: LlmRequest,
    common_attributes: Mapping[str, AttributeValue],
    telemetry_config: TelemetryConfig,
    log_only_common_attributes: Mapping[str, AttributeValue] | None = None,
) -> Iterator[GenerateContentSpan]:
  if not telemetry_config.should_use_experimental_genai_semconv:
    with _use_native_generate_content_span_stable_semconv(
        llm_request,
        common_attributes,
        log_only_common_attributes=log_only_common_attributes,
        telemetry_config=telemetry_config,
    ) as gc_span:
      yield gc_span
    return

  with _start_inference_span(llm_request) as span:
    _set_common_generate_content_attributes(
        span, llm_request, common_attributes
    )
    gc_span = GenerateContentSpan(span)
    gc_span._llm_request = llm_request  # pylint: disable=protected-access

    set_operation_details_attributes_from_request(
        gc_span.operation_details_attributes,
        llm_request,
        telemetry_config,
        reasoning=telemetry_config._experimental_feature_enabled("reasoning"),  # pylint: disable=protected-access
    )
    yield gc_span


class GenerateContentSpan:
  """Manages tracing within a `generate_content` OpenTelemetry span.

  This class provides attributes for the experimental semantic convention.
  """

  def __init__(self, span: Span):
    self.span: Final = span
    self.operation_details_attributes: dict[str, AnyValue] = {}
    self.operation_details_common_attributes: dict[str, AnyValue] = {}
    # Ends underlying span and records completion details log record.
    # Used over contextmanager to end the underlying span as soon as the
    # inference is done, instead of when the caller is done with the response.
    # Matches opentelemetry-instrumentation-google-genai behavior.
    self._exit_stack: ExitStack | None = None
    self._llm_request: LlmRequest | None = None


@deprecated(
    "Replaced by trace_inference_result to support experimental semconv."
)
def trace_generate_content_result(
    span: Span | None, llm_response: LlmResponse
) -> None:
  """Trace result of the inference in generate_content span."""

  if span is None:
    return

  # This deprecated path has no notion of an inference ending, so it keeps
  # skipping partials rather than reporting one choice per chunk.
  if llm_response.partial:
    return

  if model_version := getattr(llm_response, "model_version", None):
    span.set_attribute(GEN_AI_RESPONSE_MODEL, model_version)
  if is_reported_finish_reason(finish_reason := llm_response.finish_reason):
    span.set_attribute(GEN_AI_RESPONSE_FINISH_REASONS, [finish_reason.lower()])
  _set_usage_metadata_attributes(span, llm_response.usage_metadata)

  otel_logger.emit(
      LogRecord(
          event_name=GEN_AI_CHOICE_EVENT,
          body=choice_body(llm_response, TelemetryConfig()),
          attributes={
              GEN_AI_SYSTEM: _inference_system_name(None, llm_response)
          },
          context=trace.set_span_in_context(span),
      )
  )


def trace_inference_result(
    invocation_context: InvocationContext | None,
    span: Span | None | GenerateContentSpan,
    llm_response: LlmResponse,
) -> None:
  """Trace result of the inference in generate_content span."""
  telemetry_config = _telemetry_config_from_invocation_context(
      invocation_context
  )
  gc_span = None
  llm_request = None
  if isinstance(span, GenerateContentSpan):
    gc_span = span
    llm_request = gc_span._llm_request  # pylint: disable=protected-access
    span = gc_span.span

  if span is None:
    return

  # No `partial` check: a streamed chunk differs from a whole answer only by
  # the finish reason it does not carry. The caller stops recording once one
  # arrives, so the response an aggregator assembles from the chunks it already
  # reported does not reach here.
  if is_reported_finish_reason(finish_reason := llm_response.finish_reason):
    span.set_attribute(GEN_AI_RESPONSE_FINISH_REASONS, [finish_reason.lower()])
  if response_model := _response_model(
      invocation_context, llm_response, llm_request
  ):
    span.set_attribute(GEN_AI_RESPONSE_MODEL, response_model)
  _set_usage_metadata_attributes(span, llm_response.usage_metadata)
  # Callers outside adk pass their own response objects here, which are only
  # required to carry the fields this function already read.
  _set_context_cache_attributes(
      telemetry_config, span, getattr(llm_response, "cache_metadata", None)
  )
  _set_grounding_attributes(
      telemetry_config,
      span,
      getattr(llm_response, "grounding_metadata", None),
      telemetry_config.should_add_content_to_experimental_spans,
  )

  if telemetry_config.should_use_experimental_genai_semconv and isinstance(
      gc_span, GenerateContentSpan
  ):
    set_operation_details_attributes_from_response(
        llm_response,
        gc_span.operation_details_attributes,
        gc_span.operation_details_common_attributes,
        reasoning=telemetry_config._experimental_feature_enabled("reasoning"),  # pylint: disable=protected-access
    )

  else:
    otel_logger.emit(
        LogRecord(
            event_name=GEN_AI_CHOICE_EVENT,
            body=choice_body(
                llm_response, telemetry_config or TelemetryConfig()
            ),
            attributes={
                GEN_AI_SYSTEM: _inference_system_name(
                    invocation_context, llm_response, llm_request
                )
            },
            context=trace.set_span_in_context(span),
        )
    )


def _guess_gemini_system_name() -> str:
  return (
      GenAiSystemValues.VERTEX_AI.name.lower()
      if is_enterprise_mode_enabled()
      else GenAiSystemValues.GEMINI.name.lower()
  )


# Anthropic models reach ADK either as a bare `claude-*` id (the built-in
# Anthropic backend, and the Vertex `publishers/anthropic/models/...` path once
# normalized) or behind a LiteLLM `anthropic/...` prefix, which the generic
# prefix rule below already covers.
_ANTHROPIC_MODEL_PATTERN: Final = re.compile(r"^claude[-.]", re.IGNORECASE)

# Leading segments of a resource-path model id, e.g. a Model Garden path like
# `projects/<p>/locations/<l>/publishers/<pub>/models/<m>` or a tuned-model id
# like `tunedModels/<id>`. They name a resource collection, never a provider,
# so the provider-prefix rule must not read one as one.
_RESOURCE_COLLECTION_SEGMENTS: Final = frozenset({
    "endpoints",
    "locations",
    "models",
    "projects",
    "publishers",
    "tunedmodels",
})


def _resolve_gen_ai_system_name(model: str | None) -> str:
  """Returns the `gen_ai.system` / `gen_ai.provider.name` value for a model.

  The name has to follow the model actually being served, otherwise every
  provider is reported as Gemini. A LiteLLM-style `<provider>/<model>` id
  carries the provider in its prefix, which semantic conventions allow as a
  lowercased name outside their well-known set. The prefix is read off the bare
  model name so that a resource path, whose leading segments describe where the
  model lives rather than who serves it, is not mistaken for one. When no model
  id is available, or the id names no provider, the deployment-derived
  Gemini/Vertex name is used, since Gemini is the backend ADK talks to
  natively.

  Args:
    model: The model id the request is being served by, if known.
  """
  return _gen_ai_system_name_from_model(model) or _guess_gemini_system_name()


def _gen_ai_system_name_from_model(model: str | None) -> str | None:
  """Returns the system name `model` identifies, or None if it names none."""
  if not model:
    return None
  if is_gemini_model(model):
    return _guess_gemini_system_name()

  model_name = extract_model_name(model)
  if _ANTHROPIC_MODEL_PATTERN.match(model_name):
    return GenAiSystemValues.ANTHROPIC.name.lower()

  provider, separator, _ = model_name.partition("/")
  provider = provider.lower()
  if separator and provider and provider not in _RESOURCE_COLLECTION_SEGMENTS:
    return provider

  return None


# `gen_ai.provider.name` renamed the Google values of `gen_ai.system`; the rest
# carried over unchanged.
_PROVIDER_NAME_BY_SYSTEM_NAME: Final[Mapping[str, str]] = {
    GenAiSystemValues.GEMINI.name.lower(): (
        GenAiProviderNameValues.GCP_GEMINI.value
    ),
    GenAiSystemValues.VERTEX_AI.name.lower(): (
        GenAiProviderNameValues.GCP_VERTEX_AI.value
    ),
}


def _resolve_gen_ai_provider_name(model: str | None) -> str:
  """Returns the `gen_ai.provider.name` value for a model."""
  system_name = _resolve_gen_ai_system_name(model)
  return _PROVIDER_NAME_BY_SYSTEM_NAME.get(system_name, system_name)


def _agent_model_name(agent: BaseAgent | BaseNode) -> str | None:
  """Returns the model id configured on an agent, if it has one."""
  from ..agents.llm_agent import LlmAgent

  if not isinstance(agent, LlmAgent):
    return None

  model = agent.model
  if model == "":
    # The request processor resolved this before the call, so it is cached.
    return agent.canonical_model.model
  return model if isinstance(model, str) else model.model


def _response_model(
    invocation_context: InvocationContext | None,
    llm_response: LlmResponse,
    llm_request: LlmRequest | None = None,
) -> str | None:
  """Returns the response's model, falling back to the requested one."""
  # External callers pass duck-typed responses without `model_version` (see
  # `trace_inference_result`).
  if model := getattr(llm_response, "model_version", None):
    return model
  if llm_request is not None and llm_request.model:
    return llm_request.model
  if invocation_context is not None and invocation_context.agent is not None:
    return _agent_model_name(invocation_context.agent)
  return None


def _inference_system_name(
    invocation_context: InvocationContext | None,
    llm_response: LlmResponse,
    llm_request: LlmRequest | None = None,
) -> str:
  """Returns the system name of the model that produced an inference result."""
  # External callers pass duck-typed responses without `model_version` (see
  # `trace_inference_result`).
  if system_name := _gen_ai_system_name_from_model(
      getattr(llm_response, "model_version", None)
  ):
    return system_name
  # LiteLLM reports `model_version` without the provider prefix (`gpt-4o` for
  # `openai/gpt-4o`), so fall back to the configured model the span reports.
  model = llm_request.model if llm_request is not None else None
  if not model and invocation_context is not None:
    agent = invocation_context.agent
    if agent is not None:
      model = _agent_model_name(agent)
  return _resolve_gen_ai_system_name(model)


def _trace_skill_load(
    span: trace.Span,
    skill_telemetry: SkillLoadTelemetry,
) -> None:
  """Stamps the skill load attributes onto the ``execute_tool`` span."""
  attributes: dict[str, AttributeValue] = {}
  attributes[GEN_AI_SKILL_NAME] = (
      skill_telemetry.skill_name.maybe_hallucinated_value
  )
  skill = skill_telemetry.skill

  if skill is not None:
    attributes[GEN_AI_SKILL_DESCRIPTION] = skill.description

    if (uri := skill._uri) is not None:
      attributes[GEN_AI_SKILL_SOURCE_URI] = uri

    if (additional_tools := skill_telemetry.additional_tools) is not None:
      attributes[ADK_SKILL_ADDITIONAL_TOOLS] = additional_tools

  span.set_attributes(attributes)


def _trace_skill_resource_load(
    span: trace.Span,
    skill_telemetry: SkillResourceLoadTelemetry,
) -> None:
  """Stamps the skill resource loading information in the ``execute_tool load_skill_resource`` span."""
  attributes: dict[str, AttributeValue] = {}
  attributes[GEN_AI_SKILL_NAME] = (
      skill_telemetry.skill_name.maybe_hallucinated_value
  )
  if (skill := skill_telemetry.skill) is not None:
    if (uri := skill._uri) is not None:
      attributes[GEN_AI_SKILL_SOURCE_URI] = uri
    attributes[GEN_AI_SKILL_DESCRIPTION] = skill.description

  attributes[GEN_AI_SKILL_RESOURCE_NAME] = (
      skill_telemetry.resource_path.maybe_hallucinated_value
  )

  span.set_attributes(attributes)


def _trace_skill_script_execution(
    span: trace.Span,
    skill_telemetry: SkillScriptExecutionTelemetry,
) -> None:
  """Stamps the skill script execution information in the ``execute_tool run_skill_script`` span."""
  attributes: dict[str, AttributeValue] = {}
  attributes[GEN_AI_SKILL_NAME] = (
      skill_telemetry.skill_name.maybe_hallucinated_value
  )
  attributes[GEN_AI_SKILL_RESOURCE_NAME] = (
      skill_telemetry.script_path.maybe_hallucinated_value
  )

  if (script_exit_code := skill_telemetry.script_exit_code) is not None:
    attributes[PROCESS_EXIT_CODE] = script_exit_code

    if script_exit_code != 0:
      span.set_status(
          trace.Status(trace.StatusCode.ERROR, "SKILL_SCRIPT_EXECUTION_ERROR")
      )
      span.set_attribute(ERROR_TYPE, "SKILL_SCRIPT_EXECUTION_ERROR")

  if (skill := skill_telemetry.skill) is not None:
    if (uri := skill._uri) is not None:
      attributes[GEN_AI_SKILL_SOURCE_URI] = uri
    attributes[GEN_AI_SKILL_DESCRIPTION] = skill.description

  span.set_attributes(attributes)
