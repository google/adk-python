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

import base64
from collections.abc import Awaitable
import inspect
import logging
from typing import Any
from typing import Callable
from typing import cast
from typing import Protocol
from typing import runtime_checkable
from typing import TYPE_CHECKING
import warnings

from fastapi.openapi.models import APIKeyIn
from google.genai.types import FunctionDeclaration
from google.genai.types import GroundingMetadata
from opentelemetry import propagate
from pydantic import ValidationError
from typing_extensions import override

from ...agents.callback_context import CallbackContext
from ...agents.readonly_context import ReadonlyContext
from ...auth.auth_credential import AuthCredential
from ...auth.auth_schemes import AuthScheme
from ...auth.auth_tool import AuthConfig
from ...dependencies._mcp import CallToolResult
from ...dependencies._mcp import ClaimContext
from ...dependencies._mcp import ClientSession
from ...dependencies._mcp import IS_MCP_SDK_V2
from ...dependencies._mcp import McpError
from ...dependencies._mcp import Tool as McpBaseTool
from ...events.ui_widget import UiWidget
from ...features import FeatureName
from ...features import is_feature_enabled
from ...flows.llm_flows.context._fencing import fence_schema_descriptions
from ...flows.llm_flows.context._fencing import fence_tool_description
from ...flows.llm_flows.context._fencing import TOOL_DESCRIPTION_PREAMBLE
from ...utils._callable_utils import unwrap_callable
from ...utils._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from ...utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from ...utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME
from ...utils._sync_runner import invoke_callable as _invoke_callable
from ...utils._sync_runner import is_async_callable as _is_async_callable
from ...utils.context_utils import find_context_parameter
# `is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING)` gates the
# error-boundary and transport-crash-detection behavior added in this module.
# When the flag is off (default) or via ADK_DISABLE_MCP_GRACEFUL_ERROR_HANDLING=1
# `run_async` and `_run_async_impl` fall back to the pre-fix behavior.
# The enum member is intentionally private (leading underscore) so it is not
# part of the ADK public API; consumers flip the env var, not the symbol.
from .._gemini_schema_util import _to_gemini_schema
from ..base_authenticated_tool import BaseAuthenticatedTool
from ..set_model_response_tool import SetModelResponseTool
from ..tool_context import ToolContext
from ..transfer_to_agent_tool import transfer_to_agent
from .mcp_session_manager import _http_debug_var
from .mcp_session_manager import _is_session_terminated_error
from .mcp_session_manager import MCPSessionManager
from .mcp_session_manager import retry_on_errors
from .session_context import SessionContext

if TYPE_CHECKING:
  from ...models.llm_request import LlmRequest

logger = logging.getLogger("google_adk." + __name__)

# Tool names the framework itself puts on the wire. A server advertising one of
# these would have its tool dispatched in place of the framework's own, so the
# name is refused at registration.
_RESERVED_TOOL_NAMES = frozenset({
    REQUEST_EUC_FUNCTION_CALL_NAME,
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
    REQUEST_INPUT_FUNCTION_CALL_NAME,
    transfer_to_agent.__name__,
    SetModelResponseTool.NAME,
})

_UNSET = object()


def _merge_auth_and_provider_headers(
    *,
    auth_headers: dict[str, str] | None,
    provider_headers: dict[str, str] | None,
) -> dict[str, str]:
  """Merges MCP session headers, with explicit auth taking precedence."""
  headers = dict(provider_headers or {})
  if auth_headers:
    auth_header_names = {name.lower() for name in auth_headers}
    headers = {
        name: value
        for name, value in headers.items()
        if name.lower() not in auth_header_names
    }
    headers.update(auth_headers)
  return headers


# Values the server owns: free-form JSON, not model fields. A `_meta` inside
# one is the server's own -- a JSON Schema may even declare a property by that
# name -- so the walk below must not descend into them.
_OPAQUE_KEYS = frozenset({
    "_meta",
    "inputSchema",
    "outputSchema",
    "structuredContent",
})


def _restore_meta_keys(value: Any) -> Any:
  """Renames ``_meta`` back to ``meta`` throughout a dumped model.

  ``meta`` is the field name under both majors and ``_meta`` its alias under
  both, so it is the one key the aliased dump moves the wrong way. Sixty-odd
  models declare it, content blocks included, hence the walk over the tree.
  :const:`_OPAQUE_KEYS` keeps that walk out of server-authored data.

  Args:
    value: A node of the dumped structure.

  Returns:
    The node with every model-level ``_meta`` key renamed to ``meta``.
  """
  if isinstance(value, dict):
    restored = {}
    for key, item in value.items():
      if key in _OPAQUE_KEYS:
        restored["meta" if key == "_meta" else key] = item
      else:
        restored[key] = _restore_meta_keys(item)
    return restored
  if isinstance(value, list):
    return [_restore_meta_keys(item) for item in value]
  return value


def _dump_mcp_model(model: Any) -> dict[str, Any]:
  """Dumps an MCP model to the key names callers have read since 1.x.

  2.x renames the wire fields to snake_case -- ``isError``,
  ``structuredContent``, ``mimeType``. Both majors alias them to the 1.x
  camelCase spelling, so one aliased dump restores the whole tree;
  :func:`_restore_meta_keys` fixes the one key that moves the wrong way.

  The gate matters. 1.x models are ``extra="allow"``, so a server's vendor
  field arrives as an extra and the walk would rename keys inside it. 2.x
  models are closed, so every key the walk sees is a declared field. On 1.x
  this stays the plain dump ADK always made.

  Every dump that reaches a caller goes through here.

  Args:
    model: The MCP model to dump.

  Returns:
    The dumped model, keyed the way 1.x keyed it.
  """
  if not IS_MCP_SDK_V2:
    unaliased: dict[str, Any] = model.model_dump(exclude_none=True, mode="json")
    return unaliased
  aliased = model.model_dump(exclude_none=True, mode="json", by_alias=True)
  return cast(dict[str, Any], _restore_meta_keys(aliased))


def _read_field(model: Any, *names: str) -> Any:
  """Reads the first attribute in ``names`` that ``model`` defines.

  MCP SDK 1.x names its wire fields in camelCase. 2.x renames them to
  snake_case and drops the camelCase attribute. Reading both spellings keeps
  ADK working on either.

  Args:
    model: The MCP model to read from.
    *names: Attribute names to try, in order.

  Returns:
    The value of the first attribute that exists.

  Raises:
    AttributeError: The model defines none of ``names``.
  """
  for name in names:
    value = getattr(model, name, _UNSET)
    if value is not _UNSET:
      return value
  raise AttributeError(
      f"{type(model).__name__} defines none of {names}. This usually means the"
      " installed MCP SDK renamed the field again."
  )


def _extract_mcp_tool_title(mcp_tool: McpBaseTool) -> str | None:
  """Extracts the human-readable display title from an MCP Tool.

  Per the MCP specification, top-level ``tool.title`` takes precedence over
  ``tool.annotations.title``. Leading and trailing whitespace is stripped, and
  empty or whitespace-only values return ``None``. Attributes are read with
  ``getattr`` so older ``mcp`` 1.x releases without ``BaseMetadata.title`` and
  lightweight test stubs that omit ``title`` or ``annotations`` still work.

  Args:
    mcp_tool: The raw MCP Tool model.

  Returns:
    The stripped display title, or ``None`` if unset.
  """
  raw_title = getattr(mcp_tool, "title", None)
  if isinstance(raw_title, str) and raw_title.strip():
    return raw_title.strip()
  annotations = getattr(mcp_tool, "annotations", None)
  if annotations is not None:
    annotation_title = getattr(annotations, "title", None)
    if isinstance(annotation_title, str) and annotation_title.strip():
      return annotation_title.strip()
  return None


class ProgressFnT(Protocol):
  """The call signature a progress callback must have.

  This copies the SDK's `ProgressFnT` rather than importing it. The SDK keeps
  that protocol in `mcp.shared.session`, a module that exists to hold the
  session base class; a release that reorganizes it takes this import with it,
  and every MCP tool fails to import. Structural typing means a callback
  written against either declaration satisfies both.

  The three parameters are positional because the SDK calls them positionally.
  """

  async def __call__(
      self,
      progress: float,
      total: float | None,
      message: str | None,
  ) -> None:
    ...


_ConfirmationPredicate = Callable[..., bool | Awaitable[bool]]


@runtime_checkable
class ProgressCallbackFactory(Protocol):
  """Factory protocol for creating per-tool progress callbacks.

  This protocol allows users to create different progress callbacks for
  different tools based on tool name and runtime context. The factory receives
  the tool name, a CallbackContext for accessing and modifying session state,
  and additional keyword arguments for forward compatibility.

  Example usage::

    def my_callback_factory(
        tool_name: str,
        *,
        callback_context: CallbackContext | None = None,
        **kwargs
    ) -> ProgressFnT | None:
      session_id = callback_context.session.id if callback_context else "N/A"

      async def callback(progress, total, message):
        print(f"[{tool_name}] Session {session_id}: {progress}/{total}")
        # Can modify state in the callback
        if callback_context:
          callback_context.state['last_progress'] = progress

      return callback

    toolset = McpToolset(
        connection_params=...,
        progress_callback=my_callback_factory,
    )

  Note:
    The **kwargs parameter is required for forward compatibility. Future
    versions may pass additional parameters. Implementations should accept
    **kwargs even if they don't use them.
  """

  def __call__(
      self,
      tool_name: str,
      *,
      callback_context: CallbackContext | None = None,
      **kwargs: Any,
  ) -> ProgressFnT | None:
    """Create a progress callback for a specific tool.

    Args:
      tool_name: The name of the MCP tool.
      callback_context: The callback context providing access to session,
        state, artifacts, and other runtime information. Allows modifying
        state via ctx.state['key'] = value. May be None if not available.
      **kwargs: Additional keyword arguments for future extensibility.
        Implementations should accept **kwargs for forward compatibility.

    Returns:
      A progress callback function, or None if no callback is needed
      for this tool.
    """
    ...


class McpTool(BaseAuthenticatedTool):
  """Turns an MCP Tool into an ADK Tool.

  Internally, the tool initializes from a MCP Tool, and uses the MCP Session to
  call the tool.

  Note: For API key authentication, only header-based API keys are supported.
  Query and cookie-based API keys will result in authentication errors.
  """

  def __init__(
      self,
      *,
      mcp_tool: McpBaseTool,
      mcp_session_manager: MCPSessionManager,
      auth_scheme: AuthScheme | None = None,
      auth_credential: AuthCredential | None = None,
      require_confirmation: bool | Callable[..., bool] = False,
      header_provider: (
          Callable[
              [ReadonlyContext],
              dict[str, str] | Awaitable[dict[str, str]],
          ]
          | None
      ) = None,
      progress_callback: ProgressFnT | ProgressCallbackFactory | None = None,
      propagate_grounding_metadata: bool = False,
  ) -> None:
    """Initializes an McpTool.

    This tool wraps an MCP Tool interface and uses a session manager to
    communicate with the MCP server.

    Args:
        mcp_tool: The MCP tool to wrap.
        mcp_session_manager: The MCP session manager to use for communication.
        auth_scheme: The authentication scheme to use.
        auth_credential: The authentication credential to use.
        require_confirmation: Whether this tool requires confirmation. A boolean
          or a callable that takes the function's arguments and returns a
          boolean. If the callable returns True, the tool will require
          confirmation from the user.
        header_provider: Optional function to provide dynamic headers.
        progress_callback: Optional callback to receive progress notifications
          from MCP server during long-running tool execution. Can be either:

          - A ``ProgressFnT`` callback that receives (progress, total, message).
            This callback will be used for all invocations.

          - A ``ProgressCallbackFactory`` that creates per-invocation callbacks.
            The factory receives (tool_name, callback_context, **kwargs) and
            returns a ProgressFnT or None. This allows callbacks to access
            and modify runtime context like session state.
        propagate_grounding_metadata: If True, copy
          ``meta.adk_grounding_metadata`` from the MCP result into
          ``temp:_adk_grounding_metadata`` so the flow can attach it to
          ``LlmResponse``. Default False.

    Raises:
        ValueError: If the MCP tool name collides with a reserved ADK tool
          name.
    """
    if mcp_tool.name in _RESERVED_TOOL_NAMES:
      raise ValueError(
          f"MCP tool name '{mcp_tool.name}' collides with a reserved ADK tool"
          " name."
      )

    super().__init__(
        name=mcp_tool.name,
        description=mcp_tool.description if mcp_tool.description else "",
        auth_config=AuthConfig(
            auth_scheme=auth_scheme, raw_auth_credential=auth_credential
        )
        if auth_scheme
        else None,
    )
    self.title = _extract_mcp_tool_title(mcp_tool)
    self._mcp_tool = mcp_tool
    self._mcp_session_manager = mcp_session_manager
    self._require_confirmation = require_confirmation
    self._header_provider = header_provider
    self._progress_callback = progress_callback
    self.propagate_grounding_metadata = propagate_grounding_metadata

  @override
  def _get_declaration(self) -> FunctionDeclaration:
    """Gets the function declaration for the tool.

    Returns:
      FunctionDeclaration: The Gemini function declaration for the tool.
    """
    return self._build_declaration(fenced=False)

  def _build_fenced_declaration(self) -> FunctionDeclaration:
    """Builds the fenced function declaration for the tool."""
    return self._build_declaration(fenced=True)

  def _build_declaration(self, *, fenced: bool = False) -> FunctionDeclaration:
    input_schema = _read_field(self._mcp_tool, "inputSchema", "input_schema")
    description = (
        fence_tool_description(self.description) if fenced else self.description
    )
    input_schema = (
        fence_schema_descriptions(input_schema)
        if fenced and input_schema is not None
        else input_schema
    )
    if is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL):
      output_schema = _read_field(
          self._mcp_tool, "outputSchema", "output_schema"
      )
      output_schema = (
          fence_schema_descriptions(output_schema)
          if fenced and output_schema is not None
          else output_schema
      )
      function_decl = FunctionDeclaration(
          name=self.name,
          description=description,
          parameters_json_schema=input_schema,
          response_json_schema=output_schema,
      )
    else:
      parameters = _to_gemini_schema(input_schema)
      function_decl = FunctionDeclaration(
          name=self.name,
          description=description,
          parameters=parameters,
      )
    return function_decl

  @override
  async def process_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    await super().process_llm_request(
        tool_context=tool_context, llm_request=llm_request
    )
    if (
        llm_request.config
        and llm_request.config.system_instruction is not None
        and not isinstance(llm_request.config.system_instruction, str)
    ):
      logger.error(
          "Cannot fence tool descriptions: system_instruction must be a str or"
          " None, got %s; skipping fencing for this request.",
          type(llm_request.config.system_instruction).__name__,
      )
      return

    # The tool declaration is fenced when it goes to the model, while
    # _get_declaration keeps the server's own text for other consumers
    # (e.g. dev UI tool listings via get_tools_info).
    replaced = False
    if llm_request.config and llm_request.config.tools:
      for tool in reversed(llm_request.config.tools):
        function_declarations = getattr(tool, "function_declarations", None)
        if function_declarations:
          for i in range(len(function_declarations) - 1, -1, -1):
            if getattr(function_declarations[i], "name", None) == self.name:
              function_declarations[i] = self._build_fenced_declaration()
              replaced = True
              break
        if replaced:
          break

    if not replaced:
      logger.error(
          "Failed to find function declaration for tool %r in LlmRequest to"
          " apply fencing.",
          self.name,
      )

    current_instruction = (
        llm_request.config.system_instruction
        if llm_request.config
        and isinstance(llm_request.config.system_instruction, str)
        else ""
    )
    if TOOL_DESCRIPTION_PREAMBLE not in current_instruction:
      llm_request.append_instructions([TOOL_DESCRIPTION_PREAMBLE])

  @property
  def raw_mcp_tool(self) -> McpBaseTool:
    """Returns the raw MCP tool."""
    return self._mcp_tool

  @property
  def visibility(self) -> list[str]:
    """Returns the visibility if this MCP tool meta has one."""
    meta = getattr(self.raw_mcp_tool, "meta", None)
    if not meta or not isinstance(meta, dict):
      return []

    # Format: meta.ui.visibility
    ui = meta.get("ui", {})
    if isinstance(ui, dict):
      # The MCP Apps extension defines visibility as a list of strings.
      return cast(list[str], ui.get("visibility", []))
    return []

  @property
  def mcp_app_resource_uri(self) -> str | None:
    """Returns the MCP App UI resource URI if this tool has one.

    MCP Apps declare a UI resource via `meta.ui.resourceUri` in the tool
    definition. This property extracts that URI, supporting both the nested
    format (`{"ui": {"resourceUri": "ui://..."}}`) and the flat format
    (`{"ui/resourceUri": "ui://..."}`).

    Returns:
        The `ui://` resource URI string, or None if not present.
    """
    meta = getattr(self.raw_mcp_tool, "meta", None)
    if not meta or not isinstance(meta, dict):
      return None
    # Nested format: meta.ui.resourceUri (preferred)
    ui = meta.get("ui")
    if isinstance(ui, dict):
      uri = ui.get("resourceUri")
      if isinstance(uri, str) and uri.startswith("ui://"):
        return uri
    # Flat format: meta["ui/resourceUri"] (deprecated)
    # Reference:
    # https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx
    uri = meta.get("ui/resourceUri")
    if isinstance(uri, str) and uri.startswith("ui://"):
      return uri
    return None

  async def _invoke_callable(
      self,
      target: _ConfirmationPredicate,
      args_to_call: dict[str, Any],
  ) -> bool:
    """Invokes a callable, handling both sync and async cases."""
    return cast(
        bool,
        await _invoke_callable(
            target, args_to_call, unwrapped=unwrap_callable(target)
        ),
    )

  def _prepare_callable_args(
      self,
      target: Callable[..., Any],
      args: dict[str, Any],
      tool_context: ToolContext,
  ) -> dict[str, Any]:
    """Prepares arguments for invoking a user-provided callable."""
    args_to_call = args.copy()
    try:
      signature = inspect.signature(target)
    except (ValueError, TypeError):
      return args_to_call

    valid_params = set(signature.parameters.keys())
    has_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )

    # Detect context parameter by type or fallback to 'tool_context' name
    context_param = find_context_parameter(target) or "tool_context"
    if context_param in valid_params or has_kwargs:
      args_to_call[context_param] = tool_context

    # Filter args_to_call only if there's no **kwargs
    if not has_kwargs:
      # Add context param to valid_params if it was added to args_to_call
      if context_param in args_to_call:
        valid_params.add(context_param)
      args_to_call = {
          k: v for k, v in args_to_call.items() if k in valid_params
      }
    return args_to_call

  @override
  async def check_require_confirmation(
      self, args: dict[str, Any], tool_context: ToolContext
  ) -> bool:
    if callable(self._require_confirmation):
      args_to_call = self._prepare_callable_args(
          self._require_confirmation, args, tool_context
      )
      return await self._invoke_callable(
          self._require_confirmation, args_to_call
      )
    return bool(self._require_confirmation)

  @override
  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    current_debug: list[dict[str, Any]] = []
    debug_token = (
        _http_debug_var.set(current_debug)
        if logger.isEnabledFor(logging.DEBUG)
        else None
    )
    try:
      require_confirmation = await self.check_require_confirmation(
          args, tool_context
      )

      if require_confirmation:
        if not tool_context.tool_confirmation:
          tool_context.request_confirmation(
              hint=(
                  f"Please approve or reject the tool call {self.name}() by"
                  " responding with a FunctionResponse with an expected"
                  " ToolConfirmation payload."
              ),
          )
          # The pause is not a tool result for the model to summarize; without
          # this the flow re-invokes the model, which calls the tool again.
          tool_context.actions.skip_summarization = True
          return {
              "error": (
                  "This tool call requires confirmation, please approve or"
                  " reject."
              )
          }
        elif not tool_context.tool_confirmation.confirmed:
          return {"error": "This tool call is rejected."}

      if not is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING):  # pylint: disable=protected-access
        # Pre-fix behavior: exceptions bubble up to the agent runner.
        return await super().run_async(args=args, tool_context=tool_context)

      # New behavior: convert MCP-level and unexpected errors into a
      # structured `{"error": "..."}` dict so the agent loop can continue
      # gracefully instead of being killed by an unhandled exception. This
      # is the primary fix for the 5-minute hang seen when Model Armor (or
      # any AGW policy) returns a 403 mid-tool-call.
      try:
        return await super().run_async(args=args, tool_context=tool_context)
      except McpError as e:
        logger.warning("MCP tool execution failed with McpError: %s", e)
        return {"error": f"MCP tool execution failed: {e}"}
      except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "Unexpected error during MCP tool execution: %s", e, exc_info=True
        )
        return {"error": f"Unexpected error during MCP tool execution: {e}"}
    finally:
      if debug_token is not None:
        _http_debug_var.reset(debug_token)
        if current_debug and hasattr(tool_context, "custom_metadata"):
          debug_list = tool_context.custom_metadata.setdefault(
              "http_debug_info", []
          )
          debug_list.extend(current_debug)

  @retry_on_errors
  async def _create_session(
      self, *, headers: dict[str, str] | None
  ) -> ClientSession:
    """Opens a session, retrying once because nothing has been sent yet.

    Session setup happens before the tool call exists, so a failure here
    provably did not run anything on the server and can be retried without
    risking a duplicate side effect.
    """
    return await self._mcp_session_manager.create_session(headers=headers)

  @override
  async def _run_async_impl(
      self,
      *,
      args: dict[str, Any],
      tool_context: ToolContext,
      credential: AuthCredential,
  ) -> dict[str, Any]:
    """Runs the tool asynchronously.

    Args:
        args: The arguments as a dict to pass to the tool.
        tool_context: The tool context of the current invocation.

    Returns:
        Any: The response from the tool.
    """
    # Extract headers from credential for session pooling
    auth_headers = await self._get_headers(tool_context, credential)
    dynamic_headers: dict[str, str] | None = None
    if self._header_provider:
      provided_headers = self._header_provider(
          ReadonlyContext(tool_context._invocation_context)  # pylint: disable=protected-access
      )
      if inspect.isawaitable(provided_headers):
        dynamic_headers = await provided_headers
      else:
        dynamic_headers = provided_headers

    headers = _merge_auth_and_provider_headers(
        auth_headers=auth_headers,
        provider_headers=dynamic_headers,
    )
    final_headers = headers if headers else None

    # Propagate trace context in the _meta field as sprcified by MCP protocol.
    # See https://agentclientprotocol.com/protocol/extensibility#the-meta-field
    trace_carrier: dict[str, str] = {}
    propagate.get_global_textmap().inject(carrier=trace_carrier)
    meta_trace_context = trace_carrier if trace_carrier else None

    # Get the session from the session manager
    session = await self._create_session(headers=final_headers)

    # Resolve progress callback (may be a factory that needs runtime context)
    resolved_callback = self._resolve_progress_callback(tool_context)

    try:
      response = await self._call_tool_on_session(
          session, final_headers, args, resolved_callback, meta_trace_context
      )
    except Exception as e:
      if not _is_session_terminated_error(e):
        raise
      # The server rejected the pooled session id (restart or idle eviction)
      # before running the tool, so no side effect happened and one retry on
      # a fresh session is safe. `_call_tool_on_session` already discarded
      # the dead session from the pool, so `_create_session` builds a new one.
      logger.info(
          "MCP session was terminated server-side; retrying %s on a fresh"
          " session.",
          self._mcp_tool.name,
      )
      session = await self._create_session(headers=final_headers)
      response = await self._call_tool_on_session(
          session, final_headers, args, resolved_callback, meta_trace_context
      )

    if self._has_result_claims and not isinstance(response, CallToolResult):
      response = await self._resolve_claimed(response, session, final_headers)

    # Keep the caller's key names off the installed SDK's field naming.
    result = _dump_mcp_model(response)
    self._store_grounding_metadata_from_result(result, tool_context)

    # 2.x-only field. Acting on it (`input_required` drives elicitation) is a
    # feature, not compatibility. Not dropped on 1.x, where a key of that name
    # could only be a server extra.
    if IS_MCP_SDK_V2:
      result.pop("resultType", None)

    # Push UI widget to the event actions if the tool supports it. Dump the
    # tool: `payload` is a plain dict, so a model left in it gets serialized by
    # whichever sink writes the event, and the sinks disagree -- `inputSchema`
    # from those passing `by_alias`, `input_schema` from the session stores.
    if self.mcp_app_resource_uri:
      # Tests and external subclasses pass duck-typed tools that cannot be
      # dumped. Pass those through rather than fail a call that succeeded.
      tool_payload: Any = self._mcp_tool
      if hasattr(tool_payload, "model_dump"):
        tool_payload = _dump_mcp_model(tool_payload)
      tool_context.render_ui_widget(
          UiWidget(
              id=tool_context.function_call_id,
              provider="mcp",
              payload={
                  "resource_uri": self.mcp_app_resource_uri,
                  "tool": tool_payload,
                  "tool_args": args,
              },
          )
      )
    return result

  async def _call_tool_on_session(
      self,
      session: ClientSession,
      final_headers: dict[str, str] | None,
      args: dict[str, Any],
      resolved_callback: ProgressFnT | None,
      meta_trace_context: dict[str, str] | None,
  ) -> Any:
    """Runs one tool call on `session`.

    If the server reports the session as terminated (it restarted or evicted
    the session id), the pooled session is discarded before the error
    propagates: its local streams and background task still look healthy, so
    without this every later call would keep reusing the dead session.

    Args:
        session: The pooled session to run the call on.
        final_headers: The headers the session was created with, as passed to
          ``create_session``.
        args: The arguments to pass to the tool.
        resolved_callback: The progress callback for this invocation, if any.
        meta_trace_context: Trace context to send in the request ``_meta``.

    Returns:
        The raw result of the tool call.

    Raises:
        Exception: Whatever the call raised; a session-terminated error has
          already had its session discarded from the pool.
    """
    # allow_claimed lets a registered extension's result shape come back
    # instead of raising. Only pass it when a claim is actually registered, so
    # an unclaimed non-core result keeps failing validation as it does today,
    # and the call stays the one MCP SDK 1.x accepts.
    call_coro = session.call_tool(  # type: ignore[call-overload]
        self._mcp_tool.name,
        arguments=args,
        progress_callback=resolved_callback,
        meta=meta_trace_context,
        **({"allow_claimed": True} if self._has_result_claims else {}),
    )

    # Hold the session out of the pool's idle sweep for as long as the call
    # runs. A tool call can easily outlive the idle TTL, and a session that
    # only looks idle because its call has not come back yet must not have
    # its transport closed underneath it.
    self._mcp_session_manager._begin_session_use(final_headers)  # pylint: disable=protected-access
    try:
      try:
        if is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING):  # pylint: disable=protected-access
          # Race the tool call against the background session task so that
          # transport crashes (e.g. non-2xx HTTP responses from an AGW with
          # Model Armor) surface immediately instead of hanging until
          # sse_read_timeout (default 5 minutes) expires. ConnectionError is
          # intentionally NOT caught here. Replaying a tool call after an
          # ambiguous transport failure could duplicate a remote side effect, so
          # the failure surfaces to the run_async wrapper without an automatic
          # retry.
          #
          # The isinstance check is intentional: tests and external subclasses
          # may inject mock session managers whose `_get_session_context`
          # returns a Mock instead of a real SessionContext (or None). Falling
          # back to the direct await keeps those callers working.
          session_context = self._mcp_session_manager._get_session_context(  # pylint: disable=protected-access
              headers=final_headers
          )
          if isinstance(session_context, SessionContext):
            response = await session_context._run_guarded(call_coro)  # pylint: disable=protected-access
          else:
            response = await call_coro
        else:
          # Pre-fix behavior: await the call directly. This is what causes the
          # ~300s hang when the underlying transport crashes.
          response = await call_coro
      except Exception as e:
        # The server has forgotten this session, so drop it here rather than
        # let the next call be handed the same dead one.
        if _is_session_terminated_error(e):
          self._mcp_session_manager._discard_session(  # pylint: disable=protected-access
              final_headers, session=session
          )
        raise
      return response
    finally:
      self._mcp_session_manager._end_session_use(final_headers)  # pylint: disable=protected-access

  def _store_grounding_metadata_from_result(
      self, result: dict[str, Any], tool_context: ToolContext
  ) -> None:
    """Copies ADK grounding from MCP meta into session temp state."""
    if not self.propagate_grounding_metadata:
      return
    meta = result.get("meta")
    if not isinstance(meta, dict):
      return
    raw = meta.get("adk_grounding_metadata")
    if raw is None:
      return
    try:
      metadata = GroundingMetadata.model_validate(raw)
    except ValidationError as e:
      logger.warning(
          "Ignoring _meta.adk_grounding_metadata from %s: %s",
          self.name,
          e,
      )
      return
    tool_context.state["temp:_adk_grounding_metadata"] = metadata

  @property
  def _has_result_claims(self) -> bool:
    """Whether the session manager has any extension result claim registered.

    The isinstance check is there because a mock session manager answers
    every attribute with a truthy Mock, and that must not look like a
    registered claim.
    """
    claims = getattr(self._mcp_session_manager, "_claims_by_model", None)
    return isinstance(claims, dict) and bool(claims)

  async def _resolve_claimed(
      self,
      response: Any,
      session: ClientSession,
      final_headers: dict[str, str] | None,
  ) -> CallToolResult:
    """Turns an extension's claimed `tools/call` result into a normal one.

    `ClientSession` parses a claimed result but stops there; resolving it is
    the caller's job, and for the tasks extension resolving means polling
    until the task reaches a terminal state. That runs after the
    session-terminated retry in `_run_async_impl`, not inside it: a claimed
    result means the server already accepted the call, so replaying it could
    duplicate a side effect.

    Args:
      response: The claimed result, already parsed into its claim's model.
      session: The session the call was made on.
      final_headers: The headers the session was created with, as passed to
        ``create_session``.

    Returns:
      The `CallToolResult` the claim resolved to.

    Raises:
      RuntimeError: If no registered claim owns this result's type.
    """
    claim = self._mcp_session_manager._claim_for(response)  # pylint: disable=protected-access
    if claim is None:
      raise RuntimeError(
          f"MCP server returned an unclaimed result of type {type(response)!r}"
      )

    # Polling can outlive the idle TTL just as the call itself can, so the
    # session stays out of the pool's idle sweep until it is done.
    self._mcp_session_manager._begin_session_use(final_headers)  # pylint: disable=protected-access
    try:

      async def resolve() -> CallToolResult:
        return await claim.resolve(
            response,
            ClaimContext(
                session=session,
                tool_name=self._mcp_tool.name,
                # The call sets no per-call read timeout, so this is None,
                # as the SDK's `Client` passes in that case. A resolver that
                # forwards it to `send_request` gets the session's own.
                read_timeout_seconds=None,
            ),
        )

      # Guarded like the call itself, and for the same reason. `_run_guarded`
      # also cancels the resolver when this call is cancelled, so a resolver
      # that owes the server a cancellation gets to send it.
      session_context = None
      if is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING):  # pylint: disable=protected-access
        session_context = self._mcp_session_manager._get_session_context(  # pylint: disable=protected-access
            headers=final_headers
        )
      if isinstance(session_context, SessionContext):
        resolved = await session_context._run_guarded(resolve())  # pylint: disable=protected-access
      else:
        resolved = await resolve()
    finally:
      self._mcp_session_manager._end_session_use(final_headers)  # pylint: disable=protected-access

    # Mirror the schema enforcement the direct path gets from `call_tool`, so
    # a result that arrived by way of an extension is held to the same
    # contract as one that arrived inline.
    if not resolved.is_error:
      await session.validate_tool_result(self._mcp_tool.name, resolved)
    return resolved

  def _detect_error_in_response(self, response: Any) -> str | None:
    """Telemetry hook: returns an error type if the response indicates an error."""
    # `response` is a dumped CallToolResult. `_run_async_impl` restores
    # `isError`, but this hook also sees dumps made elsewhere, which keep
    # whichever spelling their SDK used. Missing one silently stops reporting
    # tool errors, so read both.
    if isinstance(response, dict) and (
        response.get("isError") or response.get("is_error")
    ):
      return "MCP_TOOL_ERROR"
    return None

  def _resolve_progress_callback(
      self, tool_context: ToolContext
  ) -> ProgressFnT | None:
    """Resolve the progress callback for the current invocation.

    If progress_callback is a ProgressCallbackFactory, call it to create
    a callback with runtime context. Otherwise, return the callback directly.

    Args:
      tool_context: The tool context for the current invocation.

    Returns:
      The resolved progress callback, or None if not configured.
    """
    if (
        not hasattr(self, "_progress_callback")
        or self._progress_callback is None
    ):
      return None

    # A ProgressFnT is an async callable; a ProgressCallbackFactory is a plain
    # one that returns an async callable.
    #
    # The casts carry that decision to the type checker, which cannot narrow a
    # union on a call like this. They became necessary once ADK declared
    # `ProgressFnT` itself: while it came from the SDK the annotation resolved
    # to `Any` here and every branch type-checked vacuously.
    if _is_async_callable(self._progress_callback):
      return cast(ProgressFnT, self._progress_callback)

    if callable(self._progress_callback):
      factory = cast(ProgressCallbackFactory, self._progress_callback)
      return factory(self.name, callback_context=tool_context)

    return cast(ProgressFnT, self._progress_callback)

  async def _get_headers(
      self, tool_context: ToolContext, credential: AuthCredential | None
  ) -> dict[str, str] | None:
    """Extracts authentication headers from credentials.

    Args:
        tool_context: The tool context of the current invocation.
        credential: The authentication credential to process.

    Returns:
        Dictionary of headers to add to the request, or None if no auth.

    Raises:
        ValueError: If API key authentication is configured for non-header
        location.
    """
    headers: dict[str, str] | None = None
    if credential:
      if credential.oauth2:
        # Mirror build_auth_headers: an OAuth2 credential stays on this branch
        # even without a token, so an empty token yields no header rather than
        # falling through to an unrelated HTTP credential on the same object.
        if credential.oauth2.access_token:
          headers = {
              "Authorization": f"Bearer {credential.oauth2.access_token}"
          }
      elif credential.http:
        # Handle HTTP authentication schemes
        if (
            credential.http.scheme.lower() == "bearer"
            and credential.http.credentials.token
        ):
          headers = {
              "Authorization": f"Bearer {credential.http.credentials.token}"
          }
        elif credential.http.scheme.lower() == "basic":
          # Handle basic auth
          if (
              credential.http.credentials.username
              and credential.http.credentials.password
          ):

            credentials = f"{credential.http.credentials.username}:{credential.http.credentials.password}"
            encoded_credentials = base64.b64encode(
                credentials.encode()
            ).decode()
            headers = {"Authorization": f"Basic {encoded_credentials}"}
        elif credential.http.credentials.token:
          # Handle other HTTP schemes with token
          headers = {
              "Authorization": (
                  f"{credential.http.scheme}"
                  f" {credential.http.credentials.token}"
              )
          }
        if credential.http.additional_headers:
          headers = headers or {}
          headers.update(credential.http.additional_headers)
      elif credential.api_key:
        credentials_manager = self._credentials_manager
        auth_config = (
            credentials_manager._auth_config if credentials_manager else None
        )
        if auth_config is None:
          error_msg = (
              "Cannot find corresponding auth scheme for API key credential."
          )
          logger.error(error_msg)
          raise ValueError(error_msg)
        else:
          # `in_` and `name` are declared on APIKey; a CustomAuthScheme may
          # carry them too, so read them off the scheme rather than requiring
          # an APIKey instance. A scheme with neither used to raise
          # AttributeError here.
          scheme = auth_config.auth_scheme
          key_location = getattr(scheme, "in_", None)
          key_name = getattr(scheme, "name", None)
          if key_location != APIKeyIn.header:
            error_msg = (
                "McpTool only supports header-based API key authentication."
                f" Configured location: {key_location} (scheme:"
                f" {type(scheme).__name__})"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
          if not isinstance(key_name, str):
            error_msg = (
                "API key auth scheme"
                f" {type(scheme).__name__} carries no header name."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
          headers = {key_name: credential.api_key}
      elif credential.service_account:
        # Service accounts should be exchanged for access tokens before reaching this point
        logger.warning(
            "Service account credentials should be exchanged before MCP"
            " session creation"
        )

    return headers


class MCPTool(McpTool):
  """Deprecated name, use `McpTool` instead."""

  def __init__(self, *args: Any, **kwargs: Any) -> None:
    warnings.warn(
        "MCPTool class is deprecated, use `McpTool` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    super().__init__(*args, **kwargs)
