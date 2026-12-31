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

"""Finalization and callback handling for LLM model responses."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import copy
import logging
from typing import Any
from typing import AsyncGenerator
from typing import Iterator
from typing import TYPE_CHECKING

from google.genai import types
from opentelemetry import trace
from pydantic import ValidationError

from ....agents._callback_metadata import _callback_scope
from ....agents._callback_metadata import CallbackType
from ....agents.callback_context import CallbackContext
from ....agents.invocation_context import InvocationContext
from ....agents.readonly_context import ReadonlyContext
from ....events._internal_metadata import owned_internal_metadata
from ....events._internal_metadata import restore_owned_metadata
from ....events.event import Event
from ....events.event import TOOL_DISPLAY_NAMES_METADATA_KEY
from ....models.llm_request import LlmRequest
from ....models.llm_response import LlmResponse
from ....telemetry import _instrumentation
from ....utils._callback_pipeline import _invoke_cleanup_callback
from ....utils._callback_pipeline import _run_callbacks
from ....utils._callback_pipeline import _stop_on_non_none
from ....utils._callback_pipeline import _stop_on_truthy
from ....utils._runner_utils import _stream_in_caller_scope
from ....utils.context_utils import Aclosing
from ..tools._functions import get_long_running_function_calls
from ..tools._functions import populate_client_function_call_id
from ._utils import as_llm_agent as _as_llm_agent

if TYPE_CHECKING:
  from ....tools.base_tool import BaseTool

logger = logging.getLogger('google_adk.' + __name__)


def _collect_tool_display_names(
    function_calls: Sequence[types.FunctionCall],
    tools_dict: Mapping[str, BaseTool],
) -> dict[str, str]:
  """Collects display titles for called tools that declare a non-empty title."""
  return {
      fc.name: title
      for fc in function_calls
      if fc.name
      and (tool := tools_dict.get(fc.name)) is not None
      and isinstance(raw_title := tool.title, str)
      and (title := raw_title.strip())
  }


@contextlib.contextmanager
def _model_callback_context(
    invocation_context: InvocationContext, model_response_event: Event
) -> Iterator[CallbackContext]:
  """Yields a callback context writing into the model response event's actions.

  Reading ``actions`` on the way out moves a callback's write into a container
  it read from the state into the delta, which nothing else does before the
  event is persisted.
  """
  callback_context = CallbackContext(
      invocation_context, event_actions=model_response_event.actions
  )
  try:
    yield callback_context
  finally:
    _ = callback_context.actions


def finalize_model_response_event(
    llm_request: LlmRequest,
    llm_response: LlmResponse,
    model_response_event: Event,
) -> Event:
  """Finalize and build the model response event from LLM response.

  Merges the LLM response data into the model response event and
  populates function call IDs and long-running tool information.

  Args:
    llm_request: The original LLM request.
    llm_response: The LLM response from the model.
    model_response_event: The base event to populate.

  Returns:
    The finalized Event with LLM response data merged in.
  """
  # Shallow copy with non-None LlmResponse fields overridden — avoids the
  # per-chunk dump+validate while keeping each yielded event a distinct
  # instance (callers reuse model_response_event across streaming chunks).
  # Default to None so a response that omits optional fields (e.g. a
  # duck-typed test double) is tolerated instead of raising AttributeError.
  updates = {
      name: value
      for name in LlmResponse.model_fields
      if (value := getattr(llm_response, name, None)) is not None
  }
  finalized_event = model_response_event.model_copy(update=updates)

  if finalized_event.content:
    function_calls = finalized_event.get_function_calls()
    if function_calls:
      populate_client_function_call_id(finalized_event)
      finalized_event.long_running_tool_ids = get_long_running_function_calls(
          function_calls, llm_request.tools_dict
      )
      if tool_display_names := _collect_tool_display_names(
          function_calls, llm_request.tools_dict
      ):
        raw_metadata = finalized_event.custom_metadata
        custom_metadata: dict[str, Any] = (
            dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
        )
        raw_existing = custom_metadata.get(TOOL_DISPLAY_NAMES_METADATA_KEY)
        existing_names = (
            dict(raw_existing) if isinstance(raw_existing, Mapping) else {}
        )
        custom_metadata[TOOL_DISPLAY_NAMES_METADATA_KEY] = {
            **existing_names,
            **tool_display_names,
        }
        finalized_event.custom_metadata = custom_metadata

  return finalized_event


def has_meaningful_content(llm_response: LlmResponse | None) -> bool:
  """Returns whether the LLM response contains meaningful, actionable content.

  A response is considered to have meaningful content if it contains at least
  one part with:
  - An active function call or function response
  - Executable code or a code execution result
  - Inline data or file data
  - Non-thought, non-whitespace text

  Responses that are None, have no content, have empty parts, or contain only
  thought parts (reasoning tokens) or whitespace-only text return False.

  Args:
    llm_response: The LLM response to check.

  Returns:
    True if the response contains meaningful content, False otherwise.
  """
  if (
      not llm_response
      or not llm_response.content
      or not llm_response.content.parts
  ):
    return False

  for part in llm_response.content.parts:
    if part.function_call is not None:
      return True
    if part.function_response is not None:
      return True
    if part.executable_code is not None:
      return True
    if part.code_execution_result is not None:
      return True
    if part.inline_data is not None:
      return True
    if part.file_data is not None:
      return True
    is_thought = getattr(part, 'thought', False) or False
    if not is_thought and part.text and part.text.strip():
      return True

  return False


async def handle_before_model_callback(
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
    model_response_event: Event,
) -> LlmResponse | None:
  """Runs before-model callbacks (plugins then agent callbacks).

  Args:
    invocation_context: The invocation context.
    llm_request: The LLM request being built.
    model_response_event: The model response event for callback context.

  Returns:
    An LlmResponse if a callback short-circuits the LLM call, else None.
  """
  agent = _as_llm_agent(invocation_context)

  with _model_callback_context(
      invocation_context, model_response_event
  ) as callback_context:
    # First run callbacks from the plugins.
    callback_response = (
        await invocation_context.plugin_manager.run_before_model_callback(
            callback_context=callback_context,
            llm_request=llm_request,
        )
    )
    if callback_response:
      return callback_response

    # If no overrides are provided from the plugins, further run the canonical
    # callbacks.
    callback_response = await _run_callbacks(
        agent.canonical_before_model_callbacks,  # type: ignore[arg-type]
        _stop_on_truthy,
        callback_context=callback_context,
        llm_request=llm_request,
        callback_type=CallbackType.BEFORE_MODEL,
    )
    if callback_response:
      return callback_response
    return None


def _inherit_unset_model_fields(
    original: LlmResponse, replacement: LlmResponse | None
) -> LlmResponse | None:
  """Carries model-owned fields from a replaced response.

  A callback replacement that leaves ``partial``/``turn_complete`` unset must
  not change the streaming semantics of the response it replaces. Otherwise
  every streamed delta looks final downstream: SSE clients render N final
  responses, ``Runner`` persists each delta as a separate session event, and
  the live path can close its request queue early.

  ``usage_metadata`` is carried the same way. It measures the model call
  (prompt, candidate and cached token counts as billed by the provider), not
  the content of the response, so replacing the content does not change it.
  A replacement that leaves it unset would otherwise erase the call from
  token accounting: the finalized ``Event`` copies only non-None fields, so
  the persisted session event, the BigQuery analytics plugin and A2A
  converters all see no usage for that call.

  An explicitly set value on the replacement is always respected.

  Unset model_version and live_session_id are inherited too. Provenance metadata
  from the current response is merged into a copy, with original provenance
  values taking precedence. The callback's replacement is never modified.

  Args:
    original: The response being replaced.
    replacement: The callback-provided response, if there is one.

  Returns:
    The replacement, with unset model-owned fields filled in, or None
    when there is no replacement. A copy is returned only when a field
    actually needs filling, so explicitly complete replacements keep their
    identity.
  """
  if replacement is None or replacement is original:
    return replacement
  # Only a real LlmResponse carries these fields and supports model_copy.
  if not isinstance(original, LlmResponse) or not isinstance(
      replacement, LlmResponse
  ):
    return replacement
  updates: dict[str, Any] = {}
  if replacement.partial is None and original.partial is not None:
    updates['partial'] = original.partial
  if replacement.turn_complete is None and original.turn_complete is not None:
    updates['turn_complete'] = original.turn_complete
  if replacement.usage_metadata is None and original.usage_metadata is not None:
    updates['usage_metadata'] = original.usage_metadata
  for field in ('model_version', 'live_session_id'):
    if (
        field not in replacement.model_fields_set
        and getattr(original, field) is not None
    ):
      updates[field] = getattr(original, field)
  if owned_metadata := owned_internal_metadata(original.custom_metadata):
    existing = replacement.custom_metadata
    metadata = {
        **(existing if isinstance(existing, Mapping) else {}),
        **owned_metadata,
    }
    if metadata != replacement.custom_metadata:
      updates['custom_metadata'] = metadata
  if updates:
    return replacement.model_copy(update=updates)
  return replacement


async def handle_after_model_callback(
    invocation_context: InvocationContext,
    llm_response: LlmResponse,
    model_response_event: Event,
) -> LlmResponse | None:
  """Runs after-model callbacks (plugins then agent callbacks).

  Also handles grounding metadata injection when a tool sets
  ``propagate_grounding_metadata`` and ``temp:_adk_grounding_metadata``
  is present on the session.

  Args:
    invocation_context: The invocation context.
    llm_response: The LLM response to process.
    model_response_event: The model response event for callback context.

  Returns:
    An altered LlmResponse if a callback modifies it, else None.
  """
  agent = _as_llm_agent(invocation_context)
  # Callbacks may replace the response or mutate its metadata in place.
  owned_metadata = copy.deepcopy(
      owned_internal_metadata(getattr(llm_response, 'custom_metadata', None))
      if isinstance(llm_response, LlmResponse)
      else {}
  )

  # Add grounding metadata to the response if needed.
  # TODO: Remove this function once the workaround is no longer needed.
  async def _maybe_add_grounding_metadata(
      response: LlmResponse | None = None,
  ) -> LlmResponse | None:
    readonly_context = ReadonlyContext(invocation_context)
    if (tools := invocation_context.canonical_tools_cache) is None:
      tools = await agent.canonical_tools(readonly_context)
      invocation_context.canonical_tools_cache = tools

    if not any(
        getattr(tool, 'propagate_grounding_metadata', False) for tool in tools
    ):
      return response
    ground_metadata = invocation_context.session.state.get(
        'temp:_adk_grounding_metadata', None
    )
    if not ground_metadata:
      return response
    # Validate dict or custom values stored in temp:_adk_grounding_metadata
    # into GroundingMetadata.
    try:
      ground_metadata = types.GroundingMetadata.model_validate(ground_metadata)
    except ValidationError as e:
      logger.warning('Ignoring invalid temp:_adk_grounding_metadata: %s', e)
      return response

    if not response:
      response = llm_response
    response.grounding_metadata = ground_metadata
    return response

  with _model_callback_context(
      invocation_context, model_response_event
  ) as callback_context:
    # First run callbacks from the plugins.
    callback_response = (
        await invocation_context.plugin_manager.run_after_model_callback(
            callback_context=callback_context,
            llm_response=llm_response,
        )
    )
    # If no overrides are provided from the plugins, further run the canonical
    # callbacks.
    if not callback_response:
      for callback in agent.canonical_after_model_callbacks:
        try:
          callback_response = await _run_callbacks(
              [callback],  # type: ignore[arg-type]
              _stop_on_truthy,
              callback_context=callback_context,
              llm_response=llm_response,
              callback_type=CallbackType.AFTER_MODEL,
          )
        finally:
          if isinstance(llm_response, LlmResponse):
            restore_owned_metadata(llm_response, owned_metadata)
        if callback_response:
          break
    callback_response = await _maybe_add_grounding_metadata(callback_response)
    if isinstance(llm_response, LlmResponse):
      restore_owned_metadata(llm_response, owned_metadata)
    if callback_response is llm_response:
      return callback_response
    return _inherit_unset_model_fields(llm_response, callback_response)


@contextlib.contextmanager
def _model_error_callback_scope(
    invocation_context: InvocationContext,
    model_response_event: Event,
    call_llm_span: trace.Span | None,
) -> Iterator[CallbackContext]:
  """Enters the model callback context and optional call_llm tracing span."""
  span_scope = (
      trace.use_span(call_llm_span, end_on_exit=False)
      if call_llm_span is not None
      else contextlib.nullcontext()
  )
  with (
      span_scope,
      _model_callback_context(
          invocation_context, model_response_event
      ) as callback_context,
  ):
    yield callback_context


async def _notify_model_cancelled(
    *,
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
    model_response_event: Event,
    call_llm_span: trace.Span | None,
    exc: asyncio.CancelledError | GeneratorExit,
    has_unfinished_partial_stream: bool,
) -> None:
  """Runs all plugin and agent `on_model_error` callbacks on cancellation.

  `asyncio.CancelledError` and `GeneratorExit` derive from `BaseException`, so
  an interrupted model call or a streaming generator closed after yielding only
  partial chunks skips `except Exception`. Running all registered error
  callbacks for cleanup lets plugins and agents release state acquired in
  `before_model_callback` without recovering the cancelled call.

  Args:
    invocation_context: The invocation the model call belongs to.
    llm_request: The request sent to the model.
    model_response_event: The event receiving callback action deltas.
    call_llm_span: Optional `call_llm` tracing span to rebind callbacks to.
    exc: The cancellation or generator-exit exception ending the stream.
    has_unfinished_partial_stream: Whether the last yielded chunk was partial.
  """
  if isinstance(exc, GeneratorExit):
    if not has_unfinished_partial_stream:
      return
    cancelled = asyncio.CancelledError(
        'Model response stream closed before completion.'
    )
  else:
    cancelled = exc

  agent = _as_llm_agent(invocation_context)
  with (
      _model_error_callback_scope(
          invocation_context, model_response_event, call_llm_span
      ) as callback_context,
      _callback_scope(CallbackType.ON_MODEL_ERROR, callback_context),
  ):
    for plugin in invocation_context.plugin_manager.plugins:
      await _invoke_cleanup_callback(
          plugin.on_model_error_callback,
          owner_kind='Plugin',
          owner_name=plugin.name,
          callback_name='on_model_error callback',
          subject='model call for agent',
          subject_name=callback_context.agent_name,
          callback_context=callback_context,
          llm_request=llm_request,
          error=cancelled,
      )
    for callback in agent.canonical_on_model_error_callbacks:
      await _invoke_cleanup_callback(
          callback,
          owner_kind='Agent',
          owner_name=agent.name,
          callback_name='on_model_error callback',
          subject='model call for agent',
          subject_name=callback_context.agent_name,
          callback_context=callback_context,
          llm_request=llm_request,
          error=cancelled,
      )


async def _record_model_responses(
    response_generator: AsyncGenerator[LlmResponse, None],
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
    model_response_event: Event,
) -> AsyncGenerator[LlmResponse, None]:
  """Streams responses under inference telemetry and model-await timing."""
  async with (
      _instrumentation.record_inference_telemetry(
          llm_request,
          invocation_context,
          model_response_event,
      ) as tel_ctx,
      Aclosing(response_generator) as agen,
      Aclosing(_instrumentation.time_model_awaits(agen)) as timed,
  ):
    async for llm_response in timed:
      tel_ctx.record_llm_response(invocation_context, llm_response)
      yield llm_response


async def run_and_handle_error(
    response_generator: AsyncGenerator[LlmResponse, None],
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
    model_response_event: Event,
    call_llm_span: trace.Span | None = None,
) -> AsyncGenerator[LlmResponse, None]:
  """Wraps an LLM response generator with error callback handling.

  Runs the response generator within a tracing span. If an error occurs,
  runs on-model-error callbacks (plugins then agent callbacks). If a
  callback returns a response, that response is yielded instead of
  re-raising the error. If the model call is cancelled or closed after
  yielding only partial chunks, runs all on-model-error callbacks for
  cleanup with `asyncio.CancelledError` before propagating the exit.

  Args:
    response_generator: The async generator producing LLM responses.
    invocation_context: The invocation context.
    llm_request: The LLM request.
    model_response_event: The model response event.
    call_llm_span: The call_llm span to rebind error callbacks to. When
      provided, on_model_error callbacks run under this span so plugins observe
      the same span as before/after model callbacks. With experimental telemetry
      enabled, a response they return is marked on it as theirs.

  Yields:
    LlmResponse objects from the generator.

  Raises:
    The original model error if no error callback handles it, or
    `asyncio.CancelledError` / `GeneratorExit` when cancelled or closed early.
  """
  agent = _as_llm_agent(invocation_context)
  if not hasattr(agent, 'canonical_on_model_error_callbacks'):
    raise TypeError(
        'Expected agent to have canonical_on_model_error_callbacks'
        f' attribute, but got {type(agent)}'
    )

  async def _run_on_model_error_callbacks(
      *,
      callback_context: CallbackContext,
      llm_request: LlmRequest,
      error: Exception,
  ) -> LlmResponse | None:
    error_response = (
        await invocation_context.plugin_manager.run_on_model_error_callback(
            callback_context=callback_context,
            llm_request=llm_request,
            error=error,
        )
    )
    if error_response is not None:
      return error_response

    return await _run_callbacks(
        agent.canonical_on_model_error_callbacks,  # type: ignore[arg-type]
        _stop_on_non_none,
        callback_context=callback_context,
        llm_request=llm_request,
        error=error,
        callback_type=CallbackType.ON_MODEL_ERROR,
    )

  has_unfinished_partial_stream = False
  try:
    # The inference scope stays current across yields, but only in the
    # generator's own context, so it never leaks into the consumer.
    # `_stream_in_caller_scope` closes `responses` in that context first.
    async with (
        Aclosing(
            _record_model_responses(
                response_generator,
                invocation_context,
                llm_request,
                model_response_event,
            )
        ) as responses,
        Aclosing(_stream_in_caller_scope(responses)) as agen,
    ):
      async for llm_response in agen:
        has_unfinished_partial_stream = bool(llm_response.partial)
        yield llm_response
  except (asyncio.CancelledError, GeneratorExit) as exc:
    await _notify_model_cancelled(
        invocation_context=invocation_context,
        llm_request=llm_request,
        model_response_event=model_response_event,
        call_llm_span=call_llm_span,
        exc=exc,
        has_unfinished_partial_stream=has_unfinished_partial_stream,
    )
    raise
  except Exception as model_error:
    with _model_error_callback_scope(
        invocation_context, model_response_event, call_llm_span
    ) as callback_context:
      error_response = await _run_on_model_error_callbacks(
          callback_context=callback_context,
          llm_request=llm_request,
          error=model_error,
      )
    if error_response is None:
      raise model_error
    if call_llm_span is not None:
      _instrumentation.record_response_source(
          call_llm_span, 'on_model_error_callback', invocation_context
      )
    yield error_response
