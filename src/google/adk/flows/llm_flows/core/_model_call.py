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

"""Model resolution, invocation, tracing, and empty-response policy helpers."""

from __future__ import annotations

import contextvars
from typing import Any
from typing import AsyncGenerator
from typing import TYPE_CHECKING

from google.genai import types
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE

from ....agents._streaming_mode import StreamingMode
from ....agents.invocation_context import InvocationContext
from ....events.event import Event
from ....features import FeatureName
from ....features import is_feature_enabled
from ....live.live_request_queue import LiveRequestQueue
from ....models.llm_request import LlmRequest
from ....models.llm_response import LlmResponse
from ....telemetry import _instrumentation
from ....telemetry.tracing import _start_call_llm_span
from ....telemetry.tracing import resolve_error_type
from ....telemetry.tracing import trace_call_llm
from ....utils.context_utils import Aclosing
from ._finalizer import has_meaningful_content
from ._utils import as_llm_agent as _as_llm_agent
from ._utils import require_run_config as _require_run_config
from ._utils import resolve_model_async
from ._utils import supplies_model

if TYPE_CHECKING:
  from ....models.base_llm import BaseLlm
  from ..base_llm_flow import BaseLlmFlow

ADK_AGENT_NAME_LABEL_KEY = 'adk_agent_name'

NO_CONTENT_ERROR_CODE = 'MODEL_RETURNED_NO_CONTENT'
NO_CONTENT_ERROR_MESSAGE = (
    'The model returned no content (finish_reason=STOP with empty parts).'
)
NO_MEANINGFUL_CONTENT_ERROR_MESSAGE = (
    'The model returned no actionable content (finish_reason=STOP with'
    ' thought-only or whitespace-only parts).'
)


def apply_empty_response_policy(
    invocation_context: InvocationContext,
    llm_response: LlmResponse,
) -> None:
  """Marks terminal STOP responses that lack meaningful content as errors.

  A turn that finishes with STOP but has no meaningful content (empty parts,
  thought-only parts, or whitespace-only text) would otherwise be skipped or
  treated as a complete answer; surface it as an actionable error instead.
  In SSE streaming, progressive SSE aggregates the entire turn into a single
  non-partial response, so a non-partial response carrying only thought or
  whitespace parts represents a completed turn with no answer, whereas empty
  parts (a terminal finish-only chunk) and non-progressive SSE (where the
  aggregator emits a non-partial thought-only chunk before a function call)
  are excluded.

  This must run before the response processors. Emptiness is a property of
  what the model returned, so it can only be judged before local processing
  touches the response: a processor may clear the content deliberately to
  signal that the flow should continue, as the code execution processor does
  once it has run the code and emitted its result.
  """
  run_config = _require_run_config(invocation_context)
  has_parts = bool(llm_response.content and llm_response.content.parts)
  if (
      not llm_response.partial
      and llm_response.error_code is None
      and llm_response.finish_reason == types.FinishReason.STOP
      and not has_meaningful_content(llm_response)
      and (
          run_config.streaming_mode != StreamingMode.SSE
          or (
              has_parts
              and is_feature_enabled(FeatureName.PROGRESSIVE_SSE_STREAMING)
          )
      )
  ):
    llm_response.error_code = NO_CONTENT_ERROR_CODE
    default_message = (
        NO_MEANINGFUL_CONTENT_ERROR_MESSAGE
        if has_parts
        else NO_CONTENT_ERROR_MESSAGE
    )
    llm_response.error_message = llm_response.error_message or default_message


def conformance_replay_config(
    invocation_context: InvocationContext,
) -> dict[str, Any] | None:
  """The conformance replay config for this invocation, if it is replaying."""
  return invocation_context.session.state.get('_adk_replay_config')


_CURRENT_LLM_REQUEST: contextvars.ContextVar[
    tuple[InvocationContext, LlmRequest] | None
] = contextvars.ContextVar('_adk_current_llm_request', default=None)


async def resolve_llm(
    invocation_context: InvocationContext,
    *,
    llm_request: LlmRequest | None = None,
) -> BaseLlm:
  """Resolves the model this invocation should call.

  Resolution goes through the agent's async accessors, so that it can
  depend on the invocation and can await. An agent that supplies only the
  synchronous properties is read through those instead.

  A conformance replay overrides both, because the model it substitutes has
  to be the one the recording was made against.

  Args:
    invocation_context: The invocation being served.
    llm_request: Optional request carrying the per-step model cache.

  Returns:
    The model to call for this invocation.

  Raises:
    TypeError: If the agent supplies no model at all, by either name.
  """
  agent = _as_llm_agent(invocation_context)

  # Check for conformance test replay mode
  if config := conformance_replay_config(invocation_context):
    from ....cli.conformance._conformance_test_google_llm import _ConformanceTestGemini

    # Models are stateless, so the current replay state is cached in the
    # session state to maintain the state across model calls
    # key: (agent_name, user_message_index)
    # value: replay index
    user_message_index = config.get('user_message_index')
    replay_indexes = config.get('_adk_replay_indexes', {})
    if (agent.name, user_message_index) not in replay_indexes:
      replay_indexes[(agent.name, user_message_index)] = 0
    current_replay_index = replay_indexes[(agent.name, user_message_index)]

    config['current_replay_index'] = current_replay_index
    config['agent_name'] = agent.name
    model = _ConformanceTestGemini(
        config=config,
    )

    replay_indexes[(agent.name, user_message_index)] = current_replay_index + 1
    config['_adk_replay_indexes'] = replay_indexes
    return model

  if llm_request is None:
    bound = _CURRENT_LLM_REQUEST.get()
    if bound is not None and bound[0] is invocation_context:
      llm_request = bound[1]

  if invocation_context.live_request_queue is not None:
    return await resolve_model_async(
        agent, invocation_context, live=True, llm_request=llm_request
    )

  if not supplies_model(agent):
    raise TypeError(
        'Expected agent to have a model, by either the sync or the async'
        f' accessor, but got {type(agent)}'
    )
  return await resolve_model_async(
      agent, invocation_context, llm_request=llm_request
  )


async def get_flow_llm(
    flow: BaseLlmFlow,
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
) -> BaseLlm:
  """Resolves a step's LLM via `_get_llm` with `llm_request` bound in context.

  Subclasses, tests, and runtime hooks override or monkey-patch
  `BaseLlmFlow._get_llm(self, invocation_context)` with one argument. Binding
  `llm_request` in a `ContextVar` keeps that signature intact while allowing
  both the default implementation and delegating wrappers to reuse the
  request's cached model.
  """
  token = _CURRENT_LLM_REQUEST.set((invocation_context, llm_request))
  try:
    return await flow._get_llm(invocation_context)  # pylint: disable=protected-access
  finally:
    _CURRENT_LLM_REQUEST.reset(token)


async def call_llm_async(
    flow: BaseLlmFlow,
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
    model_response_event: Event,
) -> AsyncGenerator[LlmResponse, None]:
  """Invokes the resolved LLM with tracing, callbacks, and error handling."""
  agent = _as_llm_agent(invocation_context)
  run_config = _require_run_config(invocation_context)
  # Spans opened for the model call stay attached to the ambient context
  # while this generator is suspended at a yield, so without this the
  # caller's post-processing -- tool calls, agent transfers -- is traced as
  # a child of the model call instead of a sibling of it.
  caller_context = otel_context.get_current()
  # The span is opened here and made current by `stream_in_scope` around
  # each drive of the generator below, rather than by a `with` block inside
  # it: a token attached inside a generator and held across its `yield` is
  # detached by whoever closes the stream, in a context that never attached it.
  call_llm_span = _start_call_llm_span(caller_context)
  if call_llm_span is None:
    # Schema v2 has no `call_llm` span; record onto the caller's span.
    span = trace.get_current_span(caller_context)
    model_call_context = caller_context
  else:
    span = call_llm_span
    model_call_context = trace.set_span_in_context(span, caller_context)

  async def _call_llm_with_tracing() -> AsyncGenerator[LlmResponse, None]:
    # Record the session ID before before_model_callback so callbacks can
    # inspect, override, or clear it without the flow refilling it afterwards.
    if llm_request._session_id is None:  # pylint: disable=protected-access
      llm_request._session_id = (  # pylint: disable=protected-access
          invocation_context.session.id
      )

    # Runs before_model_callback inside the call_llm span so
    # plugins observe the same span as after/error callbacks.
    if response := await flow._handle_before_model_callback(
        invocation_context, llm_request, model_response_event
    ):
      # The model was never called, but the span still has to carry its
      # attributes: trace consumers key off the event id attribute and
      # drop spans that lack it.
      trace_call_llm(
          invocation_context,
          model_response_event.id,
          llm_request,
          response,
          span,
      )
      _instrumentation.record_response_source(
          span, 'before_model_callback', invocation_context
      )
      yield response
      return

    llm_request.config = llm_request.config or types.GenerateContentConfig()
    llm_request.config.labels = llm_request.config.labels or {}

    # Add agent name as a label to the llm_request. This will help
    # with slicing billing reports on a per-agent basis.
    if ADK_AGENT_NAME_LABEL_KEY not in llm_request.config.labels:
      llm_request.config.labels[ADK_AGENT_NAME_LABEL_KEY] = agent.name

    # Calls the LLM.
    llm = await get_flow_llm(flow, invocation_context, llm_request)

    # Check if we can make this llm call or not. If the current
    # call pushes the counter beyond the max set value, then the
    # execution is stopped right here, and exception is thrown.
    invocation_context.increment_llm_call_count()

    if run_config.support_cfc:
      # Each CFC call opens a new connection, and the previous call's queue
      # was closed on turn_complete. Anything sent to it after that (a tool
      # that finished late) is already in the session history the new
      # connection gets, so start from a fresh queue.
      queue = invocation_context.live_request_queue
      if queue is None or queue.closed:
        invocation_context.live_request_queue = LiveRequestQueue()
      async with Aclosing(
          flow._run_and_handle_error(
              flow.run_live(invocation_context),
              invocation_context,
              llm_request,
              model_response_event,
              call_llm_span=span,
          )
      ) as agen:
        async for event in agen:
          live_event = event if isinstance(event, Event) else None
          # Rebind to call_llm span for after_model_callback.
          with trace.use_span(span, end_on_exit=False):
            if altered := await flow._handle_after_model_callback(
                invocation_context,
                event,
                live_event or model_response_event,
            ):
              event = altered
          # only yield partial response in SSE streaming mode
          if (
              run_config.streaming_mode == StreamingMode.SSE
              or not event.partial
          ):
            if live_event is not None:
              if not isinstance(event, Event):
                base_event = Event(
                    id=model_response_event.id,
                    invocation_id=model_response_event.invocation_id,
                    author=live_event.author or model_response_event.author,
                    branch=(
                        live_event.branch
                        if live_event.branch is not None
                        else model_response_event.branch
                    ),
                    actions=live_event.actions,
                )
                event = flow._finalize_model_response_event(
                    llm_request, event, base_event
                )
              if not event.partial:
                model_response_event.id = Event.new_id()
            yield event
          if event.turn_complete:
            queue = invocation_context.live_request_queue
            assert queue is not None
            queue.close()
    else:
      responses_generator = llm.generate_content_async(
          llm_request,
          stream=run_config.streaming_mode == StreamingMode.SSE,
      )
      async with Aclosing(
          flow._run_and_handle_error(
              responses_generator,
              invocation_context,
              llm_request,
              model_response_event,
              call_llm_span=span,
          )
      ) as agen:
        # Partials overwrite each other on the span; trace only the last one.
        deferred_partial: tuple[str, LlmResponse] | None = None
        try:
          async for llm_response in agen:
            if llm_response.partial:
              deferred_partial = (model_response_event.id, llm_response)
            else:
              deferred_partial = None
              trace_call_llm(
                  invocation_context,
                  model_response_event.id,
                  llm_request,
                  llm_response,
                  span,
              )
            # Rebind to call_llm span for after_model_callback.
            with trace.use_span(span, end_on_exit=False):
              if altered := await flow._handle_after_model_callback(
                  invocation_context,
                  llm_response,
                  model_response_event,
              ):
                llm_response = altered

            yield llm_response
        finally:
          if deferred_partial is not None:
            deferred_event_id, partial_response = deferred_partial
            trace_call_llm(
                invocation_context,
                deferred_event_id,
                llm_request,
                partial_response,
                span,
            )

  try:
    async with Aclosing(
        _instrumentation.stream_in_scope(
            model_call_context, _call_llm_with_tracing()
        )
    ) as agen:
      async for event in agen:
        yield event
  except Exception as e:  # pylint: disable=broad-except
    if call_llm_span is not None and call_llm_span.is_recording():
      call_llm_span.record_exception(e)
      call_llm_span.set_attribute(ERROR_TYPE, resolve_error_type(e))
      call_llm_span.set_status(
          trace.Status(trace.StatusCode.ERROR, f'{type(e).__name__}: {e}')
      )
    raise
  finally:
    if call_llm_span is not None:
      call_llm_span.end()
