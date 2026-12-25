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

"""Unit tests for flows.llm_flows.core._model_call."""

from __future__ import annotations

import contextlib
import copy
import functools
import pickle
from types import SimpleNamespace
from typing import Any
from typing import AsyncGenerator
from unittest import mock

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.llm_agent import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.events.event import Event
from google.adk.features._feature_registry import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.flows.llm_flows.base_llm_flow import BaseLlmFlow
from google.adk.flows.llm_flows.core import _model_call
from google.adk.flows.llm_flows.core._utils import resolve_model_async
from google.adk.flows.llm_flows.extensions import _agent_transfer
from google.adk.flows.llm_flows.prompt import _dynamic_instructions
from google.adk.flows.llm_flows.single_flow import SingleFlow
from google.adk.live import _live_llm_flow
from google.adk.live.live_request_queue import LiveRequestQueue
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.models.registry import LLMRegistry
from google.adk.telemetry import tracing
from google.adk.utils.context_utils import Aclosing
from google.genai import types
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel
import pytest

from .... import testing_utils


class _FlowForTesting(BaseLlmFlow):
  """Minimal BaseLlmFlow implementation for model call tests."""


class _CfcFlowForTesting(BaseLlmFlow):
  """BaseLlmFlow subclass that stubs run_live so the CFC branch can be driven."""

  async def run_live(self, invocation_context):
    del invocation_context
    yield Event(
        author='root_agent',
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='live_hello')]
        ),
        turn_complete=True,
    )


class _SyncOnlyAgent(BaseAgent):
  """An agent supplying the LlmAgent model surface without subclassing it."""

  @property
  def canonical_model(self) -> BaseLlm:
    return LLMRegistry.new_llm('gemini-2.5-flash')

  @property
  def canonical_live_model(self) -> BaseLlm:
    return LLMRegistry.new_llm('gemini-2.0-flash')


async def _drive_one_llm_call(flow: BaseLlmFlow, invocation_context) -> None:
  """Runs `call_llm_async` once, draining whatever it yields."""
  model_response_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author='root_agent',
  )
  async with Aclosing(
      _model_call.call_llm_async(
          flow,
          invocation_context,
          LlmRequest(model='mock'),
          model_response_event,
      )
  ) as agen:
    async for _ in agen:
      pass


# --- Tests for apply_empty_response_policy ---


@pytest.mark.asyncio
async def test_apply_empty_response_policy_marks_empty_stop_in_non_streaming():
  agent = Agent(name='test_agent', tools=[])
  ctx = await testing_utils.create_invocation_context(agent=agent)
  response = LlmResponse(
      content=types.Content(role='model', parts=[]),
      finish_reason=types.FinishReason.STOP,
      partial=False,
  )

  _model_call.apply_empty_response_policy(ctx, response)

  assert response.error_code == _model_call.NO_CONTENT_ERROR_CODE
  assert response.error_message == _model_call.NO_CONTENT_ERROR_MESSAGE


@pytest.mark.asyncio
async def test_apply_empty_response_policy_skips_sse_streaming():
  agent = Agent(name='test_agent', tools=[])
  ctx = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(streaming_mode=StreamingMode.SSE),
  )
  response = LlmResponse(
      content=types.Content(role='model', parts=[]),
      finish_reason=types.FinishReason.STOP,
      partial=False,
  )

  _model_call.apply_empty_response_policy(ctx, response)

  assert response.error_code is None


@pytest.mark.asyncio
async def test_apply_empty_response_policy_leaves_non_empty_response_untouched():
  agent = Agent(name='test_agent', tools=[])
  ctx = await testing_utils.create_invocation_context(agent=agent)
  response = LlmResponse(
      content=types.Content(
          role='model', parts=[types.Part.from_text(text='ok')]
      ),
      finish_reason=types.FinishReason.STOP,
      partial=False,
  )

  _model_call.apply_empty_response_policy(ctx, response)

  assert response.error_code is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'streaming_mode', [StreamingMode.NONE, StreamingMode.SSE]
)
async def test_apply_empty_response_policy_marks_thought_only_stop(
    streaming_mode: StreamingMode,
):
  agent = Agent(name='test_agent', tools=[])
  ctx = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(streaming_mode=streaming_mode),
  )
  response = LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part(text='thinking...', thought=True)],
      ),
      finish_reason=types.FinishReason.STOP,
      partial=False,
  )

  _model_call.apply_empty_response_policy(ctx, response)

  assert response.error_code == _model_call.NO_CONTENT_ERROR_CODE
  assert (
      response.error_message == _model_call.NO_MEANINGFUL_CONTENT_ERROR_MESSAGE
  )


@pytest.mark.asyncio
async def test_apply_empty_response_policy_skips_thought_only_stop_when_progressive_sse_off():
  agent = Agent(name='test_agent', tools=[])
  ctx = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(streaming_mode=StreamingMode.SSE),
  )
  response = LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part(text='thinking...', thought=True)],
      ),
      finish_reason=types.FinishReason.STOP,
  )

  with temporary_feature_override(FeatureName.PROGRESSIVE_SSE_STREAMING, False):
    _model_call.apply_empty_response_policy(ctx, response)

  assert response.error_code is None
  assert response.error_message is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'streaming_mode', [StreamingMode.NONE, StreamingMode.SSE]
)
async def test_apply_empty_response_policy_marks_whitespace_only_stop(
    streaming_mode: StreamingMode,
):
  agent = Agent(name='test_agent', tools=[])
  ctx = await testing_utils.create_invocation_context(
      agent=agent,
      run_config=RunConfig(streaming_mode=streaming_mode),
  )
  response = LlmResponse(
      content=types.Content(
          role='model',
          parts=[types.Part.from_text(text='   \n\t  ')],
      ),
      finish_reason=types.FinishReason.STOP,
      partial=False,
  )

  _model_call.apply_empty_response_policy(ctx, response)

  assert response.error_code == _model_call.NO_CONTENT_ERROR_CODE
  assert (
      response.error_message == _model_call.NO_MEANINGFUL_CONTENT_ERROR_MESSAGE
  )


# --- Tests for resolve_llm ---


@pytest.mark.asyncio
async def test_resolve_llm_reads_an_agent_that_has_only_the_sync_properties():
  agent = _SyncOnlyAgent(name='sync_only')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )

  llm = await _model_call.resolve_llm(invocation_context)

  assert llm.model == 'gemini-2.5-flash'


@pytest.mark.asyncio
async def test_resolve_llm_reads_live_model_when_live_queue_present():
  agent = _SyncOnlyAgent(name='sync_only')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.live_request_queue = LiveRequestQueue()

  llm = await _model_call.resolve_llm(invocation_context)

  assert llm.model == 'gemini-2.0-flash'


@pytest.mark.asyncio
async def test_resolve_llm_rejects_an_agent_with_no_model_at_all():
  agent = BaseAgent(name='no_model')
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )

  with pytest.raises(TypeError, match='Expected agent to have a model'):
    await _model_call.resolve_llm(invocation_context)


# --- Tests for call_llm_async ---


@pytest.mark.asyncio
async def test_call_llm_async_stamps_agent_name_label_and_yields_response():
  mock_model = testing_utils.MockModel.create(responses=['hello'])
  agent = Agent(name='billing_agent', model=mock_model)
  flow = _FlowForTesting()
  ctx = await testing_utils.create_invocation_context(
      agent=agent, user_content='hi'
  )
  llm_request = LlmRequest(model='mock')
  event = Event(id=Event.new_id(), invocation_id=ctx.invocation_id, author='a')

  responses = [
      r async for r in _model_call.call_llm_async(flow, ctx, llm_request, event)
  ]

  assert len(responses) == 1
  assert (
      llm_request.config.labels[_model_call.ADK_AGENT_NAME_LABEL_KEY]
      == 'billing_agent'
  )


@pytest.mark.asyncio
async def test_llm_calls_are_counted_against_max_llm_calls():
  """The cap applies on the ordinary (non-CFC) path."""
  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=['a', 'b', 'c']),
  )
  flow = _FlowForTesting()
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(max_llm_calls=2),
  )

  await _drive_one_llm_call(flow, invocation_context)
  await _drive_one_llm_call(flow, invocation_context)
  assert invocation_context._invocation_cost_manager._number_of_llm_calls == 2

  with pytest.raises(LlmCallsLimitExceededError):
    await _drive_one_llm_call(flow, invocation_context)


@pytest.mark.asyncio
async def test_cfc_llm_calls_are_counted_against_max_llm_calls():
  """support_cfc must not exempt a run from the max_llm_calls spend cap."""
  agent = Agent(
      name='root_agent', model=testing_utils.MockModel.create(responses=[])
  )
  flow = _CfcFlowForTesting()
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(
          support_cfc=True,
          streaming_mode=StreamingMode.SSE,
          max_llm_calls=2,
      ),
  )

  await _drive_one_llm_call(flow, invocation_context)
  await _drive_one_llm_call(flow, invocation_context)
  assert invocation_context._invocation_cost_manager._number_of_llm_calls == 2

  with pytest.raises(LlmCallsLimitExceededError):
    await _drive_one_llm_call(flow, invocation_context)


class _LateFunctionResponseCfcFlow(BaseLlmFlow):
  """Sends a function response after the turn completes, as a slow tool does.

  Records, for each call, whether the queue it was handed was already closed
  and which requests were waiting in it.
  """

  def __init__(self):
    super().__init__()
    self.queues_seen: list[tuple[bool, list[Any]]] = []

  async def run_live(self, invocation_context):
    queue = invocation_context.live_request_queue
    pending = []
    while not queue._queue.empty():
      pending.append(queue._queue.get_nowait())
    self.queues_seen.append((queue.closed, pending))
    yield Event(
        author='root_agent',
        content=types.Content(
            role='model', parts=[types.Part.from_text(text='done')]
        ),
        turn_complete=True,
    )
    # The run_live merge loop forwards a tool's response to the model when the
    # tool finishes, which can be after the turn_complete event was handled.
    queue.send_content(
        types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id='fc1', name='lookup', response={'answer': 42}
                    )
                )
            ],
        )
    )


@pytest.mark.asyncio
async def test_cfc_call_does_not_reuse_the_previous_calls_closed_queue():
  """Each CFC model call opens a new connection with an open, empty queue.

  The previous call's queue was closed on turn_complete. Anything sent to it
  afterwards, such as a late function response, is already in the session
  history the next connection is given, so it must not be delivered again.
  """
  agent = Agent(
      name='root_agent', model=testing_utils.MockModel.create(responses=[])
  )
  flow = _LateFunctionResponseCfcFlow()
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(support_cfc=True),
  )

  await _drive_one_llm_call(flow, invocation_context)
  await _drive_one_llm_call(flow, invocation_context)

  assert flow.queues_seen == [(False, []), (False, [])]


# --- Tests for tracing a streamed call ---


class _ScriptedStreamingModel(BaseLlm):
  """Yields a scripted list of chunks, then optionally raises."""

  model: str = 'mock'
  chunks: list[LlmResponse] = []
  error: Exception | None = None

  @classmethod
  def supported_models(cls) -> list[str]:
    return ['mock']

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    for chunk in self.chunks:
      yield chunk
    if self.error is not None:
      raise self.error


def _partial_chunk(text: str) -> LlmResponse:
  return LlmResponse(
      content=testing_utils.ModelContent([types.Part.from_text(text=text)]),
      partial=True,
  )


def _completed_response(text: str) -> LlmResponse:
  return LlmResponse(
      content=testing_utils.ModelContent([types.Part.from_text(text=text)])
  )


class _CallLlmSpanRecorder:
  """Records every `trace_call_llm` call and the spans they write to."""

  def __init__(self, monkeypatch: pytest.MonkeyPatch):
    # Schema v2 drops the `call_llm` span these tests inspect.
    monkeypatch.setenv('ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN', '1')
    self.traced_responses: list[LlmResponse] = []
    self._exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(self._exporter))
    self._tracer = provider.get_tracer(__name__)
    monkeypatch.setattr(
        tracing.tracer,
        'start_as_current_span',
        self._tracer.start_as_current_span,
    )
    monkeypatch.setattr(
        tracing.tracer,
        'start_span',
        self._tracer.start_span,
    )
    real_trace_call_llm = _model_call.trace_call_llm

    def _recording_trace_call_llm(
        invocation_context, event_id, llm_request, llm_response, span=None
    ):
      self.traced_responses.append(llm_response)
      real_trace_call_llm(
          invocation_context, event_id, llm_request, llm_response, span
      )

    monkeypatch.setattr(
        _model_call, 'trace_call_llm', _recording_trace_call_llm
    )

  def exported_attributes(self) -> dict[str, Any]:
    """The attributes of the one exported `call_llm` span."""
    spans = [
        span
        for span in self._exporter.get_finished_spans()
        if span.name == 'call_llm'
    ]
    assert len(spans) == 1
    return dict(spans[0].attributes or {})

  def attributes_of_a_single_trace(
      self,
      invocation_context: InvocationContext,
      event_id: str,
      llm_request: LlmRequest,
      llm_response: LlmResponse,
  ) -> dict[str, Any]:
    """The attributes one `trace_call_llm` call writes, to compare against."""
    with self._tracer.start_as_current_span('reference') as span:
      tracing.trace_call_llm(
          invocation_context, event_id, llm_request, llm_response, span
      )
    reference = [
        s for s in self._exporter.get_finished_spans() if s.name == 'reference'
    ][-1]
    return dict(reference.attributes or {})


async def _drive_streamed_call(
    chunks: list[LlmResponse], error: Exception | None = None
) -> tuple[InvocationContext, LlmRequest, Event]:
  """Streams one model call over `chunks` and returns what it was traced with."""
  agent = Agent(
      name='root_agent',
      model=_ScriptedStreamingModel(chunks=chunks, error=error),
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='test',
      run_config=RunConfig(streaming_mode=StreamingMode.SSE),
  )
  llm_request = LlmRequest(model='mock')
  model_response_event = Event(
      id=Event.new_id(),
      invocation_id=invocation_context.invocation_id,
      author='root_agent',
  )
  async with Aclosing(
      _model_call.call_llm_async(
          _FlowForTesting(),
          invocation_context,
          llm_request,
          model_response_event,
      )
  ) as agen:
    async for _ in agen:
      pass
  return invocation_context, llm_request, model_response_event


@pytest.mark.asyncio
async def test_stream_ending_on_a_partial_is_still_traced(
    monkeypatch: pytest.MonkeyPatch,
):
  """A stream that never completes must still describe itself on the span."""
  recorder = _CallLlmSpanRecorder(monkeypatch)
  chunks = [_partial_chunk('a'), _partial_chunk('ab'), _partial_chunk('abc')]

  context, request, event = await _drive_streamed_call(chunks)

  assert len(recorder.traced_responses) == 1
  assert recorder.traced_responses[0] is chunks[-1]
  attributes = recorder.exported_attributes()
  assert attributes == recorder.attributes_of_a_single_trace(
      context, event.id, request, chunks[-1]
  )
  # The span a failed stream is debugged from must carry the request.
  assert attributes['gcp.vertex.agent.llm_request']
  assert attributes['gen_ai.request.model'] == 'mock'
  assert attributes['gcp.vertex.agent.session_id'] == context.session.id


@pytest.mark.asyncio
async def test_multi_chunk_stream_is_traced_once_from_the_completed_response(
    monkeypatch: pytest.MonkeyPatch,
):
  """Chunks overwrite each other, so only the completed response is traced."""
  recorder = _CallLlmSpanRecorder(monkeypatch)
  chunks = [
      _partial_chunk('a'),
      _partial_chunk('ab'),
      _completed_response('abc'),
  ]

  context, request, event = await _drive_streamed_call(chunks)

  assert len(recorder.traced_responses) == 1
  assert recorder.traced_responses[0] is chunks[-1]
  assert recorder.exported_attributes() == (
      recorder.attributes_of_a_single_trace(
          context, event.id, request, chunks[-1]
      )
  )


@pytest.mark.asyncio
async def test_single_chunk_stream_is_traced_once(
    monkeypatch: pytest.MonkeyPatch,
):
  """A stream of one completed response is traced where it always was."""
  recorder = _CallLlmSpanRecorder(monkeypatch)
  chunks = [_completed_response('abc')]

  context, request, event = await _drive_streamed_call(chunks)

  assert len(recorder.traced_responses) == 1
  assert recorder.exported_attributes() == (
      recorder.attributes_of_a_single_trace(
          context, event.id, request, chunks[-1]
      )
  )


@pytest.mark.asyncio
async def test_stream_with_no_chunks_is_not_traced(
    monkeypatch: pytest.MonkeyPatch,
):
  """With nothing to describe, the span keeps the attributes it had: none."""
  recorder = _CallLlmSpanRecorder(monkeypatch)

  await _drive_streamed_call([])

  assert not recorder.traced_responses
  assert 'gcp.vertex.agent.llm_request' not in recorder.exported_attributes()


@pytest.mark.asyncio
async def test_stream_that_fails_mid_way_traces_the_last_partial(
    monkeypatch: pytest.MonkeyPatch,
):
  """The span of a stream that raised must still carry the request."""
  recorder = _CallLlmSpanRecorder(monkeypatch)
  chunks = [_partial_chunk('a'), _partial_chunk('ab')]

  with pytest.raises(ValueError, match='stream died'):
    await _drive_streamed_call(chunks, error=ValueError('stream died'))

  assert len(recorder.traced_responses) == 1
  assert recorder.traced_responses[0] is chunks[-1]
  assert recorder.exported_attributes()['gcp.vertex.agent.llm_request']


@pytest.mark.asyncio
async def test_completed_response_is_traced_before_postprocessing_mutates_it(
    monkeypatch: pytest.MonkeyPatch,
):
  """Tracing a completed response cannot be deferred to the end of the call.

  Postprocessing marks a STOP-with-no-content response as an error on the
  same object that was traced, so a trace taken later would export the
  error and a trace taken in the loop does not.
  """
  recorder = _CallLlmSpanRecorder(monkeypatch)
  response = LlmResponse(finish_reason=types.FinishReason.STOP)
  agent = Agent(
      name='root_agent', model=_ScriptedStreamingModel(chunks=[response])
  )
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test', run_config=RunConfig()
  )

  async with Aclosing(_FlowForTesting().run_async(invocation_context)) as agen:
    async for _ in agen:
      pass

  assert response.error_code is not None
  assert (
      'error_code'
      not in recorder.exported_attributes()['gcp.vertex.agent.llm_response']
  )


# --- Tests for per-step model resolution cache on LlmRequest ---


class _CountingAsyncModelAgent(Agent):
  """Agent returning scripted models and counting async resolutions."""

  models_to_return: list[BaseLlm] = []
  live_models_to_return: list[BaseLlm] = []
  sync_calls: list[str] = []
  live_calls: list[str] = []

  async def canonical_model_async(self, ctx: Any) -> BaseLlm:
    del ctx
    index = min(len(self.sync_calls), len(self.models_to_return) - 1)
    chosen = self.models_to_return[index]
    self.sync_calls.append(chosen.model)
    return chosen

  async def canonical_live_model_async(self, ctx: Any) -> BaseLlm:
    del ctx
    index = min(len(self.live_calls), len(self.live_models_to_return) - 1)
    chosen = self.live_models_to_return[index]
    self.live_calls.append(chosen.model)
    return chosen


class _UnpicklableModel(testing_utils.MockModel):
  """Stand-in for a BaseLlm holding transport clients that cannot be copied."""

  def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Any:
    del memo
    raise TypeError('cannot pickle transport client')

  def __reduce__(self) -> Any:
    raise TypeError('cannot pickle transport client')


@pytest.mark.asyncio
async def test_resolve_model_async_caches_per_request_agent_and_live_mode():
  first = testing_utils.MockModel(model='gemini-2.5-flash', responses=[])
  second = testing_utils.MockModel(model='gemini-2.5-pro', responses=[])
  live_model = testing_utils.MockModel(
      model='gemini-live-2.5-flash', responses=[]
  )
  other_model = testing_utils.MockModel(model='gemini-other', responses=[])
  agent = _CountingAsyncModelAgent(
      name='worker',
      models_to_return=[first, second],
      live_models_to_return=[live_model],
  )
  same_name_agent = _CountingAsyncModelAgent(
      name='worker',
      models_to_return=[other_model],
      live_models_to_return=[live_model],
  )
  ctx = await testing_utils.create_invocation_context(agent=agent)
  request = LlmRequest()

  assert await resolve_model_async(agent, ctx, llm_request=request) is first
  # Reading `live=True` must not evict the `live=False` slot.
  assert (
      await resolve_model_async(agent, ctx, live=True, llm_request=request)
      is live_model
  )
  assert await resolve_model_async(agent, ctx, llm_request=request) is first
  assert (
      await resolve_model_async(agent, ctx, live=True, llm_request=request)
      is live_model
  )
  assert len(agent.sync_calls) == 1
  assert len(agent.live_calls) == 1

  # Reusing the request for another agent misses even when the name matches.
  assert (
      await resolve_model_async(same_name_agent, ctx, llm_request=request)
      is other_model
  )
  # Omitting `llm_request` or starting a fresh request resolves anew.
  assert await resolve_model_async(agent, ctx) is second
  assert len(agent.sync_calls) == 2
  assert (
      await resolve_model_async(agent, ctx, llm_request=LlmRequest()) is second
  )
  assert len(agent.sync_calls) == 3


@pytest.mark.asyncio
async def test_request_model_cache_does_not_affect_equality_deepcopy_or_pickle():
  unpicklable = _UnpicklableModel(model='gemini-2.5-flash', responses=[])
  agent = _CountingAsyncModelAgent(
      name='worker', models_to_return=[unpicklable]
  )
  ctx = await testing_utils.create_invocation_context(agent=agent)
  populated = LlmRequest(model='gemini-2.5-flash')
  plain = LlmRequest(model='gemini-2.5-flash')

  await resolve_model_async(agent, ctx, llm_request=populated)

  assert populated == plain
  deep_copied = copy.deepcopy(populated)
  model_copied = populated.model_copy(deep=True)
  unpickled = pickle.loads(pickle.dumps(populated))
  assert deep_copied == plain
  assert model_copied == plain
  assert unpickled == plain
  # Copies start with an empty cache so resolving hits the agent again.
  await resolve_model_async(agent, ctx, llm_request=deep_copied)
  assert len(agent.sync_calls) == 2


@pytest.mark.asyncio
async def test_get_flow_llm_reuses_cache_and_honours_single_arg_hooks(
    monkeypatch: pytest.MonkeyPatch,
):
  cached_model = testing_utils.MockModel(model='cached', responses=[])
  hook_model = testing_utils.MockModel(model='hooked', responses=[])
  agent = _CountingAsyncModelAgent(
      name='worker', models_to_return=[cached_model]
  )
  ctx = await testing_utils.create_invocation_context(agent=agent)
  request = LlmRequest()
  await resolve_model_async(agent, ctx, llm_request=request)

  # Default flow implementation reuses the request's cached entry.
  assert await _model_call.get_flow_llm(_FlowForTesting(), ctx, request) is (
      cached_model
  )
  assert len(agent.sync_calls) == 1

  # Subclass overriding single-arg `_get_llm` still runs.
  class _SubclassFlow(BaseLlmFlow):

    async def _get_llm(self, invocation_context: InvocationContext) -> BaseLlm:
      del invocation_context
      return hook_model

  assert await _model_call.get_flow_llm(_SubclassFlow(), ctx, request) is (
      hook_model
  )

  # Instance override still runs.
  instance_flow = _FlowForTesting()

  async def _instance_get_llm(invocation_context: InvocationContext) -> BaseLlm:
    del invocation_context
    return hook_model

  instance_flow._get_llm = _instance_get_llm  # type: ignore[method-assign]
  assert await _model_call.get_flow_llm(instance_flow, ctx, request) is (
      hook_model
  )

  # Class-level monkey-patch using `functools.wraps` still runs.
  original = BaseLlmFlow._get_llm

  @functools.wraps(original)
  async def _wrapped(
      self: BaseLlmFlow, invocation_context: InvocationContext
  ) -> BaseLlm:
    del self, invocation_context
    return hook_model

  monkeypatch.setattr(BaseLlmFlow, '_get_llm', _wrapped)
  assert await _model_call.get_flow_llm(_FlowForTesting(), ctx, request) is (
      hook_model
  )


@pytest.mark.asyncio
async def test_get_flow_llm_wrapper_hits_cache_and_scopes_contextvar(
    monkeypatch: pytest.MonkeyPatch,
):
  cached_model = testing_utils.MockModel(model='cached', responses=[])
  other_ctx_model = testing_utils.MockModel(model='other-ctx', responses=[])
  after_error_model = testing_utils.MockModel(model='after-error', responses=[])
  agent = _CountingAsyncModelAgent(
      name='worker',
      models_to_return=[cached_model, other_ctx_model, after_error_model],
  )
  ctx = await testing_utils.create_invocation_context(agent=agent)
  other_ctx = await testing_utils.create_invocation_context(agent=agent)
  request = LlmRequest()
  await resolve_model_async(agent, ctx, llm_request=request)

  original = BaseLlmFlow._get_llm
  wrapper_calls = 0

  @functools.wraps(original)
  async def _delegating(
      self: BaseLlmFlow, invocation_context: InvocationContext
  ) -> BaseLlm:
    nonlocal wrapper_calls
    wrapper_calls += 1
    assert await _model_call.resolve_llm(other_ctx) is other_ctx_model
    return await original(self, invocation_context)

  monkeypatch.setattr(BaseLlmFlow, '_get_llm', _delegating)
  resolved = await _model_call.get_flow_llm(_FlowForTesting(), ctx, request)
  assert resolved is cached_model
  assert wrapper_calls == 1
  assert len(agent.sync_calls) == 2

  async def _failing(
      self: BaseLlmFlow, invocation_context: InvocationContext
  ) -> BaseLlm:
    del self, invocation_context
    raise RuntimeError('boom')

  monkeypatch.setattr(BaseLlmFlow, '_get_llm', _failing)
  with pytest.raises(RuntimeError, match='boom'):
    await _model_call.get_flow_llm(_FlowForTesting(), ctx, request)

  assert await _model_call.resolve_llm(ctx) is after_error_model
  assert len(agent.sync_calls) == 3


@pytest.mark.asyncio
async def test_get_flow_llm_and_resolve_model_async_handle_mocks():
  real_model = testing_utils.MockModel(model='real', responses=[])
  hook_model = testing_utils.MockModel(model='hooked', responses=[])
  agent = _CountingAsyncModelAgent(name='worker', models_to_return=[real_model])
  ctx = await testing_utils.create_invocation_context(agent=agent)

  mock_flow = mock.MagicMock(spec=BaseLlmFlow)
  mock_flow._get_llm = mock.AsyncMock(return_value=hook_model)
  assert (
      await _model_call.get_flow_llm(mock_flow, ctx, LlmRequest()) is hook_model
  )
  mock_flow._get_llm.assert_awaited_once_with(ctx)

  mock_request = mock.MagicMock(spec=LlmRequest)
  mock_request._resolved_models = mock.MagicMock()
  assert (
      await resolve_model_async(agent, ctx, llm_request=mock_request)
      is real_model
  )
  mock_request._resolved_models.get.assert_not_called()
  mock_request._resolved_models.put.assert_not_called()


@pytest.mark.asyncio
async def test_resolve_llm_prefers_conformance_replay_over_cached_model():
  cached_model = testing_utils.MockModel(model='cached', responses=[])
  agent = _CountingAsyncModelAgent(
      name='worker', models_to_return=[cached_model]
  )
  ctx = await testing_utils.create_invocation_context(agent=agent)
  ctx.session.state['_adk_replay_config'] = {
      'user_message_index': 0,
      '_adk_replay_recordings': SimpleNamespace(recordings=[]),
  }
  request = LlmRequest()
  await resolve_model_async(agent, ctx, llm_request=request)

  replayed = await _model_call.resolve_llm(ctx, llm_request=request)

  assert replayed is not cached_model


@pytest.mark.asyncio
async def test_agent_step_resolves_canonical_model_async_once_per_step():
  """Every flow read in a step shares one model; the next step resolves anew."""

  class _Out(BaseModel):
    answer: str

  def ping() -> str:
    """Simple tool to trigger a second LLM step."""
    return 'pong'

  step_one_model = testing_utils.MockModel.create(
      responses=[types.Part.from_function_call(name='ping', args={})]
  )
  step_one_model.model = 'model-step-1'
  step_two_model = testing_utils.MockModel.create(
      responses=['{"answer": "done"}']
  )
  step_two_model.model = 'model-step-2'
  live_model = testing_utils.MockModel.create(responses=[])
  sync_calls: list[str] = []
  live_calls: list[str] = []

  class _StepRecordingAgent(Agent):

    async def canonical_model_async(self, ctx: Any) -> BaseLlm:
      del ctx
      chosen = step_one_model if not sync_calls else step_two_model
      sync_calls.append(chosen.model)
      return chosen

    async def canonical_live_model_async(self, ctx: Any) -> BaseLlm:
      del ctx
      live_calls.append(live_model.model)
      return live_model

  agent = _StepRecordingAgent(
      name='root',
      output_schema=_Out,
      tools=[ping],
  )
  runner = testing_utils.TestInMemoryRunner(agent)

  await runner.run_async_with_new_session('go')

  assert sync_calls == ['model-step-1', 'model-step-2']
  assert len(live_calls) == 2
  assert step_one_model.requests[0].model == 'model-step-1'
  assert step_two_model.requests[0].model == 'model-step-2'


@pytest.mark.asyncio
async def test_dynamic_instructions_and_live_transfer_reuse_request_cache():
  model = testing_utils.MockModel(model='gemini-2.5-flash', responses=[])
  live_model = testing_utils.MockModel(
      model='gemini-live-2.5-flash', responses=[]
  )
  child = Agent(name='child', model='gemini-2.5-flash')
  agent = _CountingAsyncModelAgent(
      name='root',
      models_to_return=[model],
      live_models_to_return=[live_model],
      sub_agents=[child],
  )
  ctx = await testing_utils.create_invocation_context(agent=agent)
  request = LlmRequest()
  request._append_dynamic_instructions(['extra rule'])
  await resolve_model_async(agent, ctx, llm_request=request)
  await resolve_model_async(agent, ctx, live=True, llm_request=request)

  await _dynamic_instructions.finalize_dynamic_instructions(ctx, request)
  ctx.live_request_queue = LiveRequestQueue()
  async with Aclosing(
      _agent_transfer.request_processor.run_async(ctx, request)
  ) as agen:
    async for _ in agen:
      pass
  assert len(agent.sync_calls) == 1
  assert len(agent.live_calls) == 1


class _EmptyLiveConnection:
  """Minimal live connection whose receive stream finishes immediately."""

  async def send_history(self, history: Any) -> None:
    del history

  async def receive(self) -> AsyncGenerator[Any, None]:
    if False:
      yield

  async def close(self) -> None:
    pass


class _RecordingLiveModel(testing_utils.MockModel):
  """MockModel recording requests handed to `connect`."""

  connected_requests: list[LlmRequest] = []

  @contextlib.asynccontextmanager
  async def connect(self, llm_request: LlmRequest) -> AsyncGenerator[Any, None]:
    self.connected_requests.append(llm_request)
    yield _EmptyLiveConnection()


@pytest.mark.asyncio
async def test_run_live_flow_reuses_cached_live_model_normally_and_in_replay():
  """Live request assembly, connection and replay naming share one live read."""
  sync_model = _RecordingLiveModel(model='gemini-sync', responses=[])
  live_model = _RecordingLiveModel(model='gemini-live', responses=[])
  agent = _CountingAsyncModelAgent(
      name='root',
      models_to_return=[sync_model],
      live_models_to_return=[live_model],
  )
  queue = LiveRequestQueue()
  queue.close()
  ctx = await testing_utils.create_invocation_context(agent=agent)
  ctx.live_request_queue = queue

  async with Aclosing(_live_llm_flow.run_live_flow(SingleFlow(), ctx)) as agen:
    async for _ in agen:
      pass

  assert len(agent.sync_calls) == 1
  assert len(agent.live_calls) == 1
  assert live_model.connected_requests[-1].model == 'gemini-live'

  replay_model = _RecordingLiveModel(model='replay-model', responses=[])
  replay_agent = _CountingAsyncModelAgent(
      name='root',
      models_to_return=[sync_model],
      live_models_to_return=[live_model],
  )
  replay_queue = LiveRequestQueue()
  replay_queue.close()
  replay_ctx = await testing_utils.create_invocation_context(agent=replay_agent)
  replay_ctx.live_request_queue = replay_queue
  replay_ctx.session.state['_adk_replay_config'] = {
      'user_message_index': 0,
      '_adk_replay_recordings': SimpleNamespace(recordings=[]),
  }

  with mock.patch(
      'google.adk.cli.conformance._conformance_test_google_llm._ConformanceTestGemini',
      return_value=replay_model,
  ):
    async with Aclosing(
        _live_llm_flow.run_live_flow(SingleFlow(), replay_ctx)
    ) as agen:
      async for _ in agen:
        pass

  assert len(replay_agent.sync_calls) == 1
  assert len(replay_agent.live_calls) == 1
  assert replay_model.connected_requests[-1].model == 'gemini-live'
