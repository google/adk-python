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

"""Unit tests for the _live_llm_flow helper module."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import AsyncGenerator
from typing import Callable
from typing import Collection
from unittest import mock

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.flows.llm_flows.base_llm_flow import BaseLlmFlow
from google.adk.flows.llm_flows.single_flow import SingleFlow
from google.adk.live import _flow_utils
from google.adk.live import _live_llm_flow
from google.adk.live._active_background_tool import ActiveBackgroundTool
from google.adk.live._active_streaming_tool import ActiveStreamingTool
from google.adk.live._context_updater import ContextUpdater
from google.adk.live._visual_frames import unpack_visual_frames
from google.adk.live.live_request_queue import LiveRequest
from google.adk.live.live_request_queue import LiveRequestQueue
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.load_artifacts_tool import load_artifacts_tool
from google.adk.tools.set_model_response_tool import SetModelResponseTool
from google.adk.utils.context_utils import Aclosing
from google.genai import errors
from google.genai import types
from pydantic import BaseModel
import pytest
from websockets.exceptions import ConnectionClosed

from .. import testing_utils


class _TestBaseLlmFlow(BaseLlmFlow):
  """Subclass of BaseLlmFlow for unit testing."""

  pass


def _create_test_context(
    *,
    live_request_queue: LiveRequestQueue | None = None,
    run_config: RunConfig | None = None,
) -> InvocationContext:
  """Creates a minimal InvocationContext for testing."""
  agent = LlmAgent(name='test_agent', model='gemini-2.0-flash')
  session = Session(id='s1', app_name='test_app', user_id='u1', events=[])
  session_service = InMemorySessionService()
  context = InvocationContext(
      invocation_id='inv-1',
      agent=agent,
      session=session,
      session_service=session_service,
      live_request_queue=live_request_queue,
      run_config=run_config or RunConfig(),
  )
  return context


async def test_require_live_request_queue_returns_queue():
  """Returns the LiveRequestQueue when present on the invocation context."""
  queue = LiveRequestQueue()
  context = _create_test_context(live_request_queue=queue)

  result = _live_llm_flow.require_live_request_queue(context)

  assert result is queue


async def test_require_live_request_queue_raises_when_missing():
  """Raises a ValueError when live_request_queue is None."""
  context = _create_test_context(live_request_queue=None)

  with pytest.raises(
      ValueError, match='Live model execution requires a LiveRequestQueue.'
  ):
    _live_llm_flow.require_live_request_queue(context)


async def test_postprocess_live_flow_yields_session_resumption_update():
  """A session resumption update yields an event stamped with the new handle."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  update = types.LiveServerSessionResumptionUpdate(new_handle='handle-123')
  response = LlmResponse(live_session_resumption_update=update)
  event = Event(
      id='ev-1',
      invocation_id=context.invocation_id,
      author='model',
  )

  events = [
      e
      async for e in _live_llm_flow.postprocess_live_flow(
          flow, context, LlmRequest(), response, event
      )
  ]

  assert len(events) == 1
  assert events[0].live_session_resumption_update == update


async def test_postprocess_live_flow_yields_voice_activity():
  """A voice activity signal yields an event with the voice activity payload."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  vad = types.VoiceActivity(
      voice_activity_type=types.VoiceActivityType.ACTIVITY_START,
      audio_offset='0.5s',
  )
  response = LlmResponse(voice_activity=vad)
  event = Event(
      id='ev-1',
      invocation_id=context.invocation_id,
      author='model',
  )

  events = [
      e
      async for e in _live_llm_flow.postprocess_live_flow(
          flow, context, LlmRequest(), response, event
      )
  ]

  assert len(events) == 1
  assert events[0].voice_activity == vad


async def test_postprocess_live_flow_yields_input_and_output_transcriptions():
  """Input and output transcription updates yield events with partial flags preserved."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  input_transcription = types.Transcription(text='hello', finished=False)
  response = LlmResponse(input_transcription=input_transcription, partial=True)
  event = Event(
      id='ev-1',
      invocation_id=context.invocation_id,
      author='user',
  )

  events = [
      e
      async for e in _live_llm_flow.postprocess_live_flow(
          flow, context, LlmRequest(), response, event
      )
  ]

  assert len(events) == 1
  assert events[0].input_transcription == input_transcription
  assert events[0].partial is True


async def test_postprocess_live_flow_skips_empty_response():
  """An empty LLM response with no content or control signals produces no events."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  response = LlmResponse()
  event = Event(
      id='ev-1',
      invocation_id=context.invocation_id,
      author='model',
  )

  events = [
      e
      async for e in _live_llm_flow.postprocess_live_flow(
          flow, context, LlmRequest(), response, event
      )
  ]

  assert events == []


@pytest.mark.parametrize(
    'control, expected_ids',
    [
        pytest.param(
            'turn_complete', ['flushed-event', 'ev-1'], id='turn_complete'
        ),
        pytest.param(
            'interrupted', ['ev-1', 'flushed-event'], id='interrupted'
        ),
    ],
)
async def test_postprocess_live_flow_orders_control_event_with_flushed_audio(
    control, expected_ids
):
  """turn_complete is yielded after the flushed audio, interrupted before it."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(
      live_request_queue=LiveRequestQueue(),
      run_config=RunConfig(save_live_blob=True),
  )
  response = LlmResponse(**{control: True})
  event = Event(
      id='ev-1',
      invocation_id=context.invocation_id,
      author='model',
  )
  flushed = Event(id='flushed-event')

  with mock.patch.object(
      flow._realtime_cache_manager, 'flush_caches', new_callable=mock.AsyncMock
  ) as mock_flush:
    mock_flush.return_value = [flushed]
    events = [
        e
        async for e in _live_llm_flow.postprocess_live_flow(
            flow, context, LlmRequest(), response, event
        )
    ]

  assert [e.id for e in events] == expected_ids
  assert getattr(events[expected_ids.index('ev-1')], control) is True


def _save_live_blob_context() -> InvocationContext:
  """Returns a save_live_blob context with an in-memory artifact service."""
  context = _create_test_context(
      live_request_queue=LiveRequestQueue(),
      run_config=RunConfig(save_live_blob=True),
  )
  context.artifact_service = InMemoryArtifactService()
  return context


def _cache_turn_audio(flow: BaseLlmFlow, context: InvocationContext) -> None:
  """Caches a chunk of user audio and a chunk of model audio."""
  manager = flow._realtime_cache_manager
  manager.cache_blob(
      context, types.Blob(mime_type='audio/pcm', data=b'user_audio'), 'input'
  )
  manager.cache_blob(
      context, types.Blob(mime_type='audio/pcm', data=b'model_audio'), 'output'
  )


def _postprocess_stream(
    flow: BaseLlmFlow, context: InvocationContext, response: LlmResponse
) -> AsyncGenerator[Event, None]:
  """Returns `postprocess_live_flow`'s event stream for one response."""
  event = Event(
      id='ev-1', invocation_id=context.invocation_id, author='test_agent'
  )
  return _live_llm_flow.postprocess_live_flow(
      flow, context, LlmRequest(), response, event
  )


def _kind(event: Event) -> str:
  """Names an event by what it carries, to check the order of events."""
  part = (
      event.content.parts[0] if event.content and event.content.parts else None
  )
  if part and part.file_data:
    return f'saved:{event.author}'
  if event.turn_complete:
    return 'turn_complete'
  if event.interrupted:
    return 'interrupted'
  if part and part.inline_data:
    return 'audio'
  return 'other'


async def test_postprocess_live_flow_yields_interrupted_before_save_finishes():
  """interrupted reaches the caller while the model's audio is still saving."""
  save_can_finish = asyncio.Event()

  class _SlowArtifactService(InMemoryArtifactService):

    async def save_artifact(self, **kwargs):
      await save_can_finish.wait()
      return await super().save_artifact(**kwargs)

  flow = _TestBaseLlmFlow()
  context = _save_live_blob_context()
  context.artifact_service = _SlowArtifactService()
  _cache_turn_audio(flow, context)
  events = _postprocess_stream(flow, context, LlmResponse(interrupted=True))

  first = await asyncio.wait_for(anext(events), timeout=1)
  save_can_finish.set()
  rest = [e async for e in events]

  assert first.interrupted is True
  assert [_kind(e) for e in rest] == ['saved:test_agent']


async def test_postprocess_live_flow_skips_save_when_closed_at_interrupted():
  """A caller that stops at interrupted leaves the model's audio unsaved."""
  flow = _TestBaseLlmFlow()
  context = _save_live_blob_context()
  _cache_turn_audio(flow, context)
  events = _postprocess_stream(flow, context, LlmResponse(interrupted=True))

  first = await anext(events)
  await events.aclose()

  assert first.interrupted is True
  assert [e.data.data for e in context.output_realtime_cache] == [
      b'model_audio'
  ]
  assert not await context.artifact_service.list_artifact_keys(
      app_name=context.app_name,
      user_id=context.user_id,
      session_id=context.session.id,
  )


async def test_postprocess_live_flow_saves_before_interrupted_turn_complete():
  """A turn_complete that is also interrupted saves first, like a turn end."""
  flow = _TestBaseLlmFlow()
  context = _save_live_blob_context()
  _cache_turn_audio(flow, context)
  response = LlmResponse(turn_complete=True, interrupted=True)

  events = [e async for e in _postprocess_stream(flow, context, response)]

  assert [_kind(e) for e in events] == ['saved:test_agent', 'turn_complete']
  assert events[-1].interrupted is True


async def test_receive_from_model_saves_audio_with_interrupted_in_one_clip():
  """Audio that arrives with interrupted is saved with the audio before it."""
  flow = _TestBaseLlmFlow()
  context = _save_live_blob_context()
  calls = 0

  def _audio(data: bytes, **kwargs) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role='model',
            parts=[
                types.Part(
                    inline_data=types.Blob(mime_type='audio/pcm', data=data)
                )
            ],
        ),
        **kwargs,
    )

  async def _receive():
    nonlocal calls
    calls += 1
    if calls == 1:
      # GeminiLlmConnection turns a message with audio and `interrupted` into
      # the audio with `interrupted`, then a standalone `interrupted`.
      yield _audio(b'A')
      yield _audio(b'B', interrupted=True)
      yield LlmResponse(interrupted=True)

  connection = mock.MagicMock(receive=_receive)
  llm_request = LlmRequest()
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  events = [
      event
      async for event in _live_llm_flow.receive_from_model(
          flow, connection, context, llm_request, context_updater
      )
  ]

  assert [_kind(e) for e in events] == [
      'audio',
      'interrupted',
      'saved:test_agent',
      'interrupted',
  ]
  (filename,) = await context.artifact_service.list_artifact_keys(
      app_name=context.app_name,
      user_id=context.user_id,
      session_id=context.session.id,
  )
  clip = await context.artifact_service.load_artifact(
      app_name=context.app_name,
      user_id=context.user_id,
      session_id=context.session.id,
      filename=filename,
  )
  assert clip.inline_data.data == b'AB'


async def test_handle_control_event_flush_on_interrupted():
  """An interrupted response triggers a model-only cache flush."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  response = LlmResponse(interrupted=True)

  with mock.patch.object(
      flow._realtime_cache_manager, 'flush_caches', new_callable=mock.AsyncMock
  ) as mock_flush:
    mock_flush.return_value = [Event(id='flushed-event')]
    events = await _live_llm_flow.handle_control_event_flush(
        flow, context, response
    )

  assert len(events) == 1
  mock_flush.assert_awaited_once_with(
      context,
      flush_user_audio=False,
      flush_model_audio=True,
      flush_user_visual=False,
  )


async def test_handle_control_event_flush_on_turn_complete():
  """A turn_complete response triggers both user and model cache flushes."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  response = LlmResponse(turn_complete=True)

  with mock.patch.object(
      flow._realtime_cache_manager, 'flush_caches', new_callable=mock.AsyncMock
  ) as mock_flush:
    mock_flush.return_value = [Event(id='flushed-event')]
    events = await _live_llm_flow.handle_control_event_flush(
        flow, context, response
    )

  assert len(events) == 1
  mock_flush.assert_awaited_once_with(
      context,
      flush_user_audio=True,
      flush_model_audio=True,
      flush_user_visual=True,
  )


async def test_stop_background_tool_tasks_cancels_and_clears():
  """Cancels pending background tasks and clears active tool registries on the context."""
  context = _create_test_context()

  async def _long_task():
    await asyncio.sleep(100)

  task1 = asyncio.create_task(_long_task(), name='test_bg_task')
  task2 = asyncio.create_task(_long_task(), name='test_bg_task_2')
  context._add_background_tool(
      ActiveBackgroundTool(
          tool_name='stream_tool',
          function_call_id='call_1',
          task=task1,
          is_generator=True,
      )
  )
  context._add_background_tool(
      ActiveBackgroundTool(
          tool_name='non_blocking_tool', function_call_id='call_2', task=task2
      )
  )

  await _live_llm_flow.stop_background_tool_tasks(context)

  assert task1.cancelled()
  assert task2.cancelled()
  assert not context._active_background_tools


async def test_stop_background_tool_tasks_skips_cleared_tasks():
  """An entry whose task was cleared is retired without being cancelled."""
  context = _create_test_context()

  async def _long_task():
    await asyncio.sleep(100)

  task = asyncio.create_task(_long_task())
  context._add_background_tool(
      ActiveBackgroundTool(
          tool_name='stream_tool',
          function_call_id='call_1',
          task=None,
          input_stream=LiveRequestQueue(),
          is_generator=True,
      )
  )
  context._add_background_tool(
      ActiveBackgroundTool(
          tool_name='non_blocking_tool', function_call_id='call_2', task=task
      )
  )

  await _live_llm_flow.stop_background_tool_tasks(context)

  assert task.cancelled()
  assert not context._active_background_tools


async def test_screen_live_user_content_returns_blocked_event():
  """A blocked before_model_callback returns a finalized event marked with turn_complete."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context()
  content = types.Content(parts=[types.Part.from_text(text='blocked text')])
  blocked_response = LlmResponse(
      content=types.Content(
          parts=[types.Part.from_text(text='Blocked content')]
      )
  )

  with mock.patch.object(
      flow, '_handle_before_model_callback', new_callable=mock.AsyncMock
  ) as mock_cb:
    mock_cb.return_value = blocked_response
    blocked_event = await _live_llm_flow.screen_live_user_content(
        flow, context, content, LlmRequest()
    )

  assert blocked_event is not None
  assert blocked_event.turn_complete is True
  assert blocked_event.content == blocked_response.content


def _added_tool() -> str:
  return 'added'


async def test_screen_live_user_content_does_not_mutate_live_request():
  """A callback that edits the request does not change the live request."""
  flow = _TestBaseLlmFlow()
  tool = types.Tool(
      function_declarations=[types.FunctionDeclaration(name='lookup')]
  )
  llm_request = LlmRequest(config=types.GenerateContentConfig(tools=[tool]))
  llm_request.tools_dict['lookup'] = mock.Mock()

  def _edit_request(context, request, event):
    request.config.system_instruction = 'changed'
    request.append_tools([FunctionTool(_added_tool)])
    request.config.tools.clear()
    request.tools_dict.clear()

  with mock.patch.object(
      flow, '_handle_before_model_callback', side_effect=_edit_request
  ):
    await _live_llm_flow.screen_live_user_content(
        flow, _create_test_context(), types.Content(), llm_request
    )

  assert llm_request.config.system_instruction is None
  assert llm_request.config.tools == [tool]
  assert [d.name for d in tool.function_declarations] == ['lookup']
  assert list(llm_request.tools_dict) == ['lookup']


async def test_stop_background_tool_tasks_uses_timeout():
  """stop_background_tool_tasks uses _TOOL_SHUTDOWN_TIMEOUT_SECONDS."""
  from google.adk.live import _flow_utils

  context = _create_test_context()

  async def _dummy():
    await asyncio.sleep(10)

  task = asyncio.create_task(_dummy())
  context._add_background_tool(
      ActiveBackgroundTool(tool_name='t', function_call_id='call_1', task=task)
  )

  with (
      mock.patch.object(_flow_utils, '_TOOL_SHUTDOWN_TIMEOUT_SECONDS', 0.01),
      mock.patch('asyncio.wait', wraps=asyncio.wait) as mock_wait,
  ):
    await _live_llm_flow.stop_background_tool_tasks(context)

  assert mock_wait.call_args.kwargs['timeout'] == 0.01


async def test_handle_control_event_flush_logs_stats_when_enabled():
  """handle_control_event_flush queries DEFAULT_ENABLE_CACHE_STATISTICS."""
  from google.adk.live import _flow_utils

  flow = _TestBaseLlmFlow()
  context = _create_test_context()
  response = LlmResponse(turn_complete=True)

  with (
      mock.patch.object(_flow_utils, 'DEFAULT_ENABLE_CACHE_STATISTICS', True),
      mock.patch.object(
          flow._realtime_cache_manager, 'get_cache_stats'
      ) as mock_get_stats,
      mock.patch.object(
          flow._realtime_cache_manager, 'flush_caches', return_value=[]
      ),
  ):
    await _live_llm_flow.handle_control_event_flush(flow, context, response)

  mock_get_stats.assert_called_once_with(context)


async def test_send_to_model_uses_flow_realtime_cache_manager():
  """send_to_model accesses the realtime cache manager directly from the flow instance."""
  flow = _TestBaseLlmFlow()
  queue = LiveRequestQueue()
  audio_blob = types.Blob(mime_type='audio/pcm', data=b'audio_bytes')
  queue.send_realtime(audio_blob)
  context = _create_test_context(
      live_request_queue=queue, run_config=RunConfig(save_live_blob=True)
  )
  mock_connection = mock.AsyncMock()

  with mock.patch.object(
      flow._realtime_cache_manager, 'cache_blob'
  ) as mock_cache_blob:
    # Run send_to_model briefly and cancel it after processing the queued item
    llm_request = LlmRequest()
    context_updater = ContextUpdater(
        flow=flow,
        llm_connection=mock_connection,
        invocation_context=context,
        llm_request=llm_request,
    )
    send_task = asyncio.create_task(
        _live_llm_flow.send_to_model(
            flow, mock_connection, context, llm_request, context_updater
        )
    )
    await asyncio.sleep(0.01)
    send_task.cancel()
    try:
      await send_task
    except asyncio.CancelledError:
      pass

  mock_cache_blob.assert_called_once_with(
      context, audio_blob, cache_type='input'
  )


async def test_send_to_model_keeps_non_audio_blobs_out_of_audio_cache():
  """Non-audio blobs are sent but stay out of the audio cache."""
  flow = _TestBaseLlmFlow()
  queue = LiveRequestQueue()
  audio_blob = types.Blob(mime_type='audio/pcm', data=b'audio_bytes')
  video_blob = types.Blob(mime_type='image/jpeg', data=b'video_frame')
  queue.send_realtime(video_blob)
  queue.send_realtime(audio_blob)
  context = _create_test_context(
      live_request_queue=queue, run_config=RunConfig(save_live_blob=True)
  )
  mock_connection = mock.AsyncMock()

  llm_request = LlmRequest()
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=mock_connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  send_task = asyncio.create_task(
      _live_llm_flow.send_to_model(
          flow, mock_connection, context, llm_request, context_updater
      )
  )
  await asyncio.sleep(0.01)
  send_task.cancel()
  try:
    await send_task
  except asyncio.CancelledError:
    pass

  assert [entry.data for entry in context.input_realtime_cache] == [audio_blob]
  assert mock_connection.send_realtime.await_args_list == [
      mock.call(video_blob),
      mock.call(audio_blob),
  ]


async def test_send_to_model_does_not_mutate_caller_content_role():
  """Defaulting role='user' must not mutate the caller's Content object."""
  flow = _TestBaseLlmFlow()
  queue = LiveRequestQueue()
  content = types.Content(parts=[types.Part.from_text(text='hello')])
  queue.send_content(content)
  queue.close()
  context = _create_test_context(live_request_queue=queue)
  await context.session_service.create_session(
      app_name='test_app', user_id='u1', session_id='s1'
  )
  mock_connection = mock.AsyncMock()

  llm_request = LlmRequest()
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=mock_connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  await _live_llm_flow.send_to_model(
      flow, mock_connection, context, llm_request, context_updater
  )

  assert content.role is None
  sent_content = mock_connection._send_content.await_args.args[0]
  assert sent_content.role == 'user'


async def test_send_to_model_feeds_streams_set_through_deprecated_field():
  """A stream registered through active_streaming_tools receives requests."""
  flow = _TestBaseLlmFlow()
  queue = LiveRequestQueue()
  blob = types.Blob(mime_type='audio/pcm', data=b'audio_bytes')
  queue.send_realtime(blob)
  context = _create_test_context(live_request_queue=queue)
  tool_stream = LiveRequestQueue()
  with pytest.warns(DeprecationWarning):
    context.active_streaming_tools = {
        'stream_tool': ActiveStreamingTool(stream=tool_stream)
    }

  connection = mock.AsyncMock()
  llm_request = LlmRequest()
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  send_task = asyncio.create_task(
      _live_llm_flow.send_to_model(
          flow, connection, context, llm_request, context_updater
      )
  )
  try:
    forwarded = await asyncio.wait_for(tool_stream.get(), timeout=1)
  finally:
    send_task.cancel()
    try:
      await send_task
    except asyncio.CancelledError:
      pass

  assert forwarded.blob == blob


async def _staged_context() -> InvocationContext:
  context = await testing_utils.create_invocation_context(
      LlmAgent(
          name='bank', model='gemini-3.8-live', instruction='Stage: {stage?}'
      )
  )
  context.live_request_queue = LiveRequestQueue()
  return context


async def _connected_request(context: InvocationContext) -> LlmRequest:
  llm_request = LlmRequest(model='gemini-3.8-live')
  async for _ in SingleFlow()._preprocess_async(
      context, llm_request, live=True
  ):
    pass
  return llm_request


async def _save_state(context: InvocationContext, state_delta) -> None:
  await context.session_service.append_event(
      context.session,
      Event(author='bank', actions=EventActions(state_delta=state_delta)),
  )


async def _send_queued(
    context, llm_request, connection, context_updater=None
) -> None:
  """Sends the queued requests, then returns when send_to_model closes."""
  context.live_request_queue.close()
  if context_updater is None:
    context_updater = ContextUpdater(
        flow=SingleFlow(),
        llm_connection=connection,
        invocation_context=context,
        llm_request=llm_request,
    )
  await asyncio.wait_for(
      _live_llm_flow.send_to_model(
          SingleFlow(), connection, context, llm_request, context_updater
      ),
      timeout=10,
  )


def _calls(connection) -> list[str]:
  return [name for name, _, _ in connection.mock_calls]


def _assert_sent_before(connection, first: str, then: str) -> None:
  sent = [name for name in _calls(connection) if name in (first, then)]
  assert sent[:2] == [
      first,
      then,
  ], f'Expected {first} before {then}; calls were {_calls(connection)}'


def _text(text: str) -> types.Content:
  return types.Content(role='user', parts=[types.Part.from_text(text=text)])


def _function_response() -> types.Content:
  return types.Content(
      role='user',
      parts=[types.Part.from_function_response(name='verify', response={})],
  )


def _scripted_receive(*responses: LlmResponse):
  """Returns a receive() that yields `responses` once, then nothing."""
  pending = list(responses)

  async def _receive():
    while pending:
      yield pending.pop(0)

  return _receive


async def test_send_to_model_updates_context_once_before_text_with_state_delta():
  """Text with a state change after a turn end gets one update for both."""
  outside = {'language': 'English'}
  context = await _staged_context()
  context.agent.instruction = lambda c: (
      f'Stage: {c.state.get("stage")}. Language: {outside["language"]}.'
  )
  llm_request = await _connected_request(context)
  connection = mock.AsyncMock()
  updater = ContextUpdater(
      flow=SingleFlow(),
      llm_connection=connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  await updater.update_context()
  outside['language'] = 'French'
  updater.mark_turn_ended()
  context.live_request_queue.send(
      LiveRequest(content=_text('hi'), state_delta={'stage': 'transfer'})
  )

  await _send_queued(context, llm_request, connection, updater)

  connection.send_context_update.assert_awaited_once()
  instruction = connection.send_context_update.await_args.kwargs[
      'system_instruction'
  ]
  assert 'Stage: transfer. Language: French.' in instruction
  _assert_sent_before(connection, 'send_context_update', '_send_content')


async def test_send_to_model_updates_context_before_realtime_input_with_content_and_state_delta():
  context = await _staged_context()
  llm_request = await _connected_request(context)
  connection = mock.AsyncMock()
  context.live_request_queue.send(
      LiveRequest(
          blob=types.Blob(mime_type='audio/pcm', data=b'\x00'),
          content=_text('hi'),
          state_delta={'stage': 'transfer'},
      )
  )

  await _send_queued(context, llm_request, connection)

  _assert_sent_before(connection, 'send_context_update', 'send_realtime')
  assert [
      event.actions.state_delta
      for event in context.session.events
      if event.actions.state_delta
  ] == [{'stage': 'transfer'}]


async def test_send_to_model_updates_context_before_function_response_with_state_delta():
  context = await _staged_context()
  llm_request = await _connected_request(context)
  connection = mock.AsyncMock()
  context.live_request_queue.send(
      LiveRequest(
          content=_function_response(), state_delta={'stage': 'transfer'}
      )
  )

  await _send_queued(context, llm_request, connection)

  _assert_sent_before(connection, 'send_context_update', '_send_content')


async def test_send_to_model_updates_context_before_tool_response_after_state_saved():
  context = await _staged_context()
  llm_request = await _connected_request(context)
  connection = mock.AsyncMock()
  await _save_state(context, {'stage': 'transfer'})
  context.live_request_queue.send_content(_function_response())

  await _send_queued(context, llm_request, connection)

  _assert_sent_before(connection, 'send_context_update', '_send_content')


async def test_send_to_model_updates_context_before_audio_after_state_saved():
  context = await _staged_context()
  llm_request = await _connected_request(context)
  connection = mock.AsyncMock()
  await _save_state(context, {'stage': 'transfer'})
  context.live_request_queue.send_realtime(
      types.Blob(mime_type='audio/pcm', data=b'\x00')
  )

  await _send_queued(context, llm_request, connection)

  _assert_sent_before(connection, 'send_context_update', 'send_realtime')


@pytest.mark.parametrize(
    'response, ends_turn',
    [
        (LlmResponse(turn_complete=True), True),
        (LlmResponse(interrupted=True), True),
        (
            LlmResponse(
                content=types.Content(
                    role='model', parts=[types.Part.from_text(text='Hi')]
                ),
                partial=True,
            ),
            False,
        ),
    ],
    ids=['turn_complete', 'interrupted', 'partial_text'],
)
async def test_receive_from_model_marks_turn_end(response, ends_turn):
  context = await _staged_context()
  llm_request = await _connected_request(context)
  connection = mock.AsyncMock()
  connection.receive = _scripted_receive(response)
  updater = mock.Mock()

  async for _ in _live_llm_flow.receive_from_model(
      SingleFlow(), connection, context, llm_request, updater
  ):
    pass

  assert updater.mark_turn_ended.called == ends_turn


async def test_run_live_updates_context_after_turn_end():
  """The receive loop's turn end makes the send loop update the context."""

  class _TurnPerMessageConnection(testing_utils.MockLlmConnection):
    """Ends a turn after each message, recording what it receives."""

    def __init__(self):
      super().__init__(llm_responses=[])
      self.calls = mock.AsyncMock()
      self.send_context_update = self.calls.send_context_update
      self._turns: asyncio.Queue[LlmResponse | None] = asyncio.Queue()

    async def _send_content(self, content, *, partial=False):
      await self.calls._send_content(content)
      self._turns.put_nowait(LlmResponse(turn_complete=True))

    async def receive(self) -> AsyncGenerator[LlmResponse, None]:
      while not self._closed.is_set():
        if response := await self._turns.get():
          yield response

    async def close(self):
      await super().close()
      self._turns.put_nowait(None)

  source = {'stage': 'greeting'}
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(
      app_name='app',
      agent=LlmAgent(
          name='root_agent',
          model=testing_utils.MockModel.create([]),
          instruction=lambda c: f'Stage: {source["stage"]}',
      ),
      session_service=session_service,
  )
  queue = LiveRequestQueue()
  queue.send_content(_text('hi'))
  connection = _TurnPerMessageConnection()

  async def _run() -> None:
    async with contextlib.aclosing(
        runner.run_live(
            user_id='u', session_id=session.id, live_request_queue=queue
        )
    ) as events:
      async for event in events:
        if event.turn_complete and source['stage'] == 'greeting':
          source['stage'] = 'verify'
          queue.send_content(_text('next'))
        elif event.turn_complete:
          queue.close()

  with mock.patch.object(
      testing_utils, 'MockLlmConnection', return_value=connection
  ):
    await asyncio.wait_for(_run(), timeout=10)

  assert _calls(connection.calls) == [
      '_send_content',
      'send_context_update',
      '_send_content',
  ]
  update = connection.calls.send_context_update.await_args.kwargs
  assert 'Stage: verify' in update['system_instruction']


async def test_receive_from_model_keeps_non_audio_blobs_out_of_audio_cache():
  """Model audio blobs go to the audio cache; other inline blobs don't."""
  flow = _TestBaseLlmFlow()
  context = _create_test_context(run_config=RunConfig(save_live_blob=True))
  calls = 0

  async def _receive():
    nonlocal calls
    calls += 1
    if calls == 1:
      yield LlmResponse(
          content=types.Content(
              role='model',
              parts=[
                  types.Part(
                      inline_data=types.Blob(
                          mime_type='image/png', data=b'model_image'
                      )
                  ),
                  types.Part(
                      inline_data=types.Blob(
                          mime_type='audio/pcm', data=b'model_audio'
                      )
                  ),
              ],
          )
      )

  connection = mock.MagicMock(receive=_receive)
  llm_request = LlmRequest()
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  events = [
      event
      async for event in _live_llm_flow.receive_from_model(
          flow, connection, context, llm_request, context_updater
      )
  ]

  assert len(events) == 1
  assert [entry.data.data for entry in context.output_realtime_cache] == [
      b'model_audio'
  ]


@pytest.mark.parametrize(
    'update_without_handle',
    [
        types.LiveServerSessionResumptionUpdate(resumable=False),
        types.LiveServerSessionResumptionUpdate(
            last_consumed_client_message_index=7
        ),
    ],
    ids=['not_resumable', 'consumed_index_only'],
)
async def test_receive_from_model_keeps_the_last_handle_the_server_offered(
    update_without_handle: types.LiveServerSessionResumptionUpdate,
) -> None:
  """An update that carries no handle does not erase the one held.

  While the model is generating or a tool call is in flight, the server reports
  the session as not resumable with an update that has no handle. The handle a
  reconnect resumes with must stay the latest one the server actually offered.
  """
  flow = _TestBaseLlmFlow()
  context = _create_test_context()
  calls = 0

  async def _receive() -> AsyncGenerator[LlmResponse, None]:
    nonlocal calls
    calls += 1
    if calls == 1:
      for update in (
          types.LiveServerSessionResumptionUpdate(
              new_handle='handle-1', resumable=True
          ),
          update_without_handle,
          types.LiveServerSessionResumptionUpdate(
              new_handle='handle-2', resumable=True
          ),
          update_without_handle,
      ):
        yield LlmResponse(live_session_resumption_update=update)

  connection = mock.MagicMock(receive=_receive)

  llm_request = LlmRequest()
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  async for _ in _live_llm_flow.receive_from_model(
      flow, connection, context, llm_request, context_updater
  ):
    pass

  assert context.live_session_resumption_handle == 'handle-2'


@pytest.mark.parametrize(
    'interruption',
    [
        LlmResponse(go_away=types.LiveServerGoAway(time_left='10s')),
        errors.APIError(1006, {}),
        errors.APIError(1011, {}),
        ConnectionClosed(None, None),
    ],
    ids=['go_away', 'abnormal_closure', 'internal_error', 'connection_closed'],
)
async def test_run_live_resumes_a_connection_lost_while_not_resumable(
    interruption: LlmResponse | Exception,
) -> None:
  """A connection lost while the model is answering still resumes the session.

  Setup: the server offers a handle, then reports the session as not resumable
    because the model has started answering, and then the connection goes: a
    GoAway, or a connection that drops.
  Act: run the live session through `Runner.run_live`.
  Assert: the run reconnects with the handle the server offered, and does not
    replay the conversation history that the resumed session already holds.
  """

  class _ScriptedConnection(testing_utils.MockLlmConnection):
    """Plays one connection's script once, raising the exceptions in it."""

    def __init__(self, script: list[LlmResponse | Exception]):
      super().__init__(llm_responses=[])
      self.script = script
      self.history: list[types.Content] | None = None

    async def send_history(self, history: list[types.Content]) -> None:
      self.history = history

    async def receive(self) -> AsyncGenerator[LlmResponse, None]:
      while self.script:
        item = self.script.pop(0)
        if isinstance(item, Exception):
          raise item
        yield item

  class _ScriptedModel(testing_utils.MockModel):
    """Opens the next scripted connection on each connect."""

    scripts: list[list[LlmResponse | Exception]]
    connections: list[_ScriptedConnection] = []
    handles: list[str | None] = []

    # MockModel.connect is annotated as returning the connection itself, so
    # mypy reads its yield type as Never and rejects any typed override.
    @contextlib.asynccontextmanager
    async def connect(  # type: ignore[override]
        self, llm_request: LlmRequest
    ) -> AsyncGenerator[_ScriptedConnection, None]:
      resumption = llm_request.live_connect_config.session_resumption
      self.handles.append(resumption.handle if resumption else None)
      connection = _ScriptedConnection(self.scripts[len(self.connections)])
      self.connections.append(connection)
      yield connection

  def _resumption_update(
      *, new_handle: str | None = None, resumable: bool
  ) -> LlmResponse:
    return LlmResponse(
        live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
            new_handle=new_handle, resumable=resumable
        )
    )

  model = _ScriptedModel(
      responses=[],
      scripts=[
          [
              _resumption_update(new_handle='handle-1', resumable=True),
              _resumption_update(resumable=False),
              interruption,
          ],
          # The resumed connection has nothing more to send, which ends the
          # run.
          [],
      ],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  # An earlier turn, which a session started from scratch replays.
  await session_service.append_event(
      session,
      Event(
          invocation_id='earlier',
          author='user',
          content=types.UserContent('Book a table for two.'),
      ),
  )
  runner = Runner(
      app_name='app',
      agent=LlmAgent(name='root_agent', model=model),
      session_service=session_service,
  )

  async def _run_to_end() -> None:
    async with contextlib.aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=LiveRequestQueue(),
            run_config=RunConfig(
                session_resumption=types.SessionResumptionConfig()
            ),
        )
    ) as events:
      async for _ in events:
        pass

  await asyncio.wait_for(_run_to_end(), timeout=5)

  assert model.handles == [None, 'handle-1']
  # The first connection started the session and replayed the earlier turn;
  # the resumed one must not replay it into the session that already has it.
  assert model.connections[0].history
  assert model.connections[1].history is None


async def test_turn_complete_saves_image_frames_sent_to_the_model():
  """Camera frames sent during a turn are saved as one archive at its end."""
  flow = _TestBaseLlmFlow()
  queue = LiveRequestQueue()
  for data in (b'frame_1', b'frame_2'):
    queue.send_realtime(types.Blob(mime_type='image/jpeg', data=data))
  queue.close()
  context = _create_test_context(
      live_request_queue=queue, run_config=RunConfig(save_live_blob=True)
  )
  artifact_service = InMemoryArtifactService()
  context.artifact_service = artifact_service
  connection = mock.AsyncMock()
  llm_request = LlmRequest()
  context_updater = ContextUpdater(
      flow=flow,
      llm_connection=connection,
      invocation_context=context,
      llm_request=llm_request,
  )
  await _live_llm_flow.send_to_model(
      flow, connection, context, llm_request, context_updater
  )

  events = await _live_llm_flow.handle_control_event_flush(
      flow, context, LlmResponse(turn_complete=True)
  )

  (event,) = events
  file_data = event.content.parts[0].file_data
  assert event.author == 'user'
  assert file_data.mime_type == 'application/zip'
  filename = file_data.file_uri.split('/_adk_live/')[1].split('#')[0]
  saved = await artifact_service.load_artifact(
      app_name=context.app_name,
      user_id=context.user_id,
      session_id=context.session.id,
      filename=filename,
  )
  frames, _ = unpack_visual_frames(saved.inline_data.data)
  assert [frame.blob.data for frame in frames] == [b'frame_1', b'frame_2']


async def _postprocess(
    flow: BaseLlmFlow, context: InvocationContext, response: LlmResponse
) -> list[Event]:
  """Returns the events `postprocess_live_flow` yields for one response."""
  event = Event(
      id='ev-1', invocation_id=context.invocation_id, author='test_agent'
  )
  return [
      e
      async for e in _live_llm_flow.postprocess_live_flow(
          flow, context, LlmRequest(), response, event
      )
  ]


def _context_with_cached_frames(flow: BaseLlmFlow) -> InvocationContext:
  """Returns a save_live_blob context holding two cached camera frames."""
  context = _create_test_context(
      live_request_queue=LiveRequestQueue(),
      run_config=RunConfig(save_live_blob=True),
  )
  context.artifact_service = InMemoryArtifactService()
  for data in (b'frame_1', b'frame_2'):
    flow._realtime_cache_manager.cache_blob(
        context, types.Blob(mime_type='image/jpeg', data=data), 'input'
    )
  return context


async def test_turn_complete_follows_the_saved_frames_in_a_text_session():
  """Frames from a session without audio are saved before turn_complete."""
  flow = _TestBaseLlmFlow()
  context = _context_with_cached_frames(flow)

  saved, turn_end = await _postprocess(
      flow, context, LlmResponse(turn_complete=True)
  )

  assert saved.content.parts[0].file_data.mime_type == 'application/zip'
  assert turn_end.turn_complete is True


async def test_interrupted_keeps_frames_for_the_turn_end():
  """interrupted is yielded alone; the frames are saved at the turn end."""
  flow = _TestBaseLlmFlow()
  context = _context_with_cached_frames(flow)

  interrupted = await _postprocess(flow, context, LlmResponse(interrupted=True))
  saved, turn_end = await _postprocess(
      flow, context, LlmResponse(turn_complete=True)
  )

  assert [event.interrupted for event in interrupted] == [True]
  file_uri = saved.content.parts[0].file_data.file_uri
  archive = await context.artifact_service.load_artifact(
      app_name=context.app_name,
      user_id=context.user_id,
      session_id=context.session.id,
      filename=file_uri.split('/_adk_live/')[1].split('#')[0],
  )
  frames, _ = unpack_visual_frames(archive.inline_data.data)
  assert [frame.blob.data for frame in frames] == [b'frame_1', b'frame_2']
  assert turn_end.turn_complete is True


def test_audio_cache_manager_alias_points_to_realtime_cache_manager():
  """`flow.audio_cache_manager` is kept as an alias of the flow's manager."""
  flow = _TestBaseLlmFlow()

  assert flow.audio_cache_manager is flow._realtime_cache_manager


class _WeatherReport(BaseModel):
  city: str
  temperature_celsius: float


def _get_weather(city: str) -> dict[str, object]:
  """Returns the weather in a city.

  Args:
    city: The city name.
  """
  return {'city': city, 'temperature_celsius': 26}


def test_run_live_ignores_output_schema(caplog):
  """A live session gets no set_model_response tool and logs a warning."""
  mock_model = testing_utils.MockModel.create([LlmResponse(turn_complete=True)])
  agent = LlmAgent(
      name='weather_agent',
      model=mock_model,
      tools=[_get_weather],
      output_schema=_WeatherReport,
  )
  runner = testing_utils.InMemoryRunner(
      root_agent=agent, response_modalities=['AUDIO']
  )
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      blob=types.Blob(data=b'\x00\xFF', mime_type='audio/pcm')
  )

  with caplog.at_level(logging.WARNING):
    runner.run_live(live_request_queue)

  llm_request = mock_model.requests[0]
  assert SetModelResponseTool.NAME not in llm_request.tools_dict
  assert SetModelResponseTool.NAME not in (
      llm_request.config.system_instruction or ''
  )
  assert 'not supported in live mode' in caplog.text


def test_run_live_does_not_warn_for_task_mode_output_schema(caplog):
  """A task-mode agent reports output via finish_task, so no warning."""
  mock_model = testing_utils.MockModel.create([LlmResponse(turn_complete=True)])
  agent = LlmAgent(
      name='weather_agent',
      model=mock_model,
      mode='task',
      tools=[_get_weather],
      output_schema=_WeatherReport,
  )
  runner = testing_utils.InMemoryRunner(
      root_agent=agent, response_modalities=['AUDIO']
  )
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      blob=types.Blob(data=b'\x00\xFF', mime_type='audio/pcm')
  )

  with caplog.at_level(logging.WARNING):
    runner.run_live(live_request_queue)

  assert mock_model.requests
  assert 'not supported in live mode' not in caplog.text


async def test_run_live_does_not_synthesize_structured_response():
  """A set_model_response call yields only the call and its response."""
  agent = LlmAgent(
      name='weather_agent',
      model=testing_utils.MockModel.create([
          LlmResponse(
              content=types.Content(
                  role='model',
                  parts=[
                      types.Part.from_function_call(
                          name=SetModelResponseTool.NAME,
                          args={'city': 'Tokyo', 'temperature_celsius': 26},
                      )
                  ],
              )
          )
      ]),
      tools=[SetModelResponseTool(_WeatherReport)],
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(app_name='app', agent=agent, session_service=session_service)
  live_request_queue = LiveRequestQueue()
  live_request_queue.send_realtime(
      blob=types.Blob(data=b'\x00\xFF', mime_type='audio/pcm')
  )
  events: list[Event] = []

  async def consume() -> None:
    async with Aclosing(
        runner.run_live(
            user_id='u',
            session_id=session.id,
            live_request_queue=live_request_queue,
            run_config=RunConfig(response_modalities=['AUDIO']),
        )
    ) as agen:
      async for event in agen:
        events.append(event)
        if event.get_function_responses():
          live_request_queue.close()

  await asyncio.wait_for(consume(), timeout=5)

  agent_events = [e for e in events if e.author == agent.name and e.content]
  assert [bool(e.get_function_calls()) for e in agent_events] == [True, False]
  assert agent_events[1].get_function_responses()


@pytest.mark.asyncio
async def test_run_live_tool_instruction_does_not_start_a_turn() -> None:
  """A tool's instruction stays in system_instruction on a new live session."""
  model = testing_utils.MockModel.create([])
  runner = InMemoryRunner(
      agent=LlmAgent(
          name='root_agent', model=model, tools=[load_artifacts_tool]
      ),
      app_name='app',
  )
  session = await runner.session_service.create_session(
      app_name='app', user_id='u'
  )
  await runner.artifact_service.save_artifact(
      app_name='app',
      user_id='u',
      session_id=session.id,
      filename='report.txt',
      artifact=types.Part.from_text(text='q3 numbers'),
  )
  queue = LiveRequestQueue()
  queue.close()

  async def _drain() -> None:
    async with Aclosing(
        runner.run_live(
            user_id='u', session_id=session.id, live_request_queue=queue
        )
    ) as events:
      async for _ in events:
        pass

  with (
      temporary_feature_override(FeatureName.DYNAMIC_INSTRUCTION_ROUTING, True),
      mock.patch.object(
          testing_utils.MockLlmConnection, 'send_history', autospec=True
      ) as send_history,
  ):
    await asyncio.wait_for(_drain(), timeout=5)

  assert 'report.txt' in (model.requests[0].config.system_instruction or '')
  send_history.assert_not_called()


_END_OF_RECEIVE_STREAM = object()


async def _until(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
  async def wait() -> None:
    while not predicate():
      await asyncio.sleep(0)

  await asyncio.wait_for(wait(), timeout)


class _MergeHarness:
  """Drives `_merge_function_responses`."""

  def __init__(self):
    self._receive_items: asyncio.Queue[object] = asyncio.Queue()
    self.function_response_queue: asyncio.Queue[Event] = asyncio.Queue()
    self.model_events_read = 0
    self.read_ids: list[str] = []
    self._merged_stream = _live_llm_flow._merge_function_responses(
        self._receive_stream(), self.function_response_queue
    )

  async def _receive_stream(self) -> AsyncGenerator[Event, None]:
    while True:
      item = await self._receive_items.get()
      if item is _END_OF_RECEIVE_STREAM:
        return
      if isinstance(item, Exception):
        raise item
      self.model_events_read += 1
      yield item

  def send_model_event(self, event_id: str) -> None:
    self._receive_items.put_nowait(Event(id=event_id, author='model'))

  def send_function_response(self, event_id: str) -> None:
    self.function_response_queue.put_nowait(
        Event(id=event_id, author='test_agent')
    )

  def end_receive_stream(self) -> None:
    self._receive_items.put_nowait(_END_OF_RECEIVE_STREAM)

  def fail_receive_stream(self, error: Exception) -> None:
    self._receive_items.put_nowait(error)

  async def read(self) -> str:
    """Reads the next event from the merged stream."""
    event = await asyncio.wait_for(self._merged_stream.__anext__(), 2)
    self.read_ids.append(event.id)
    return event.id

  async def read_rest(self) -> list[str]:
    """Reads the merged stream until it ends."""
    event_ids = []
    async for event in self._merged_stream:
      self.read_ids.append(event.id)
      event_ids.append(event.id)
    return event_ids

  async def close(self) -> None:
    """Closes the merged stream, as the flow does to reconnect or hand off."""
    await self._merged_stream.aclose()

  def take_queued_function_responses(self) -> list[str]:
    """Empties the function response queue and returns what was in it."""
    event_ids = []
    while not self.function_response_queue.empty():
      event_ids.append(self.function_response_queue.get_nowait().id)
    return event_ids

  async def until_function_responses_taken(self) -> None:
    """Waits until the merge has taken every queued function response."""
    await _until(self.function_response_queue.empty)

  async def let_merge_run(self) -> None:
    """Gives the merge time to read ahead, if it would."""
    for _ in range(10):
      await asyncio.sleep(0)


@pytest.fixture
async def merge_harness():
  harness = _MergeHarness()
  yield harness
  await harness.close()


async def test_merge_yields_events_from_both_inputs(
    merge_harness,
):
  """Model events and function responses come out of one merged stream, once."""
  merge_harness.send_model_event('model-1')
  assert await merge_harness.read() == 'model-1'

  merge_harness.send_function_response('response-a')
  assert await merge_harness.read() == 'response-a'

  await merge_harness.close()
  assert merge_harness.take_queued_function_responses() == []


async def test_merge_hands_over_one_model_event_at_a_time(
    merge_harness,
):
  """The receive stream is not read ahead of the flow."""
  merge_harness.send_model_event('model-1')
  merge_harness.send_model_event('model-2')

  assert await merge_harness.read() == 'model-1'
  await merge_harness.let_merge_run()

  assert merge_harness.model_events_read == 1


async def test_merge_hands_over_one_function_response_at_a_time(
    merge_harness,
):
  """Function responses are not taken from the queue ahead of the flow."""
  merge_harness.send_function_response('response-a')
  merge_harness.send_function_response('response-b')

  assert await merge_harness.read() == 'response-a'
  await merge_harness.let_merge_run()

  assert merge_harness.take_queued_function_responses() == ['response-b']


async def test_merge_raises_receive_stream_error(
    merge_harness,
):
  """A receive stream error reaches the flow after the events before it."""
  merge_harness.send_model_event('model-1')
  merge_harness.fail_receive_stream(RuntimeError('connection lost'))

  assert await merge_harness.read() == 'model-1'
  with pytest.raises(RuntimeError, match='connection lost'):
    await merge_harness.read()


async def test_merge_yields_waiting_responses_when_receive_stream_ends(
    merge_harness,
):
  """The run ends with the receive stream, so every response is yielded."""
  merge_harness.send_model_event('model-1')
  assert await merge_harness.read() == 'model-1'
  merge_harness.send_function_response('response-b')
  await merge_harness.until_function_responses_taken()
  merge_harness.send_function_response('response-c')

  merge_harness.end_receive_stream()

  assert await merge_harness.read_rest() == [
      'response-b',
      'response-c',
  ]


async def test_merge_keeps_waiting_responses_when_receive_stream_fails(
    merge_harness,
):
  """Each response is either yielded or left queued for the next connection."""
  merge_harness.send_model_event('model-1')
  assert await merge_harness.read() == 'model-1'
  merge_harness.send_function_response('response-b')
  await merge_harness.until_function_responses_taken()
  merge_harness.send_function_response('response-c')

  merge_harness.fail_receive_stream(RuntimeError('connection lost'))

  with pytest.raises(RuntimeError, match='connection lost'):
    await merge_harness.read_rest()
  assert merge_harness.read_ids + (
      merge_harness.take_queued_function_responses()
  ) == ['model-1', 'response-b', 'response-c']


async def test_merge_requeues_waiting_responses_when_flow_closes_merged_stream(
    merge_harness,
):
  """The flow reconnects, so every response is left queued for it."""
  merge_harness.send_model_event('model-1')
  assert await merge_harness.read() == 'model-1'
  merge_harness.send_function_response('response-b')
  await merge_harness.until_function_responses_taken()
  merge_harness.send_function_response('response-c')

  await merge_harness.close()

  assert merge_harness.take_queued_function_responses() == [
      'response-b',
      'response-c',
  ]


@pytest.mark.parametrize('absorb_cancel', [False, True])
async def test_run_live_propagates_caller_cancel_during_send_task_teardown(
    absorb_cancel: bool,
):
  """Caller cancellation while awaiting send_task teardown must not be eaten."""
  cleanup_started = asyncio.Event()
  release_cleanup = asyncio.Event()
  model = testing_utils.MockModel(responses=[])

  async def _slow_send_to_model(*args, **kwargs):
    del args, kwargs
    if len(model.requests) > 1:
      return
    try:
      await asyncio.Event().wait()
    except asyncio.CancelledError:
      cleanup_started.set()
      await release_cleanup.wait()
      if not absorb_cancel:
        raise

  async def _receive_then_reconnect(*args, **kwargs):
    del args, kwargs
    if len(model.requests) == 1:
      sentinel = _live_llm_flow.ReconnectSentinel(
          mode=_live_llm_flow.ReconnectMode.RESUME
      )
      yield sentinel

  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  context.agent = LlmAgent(name='test_agent', model=model)

  async def _consume() -> None:
    async with Aclosing(flow.run_live(context)) as agen:
      async for _ in agen:
        pass

  with (
      mock.patch.object(
          _live_llm_flow, 'send_to_model', side_effect=_slow_send_to_model
      ),
      mock.patch.object(
          _live_llm_flow,
          'receive_from_model',
          side_effect=_receive_then_reconnect,
      ),
  ):
    consumer = asyncio.create_task(_consume())
    try:
      await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)
      consumer.cancel('caller-stop')
      with pytest.raises(asyncio.CancelledError, match='caller-stop'):
        await asyncio.wait_for(consumer, timeout=2.0)
    finally:
      release_cleanup.set()
      await asyncio.sleep(0)

  assert len(model.requests) == 1


async def test_run_live_preserves_outer_cancel_during_send_task_teardown():
  """Outer cancel preserves its message across send_task teardown."""
  receive_started = asyncio.Event()
  send_cleaned_up = asyncio.Event()
  model = testing_utils.MockModel(responses=[])

  async def _send_with_cleanup(*args, **kwargs):
    del args, kwargs
    try:
      await asyncio.Event().wait()
    except asyncio.CancelledError:
      await asyncio.sleep(0)
      send_cleaned_up.set()
      raise

  async def _blocking_receive(*args, **kwargs):
    del args, kwargs
    receive_started.set()
    await asyncio.Event().wait()
    yield  # pragma: no cover

  flow = _TestBaseLlmFlow()
  context = _create_test_context(live_request_queue=LiveRequestQueue())
  context.agent = LlmAgent(name='test_agent', model=model)

  async def _consume() -> None:
    async with Aclosing(flow.run_live(context)) as agen:
      async for _ in agen:
        pass

  with (
      mock.patch.object(
          _live_llm_flow, 'send_to_model', side_effect=_send_with_cleanup
      ),
      mock.patch.object(
          _live_llm_flow, 'receive_from_model', side_effect=_blocking_receive
      ),
  ):
    consumer = asyncio.create_task(_consume())
    await asyncio.wait_for(receive_started.wait(), timeout=2.0)
    consumer.cancel('outer-stop')
    with pytest.raises(asyncio.CancelledError, match='outer-stop'):
      await asyncio.wait_for(consumer, timeout=2.0)

  assert send_cleaned_up.is_set()
  assert len(model.requests) == 1


async def test_cancel_and_drain_send_task_propagates_sync_queued_cancel():
  """A synchronously queued caller cancel before teardown must still raise."""
  started = asyncio.Event()
  release = asyncio.Event()

  async def _slow_send() -> None:
    started.set()
    try:
      await asyncio.Event().wait()
    except asyncio.CancelledError:
      await release.wait()
      raise

  send_task = asyncio.create_task(_slow_send())
  await asyncio.wait_for(started.wait(), timeout=2.0)

  async def _caller() -> None:
    curr = asyncio.current_task()
    assert curr is not None
    curr.cancel('sync-stop')
    # pylint: disable=protected-access
    await _live_llm_flow._cancel_and_drain_send_task(send_task)
    # pylint: enable=protected-access

  try:
    with pytest.raises(asyncio.CancelledError, match='sync-stop'):
      await asyncio.wait_for(asyncio.create_task(_caller()), timeout=2.0)
    assert send_task.cancelling() > 0
  finally:
    release.set()
    await asyncio.gather(send_task, return_exceptions=True)


_ALREADY_CONNECTED_1008 = (
    'BidiGenerateContent session is already connected to an existing client'
)


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(_live_llm_flow, '_reconnect_delay', lambda attempt: 0)


async def _run_live_with_failures(
    failures: list[Exception],
    handles: list[str | None],
    *,
    keep_handle: bool = True,
    fail_on_connect: bool = False,
    queue: LiveRequestQueue | None = None,
    delivering: Collection[int] = (),
) -> None:
  """Runs a live session whose connections fail with `failures`, in order.

  The first connection offers a resumption handle (unless `keep_handle` is
  false) and raises its failure from `receive`. Later ones raise theirs from
  `receive`, or from `connect` when `fail_on_connect` is set, without
  delivering anything. The connections numbered (from 1) in `delivering`
  deliver one event before failing. The connection after the last failure
  ends cleanly.
  The handle each connection was opened with is appended to `handles`.
  """
  update = LlmResponse(
      live_session_resumption_update=types.LiveServerSessionResumptionUpdate(
          new_handle='handle-1', resumable=True
      )
  )
  opened = 0

  class _Connection(testing_utils.MockLlmConnection):

    def __init__(self, script: list[LlmResponse | Exception]):
      super().__init__(llm_responses=[])
      self.script = script

    async def receive(self) -> AsyncGenerator[LlmResponse, None]:
      while self.script:
        item = self.script.pop(0)
        if isinstance(item, Exception):
          raise item
        yield item

  class _Model(testing_utils.MockModel):

    @contextlib.asynccontextmanager
    async def connect(  # type: ignore[override]
        self, llm_request: LlmRequest
    ) -> AsyncGenerator[_Connection, None]:
      nonlocal opened
      resumption = llm_request.live_connect_config.session_resumption
      handles.append(resumption.handle if resumption else None)
      opened += 1
      failure = failures[opened - 1] if opened <= len(failures) else None
      if failure and opened > 1 and fail_on_connect:
        raise failure
      script: list[LlmResponse | Exception] = []
      if failure:
        delivers = (keep_handle and opened == 1) or opened in delivering
        script = [*([update] if delivers else []), failure]
      yield _Connection(script)

  session_service = InMemorySessionService()
  session = await session_service.create_session(app_name='app', user_id='u')
  runner = Runner(
      app_name='app',
      agent=LlmAgent(name='root_agent', model=_Model(responses=[])),
      session_service=session_service,
  )
  async with contextlib.aclosing(
      runner.run_live(
          user_id='u',
          session_id=session.id,
          live_request_queue=queue or LiveRequestQueue(),
          run_config=RunConfig(
              session_resumption=types.SessionResumptionConfig()
          ),
      )
  ) as events:
    async for _ in events:
      pass


_ALREADY_CONNECTED = errors.APIError(1008, _ALREADY_CONNECTED_1008)


_OTHER_1008 = errors.APIError(1008, 'policy violation')


@pytest.mark.parametrize(
    ('failures', 'keep_handle', 'fail_on_connect', 'want_handles'),
    [
        (
            [errors.APIError(1006, {}), _ALREADY_CONNECTED],
            True,
            False,
            [None, 'handle-1', 'handle-1'],
        ),
        (
            [errors.APIError(1006, {}), _ALREADY_CONNECTED],
            True,
            True,
            [None, 'handle-1', 'handle-1'],
        ),
        ([errors.APIError(1006, {}), _OTHER_1008], True, True, None),
        ([_ALREADY_CONNECTED], False, False, None),
    ],
    ids=[
        'already_connected_from_receive',
        'already_connected_from_connect',
        'other_reason_from_connect',
        'already_connected_without_handle',
    ],
)
@pytest.mark.usefixtures('no_backoff')
async def test_run_live_retries_only_1008_already_connected_on_reconnect(
    failures: list[Exception],
    keep_handle: bool,
    fail_on_connect: bool,
    want_handles: list[str | None] | None,
) -> None:
  """Only "already connected" is retried, and only when resuming."""
  handles: list[str | None] = []
  run = _run_live_with_failures(
      failures,
      handles,
      keep_handle=keep_handle,
      fail_on_connect=fail_on_connect,
  )

  if want_handles is None:
    with pytest.raises(errors.APIError) as exc_info:
      await asyncio.wait_for(run, timeout=5)
    assert exc_info.value.code == 1008
  else:
    await asyncio.wait_for(run, timeout=5)
    assert handles == want_handles


@pytest.mark.parametrize(
    ('attempt', 'want_seconds'),
    [(1, 0.0), (2, 0.5), (3, 1.0), (4, 2.0), (5, 4.0), (6, 4.0)],
)
def test_reconnect_delay_is_immediate_then_doubles_up_to_the_cap(
    attempt: int, want_seconds: float
) -> None:
  assert _live_llm_flow._reconnect_delay(attempt) == want_seconds


@pytest.mark.usefixtures('no_backoff')
async def test_run_live_bounds_connections_accepted_then_dropped() -> None:
  """A connection that is accepted and then drops is not retried forever."""
  failures = [errors.APIError(1011, {})] * 20
  handles: list[str | None] = []

  with pytest.raises(errors.APIError):
    await asyncio.wait_for(
        _run_live_with_failures(failures, handles), timeout=5
    )

  assert len(handles) == 1 + _flow_utils.DEFAULT_MAX_RECONNECT_ATTEMPTS


async def test_run_live_backoff_restarts_after_a_connection_delivers_an_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Drops without events keep backing off; a delivering one starts over."""
  attempts: list[int] = []

  def _record(attempt: int) -> float:
    attempts.append(attempt)
    return 0

  monkeypatch.setattr(_live_llm_flow, '_reconnect_delay', _record)
  failures = [
      errors.APIError(1011, {}),  # delivers the handle, then drops
      errors.APIError(1011, {}),
      errors.APIError(1006, {}),
      errors.APIError(1011, {}),  # delivers an event, then drops
      errors.APIError(1006, {}),
  ]

  await asyncio.wait_for(
      _run_live_with_failures(failures, [], delivering={4}), timeout=5
  )

  assert attempts == [1, 2, 3, 1, 2]


async def test_run_live_does_not_reconnect_if_client_closed_during_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  queue = LiveRequestQueue()

  def _close_while_waiting(attempt: int) -> float:
    queue.close()
    return 0

  monkeypatch.setattr(_live_llm_flow, '_reconnect_delay', _close_while_waiting)
  handles: list[str | None] = []

  with pytest.raises(errors.APIError):
    await asyncio.wait_for(
        _run_live_with_failures(
            [errors.APIError(1006, {})], handles, queue=queue
        ),
        timeout=5,
    )

  assert handles == [None]
