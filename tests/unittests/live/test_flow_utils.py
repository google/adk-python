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

"""Tests for google.adk.live._flow_utils."""

from __future__ import annotations

import asyncio
import logging
from unittest import mock

from google.adk.events.event import Event
from google.adk.live import _flow_utils
from google.adk.live._active_background_tool import ActiveBackgroundTool
from google.adk.live._flow_utils import handle_control_event_flush
from google.adk.live._flow_utils import require_live_request_queue
from google.adk.live._flow_utils import wait_for_tool_calls_to_finish
from google.adk.live.live_request_queue import LiveRequestQueue
from google.adk.models.llm_response import LlmResponse
import pytest


def test_require_live_request_queue_returns_queue():
  """Returns the active LiveRequestQueue when present on the context."""
  queue = LiveRequestQueue()
  invocation_context = mock.Mock(live_request_queue=queue)

  result = require_live_request_queue(invocation_context)

  assert result is queue


def test_require_live_request_queue_raises_when_missing():
  """Raises ValueError when the context has no LiveRequestQueue."""
  invocation_context = mock.Mock(live_request_queue=None)

  with pytest.raises(ValueError, match='LiveRequestQueue'):
    require_live_request_queue(invocation_context)


async def test_handle_control_event_flush_flushes_model_audio_on_interrupt():
  """Flushes only the model's audio on an interruption."""
  flushed_event = Event(author='model')
  realtime_cache_manager = mock.Mock()
  realtime_cache_manager.flush_caches = mock.AsyncMock(
      return_value=[flushed_event]
  )
  flow = mock.Mock(_realtime_cache_manager=realtime_cache_manager)
  invocation_context = mock.Mock()
  llm_response = LlmResponse(interrupted=True)

  events = await handle_control_event_flush(
      flow, invocation_context, llm_response
  )

  assert events == [flushed_event]
  realtime_cache_manager.flush_caches.assert_awaited_once_with(
      invocation_context,
      flush_user_audio=False,
      flush_model_audio=True,
      flush_user_visual=False,
  )


async def test_handle_control_event_flush_flushes_both_on_turn_complete():
  """Flushes the user's audio and frames and the model's audio at a turn's end."""
  flushed_event = Event(author='model')
  realtime_cache_manager = mock.Mock()
  realtime_cache_manager.flush_caches = mock.AsyncMock(
      return_value=[flushed_event]
  )
  flow = mock.Mock(_realtime_cache_manager=realtime_cache_manager)
  invocation_context = mock.Mock()
  llm_response = LlmResponse(turn_complete=True)

  events = await handle_control_event_flush(
      flow, invocation_context, llm_response
  )

  assert events == [flushed_event]
  realtime_cache_manager.flush_caches.assert_awaited_once_with(
      invocation_context,
      flush_user_audio=True,
      flush_model_audio=True,
      flush_user_visual=True,
  )


async def test_wait_for_tool_calls_to_finish_logs_calls_still_running(
    caplog: pytest.LogCaptureFixture,
):
  """Logs the calls still running when the wait times out."""
  task = asyncio.create_task(asyncio.Event().wait())
  invocation_context = mock.Mock(
      _active_background_tools={
          'fc-1': ActiveBackgroundTool(
              tool_name='lookup', function_call_id='fc-1', task=task
          )
      }
  )

  try:
    with (
        mock.patch.object(_flow_utils, '_TOOL_FINISH_TIMEOUT_SECONDS', 0),
        caplog.at_level(logging.WARNING),
    ):
      await wait_for_tool_calls_to_finish(invocation_context)
  finally:
    task.cancel()

  assert 'lookup (fc-1)' in caplog.text
