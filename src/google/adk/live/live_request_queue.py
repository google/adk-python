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

"""Live request queue for bidirectional streaming agents."""

from __future__ import annotations

import asyncio
from typing import Any

from google.genai import types
from pydantic import BaseModel
from pydantic import ConfigDict

# Bound used by network-facing producers (e.g. /run_live WebSocket) so a slow
# consumer cannot grow the queue without limit and OOM the process.
DEFAULT_LIVE_REQUEST_QUEUE_MAXSIZE = 32


class LiveRequest(BaseModel):
  """Request send to live agents.

  When multiple fields are set, they are processed by priority (highest first):
  activity_start > activity_end > audio_stream_end > blob > content.
  state_delta, if set, is always applied regardless of the other fields.
  """

  model_config = ConfigDict(ser_json_bytes='base64', val_json_bytes='base64')
  """The pydantic model config."""

  content: types.Content | None = None
  """If set, send the content to the model in turn-by-turn mode."""

  blob: types.Blob | None = None
  """If set, send the blob to the model in realtime mode."""

  activity_start: types.ActivityStart | None = None
  """If set, signal the start of user activity to the model.

  Only used when server-side Voice Activity Detection is disabled, i.e. when
  the client performs its own (client-side) VAD.
  """

  activity_end: types.ActivityEnd | None = None
  """If set, signal the end of user activity to the model.

  Only used when server-side Voice Activity Detection is disabled, i.e. when
  the client performs its own (client-side) VAD.
  """

  audio_stream_end: bool = False
  """If set, signal the end of the audio stream to the model. This is only used
  when Voice Activity Detection is enabled.

  For example, when the user mutes the microphone, send this signal so the
  server flushes any cached audio instead of waiting for more input.
  """

  close: bool = False
  """If set, close the queue. queue.shutdown() is only supported in Python 3.13+."""

  partial: bool = False
  """If set, the content is a partial turn update that does not complete the current model turn."""

  state_delta: dict[str, Any] | None = None
  """If set, these state changes are applied to the session, so they take
  effect even when the request carries no content or a partial/
  function-response turn."""


class LiveRequestQueue:
  """Queue used to send LiveRequest in a live(bidirectional streaming) way.

  Args:
    maxsize: Maximum number of pending LiveRequest items. ``0`` means
      unbounded (historical default). Network-facing producers such as
      ``/run_live`` should use ``DEFAULT_LIVE_REQUEST_QUEUE_MAXSIZE`` and
      ``send_async`` so a stalled consumer applies backpressure instead of
      buffering without limit.
  """

  def __init__(self, maxsize: int = 0) -> None:
    if maxsize < 0:
      raise ValueError('maxsize must be >= 0')
    self._queue: asyncio.Queue[LiveRequest] = asyncio.Queue(maxsize=maxsize)
    self._closed = False

  @property
  def closed(self) -> bool:
    """Whether the client has closed this queue.

    Sticky: the `close=True` sentinel is gone by the time reconnect logic asks.
    """
    return self._closed

  def close(self) -> None:
    self._closed = True
    close_req = LiveRequest(close=True)
    try:
      self._queue.put_nowait(close_req)
    except asyncio.QueueFull:
      # Prefer delivering the close sentinel over retaining one payload.
      try:
        self._queue.get_nowait()
      except asyncio.QueueEmpty:
        pass
      self._queue.put_nowait(close_req)

  def send_content(self, content: types.Content, partial: bool = False) -> None:
    self._queue.put_nowait(LiveRequest(content=content, partial=partial))

  def send_realtime(self, blob: types.Blob) -> None:
    self._queue.put_nowait(LiveRequest(blob=blob))

  def send_activity_start(self) -> None:
    """Sends an activity start signal to mark the beginning of user input.

    Only use this when server-side Voice Activity Detection is disabled, i.e.
    when the client performs its own (client-side) VAD.
    """
    self._queue.put_nowait(LiveRequest(activity_start=types.ActivityStart()))

  def send_activity_end(self) -> None:
    """Sends an activity end signal to mark the end of user input.

    Only use this when server-side Voice Activity Detection is disabled, i.e.
    when the client performs its own (client-side) VAD.
    """
    self._queue.put_nowait(LiveRequest(activity_end=types.ActivityEnd()))

  def send_audio_stream_end(self) -> None:
    """Sends an audio stream end signal to force flush audio.

    For example, when the user mutes the microphone or the audio stream pauses
    for more than a second, call this so the server flushes any cached audio
    instead of waiting for more input.
    """
    self._queue.put_nowait(LiveRequest(audio_stream_end=True))

  def send(self, req: LiveRequest) -> None:
    if req.close:
      self._closed = True
    self._queue.put_nowait(req)

  async def send_async(self, req: LiveRequest) -> None:
    """Enqueue a request, waiting when the queue is at capacity.

    Use this from async producers (e.g. WebSocket readers) so backpressure
    propagates to the caller instead of buffering unbounded payloads in RAM.
    """
    if req.close:
      self._closed = True
    await self._queue.put(req)

  async def get(self) -> LiveRequest:
    return await self._queue.get()
