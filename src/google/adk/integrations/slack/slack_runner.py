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
import collections
import logging
import re
import time
from typing import Any
from typing import cast
from typing import Protocol
import weakref

from google.adk.runners import Runner
from google.genai import types

from ...utils import _error_reporting

try:
  from slack_bolt.adapter.socket_mode.aiohttp import AsyncSocketModeHandler
  from slack_bolt.app.async_app import AsyncApp
except ImportError as e:
  raise ImportError(
      "slack_bolt is not installed. Please install it with "
      '`pip install "google-adk[slack]"`.'
  ) from e

logger = logging.getLogger("google_adk." + __name__)

_SESSION_ID_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_MAX_PROCESSED_EVENTS = 1024
_PROCESSED_EVENT_TTL_SECONDS = 600.0


def _sanitize_session_id(value: str) -> str:
  """Converts Slack identifiers into ADK session-id-safe strings."""
  return _SESSION_ID_UNSAFE_CHARS.sub("_", value)


class _SocketModeHandler(Protocol):

  async def start_async(self) -> None:
    ...


class SlackRunner:
  """Runner for ADK agents on Slack."""

  def __init__(
      self,
      runner: Runner,
      slack_app: AsyncApp,
  ):
    self.runner = runner
    self.slack_app = slack_app
    self._processed_events: collections.OrderedDict[tuple[str, str], float] = (
        collections.OrderedDict()
    )
    self._session_locks: weakref.WeakValueDictionary[
        tuple[str, str], asyncio.Lock
    ] = weakref.WeakValueDictionary()
    self._setup_handlers()

  def _is_duplicate_event(self, channel_id: str, ts: str | None) -> bool:
    """Records `(channel_id, ts)` and returns whether it was seen within the TTL."""
    if not ts:
      return False
    now = time.monotonic()
    expired_before = now - _PROCESSED_EVENT_TTL_SECONDS
    while (
        self._processed_events
        and next(iter(self._processed_events.values())) < expired_before
    ):
      self._processed_events.popitem(last=False)
    event_key = (channel_id, ts)
    if event_key in self._processed_events:
      return True
    self._processed_events[event_key] = now
    if len(self._processed_events) > _MAX_PROCESSED_EVENTS:
      self._processed_events.popitem(last=False)
    return False

  def _setup_handlers(self) -> None:
    """Sets up event handlers for Slack."""

    @self.slack_app.event("app_mention")
    async def handle_app_mentions(event: dict[str, Any], say: Any) -> None:
      await self._handle_message(event, say)

    @self.slack_app.event("message")
    async def handle_message_events(event: dict[str, Any], say: Any) -> None:
      # Skip bot messages to avoid loops
      if event.get("bot_id") or event.get("bot_profile"):
        return

      is_im = event.get("channel_type") == "im"
      in_thread = event.get("thread_ts") is not None

      if is_im or in_thread:
        await self._handle_message(event, say)

  async def _handle_message(self, event: dict[str, Any], say: Any) -> None:
    """Handles a message or app_mention event."""
    text = event.get("text", "")
    user_id = event.get("user")
    channel_id = event.get("channel")
    thread_ts = event.get("thread_ts") or event.get("ts")

    if not text or not user_id or not channel_id:
      return
    if self._is_duplicate_event(channel_id, event.get("ts")):
      return

    # In Slack, we can use the channel_id (and optionally thread_ts) as a
    # session ID. Slack timestamps contain "." but managed session services only
    # accept letters, numbers, "_" and "-".
    session_id = _sanitize_session_id(
        f"{channel_id}-{thread_ts}" if thread_ts else channel_id
    )

    # A message sent during another run can make the session service refuse
    # that run's next event, such as the result of a tool that already ran.
    lock = self._session_locks.setdefault((user_id, session_id), asyncio.Lock())
    async with lock:
      await self._run_agent(
          text=text,
          user_id=user_id,
          session_id=session_id,
          channel_id=channel_id,
          thread_ts=thread_ts,
          say=say,
      )

  async def _run_agent(
      self,
      *,
      text: str,
      user_id: str,
      session_id: str,
      channel_id: str,
      thread_ts: str | None,
      say: Any,
  ) -> None:
    """Runs the agent on a message and posts its replies."""
    new_message = types.Content(role="user", parts=[types.Part(text=text)])

    thinking_ts: str | None = None
    try:
      thinking_response = await say(text="_Thinking..._", thread_ts=thread_ts)
      thinking_ts = thinking_response.get("ts")

      async for run_event in self.runner.run_async(
          user_id=user_id,
          session_id=session_id,
          new_message=new_message,
      ):
        if run_event.content and run_event.content.parts:
          for part in run_event.content.parts:
            # Thoughts are the model's reasoning, not part of its reply.
            if part.text and not part.thought:
              if thinking_ts:
                await self.slack_app.client.chat_update(
                    channel=channel_id,
                    ts=thinking_ts,
                    text=part.text,
                )
                thinking_ts = None
              else:
                await say(text=part.text, thread_ts=thread_ts)
      if thinking_ts:
        await self.slack_app.client.chat_delete(
            channel=channel_id, ts=thinking_ts
        )
        thinking_ts = None
    except Exception as e:
      error_message = _error_reporting.report_error(
          logger,
          e,
          summary="Sorry, I encountered an error.",
          log_message="Error running ADK agent for Slack",
      )
      if thinking_ts:
        await self.slack_app.client.chat_update(
            channel=channel_id,
            ts=thinking_ts,
            text=error_message,
        )
      else:
        await say(text=error_message, thread_ts=thread_ts)

  async def start(self, app_token: str) -> None:
    """Starts the Slack app using Socket Mode."""
    handler = cast(
        _SocketModeHandler,
        AsyncSocketModeHandler(self.slack_app, app_token),
    )
    await handler.start_async()
