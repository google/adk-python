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

"""Live session utilities, reconnection state, and background task lifecycle."""

from __future__ import annotations

import asyncio
import enum
import logging
from typing import TYPE_CHECKING

from ..events.event import Event
from .live_request_queue import LiveRequestQueue

if TYPE_CHECKING:
  from ..agents.invocation_context import InvocationContext
  from ..agents.run_config import RunConfig
  from ..flows.llm_flows.base_llm_flow import BaseLlmFlow
  from ..models.llm_response import LlmResponse

logger = logging.getLogger('google_adk.' + __name__)

# Timing configuration
DEFAULT_TRANSFER_AGENT_DELAY = 1.0
DEFAULT_TASK_COMPLETION_DELAY = 1.0

# How long a live run waits for a background tool task to honor cancellation
# before giving up on it. Matches the budget `stop_streaming` already gives a
# streaming tool it cancels.
_TOOL_SHUTDOWN_TIMEOUT_SECONDS = 1.0

# How long a live run that ends normally waits for its running non-streaming
# tool calls to finish before it stops them.
_TOOL_FINISH_TIMEOUT_SECONDS = 10.0

DEFAULT_MAX_RECONNECT_ATTEMPTS = 5

# Delay before the first reconnect; it doubles on each further attempt up to
# the cap, so a server still holding the old connection is not hammered.
RECONNECT_BACKOFF_BASE_SECONDS = 0.5
RECONNECT_BACKOFF_MAX_SECONDS = 4.0

# Statistics configuration
DEFAULT_ENABLE_CACHE_STATISTICS = False


class ReconnectMode(enum.Enum):
  """The mode of reconnection for the live session."""

  RESUME = 'resume'
  RESTART = 'restart'


class ReconnectSentinel(Event):
  """Internal sentinel event to signal a silent reconnection request."""

  mode: ReconnectMode = ReconnectMode.RESUME


def require_live_request_queue(
    invocation_context: InvocationContext,
) -> LiveRequestQueue:
  """Returns the request queue required by live model execution."""
  live_request_queue = invocation_context.live_request_queue
  if live_request_queue is None:
    raise ValueError('Live model execution requires a LiveRequestQueue.')
  return live_request_queue


def run_config_for_new_live_session(run_config: RunConfig) -> RunConfig:
  """Copies ``run_config`` for a fresh live session, clearing any handle.

  Only ``session_resumption`` is copied. A deep copy of the whole config would
  drag ``http_options`` along, and that can hold a live httpx or aiohttp client
  which raises ``TypeError: cannot pickle``; the rest of the config is not
  mutated here, so sharing it is what the caller wants anyway.
  """
  resumption_copy = (
      None
      if run_config.session_resumption is None
      else run_config.session_resumption.model_copy(deep=True)
  )
  copied = run_config.model_copy(update={'session_resumption': resumption_copy})
  if copied.session_resumption:
    copied.session_resumption.handle = None
  return copied


async def wait_for_tool_calls_to_finish(
    invocation_context: InvocationContext,
) -> None:
  """Waits for the running non-streaming tool calls to finish.

  Streaming calls run until they are stopped, so they are not waited for. A
  call still running after ``_TOOL_FINISH_TIMEOUT_SECONDS`` is logged and left
  for ``stop_background_tool_tasks`` to stop.
  """
  running = [
      active
      for active in (invocation_context._active_background_tools or {}).values()
      if not active.is_generator
      and active.task is not None
      and not active.task.done()
  ]
  if running:
    await asyncio.wait(
        [active.task for active in running if active.task is not None],
        timeout=_TOOL_FINISH_TIMEOUT_SECONDS,
    )
    if still_running := [
        a for a in running if a.task is not None and not a.task.done()
    ]:
      logger.warning(
          'Tool calls still running after %s seconds will be cancelled: %s',
          _TOOL_FINISH_TIMEOUT_SECONDS,
          ', '.join(
              f'{a.tool_name} ({a.function_call_id})' for a in still_running
          ),
      )


async def stop_background_tool_tasks(
    invocation_context: InvocationContext,
) -> None:
  """Cancels the background tool tasks this live run started.

  A live run starts each function call as a bare asyncio task and registers
  it on the invocation context.

  The tools stop when the run that started them ends, whether that is a
  handoff to another agent, ``task_completed``, the connection closing, or
  the caller walking away. Tying this to the agent run rather than to the
  whole invocation is what keeps a tool from reaching the model of the
  agent that comes after it.

  Cancellation is best effort: a task that does not stop within
  ``_TOOL_SHUTDOWN_TIMEOUT_SECONDS`` is logged and left behind rather than
  stalling the handoff or the caller's teardown on it.
  """
  pending = [
      active.task
      for active in (invocation_context._active_background_tools or {}).values()
      if active.task is not None and not active.task.done()
  ]
  if pending:
    logger.debug('Stopping %d background tool task(s).', len(pending))
    for task in pending:
      task.cancel()
    stopped, still_running = await asyncio.wait(
        pending, timeout=_TOOL_SHUTDOWN_TIMEOUT_SECONDS
    )
    for task in still_running:
      logger.warning(
          'Tool task %s ignored cancellation and outlives its agent.',
          task.get_name(),
      )
    for task in stopped:
      # A tool reports its own failures to the model, so an exception here is
      # unexpected. Retrieve it anyway: an unread one is reported by asyncio
      # itself, out of context, when the task is garbage collected.
      if not task.cancelled() and task.exception() is not None:
        logger.error(
            'Tool task %s failed.', task.get_name(), exc_info=task.exception()
        )

  # Retire the registry entries: the run is over, so nothing it started is
  # current any more, whether or not the task honored the cancellation. A tool
  # drops its own entry when it finishes, so what is left here belongs to a
  # task that ignored the cancellation or was cancelled before it first ran.
  # Letting go of the streams is what matters most: ``send_to_model`` copies
  # every live request into each registered stream, so one left behind by a
  # tool that no longer reads it grows for as long as the session lasts, an
  # entry per audio chunk the user speaks.
  if invocation_context._active_background_tools:
    invocation_context._active_background_tools.clear()


async def handle_control_event_flush(
    flow: BaseLlmFlow,
    invocation_context: InvocationContext,
    llm_response: LlmResponse,
) -> list[Event]:
  """Flush the audio and image frame caches based on control events.

  Args:
    flow: The LLM flow instance.
    invocation_context: The invocation context containing the caches.
    llm_response: The LLM response containing control event information.

  Returns:
    A list of Event objects created from the flushed caches.
  """
  realtime_cache_manager = flow._realtime_cache_manager

  # Log cache statistics if enabled
  if DEFAULT_ENABLE_CACHE_STATISTICS:
    stats = realtime_cache_manager.get_cache_stats(invocation_context)
    logger.debug('Audio cache stats: %s', stats)

  if llm_response.interrupted:
    # The user interrupts, so the model stops: flush the model's audio. The
    # user's audio and frames wait for the turn to end.
    return await realtime_cache_manager.flush_caches(
        invocation_context,
        flush_user_audio=False,
        flush_model_audio=True,
        flush_user_visual=False,
    )
  elif llm_response.turn_complete:
    # The turn completes, so flush the user's audio and frames and the model's
    # audio.
    return await realtime_cache_manager.flush_caches(
        invocation_context,
        flush_user_audio=True,
        flush_model_audio=True,
        flush_user_visual=True,
    )
  # LlmResponse does not surface generation_complete, so model audio is not
  # flushed when generation completes. turn_complete, which follows it, already
  # flushes model audio.
  return []
