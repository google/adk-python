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

"""A prompt queue that lets callers submit prompts while a run is in flight."""

from __future__ import annotations

import asyncio
from collections import deque
import enum
from typing import AsyncGenerator
from typing import Optional
from typing import TYPE_CHECKING

from google.genai import types
from typing_extensions import override

from .agents.callback_context import CallbackContext
from .agents.run_config import RunConfig
from .events.event import Event
from .models.llm_request import LlmRequest
from .models.llm_response import LlmResponse
from .plugins.base_plugin import BasePlugin

if TYPE_CHECKING:
  from .runners import Runner


class PromptPriority(str, enum.Enum):
  """When a submitted prompt is delivered to the agent."""

  NOW = 'now'
  """Interrupt the run in flight and start a new turn with this prompt."""

  NEXT = 'next'
  """Deliver the prompt before the next model call of the run in flight.

  The run is not interrupted. The prompt is seen by the model right after the
  current tool calls finish. If the run ends without making another model call,
  the prompt becomes a regular turn, as if it had been submitted with `LATER`.
  """

  LATER = 'later'
  """Run the prompt as a new turn once the run in flight has finished."""


class _PromptQueuePlugin(BasePlugin):
  """Delivers `NEXT` prompts to the model before its next call."""

  def __init__(self, queue: PromptQueue) -> None:
    super().__init__(name=f'prompt_queue_{id(queue)}')
    self._queue = queue

  @override
  async def before_model_callback(
      self, *, callback_context: CallbackContext, llm_request: LlmRequest
  ) -> Optional[LlmResponse]:
    session = callback_context.session
    # Only deliver to the session this queue serves.
    if session.id != self._queue.session_id:
      return None
    invocation_context = callback_context._invocation_context  # pylint: disable=protected-access
    while self._queue._next:  # pylint: disable=protected-access
      content = self._queue._next.popleft()  # pylint: disable=protected-access
      llm_request.contents.append(content)
      # Persist the prompt so later turns still see it.
      await invocation_context.session_service.append_event(
          session,
          Event(
              invocation_id=invocation_context.invocation_id,
              author='user',
              content=content,
          ),
      )
    return None


class PromptQueue:
  """Queues prompts for one session and runs them with a `Runner`.

  Prompts can be submitted at any time, including while the agent is running.
  Each prompt carries a `PromptPriority` that says when it is delivered:
  `NOW` interrupts the run in flight, `NEXT` is injected before the next model
  call, and `LATER` waits for the run in flight to finish. `LATER` prompts run
  in submission order.

  Example:
    ```python
    queue = PromptQueue(runner, user_id='u', session_id='s')
    queue.submit('Summarize the repo')

    async def watch():
      async for event in queue.events():
        print(event)

    task = asyncio.create_task(watch())
    queue.submit('Only the Python files', PromptPriority.NEXT)
    queue.submit('Then write tests', PromptPriority.LATER)
    queue.close()  # Finish the queued prompts, then end `events()`.
    await task
    ```

  The queue registers one plugin on the runner so that `NEXT` prompts can reach
  the model. A queue serves a single session and one `events()` consumer.
  """

  def __init__(
      self,
      runner: Runner,
      *,
      user_id: str,
      session_id: str,
      run_config: RunConfig | None = None,
  ) -> None:
    self.session_id = session_id
    self._runner = runner
    self._user_id = user_id
    self._run_config = run_config
    self._now: deque[types.Content] = deque()
    self._next: deque[types.Content] = deque()
    self._later: deque[types.Content] = deque()
    self._closed = False
    self._wakeup = asyncio.Event()
    runner.plugin_manager.register_plugin(_PromptQueuePlugin(self))

  def submit(
      self,
      message: str | types.Content,
      priority: PromptPriority = PromptPriority.LATER,
  ) -> None:
    """Adds a prompt to the queue.

    Args:
      message: The prompt, as text or as a `types.Content`.
      priority: When the prompt is delivered. See `PromptPriority`.

    Raises:
      RuntimeError: If the queue was closed.
    """
    if self._closed:
      raise RuntimeError('Cannot submit to a closed PromptQueue.')
    content = (
        types.Content(role='user', parts=[types.Part(text=message)])
        if isinstance(message, str)
        else message
    )
    priority = PromptPriority(priority)
    if priority is PromptPriority.NOW:
      self._now.append(content)
    elif priority is PromptPriority.NEXT:
      self._next.append(content)
    else:
      self._later.append(content)
    self._wakeup.set()

  def close(self) -> None:
    """Stops accepting prompts. `events()` ends once the queue is drained."""
    self._closed = True
    self._wakeup.set()

  def _pop_next_turn(self) -> types.Content | None:
    if self._now:
      return self._now.popleft()
    if self._later:
      return self._later.popleft()
    return None

  async def events(self) -> AsyncGenerator[Event, None]:
    """Runs queued prompts and yields the events of every run.

    Waits for prompts when the queue is empty and ends after `close()` once all
    queued prompts have run.
    """
    while True:
      # `NEXT` prompts left over from a run that made no further model call
      # become regular turns.
      self._later.extendleft(reversed(self._next))
      self._next.clear()
      content = self._pop_next_turn()
      if content is None:
        if self._closed:
          return
        self._wakeup.clear()
        await self._wakeup.wait()
        continue
      async for event in self._run_turn(content):
        yield event

  async def _run_turn(
      self, content: types.Content
  ) -> AsyncGenerator[Event, None]:
    """Runs one turn, abandoning it as soon as a `NOW` prompt arrives."""
    agen = self._runner.run_async(
        user_id=self._user_id,
        session_id=self.session_id,
        new_message=content,
        run_config=self._run_config,
    )
    try:
      while True:
        if self._now:
          return
        step = asyncio.ensure_future(anext(agen))
        self._wakeup.clear()
        waiter = asyncio.ensure_future(self._wakeup.wait())
        try:
          await asyncio.wait(
              {step, waiter}, return_when=asyncio.FIRST_COMPLETED
          )
        finally:
          waiter.cancel()
        if not step.done():
          # A `NOW` prompt (or any wake-up) arrived. Only `NOW` ends the turn.
          if self._now:
            step.cancel()
            await asyncio.gather(step, return_exceptions=True)
            return
          try:
            event = await step
          except StopAsyncIteration:
            return
        else:
          try:
            event = step.result()
          except StopAsyncIteration:
            return
        yield event
    finally:
      await agen.aclose()
