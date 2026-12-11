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

"""Run a sub-agent in the background without blocking the calling agent.

``AgentTool`` and ``mode='single_turn'`` sub-agents are called like functions:
the parent's turn waits until the sub-agent has returned. This module adds an
opt-in alternative. ``BackgroundAgentTool`` starts the sub-agent and returns a
task id right away, so the parent keeps working. When the sub-agent finishes,
``run_with_background_tasks`` delivers its result to the parent as a new user
message and runs another turn.

Example:

  manager = BackgroundTaskManager()
  researcher = LlmAgent(name='researcher', instruction='...')
  root = LlmAgent(
      name='root',
      tools=[BackgroundAgentTool(researcher, manager=manager)],
  )
  runner = Runner(app_name='app', agent=root, session_service=...)

  async for event in run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id='s',
      new_message=types.Content(role='user', parts=[types.Part(text='hi')]),
  ):
    ...
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from collections.abc import Coroutine
import dataclasses
import itertools
import logging
from typing import Any
from typing import TYPE_CHECKING

from google.genai import types
from typing_extensions import override

from ..events.event import Event
from .agent_tool import AgentTool
from .tool_context import ToolContext

if TYPE_CHECKING:
  from ..agents.base_agent import BaseAgent
  from ..runners import Runner

logger = logging.getLogger('google_adk.' + __name__)

__all__ = [
    'BackgroundAgentTool',
    'BackgroundTaskManager',
    'BackgroundTaskResult',
    'run_with_background_tasks',
]


@dataclasses.dataclass(frozen=True)
class BackgroundTaskResult:
  """The outcome of a finished background task.

  Attributes:
    task_id: The id returned to the model when the task was launched.
    agent_name: The name of the sub-agent that ran.
    status: ``'completed'`` or ``'failed'``.
    output: The sub-agent's output, or the error message if it failed.
  """

  task_id: str
  agent_name: str
  status: str
  output: Any

  def to_message(self) -> types.Content:
    """Renders the result as the user message that wakes the parent agent."""
    text = (
        f'<task-notification task_id="{self.task_id}"'
        f' agent="{self.agent_name}" status="{self.status}">\n'
        f'{self.output}\n'
        '</task-notification>'
    )
    return types.Content(role='user', parts=[types.Part.from_text(text=text)])


class BackgroundTaskManager:
  """Tracks sub-agent runs that were started in the background.

  One manager is shared by the ``BackgroundAgentTool`` instances that belong to
  an application and by ``run_with_background_tasks``, which drains it.
  """

  def __init__(self) -> None:
    self._counter = itertools.count(1)
    self._tasks: dict[str, asyncio.Task[None]] = {}
    self._finished: asyncio.Queue[BackgroundTaskResult] = asyncio.Queue()
    self._unconsumed = 0

  @property
  def pending(self) -> int:
    """Number of launched tasks whose result has not been consumed yet."""
    return self._unconsumed

  def launch(self, agent_name: str, coro: Coroutine[Any, Any, Any]) -> str:
    """Starts ``coro`` in the background and returns its task id."""
    task_id = f'{agent_name}-{next(self._counter)}'
    self._unconsumed += 1
    self._tasks[task_id] = asyncio.create_task(
        self._run(task_id, agent_name, coro), name=f'adk-background-{task_id}'
    )
    return task_id

  async def _run(
      self, task_id: str, agent_name: str, coro: Coroutine[Any, Any, Any]
  ) -> None:
    try:
      output = await coro
      result = BackgroundTaskResult(task_id, agent_name, 'completed', output)
    except asyncio.CancelledError:
      self._unconsumed -= 1
      raise
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.warning('Background task %s failed: %s', task_id, e)
      result = BackgroundTaskResult(task_id, agent_name, 'failed', str(e))
    finally:
      self._tasks.pop(task_id, None)
    self._finished.put_nowait(result)

  async def next_result(self) -> BackgroundTaskResult:
    """Waits for the next task to finish and returns its result."""
    if self._unconsumed <= 0:
      raise RuntimeError('No background task is pending.')
    result = await self._finished.get()
    self._unconsumed -= 1
    return result

  async def cancel_all(self) -> None:
    """Cancels every task that is still running and drops finished results."""
    tasks = list(self._tasks.values())
    for task in tasks:
      task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    while not self._finished.empty():
      self._finished.get_nowait()
    self._unconsumed = 0


class BackgroundAgentTool(AgentTool):
  """Exposes an agent as a tool that runs in the background.

  The call returns immediately with a task id and the sub-agent keeps running.
  The parent can do other work, or end its turn. The result comes back later
  through ``run_with_background_tasks``.
  """

  def __init__(
      self, agent: BaseAgent, manager: BackgroundTaskManager, **kwargs: Any
  ):
    super().__init__(agent, **kwargs)
    self._manager = manager

  @override
  def _get_declaration(self) -> types.FunctionDeclaration | None:
    declaration = super()._get_declaration()
    if declaration is not None:
      declaration.description = (
          f'{declaration.description or ""}\n'
          'NOTE: This runs in the background. The call returns a task id at'
          ' once, without the result. The result arrives later as a'
          ' <task-notification> message. Do not call this tool again for the'
          ' same work, and do not guess the result.'
      ).strip()
    return declaration

  @override
  async def run_async(
      self,
      *,
      args: dict[str, Any],
      tool_context: ToolContext,
  ) -> Any:
    task_id = self._manager.launch(
        self.agent.name,
        super().run_async(args=args, tool_context=tool_context),
    )
    return {'status': 'launched', 'task_id': task_id}


async def run_with_background_tasks(
    runner: Runner,
    manager: BackgroundTaskManager,
    *,
    user_id: str,
    session_id: str,
    new_message: types.Content,
    **run_kwargs: Any,
) -> AsyncGenerator[Event, None]:
  """Runs a turn, then keeps going while background tasks are pending.

  After each turn ends, this waits for the next background task to finish and
  runs another turn whose user message carries the result. It stops once the
  parent has no pending tasks left. If the caller stops iterating early, the
  tasks that are still running are cancelled.

  Args:
    runner: The runner of the parent agent.
    manager: The manager shared with the ``BackgroundAgentTool`` instances.
    user_id: The user id of the session.
    session_id: The session id.
    new_message: The first user message.
    **run_kwargs: Extra arguments for ``runner.run_async``, such as
      ``run_config``.

  Yields:
    The events of every turn, in order.
  """
  message = new_message
  try:
    while True:
      async for event in runner.run_async(
          user_id=user_id,
          session_id=session_id,
          new_message=message,
          **run_kwargs,
      ):
        yield event
      if manager.pending == 0:
        return
      message = (await manager.next_result()).to_message()
  finally:
    if manager.pending:
      await manager.cancel_all()
