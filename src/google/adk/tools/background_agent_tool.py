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
message and runs another turn. While the parent keeps the ``task_id``, it can
also ask a finished task a follow-up question, by calling the same tool again
with that ``task_id``.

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
import json
import logging
from typing import Any
from typing import Optional
from typing import TYPE_CHECKING

from google.genai import types
from typing_extensions import override

from ..events.event import Event
from .agent_tool import _get_input_schema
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
    # For each task id, the (request, output) pairs of its completed runs.
    self._history: dict[str, list[tuple[str, Any]]] = {}

  @property
  def pending(self) -> int:
    """Number of launched tasks whose result has not been consumed yet."""
    return self._unconsumed

  def is_running(self, task_id: str) -> bool:
    """Whether the task is still running."""
    return task_id in self._tasks

  def history(self, task_id: str) -> list[tuple[str, Any]]:
    """The (request, output) pairs of the completed runs of a task."""
    return list(self._history.get(task_id, []))

  def launch(
      self,
      agent_name: str,
      coro: Coroutine[Any, Any, Any],
      *,
      task_id: Optional[str] = None,
      request: str = '',
  ) -> str:
    """Starts ``coro`` in the background and returns its task id.

    Args:
      agent_name: The name of the sub-agent.
      coro: The coroutine that runs it.
      task_id: Reuse the id of an earlier task, to continue it. A new id is
        made when it is omitted.
      request: The request text, kept so a follow-up can replay it.
    """
    task_id = task_id or f'{agent_name}-{next(self._counter)}'
    self._unconsumed += 1
    self._tasks[task_id] = asyncio.create_task(
        self._run(task_id, agent_name, coro, request),
        name=f'adk-background-{task_id}',
    )
    return task_id

  async def _run(
      self,
      task_id: str,
      agent_name: str,
      coro: Coroutine[Any, Any, Any],
      request: str,
  ) -> None:
    try:
      output = await coro
      result = BackgroundTaskResult(task_id, agent_name, 'completed', output)
      self._history.setdefault(task_id, []).append((request, output))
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
    self._history.clear()


def _request_text(args: dict[str, Any]) -> str:
  """The request of a call, as ``AgentTool`` sends it to the agent."""
  if 'request' in args:
    return str(args['request'])
  return json.dumps(args, ensure_ascii=False, sort_keys=True)


def _replay(history: list[tuple[str, Any]], request: str) -> str:
  """Builds the request of a follow-up from the earlier runs of a task."""
  lines = ['This continues an earlier conversation with you.']
  for i, (earlier_request, output) in enumerate(history, start=1):
    lines.append(f'Request {i}: {earlier_request}')
    lines.append(f'Your answer {i}: {output}')
  lines.append(f'New request: {request}')
  return '\n'.join(lines)


class BackgroundAgentTool(AgentTool):
  """Exposes an agent as a tool that runs in the background.

  The call returns immediately with a task id and the sub-agent keeps running.
  The parent can do other work, or end its turn. The result comes back later
  through ``run_with_background_tasks``.

  The tool also takes an optional ``task_id``. With the id of a task that has
  finished, the call sends that task a follow-up: the agent runs again with its
  earlier requests and answers in front of the new request, and the result
  arrives under the same task id. The agent does not keep its internal state
  (tool calls, intermediate steps) between runs, only what was asked and
  answered.
  """

  def __init__(
      self, agent: BaseAgent, manager: BackgroundTaskManager, **kwargs: Any
  ):
    super().__init__(agent, **kwargs)
    self._manager = manager

  @override
  def _get_declaration(self) -> types.FunctionDeclaration | None:
    declaration = super()._get_declaration()
    if declaration is None:
      return None
    declaration.description = (
        f'{declaration.description or ""}\n'
        'NOTE: This runs in the background. The call returns a task id at'
        ' once, without the result. The result arrives later as a'
        ' <task-notification> message. Do not call this tool again for the'
        ' same work, and do not guess the result. To ask a follow-up question'
        ' of a task that has finished, call this tool again with its task_id'
        ' and your new request.'
    ).strip()
    if _get_input_schema(self.agent) is None:
      self._add_task_id_parameter(declaration)
    return declaration

  @staticmethod
  def _add_task_id_parameter(declaration: types.FunctionDeclaration) -> None:
    """Adds the optional ``task_id`` argument to the tool's parameters."""
    description = (
        'Optional. The id of an earlier, finished task, to send it a'
        ' follow-up request.'
    )
    schema = declaration.parameters_json_schema
    if isinstance(schema, dict):
      schema.setdefault('properties', {})['task_id'] = {
          'type': 'string',
          'description': description,
      }
    elif declaration.parameters is not None:
      declaration.parameters.properties = {
          **(declaration.parameters.properties or {}),
          'task_id': types.Schema(
              type=types.Type.STRING, description=description
          ),
      }

  @override
  async def run_async(
      self,
      *,
      args: dict[str, Any],
      tool_context: ToolContext,
  ) -> Any:
    args = dict(args)
    task_id = args.pop('task_id', None)
    request = _request_text(args)
    if task_id:
      error = self._follow_up_error(str(task_id))
      if error:
        return {'status': 'error', 'error': error}
      args = {'request': _replay(self._manager.history(task_id), request)}
    task_id = self._manager.launch(
        self.agent.name,
        super().run_async(args=args, tool_context=tool_context),
        task_id=str(task_id) if task_id else None,
        request=request,
    )
    return {'status': 'launched', 'task_id': task_id}

  def _follow_up_error(self, task_id: str) -> Optional[str]:
    """Why ``task_id`` cannot get a follow-up, or None if it can."""
    if _get_input_schema(self.agent) is not None:
      return (
          f'Agent {self.agent.name!r} takes structured input, so follow-ups'
          ' are not supported. Start a new task instead.'
      )
    if self._manager.is_running(task_id):
      return (
          f'Task {task_id!r} is still running. Wait for its'
          ' <task-notification> before sending a follow-up.'
      )
    if not task_id.startswith(f'{self.agent.name}-') or not (
        self._manager.history(task_id)
    ):
      return (
          f'No finished task with id {task_id!r} for agent {self.agent.name!r}.'
      )
    return None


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
