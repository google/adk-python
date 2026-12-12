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

"""A task list the agent can create, update and read.

``TaskListToolset`` gives an agent three tools, ``create_task``,
``update_task`` and ``list_tasks``, to plan its own work and mark each step as
``pending``, ``in_progress`` or ``completed``. The list is a plain list of
dicts kept in the session state, so it is persisted by every session service
that persists state, and a resumed session keeps its list. Other code, such as
a UI, can read it from ``session.state``.

Example:

  agent = LlmAgent(
      name='worker',
      instruction='Plan your work with the task tools, then do it.',
      tools=[TaskListToolset()],
  )

The state key defaults to ``'tasks'`` (scoped to the session). Use
``'user:tasks'`` to share one list across all sessions of a user.
"""

from __future__ import annotations

from typing import Any
from typing import Callable
from typing import Optional
from typing import Union

from typing_extensions import override

from ..agents.readonly_context import ReadonlyContext
from .base_tool import BaseTool
from .base_toolset import BaseToolset
from .base_toolset import ToolPredicate
from .function_tool import FunctionTool
from .tool_context import ToolContext

__all__ = ['TaskListToolset', 'TASK_STATUSES']

TASK_STATUSES = ('pending', 'in_progress', 'completed')


def _read_tasks(tool_context: ToolContext, state_key: str) -> list[dict]:
  return [dict(task) for task in tool_context.state.get(state_key) or []]


def _counts(tasks: list[dict]) -> dict[str, int]:
  return {s: sum(1 for t in tasks if t['status'] == s) for s in TASK_STATUSES}


def _build_functions(state_key: str) -> list[Callable[..., Any]]:
  """Builds the three tool functions bound to ``state_key``."""

  def create_task(
      title: str, description: str, tool_context: ToolContext
  ) -> dict[str, Any]:
    """Adds a task to the task list, with status "pending".

    Args:
      title: A short imperative title, such as "Run the tests".
      description: Details of what has to be done. Use an empty string if the
        title says it all.

    Returns:
      The created task, with its id.
    """
    if not title or not title.strip():
      return {'error': 'title must not be empty.'}
    tasks = _read_tasks(tool_context, state_key)
    next_id = max((int(t['id']) for t in tasks), default=0) + 1
    task = {
        'id': str(next_id),
        'title': title.strip(),
        'description': description or '',
        'status': 'pending',
    }
    # Assign a new list: state only records a change on assignment.
    tool_context.state[state_key] = tasks + [task]
    return {'task': task}

  def update_task(
      task_id: str,
      tool_context: ToolContext,
      status: Optional[str] = None,
      title: Optional[str] = None,
      description: Optional[str] = None,
  ) -> dict[str, Any]:
    """Updates a task: mark its progress or change its text.

    Mark a task "in_progress" when you start it and "completed" as soon as it
    is done. Leave an argument out to keep its current value.

    Args:
      task_id: The id of the task, as returned by create_task or list_tasks.
      status: The new status: "pending", "in_progress" or "completed".
      title: A new title.
      description: A new description.

    Returns:
      The updated task, or an error.
    """
    if status is not None and status not in TASK_STATUSES:
      return {
          'error': (
              f'Invalid status {status!r}. Use one of: '
              + ', '.join(TASK_STATUSES)
              + '.'
          )
      }
    tasks = _read_tasks(tool_context, state_key)
    for task in tasks:
      if task['id'] == str(task_id):
        if status is not None:
          task['status'] = status
        if title is not None:
          task['title'] = title
        if description is not None:
          task['description'] = description
        tool_context.state[state_key] = tasks
        return {'task': task}
    return {'error': f'No task with id {task_id!r}.'}

  def list_tasks(tool_context: ToolContext) -> dict[str, Any]:
    """Lists every task with its status, and how many are in each status."""
    tasks = _read_tasks(tool_context, state_key)
    return {'tasks': tasks, 'counts': _counts(tasks)}

  return [create_task, update_task, list_tasks]


class TaskListToolset(BaseToolset):
  """Tools to create, update and list the agent's tasks.

  Attributes:
    state_key: The session state key that holds the list.
  """

  def __init__(
      self,
      *,
      state_key: str = 'tasks',
      tool_filter: Optional[Union[ToolPredicate, list[str]]] = None,
      tool_name_prefix: Optional[str] = None,
  ):
    """Initializes the toolset.

    Args:
      state_key: The session state key that holds the list. Use a ``user:``
        prefix to share the list across the sessions of a user.
      tool_filter: Filter to apply to the tools.
      tool_name_prefix: Prefix to prepend to the tool names.
    """
    super().__init__(tool_filter=tool_filter, tool_name_prefix=tool_name_prefix)
    self.state_key = state_key
    self._tools = [FunctionTool(f) for f in _build_functions(state_key)]

  @override
  async def get_tools(
      self, readonly_context: Optional[ReadonlyContext] = None
  ) -> list[BaseTool]:
    return [
        tool
        for tool in self._tools
        if self._is_tool_selected(tool, readonly_context)
    ]
