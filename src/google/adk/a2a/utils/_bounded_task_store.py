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

import collections
from collections.abc import Callable
import time
from typing import TYPE_CHECKING

from a2a.auth.user import UnauthenticatedUser
from a2a.auth.user import User
from a2a.server.context import ServerCallContext
from a2a.server.tasks import TaskStore
from a2a.types import Task

from .. import _compat

if TYPE_CHECKING:
  from a2a.types import ListTasksRequest
  from a2a.types import ListTasksResponse

_MAX_TASKS = 10_000
_TERMINAL_TASK_TTL_SECONDS = 60 * 60
_TERMINAL_STATES = frozenset({
    _compat.TS_COMPLETED,
    _compat.TS_FAILED,
    _compat.TS_CANCELED,
    _compat.TS_REJECTED,
})


def _effective_context(
    context: ServerCallContext | None,
) -> ServerCallContext:
  if context is None:
    return ServerCallContext()
  if context.user.is_authenticated:
    return context
  return context.model_copy(update={"user": UnauthenticatedUser()})


class _BoundedTaskStore(TaskStore):  # type: ignore[misc]  # a2a-sdk is optional
  """Task store that serves each task only to the user who created it.

  A save or delete by any other user is ignored. A missing or unauthenticated
  context uses `UnauthenticatedUser`. A task in a terminal state is dropped an
  hour after its last save, and the least recently saved task is dropped once
  there are more than `max_tasks`.
  """

  def __init__(
      self,
      store: TaskStore,
      *,
      max_tasks: int = _MAX_TASKS,
      clock: Callable[[], float] = time.monotonic,
  ) -> None:
    self._store = store
    self._max_tasks = max_tasks
    self._clock = clock
    self._owners: collections.OrderedDict[str, User] = collections.OrderedDict()
    self._expiries: collections.OrderedDict[str, float] = (
        collections.OrderedDict()
    )

  async def save(
      self, task: Task, context: ServerCallContext | None = None
  ) -> None:
    context = _effective_context(context)
    owner = self._owners.setdefault(task.id, context.user)
    if owner.user_name != context.user.user_name:
      return
    self._owners.move_to_end(task.id)
    self._expiries.pop(task.id, None)
    if task.status.state in _TERMINAL_STATES:
      self._expiries[task.id] = self._clock() + _TERMINAL_TASK_TTL_SECONDS
    await self._store.save(task, context)
    await self._evict()

  async def get(
      self, task_id: str, context: ServerCallContext | None = None
  ) -> Task | None:
    context = _effective_context(context)
    await self._evict()
    if not self._is_owner(task_id, context):
      return None
    return await self._store.get(task_id, context)

  async def list(
      self, params: ListTasksRequest, context: ServerCallContext
  ) -> ListTasksResponse:
    context = _effective_context(context)
    await self._evict()
    return await self._store.list(params, context)

  async def delete(
      self, task_id: str, context: ServerCallContext | None = None
  ) -> None:
    if self._is_owner(task_id, _effective_context(context)):
      await self._drop(task_id)

  def _is_owner(self, task_id: str, context: ServerCallContext) -> bool:
    owner = self._owners.get(task_id)
    return owner is not None and owner.user_name == context.user.user_name

  async def _evict(self) -> None:
    now = self._clock()
    while self._expiries and next(iter(self._expiries.values())) <= now:
      await self._drop(next(iter(self._expiries)))
    while len(self._owners) > self._max_tasks:
      await self._drop(next(iter(self._owners)))

  async def _drop(self, task_id: str) -> None:
    owner = self._owners.pop(task_id)
    self._expiries.pop(task_id, None)
    await self._store.delete(task_id, ServerCallContext(user=owner))
