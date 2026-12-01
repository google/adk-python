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

"""Tests for the default in-memory A2A task store."""

from a2a.auth.user import User
from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore
from google.adk.a2a import _compat
from google.adk.a2a.utils._bounded_task_store import _BoundedTaskStore
from google.adk.a2a.utils._bounded_task_store import _TERMINAL_TASK_TTL_SECONDS
import pytest


class _User(User):

  def __init__(self, name: str, *, authenticated: bool = True):
    self._name = name
    self._authenticated = authenticated

  @property
  def is_authenticated(self) -> bool:
    return self._authenticated

  @property
  def user_name(self) -> str:
    return self._name


class _FakeClock:

  def __init__(self):
    self.now = 0.0

  def __call__(self) -> float:
    return self.now


def _context(
    user_name: str = "alice", *, authenticated: bool = True
) -> ServerCallContext:
  return ServerCallContext(user=_User(user_name, authenticated=authenticated))


def _task(task_id: str, state=_compat.TS_WORKING):
  return _compat.make_task(
      id=task_id, context_id="ctx", status=_compat.make_task_status(state)
  )


async def test_get_hides_task_from_another_user():
  """Another user asking for the same task id gets nothing."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  task = await store.get("t1", _context("bob"))

  assert task is None


async def test_delete_by_another_user_keeps_the_task():
  """Another user cannot delete a task they did not save."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  await store.delete("t1", _context("bob"))

  assert await store.get("t1", _context("alice")) is not None


async def test_delete_by_the_owner_removes_the_task():
  """The user who saved a task can delete it."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  await store.delete("t1", _context("alice"))

  assert await store.get("t1", _context("alice")) is None


async def test_save_by_another_user_leaves_the_creators_task():
  """A save by a user who did not create the task changes nothing."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  await store.save(_task("t1", _compat.TS_COMPLETED), _context("bob"))

  task = await store.get("t1", _context("alice"))
  assert task.status.state == _compat.TS_WORKING


async def test_task_saved_without_context_is_readable_without_context():
  """A missing context is one caller, so it reads back what it saved."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"))

  task = await store.get("t1")

  assert task.id == "t1"


@pytest.mark.parametrize(
    "state",
    [
        _compat.TS_COMPLETED,
        _compat.TS_FAILED,
        _compat.TS_CANCELED,
        _compat.TS_REJECTED,
    ],
)
async def test_terminal_task_is_dropped_once_the_ttl_passes(state):
  """A finished task is gone once the TTL has passed since its last save."""
  clock = _FakeClock()
  store = _BoundedTaskStore(InMemoryTaskStore(), clock=clock)
  await store.save(_task("t1", state), _context())
  clock.now = _TERMINAL_TASK_TTL_SECONDS

  task = await store.get("t1", _context())

  assert task is None


async def test_terminal_task_is_kept_within_the_ttl():
  """A finished task is still readable before the TTL passes."""
  clock = _FakeClock()
  store = _BoundedTaskStore(InMemoryTaskStore(), clock=clock)
  await store.save(_task("t1", _compat.TS_COMPLETED), _context())
  clock.now = _TERMINAL_TASK_TTL_SECONDS - 1

  task = await store.get("t1", _context())

  assert task.id == "t1"


async def test_resaved_finished_task_does_not_delay_other_expiries():
  """Re-saving a finished task leaves other finished tasks expiring on time."""
  clock = _FakeClock()
  store = _BoundedTaskStore(InMemoryTaskStore(), clock=clock)
  await store.save(_task("t1", _compat.TS_COMPLETED), _context())
  clock.now = 10
  await store.save(_task("t2", _compat.TS_COMPLETED), _context())
  clock.now = 20
  await store.save(_task("t1", _compat.TS_COMPLETED), _context())
  clock.now = _TERMINAL_TASK_TTL_SECONDS + 10

  task = await store.get("t2", _context())

  assert task is None


@pytest.mark.parametrize(
    "state",
    [
        _compat.TS_SUBMITTED,
        _compat.TS_WORKING,
        _compat.TS_INPUT_REQUIRED,
        _compat.TS_AUTH_REQUIRED,
    ],
)
async def test_unfinished_task_is_kept_past_the_ttl(state):
  """A task that can still make progress is not dropped for its age."""
  clock = _FakeClock()
  store = _BoundedTaskStore(InMemoryTaskStore(), clock=clock)
  await store.save(_task("t1", state), _context())
  clock.now = _TERMINAL_TASK_TTL_SECONDS * 24

  task = await store.get("t1", _context())

  assert task.id == "t1"


async def test_least_recently_saved_task_is_dropped_over_max_tasks():
  """Past max_tasks, the task saved least recently is the one dropped."""
  store = _BoundedTaskStore(InMemoryTaskStore(), max_tasks=2)
  await store.save(_task("t1"), _context())
  await store.save(_task("t2"), _context())
  await store.save(_task("t1"), _context())

  await store.save(_task("t3"), _context())

  assert [
      await store.get(task_id, _context()) is not None
      for task_id in ("t1", "t2", "t3")
  ] == [True, False, True]


async def test_dropped_task_is_deleted_from_the_wrapped_store():
  """Dropping a task frees it in the underlying store too."""
  inner = InMemoryTaskStore()
  store = _BoundedTaskStore(inner, max_tasks=1)
  await store.save(_task("t1"), _context())

  await store.save(_task("t2"), _context())

  assert await inner.get("t1", _context()) is None


@pytest.mark.skipif(
    not _compat.IS_A2A_V1, reason="ListTasks exists only on a2a-sdk 1.x"
)
async def test_list_omits_expired_terminal_tasks():
  """Listing tasks leaves out finished tasks whose TTL has passed."""
  from a2a.types import ListTasksRequest

  clock = _FakeClock()
  store = _BoundedTaskStore(InMemoryTaskStore(), clock=clock)
  await store.save(_task("done", _compat.TS_COMPLETED), _context())
  await store.save(_task("running"), _context())
  clock.now = _TERMINAL_TASK_TTL_SECONDS

  response = await store.list(ListTasksRequest(), _context())

  assert [task.id for task in response.tasks] == ["running"]


async def test_get_hides_task_from_unauthenticated_caller_claiming_owners_name():
  """An unauthenticated caller with the owner's user_name cannot read the task."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  task = await store.get("t1", _context("alice", authenticated=False))

  assert task is None


async def test_delete_ignores_unauthenticated_caller_claiming_owners_name():
  """An unauthenticated caller with the owner's user_name cannot delete the task."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  await store.delete("t1", _context("alice", authenticated=False))

  assert await store.get("t1", _context("alice")) is not None


async def test_save_ignores_unauthenticated_caller_claiming_owners_name():
  """An unauthenticated caller with the owner's user_name cannot overwrite the task."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  await store.save(
      _task("t1", _compat.TS_COMPLETED), _context("alice", authenticated=False)
  )

  task = await store.get("t1", _context("alice"))
  assert task.status.state == _compat.TS_WORKING


async def test_save_by_unauthenticated_named_caller_uses_unauthenticated_scope():
  """A task saved by an unauthenticated named caller belongs to the unauthenticated scope."""
  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice", authenticated=False))

  assert await store.get("t1") is not None
  assert await store.get("t1", _context("alice")) is None


@pytest.mark.skipif(
    not _compat.IS_A2A_V1, reason="ListTasks exists only on a2a-sdk 1.x"
)
async def test_list_hides_tasks_from_unauthenticated_caller_claiming_owners_name():
  """An unauthenticated caller with the owner's user_name cannot list their tasks."""
  from a2a.types import ListTasksRequest

  store = _BoundedTaskStore(InMemoryTaskStore())
  await store.save(_task("t1"), _context("alice"))

  response = await store.list(
      ListTasksRequest(), _context("alice", authenticated=False)
  )

  assert not response.tasks
