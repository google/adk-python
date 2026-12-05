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

"""Tests for PlimsollEnvironment, with the Plimsoll client mocked."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from pathlib import Path
from pathlib import PureWindowsPath
import pickle
import threading
import time
from types import SimpleNamespace
from unittest import mock

from google.adk.integrations.plimsoll import PlimsollEnvironment
from google.adk.tools.environment import EnvironmentToolset
import plimsoll_client
import pytest

_ROOT = "/work"


def _info(*, sessions: bool = True, max_timeout_ms: int = 300_000):
  return SimpleNamespace(
      provider="docker",
      supports_sessions=sessions,
      session_environment=SimpleNamespace(max_timeout_ms=max_timeout_ms),
  )


def _outcome(
    *,
    exit_code: int = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
    timed_out: bool = False,
    stdout_truncated: bool = False,
    stderr_truncated: bool = False,
):
  return SimpleNamespace(
      exit_code=exit_code,
      stdout_text=stdout.decode(),
      stderr_text=stderr.decode(),
      timed_out=timed_out,
      stdout_truncated=stdout_truncated,
      stderr_truncated=stderr_truncated,
      result=SimpleNamespace(
          isolation="kernel", record=SimpleNamespace(sha256="ab" * 32)
      ),
  )


@pytest.fixture(name="session")
def _session() -> mock.MagicMock:
  session = mock.MagicMock(name="Session")
  session.isolation = "kernel"
  # What plimsoll_client.Session states once a call ended without an answer
  # it could check, and once an answer reported the session's end.
  session.stopped = None
  session.ended = None
  return session


@pytest.fixture(name="client")
def _client(session: mock.MagicMock) -> mock.MagicMock:
  client = mock.MagicMock(name="Client")
  client.describe.return_value = _info()
  client.open_session.return_value = session
  return client


@pytest.fixture(name="workspace")
def _workspace() -> mock.MagicMock:
  workspace = mock.MagicMock(name="Workspace")
  workspace.root = _ROOT
  workspace.run.return_value = _outcome(stdout=b"42\n")
  workspace.read_whole.return_value = b"data"
  return workspace


@pytest.fixture(name="workspace_class")
def _workspace_class(workspace: mock.MagicMock):
  with mock.patch.object(
      plimsoll_client, "Workspace", return_value=workspace
  ) as workspace_class:
    yield workspace_class


@pytest.fixture(name="env")
def _env(client: mock.MagicMock, workspace_class: mock.MagicMock):
  del workspace_class
  return PlimsollEnvironment(client=client)


def _held_open(client: mock.MagicMock, session: mock.MagicMock):
  """Makes the client's open wait for release; returns (opened, release)."""
  opened = threading.Event()
  release = threading.Event()

  def slow_open(**kwargs):
    del kwargs
    opened.set()
    release.wait(5)
    return session

  client.open_session.side_effect = slow_open
  return opened, release


def _blocking(release: threading.Event, started: threading.Event, result=None):
  """A blocking client call: sets started, waits for release, returns result."""

  def call(*args, **kwargs):
    del args, kwargs
    started.set()
    release.wait(5)
    if isinstance(result, BaseException):
      raise result
    return result

  return call


def _not_found() -> plimsoll_client.SessionEndedError:
  """What the client raises for a session the daemon does not have.

  As after the daemon restarted: every request that names the session gets
  it, its close included, and each time the close is called.
  """
  return plimsoll_client.SessionEndedError(
      "plimsoll: not_found: no such session for this caller",
      reason="not_found",
      code="not_found",
      not_dispatched="request",
  )


class _Fatal(BaseException):
  """An error that no ``except Exception`` catches, as SystemExit is."""


class _InOrder:
  """Stands in for the environment's lock; gives the turn to tasks by name.

  Operations that wait for their turn get it in no fixed order. A test that
  needs one names its tasks and lists the names here: a task gets the turn
  only when its name is the next one.
  """

  def __init__(self, *names: str):
    self._names = list(names)
    self._lock = threading.Lock()

  def acquire(self, blocking: bool = True) -> bool:
    name = asyncio.current_task().get_name()
    if self._names and self._names[0] != name:
      return False
    if not self._lock.acquire(blocking=blocking):
      return False
    if self._names:
      self._names.pop(0)
    return True

  def release(self) -> None:
    self._lock.release()


def _watched(
    client: mock.MagicMock, session: mock.MagicMock, *close_errors: Exception
):
  """An environment whose every change of state is checked.

  Returns it with a list of what ``is_initialized`` said after each change
  made while the daemon had its session: from the moment the client's open
  returns until a close of the session succeeds, or raises ChainError, which
  says the daemon closed it. ``close_errors`` are what the session's closes
  raise, in order; a close after them succeeds.
  """
  seen: list[tuple[str, bool]] = []
  on_daemon: list[bool] = []
  errors = list(close_errors)

  def open_session(**kwargs):
    del kwargs
    on_daemon.append(True)
    return session

  def close():
    error = errors.pop(0) if errors else None
    if error is None or isinstance(error, plimsoll_client.ChainError):
      on_daemon.clear()
    if error is not None:
      raise error

  class Watched(PlimsollEnvironment):

    def __setattr__(self, name, value):
      super().__setattr__(name, value)
      if on_daemon:
        seen.append((name, self.is_initialized))

  client.open_session.side_effect = open_session
  session.close.side_effect = close
  return Watched(client=client), seen


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"minimum_isolation": "none"}, "minimum_isolation"),
        ({"timeout": 0}, "timeout"),
        ({"timeout": True}, "timeout"),
        ({"timeout": float("nan")}, "timeout"),
        ({"timeout": float("inf")}, "timeout"),
        ({"env_vars": {"A\n": "1"}}, "shell variable name"),
        ({"env_vars": {"A-B": "1"}}, "shell variable name"),
        ({"env_vars": {"A": "x\x00y"}}, "must be text"),
        ({"client": mock.MagicMock(), "url": "http://h"}, "client"),
        ({"lifetime": 0}, "lifetime must be a positive number"),
        ({"lifetime": -1}, "lifetime"),
        ({"lifetime": "600"}, "lifetime"),
        ({"lifetime": True}, "lifetime"),
        ({"lifetime": float("nan")}, "lifetime"),
        ({"idle_timeout": 0}, "idle_timeout must be a positive number"),
        ({"idle_timeout": float("inf")}, "idle_timeout"),
        ({"idle_timeout": 10**400}, "idle_timeout"),
        ({"owner": ""}, "owner must be a non-empty string"),
        ({"owner": 7}, "owner"),
    ],
)
def test_constructor_rejects_invalid_configuration(kwargs, message):
  with pytest.raises(ValueError, match=message):
    PlimsollEnvironment(**kwargs)


def test_constructor_accepts_session_options_and_their_absence():
  PlimsollEnvironment(lifetime=600, idle_timeout=0.5, owner="user-1")
  PlimsollEnvironment(lifetime=None, idle_timeout=None, owner=None)


def test_constructor_contacts_nothing(client: mock.MagicMock):
  env = PlimsollEnvironment(client=client)

  client.describe.assert_not_called()
  client.open_session.assert_not_called()
  assert env.working_dir is None
  assert env.isolation is None
  assert env.is_initialized is False


async def test_initialize_opens_session_at_the_floor(
    env: PlimsollEnvironment,
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  await env.initialize()

  client.open_session.assert_called_once_with(
      minimum_isolation="kernel", lifetime=None, idle_timeout=None, owner=None
  )
  workspace_class.assert_called_once_with(
      session, timeout=120.0, max_timeout=300.0, confined=False
  )
  assert env.working_dir == Path(_ROOT)
  assert env.isolation == "kernel"
  assert env.is_initialized is True


async def test_initialize_is_idempotent(
    env: PlimsollEnvironment, client: mock.MagicMock
):
  await env.initialize()
  await env.initialize()

  client.open_session.assert_called_once()


async def test_initialize_passes_session_options(
    client: mock.MagicMock, workspace_class: mock.MagicMock
):
  del workspace_class
  env = PlimsollEnvironment(
      client=client,
      minimum_isolation="vm",
      lifetime=600,
      idle_timeout=60,
      owner="user-1",
  )
  client.open_session.return_value.isolation = "vm"

  await env.initialize()

  client.open_session.assert_called_once_with(
      minimum_isolation="vm", lifetime=600, idle_timeout=60, owner="user-1"
  )


async def test_initialize_refuses_a_daemon_without_sessions(
    env: PlimsollEnvironment, client: mock.MagicMock
):
  client.describe.return_value = _info(sessions=False)

  with pytest.raises(plimsoll_client.UnsupportedError) as raised:
    await env.initialize()

  assert raised.value.not_dispatched == "unsupported"
  client.open_session.assert_not_called()
  assert env.is_initialized is False


async def test_initialize_refuses_and_closes_a_session_below_the_floor(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  session.isolation = "container"

  with pytest.raises(plimsoll_client.InsufficientIsolationError) as raised:
    await env.initialize()

  assert raised.value.not_dispatched == "isolation"
  session.close.assert_called_once()
  workspace_class.assert_not_called()
  assert env.working_dir is None


async def test_initialize_closes_the_session_when_the_workspace_fails(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
):
  type(workspace).root = mock.PropertyMock(side_effect=OSError("gone"))

  with pytest.raises(OSError, match="gone"):
    await env.initialize()

  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_initialize_builds_a_client_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    client: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  monkeypatch.setenv("PLIMSOLL_URL", "http://127.0.0.1:9999")
  monkeypatch.setenv("PLIMSOLL_TOKEN", "t" * 32)
  with mock.patch.object(
      plimsoll_client, "Client", return_value=client
  ) as client_class:
    await PlimsollEnvironment().initialize()

  client_class.assert_called_once_with("http://127.0.0.1:9999", token="t" * 32)


async def test_concurrent_initialize_calls_open_one_session(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  opened, release = _held_open(client, session)
  first = asyncio.create_task(env.initialize())
  await asyncio.to_thread(opened.wait, 5)
  second = asyncio.create_task(env.initialize())
  await asyncio.sleep(0.05)
  release.set()

  await asyncio.gather(first, second)

  client.open_session.assert_called_once()
  session.close.assert_not_called()


async def test_methods_before_initialize_raise(env: PlimsollEnvironment):
  with pytest.raises(RuntimeError, match="initialize"):
    await env.execute("true")
  with pytest.raises(RuntimeError, match="initialize"):
    await env.read_file(Path("a.txt"))
  with pytest.raises(RuntimeError, match="initialize"):
    await env.write_file(Path("a.txt"), "x")


async def test_execute_runs_the_command_in_a_shell(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  env = PlimsollEnvironment(
      client=env._client, env_vars={"GREETING": "hi"}, timeout=30
  )
  await env.initialize()

  result = await env.execute("echo 42", timeout=5)

  args, kwargs = workspace.run.call_args
  assert args == (["sh", "-c", "echo 42"],)
  assert kwargs["env"] == {"GREETING": "hi"}
  assert kwargs["timeout"] == 5.0
  assert result.exit_code == 0
  assert result.stdout == "42\n"
  assert result.timed_out is False


async def test_execute_without_timeout_uses_the_daemon_ceiling(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  await env.initialize()

  await env.execute("true")

  assert workspace.run.call_args.kwargs["timeout"] == 300.0


async def test_execute_without_timeout_or_ceiling_uses_the_timeout(
    client: mock.MagicMock,
    workspace: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  client.describe.return_value = _info(max_timeout_ms=0)
  env = PlimsollEnvironment(client=client, timeout=45)
  await env.initialize()

  await env.execute("true")

  assert workspace.run.call_args.kwargs["timeout"] == 45.0


async def test_execute_maps_failure_and_timeout(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  workspace.run.return_value = _outcome(
      exit_code=124, stderr=b"slow", timed_out=True
  )
  await env.initialize()

  result = await env.execute("sleep 99", timeout=1)

  assert result.exit_code == 124
  assert result.stderr == "slow"
  assert result.timed_out is True


async def test_execute_with_a_zero_timeout_sends_the_shortest_budget(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  # As OpenSandboxEnvironment does: zero is a valid budget, sent as the
  # shortest one the daemon takes (1 ms), not a result made up here.
  await env.initialize()

  result = await env.execute("true", timeout=0)

  assert workspace.run.call_args.kwargs["timeout"] == 0.001
  assert result.exit_code == 0


@pytest.mark.parametrize(
    "timeout", [-5, -0.5, float("nan"), float("inf"), float("-inf"), True, "5"]
)
async def test_execute_rejects_an_invalid_timeout(
    env: PlimsollEnvironment, workspace: mock.MagicMock, timeout
):
  await env.initialize()

  with pytest.raises(ValueError, match="timeout"):
    await env.execute("true", timeout=timeout)

  workspace.run.assert_not_called()


async def test_execute_reports_truncated_streams(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  workspace.run.return_value = _outcome(
      stderr=b"warn", stdout_truncated=True, stderr_truncated=True
  )
  await env.initialize()

  result = await env.execute("yes")

  assert result.stderr == (
      "warn\n"
      "plimsoll: the daemon cut stdout at its output limit\n"
      "plimsoll: the daemon cut stderr at its output limit\n"
  )


async def test_unusable_answer_raises_without_sandbox_text(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  workspace.run.side_effect = plimsoll_client.WorkspaceCallError(
      "guest text", SimpleNamespace(outcome="runner_failed")
  )
  await env.initialize()

  with pytest.raises(RuntimeError) as raised:
    await env.execute("true")

  assert "runner_failed" in str(raised.value)
  assert "may have run" in str(raised.value)
  assert "guest text" not in str(raised.value)


async def test_refusals_pass_through_with_their_mark(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  workspace.run.side_effect = plimsoll_client.SessionEndedError(
      "ended", reason="expired", not_dispatched="request"
  )
  await env.initialize()

  with pytest.raises(plimsoll_client.SessionEndedError) as raised:
    await env.execute("true")

  assert raised.value.not_dispatched == "request"


async def test_cancelled_execute_cuts_the_call(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  started = threading.Event()
  handles = []

  def slow_run(argv, *, env, timeout, cancel):
    del argv, env, timeout
    handles.append(cancel)
    started.set()
    for _ in range(500):
      if cancel.cancelled:
        break
      threading.Event().wait(0.01)
    return _outcome()

  workspace.run.side_effect = slow_run
  await env.initialize()
  task = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  task.cancel()

  with pytest.raises(asyncio.CancelledError):
    await task
  assert handles[0].cancelled is True


def _cut_when_cancelled(session: mock.MagicMock, started: threading.Event):
  """A run cut when its handle is cancelled, as the client cuts its own."""

  def run(argv, *, env, timeout, cancel):
    del argv, env, timeout
    if session.stopped is not None:
      raise plimsoll_client.PlimsollError(
          "an earlier call of this session ended without an answer",
          code="failed_precondition",
          not_dispatched="request",
      )
    started.set()
    for _ in range(500):
      if cancel.cancelled:
        session.stopped = "the request was cut"
        raise plimsoll_client.RequestCanceledError("cut")
      threading.Event().wait(0.01)
    return _outcome()

  return run


async def _cancel_a_call(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    close_error: Exception | None = None,
):
  started = threading.Event()
  closed = threading.Event()

  def close():
    closed.set()
    if close_error is not None:
      raise close_error

  session.close.side_effect = close
  env._workspace.run.side_effect = _cut_when_cancelled(session, started)
  task = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task
  # The call waited for the client to cut it, then let the sandbox go.
  assert closed.is_set()


async def test_a_cut_call_lets_the_sandbox_go_and_says_so(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  await env.initialize()

  await _cancel_a_call(env, session)

  # Without reopen_after_close, every later call says the sandbox was lost,
  # and none opens an empty one in its place.
  for _ in range(2):
    with pytest.raises(RuntimeError, match="lost its sandbox"):
      await env.initialize()
    with pytest.raises(RuntimeError, match="lost its sandbox"):
      await env.execute("ls")
  client.open_session.assert_called_once()
  session.close.assert_called_once()
  assert env.isolation is None
  # Still initialized, so the Runner's close reaches close().
  assert env.is_initialized is True


def _another_session() -> mock.MagicMock:
  second = mock.MagicMock(name="Session2")
  second.isolation = "kernel"
  second.stopped = None
  second.ended = None
  return second


async def test_a_lost_sandbox_is_replaced_by_initialize_when_reopen_is_set(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  # A host that never closes the environment, as one Runner kept for many
  # turns: the call that found the loss raised, so the model was told, and
  # the next initialize() opens a new, empty sandbox.
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  await env.initialize()
  await _cancel_a_call(env, session)

  # Only initialize() opens: a call made before it still says so.
  with pytest.raises(RuntimeError, match="lost its sandbox"):
    await env.execute("ls")
  client.open_session.assert_called_once()
  second = _another_session()
  client.open_session.return_value = second
  workspace.run.side_effect = None
  await env.initialize()
  out = await env.execute("true")

  assert out.exit_code == 0
  assert client.open_session.call_count == 2
  assert env.is_initialized is True
  # The lost session was closed when it was lost, and not again.
  session.close.assert_called_once()
  second.close.assert_not_called()
  await env.close()
  second.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_reopen_after_a_loss_first_closes_what_the_loss_left(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
):
  # The lost session's close got no answer, so the session still holds one
  # of the daemon's places: initialize() closes it before it opens another,
  # and raises while that fails.
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  await env.initialize()
  await _cancel_a_call(env, session, OSError("no answer"))

  session.close.side_effect = [
      OSError("still none"),
      plimsoll_client.ChainError("the daemon counts 1 call"),
  ]
  with pytest.raises(OSError, match="still none"):
    await env.initialize()
  # Nothing was opened, and the environment still says its sandbox is lost.
  client.open_session.assert_called_once()
  with pytest.raises(RuntimeError, match="lost its sandbox"):
    await env.execute("ls")
  client.open_session.return_value = _another_session()
  await env.initialize()

  # The close that says the daemon counted the cut call is what a lost
  # session's close usually raises: it is logged, not raised.
  assert session.close.call_count == 3
  assert client.open_session.call_count == 2
  assert {r.levelno for r in caplog.records} == {logging.WARNING}
  assert env.isolation == "kernel"


async def test_a_reopen_after_a_loss_whose_open_fails_still_reports_the_loss(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  toolset = EnvironmentToolset(environment=env)
  await env.initialize()
  await _cancel_a_call(env, session)

  client.open_session.side_effect = OSError("daemon down")
  with pytest.raises(OSError, match="daemon down"):
    await env.initialize()

  # No sandbox took the lost one's place, so the loss is still what a call
  # is told, and a toolset's close still reaches close().
  with pytest.raises(RuntimeError, match="lost its sandbox"):
    await env.execute("ls")
  assert env.is_initialized is True
  client.open_session.side_effect = None
  client.open_session.return_value = _another_session()
  await env.initialize()
  assert client.open_session.call_count == 3
  assert env.isolation == "kernel"
  await toolset.close()
  assert env.is_initialized is False


async def test_a_reopen_after_a_loss_that_is_cancelled_opens_nothing(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  await env.initialize()
  await _cancel_a_call(env, session, OSError("no answer"))
  started, release = threading.Event(), threading.Event()
  session.close.side_effect = _blocking(release, started)

  task = asyncio.create_task(env.initialize())
  await asyncio.to_thread(started.wait, 5)
  task.cancel()
  release.set()
  with pytest.raises(asyncio.CancelledError):
    await task

  # What the loss left is closed; the loss is still reported, until an
  # initialize() that is not cancelled opens a new sandbox.
  client.open_session.assert_called_once()
  with pytest.raises(RuntimeError, match="lost its sandbox"):
    await env.execute("ls")
  assert env.is_initialized is True
  client.open_session.return_value = _another_session()
  await env.initialize()
  assert client.open_session.call_count == 2


async def test_close_after_a_lost_sandbox_applies_the_reopen_rule(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  toolset = EnvironmentToolset(environment=env)
  await env.initialize()
  await _cancel_a_call(env, session)

  await toolset.close()

  assert env.is_initialized is False
  session.close.assert_called_once()
  session.stopped = None
  await env.initialize()
  assert client.open_session.call_count == 2


async def test_a_lost_sandbox_closed_with_a_chain_error_is_not_kept(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  # The usual close of a cut session: the daemon counts the cut call, which
  # the client never saw answered.
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  await env.initialize()
  await _cancel_a_call(
      env, session, plimsoll_client.ChainError("the daemon counts 1 call")
  )

  await env.close()
  session.stopped = None
  session.close.side_effect = None
  await env.initialize()

  session.close.assert_called_once()
  assert client.open_session.call_count == 2


async def test_a_session_the_daemon_ended_lets_the_sandbox_go(
    env: PlimsollEnvironment,
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
):
  def ended(*args, **kwargs):
    del args, kwargs
    session.ended = SimpleNamespace(reason="expired", detail="")
    raise plimsoll_client.SessionEndedError(
        "ended", reason="expired", not_dispatched="request"
    )

  workspace.read_whole.side_effect = ended
  await env.initialize()

  with pytest.raises(plimsoll_client.SessionEndedError):
    await env.read_file("a.txt")
  with pytest.raises(RuntimeError, match=r"lost its sandbox.*expired"):
    await env.initialize()

  session.close.assert_called_once()
  client.open_session.assert_called_once()


@pytest.mark.parametrize("reopen_after_close", [False, True])
async def test_a_session_the_daemon_no_longer_has_is_not_closed_again(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
    workspace_class: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
    reopen_after_close: bool,
):
  # The daemon restarted. The next call is refused and so is the close of
  # the lost session, with the same error, as often as it is sent: nothing
  # is left to close, so no close() raises it and none sends it again.
  del workspace_class
  env = PlimsollEnvironment(
      client=client, reopen_after_close=reopen_after_close
  )

  def gone(*args, **kwargs):
    del args, kwargs
    session.ended = SimpleNamespace(reason="not_found", detail="")
    raise _not_found()

  workspace.run.side_effect = gone
  session.close.side_effect = _not_found()
  await env.initialize()

  with pytest.raises(plimsoll_client.SessionEndedError):
    await env.execute("ls")
  await env.close()
  await env.close()

  session.close.assert_called_once()
  assert env.is_initialized is False
  # Reported once, by the call that met it: its own error, and the close's
  # in the log.
  assert [r.levelno for r in caplog.records] == [logging.WARNING]
  if reopen_after_close:
    await env.initialize()
    assert client.open_session.call_count == 2


async def test_a_call_cancelled_before_it_was_sent_keeps_the_sandbox(
    env: PlimsollEnvironment, session: mock.MagicMock, workspace: mock.MagicMock
):
  # The client refuses a cancelled call that it has not sent yet, and the
  # session goes on: nothing is let go.
  started = threading.Event()

  def refused(argv, *, env, timeout, cancel):
    del argv, env, timeout
    started.set()
    for _ in range(500):
      if cancel.cancelled:
        raise plimsoll_client.RequestCanceledError(
            "not sent", not_dispatched="request"
        )
      threading.Event().wait(0.01)
    return _outcome()

  workspace.run.side_effect = refused
  await env.initialize()
  task = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task
  workspace.run.side_effect = None

  result = await env.execute("echo 42")

  assert result.stdout == "42\n"
  session.close.assert_not_called()


async def test_read_file_returns_bytes_for_a_posix_path(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  await env.initialize()

  data = await env.read_file(PureWindowsPath("dir\\a.txt"))

  assert data == b"data"
  assert workspace.read_whole.call_args.args == ("/work/dir/a.txt",)


async def test_read_file_missing_raises_file_not_found(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  workspace.read_whole.side_effect = FileNotFoundError("a.txt")
  await env.initialize()

  with pytest.raises(FileNotFoundError):
    await env.read_file(Path("a.txt"))


@pytest.mark.parametrize(
    "content, sent",
    [("héllo\n", "héllo\n".encode()), (b"\x00\xff", b"\x00\xff")],
)
async def test_write_file_sends_bytes(
    env: PlimsollEnvironment, workspace: mock.MagicMock, content, sent
):
  await env.initialize()

  await env.write_file(Path("sub/dir/a.bin"), content)

  assert workspace.write.call_args.args == ("/work/sub/dir/a.bin", sent)


async def test_write_file_rejects_other_content(env: PlimsollEnvironment):
  await env.initialize()

  with pytest.raises(TypeError, match="str or bytes"):
    await env.write_file(Path("a"), 3)


_ESCAPES = [
    "../../etc/passwd",
    "sub/../../etc/passwd",
    "/work/../etc/passwd",
    "//work/../../etc/passwd",
]


@pytest.mark.parametrize("path", _ESCAPES)
async def test_read_file_rejects_a_path_that_escapes_the_working_directory(
    env: PlimsollEnvironment, workspace: mock.MagicMock, path: str
):
  await env.initialize()

  with pytest.raises(ValueError, match="escapes working directory"):
    await env.read_file(path)

  workspace.read_whole.assert_not_called()
  assert env.is_initialized is True


@pytest.mark.parametrize("path", _ESCAPES)
async def test_write_file_rejects_a_path_that_escapes_the_working_directory(
    env: PlimsollEnvironment, workspace: mock.MagicMock, path: str
):
  await env.initialize()

  with pytest.raises(ValueError, match="escapes working directory"):
    await env.write_file(path, "x")

  workspace.write.assert_not_called()
  assert env.is_initialized is True


@pytest.mark.parametrize(
    "path, sent",
    [
        ("sub/../notes.txt", "/work/notes.txt"),
        ("/work/a.txt", "/work/a.txt"),
        ("/work/sub/../a.txt", "/work/a.txt"),
        ("/etc/hosts", "/etc/hosts"),
        ("//etc/hosts", "/etc/hosts"),
    ],
)
async def test_file_paths_resolve_against_the_working_directory(
    env: PlimsollEnvironment, workspace: mock.MagicMock, path: str, sent: str
):
  await env.initialize()

  await env.read_file(path)
  await env.write_file(path, "x")

  assert workspace.read_whole.call_args.args == (sent,)
  assert workspace.write.call_args.args == (sent, b"x")


async def test_close_closes_the_session_and_is_idempotent(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  await env.initialize()

  await env.close()
  await env.close()

  session.close.assert_called_once()
  assert env.is_initialized is False
  assert env.working_dir is None
  with pytest.raises(RuntimeError, match="was closed"):
    await env.execute("true")
  with pytest.raises(RuntimeError, match="was closed"):
    await env.initialize()
  client.open_session.assert_called_once()


async def test_reopen_after_close_opens_a_new_session(
    client: mock.MagicMock, workspace_class: mock.MagicMock
):
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  await env.initialize()
  await env.close()

  await env.initialize()

  assert client.open_session.call_count == 2
  assert env.is_initialized is True


async def test_close_before_any_open_is_harmless(
    env: PlimsollEnvironment, client: mock.MagicMock
):
  await env.close()

  await env.initialize()

  client.open_session.assert_called_once()


async def test_a_failed_close_still_refuses_a_reopen(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  session.close.side_effect = OSError("daemon gone")
  await env.initialize()

  with pytest.raises(OSError, match="daemon gone"):
    await env.close()
  with pytest.raises(RuntimeError, match="was closed"):
    await env.initialize()

  client.open_session.assert_called_once()


async def test_a_failed_close_is_retried_by_the_next_close(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  session.close.side_effect = [OSError("daemon gone"), None]
  toolset = EnvironmentToolset(environment=env)
  await env.initialize()

  with pytest.raises(OSError, match="daemon gone"):
    await toolset.close()
  # Still initialized, so the toolset's next close comes back to retry; no
  # call reaches the sandbox meanwhile.
  assert env.is_initialized is True
  assert env.working_dir is None
  with pytest.raises(RuntimeError, match="was closed"):
    await env.execute("true")
  await toolset.close()

  assert session.close.call_count == 2
  assert env.is_initialized is False
  await env.close()
  assert session.close.call_count == 2
  with pytest.raises(RuntimeError, match="was closed"):
    await env.initialize()
  client.open_session.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        plimsoll_client.ChainError("the daemon counts 1 call"),
        plimsoll_client.StaleOwnerError(
            "another worker", not_dispatched="request"
        ),
        _not_found(),
    ],
)
async def test_a_close_that_would_fail_again_is_not_retried(
    env: PlimsollEnvironment, session: mock.MagicMock, error
):
  # The daemon answered the close (ChainError: the session is closed there),
  # another worker holds the session, or the daemon says the session has
  # ended (SessionEndedError): a second close would fail the same way, so
  # the error is raised once.
  session.close.side_effect = error
  await env.initialize()

  with pytest.raises(type(error)):
    await env.close()
  await env.close()

  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_reopen_retries_a_failed_close_before_opening(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  session.close.side_effect = [OSError("gone"), OSError("still gone"), None]
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  await env.initialize()
  with pytest.raises(OSError, match="gone"):
    await env.close()

  # The old sandbox holds one of the daemon's places until it is closed.
  with pytest.raises(OSError, match="still gone"):
    await env.initialize()
  assert client.open_session.call_count == 1
  await env.initialize()

  assert session.close.call_count == 3
  assert client.open_session.call_count == 2
  assert env.is_initialized is True


async def test_an_unopened_environment_pickles_with_its_toolset():
  toolset = EnvironmentToolset(
      environment=PlimsollEnvironment(url="http://127.0.0.1:1")
  )

  restored = pickle.loads(pickle.dumps(toolset))

  await restored.close()
  assert restored._environment.is_initialized is False


async def test_toolset_drives_the_environment(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  toolset = EnvironmentToolset(environment=env)

  tools = await toolset.get_tools()
  await env.initialize()
  await toolset.close()

  assert {"Execute", "ReadFile", "WriteFile", "EditFile"} <= {
      tool.name for tool in tools
  }
  assert env.is_initialized is False
  del workspace


@pytest.mark.parametrize("cancelled", [False, True])
async def test_close_waits_for_a_call_in_flight(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
    cancelled: bool,
):
  # A cancelled call's thread may still be stopping its request when the
  # Runner closes: the close waits for it, as for a call still running.
  started, release = threading.Event(), threading.Event()
  in_flight = []

  def run(*args, **kwargs):
    in_flight.append(True)
    try:
      return _blocking(release, started, _outcome())(*args, **kwargs)
    finally:
      in_flight.pop()

  workspace.run.side_effect = run
  session.close.side_effect = lambda: closed_during.extend(in_flight)
  closed_during = []
  await env.initialize()
  call = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  if cancelled:
    call.cancel()
  closing = asyncio.create_task(env.close())
  await asyncio.sleep(0.1)

  assert not closing.done()
  release.set()
  await closing
  await asyncio.gather(call, return_exceptions=True)

  assert closed_during == []
  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_failed_close_of_a_session_that_failed_to_open_is_retried(
    env: PlimsollEnvironment,
    client: mock.MagicMock,
    session: mock.MagicMock,
):
  # The session opened below the floor, and closing it failed: the
  # toolset's close tries again.
  session.isolation = "container"
  session.close.side_effect = [OSError("no answer"), None]
  toolset = EnvironmentToolset(environment=env)

  with pytest.raises(plimsoll_client.InsufficientIsolationError):
    await env.initialize()
  await toolset.close()

  assert session.close.call_count == 2
  assert env.is_initialized is False
  client.open_session.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        plimsoll_client.ChainError("the daemon counts 1 call"),
        plimsoll_client.StaleOwnerError(
            "another worker", not_dispatched="request"
        ),
        _not_found(),
    ],
)
async def test_a_final_close_error_leaves_the_environment_uninitialized(
    env: PlimsollEnvironment, session: mock.MagicMock, error
):
  session.close.side_effect = error
  await env.initialize()

  with pytest.raises(type(error)):
    await env.close()

  assert env.is_initialized is False


def test_constructor_rejects_a_timeout_too_large_for_a_float():
  with pytest.raises(ValueError, match="timeout"):
    PlimsollEnvironment(timeout=10**400)


async def test_execute_rejects_a_timeout_too_large_for_a_float(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  await env.initialize()

  with pytest.raises(ValueError, match="timeout"):
    await env.execute("true", timeout=10**400)

  workspace.run.assert_not_called()


async def test_an_opened_environment_pickles_without_its_sandbox(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  # The copy opens a sandbox of its own: the session's handles belong to
  # this process, and two processes must not drive one sandbox.
  del workspace_class
  env = PlimsollEnvironment(url="http://127.0.0.1:1")
  toolset = EnvironmentToolset(environment=env)
  with mock.patch.object(plimsoll_client, "Client", return_value=client):
    await env.initialize()

  restored = pickle.loads(pickle.dumps(toolset))._environment

  assert restored.is_initialized is False
  assert restored.working_dir is None
  assert restored.isolation is None
  assert env.isolation == "kernel"
  await env.close()
  session.close.assert_called_once()


async def test_a_closed_environment_pickles_as_one_never_opened(
    client: mock.MagicMock, workspace_class: mock.MagicMock
):
  # A copy carries the configuration only: that the original was closed says
  # nothing of the copy, which has had no sandbox to lose.
  del workspace_class
  env = PlimsollEnvironment(url="http://127.0.0.1:1")
  with mock.patch.object(plimsoll_client, "Client", return_value=client):
    await env.initialize()
    await env.close()
    with pytest.raises(RuntimeError, match="was closed"):
      await env.initialize()

    restored = pickle.loads(pickle.dumps(env))
    await restored.initialize()

  assert restored.is_initialized is True
  assert client.open_session.call_count == 2


# One operation at a time: initialize(), close() and the calls take turns, and
# a cancelled one waits for its worker thread before it ends.


async def test_calls_run_one_at_a_time(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  running, most = [], []

  def call(*args, **kwargs):
    del args, kwargs
    running.append(True)
    most.append(len(running))
    threading.Event().wait(0.02)
    running.pop()
    return _outcome()

  workspace.run.side_effect = call
  workspace.read_whole.side_effect = call
  workspace.write.side_effect = call
  await env.initialize()

  await asyncio.gather(
      env.execute("true"),
      env.read_file("a.txt"),
      env.write_file("a.txt", "x"),
      env.execute("true"),
  )

  assert most == [1, 1, 1, 1]


def test_calls_from_several_event_loops_take_turns(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  # ADK's tool thread pool runs each tool call in an event loop of its own.
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(
      release, started, _outcome(stdout=b"1\n")
  )
  asyncio.run(env.initialize())

  with concurrent.futures.ThreadPoolExecutor(4) as pool:
    calls = [pool.submit(asyncio.run, env.execute("true")) for _ in range(4)]
    assert started.wait(5)
    time.sleep(0.1)  # the other three wait for their turn, each on its loop
    release.set()
    results = [call.result(10) for call in calls]

  assert [result.stdout for result in results] == ["1\n"] * 4


def test_a_close_from_another_event_loop_waits_for_the_call_under_way(
    env: PlimsollEnvironment, session: mock.MagicMock, workspace: mock.MagicMock
):
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(release, started, _outcome())
  asyncio.run(env.initialize())

  with concurrent.futures.ThreadPoolExecutor(2) as pool:
    call = pool.submit(asyncio.run, env.execute("sleep 9"))
    assert started.wait(5)
    closing = pool.submit(asyncio.run, env.close())
    time.sleep(0.1)
    assert not closing.done()
    session.close.assert_not_called()
    release.set()
    call.result(10)
    closing.result(10)

  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_cancelled_waiting_call_holds_nothing(
    env: PlimsollEnvironment, workspace: mock.MagicMock
):
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(
      release, started, _outcome(stdout=b"1\n")
  )
  await env.initialize()
  first = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  waiting = asyncio.create_task(env.execute("true"))
  await asyncio.sleep(0.05)

  waiting.cancel()
  with pytest.raises(asyncio.CancelledError):
    await waiting  # at once: the first call is still running
  assert not first.done()
  release.set()

  assert (await first).stdout == "1\n"
  assert workspace.run.call_count == 1
  workspace.run.side_effect = None
  assert (await env.execute("echo 42")).stdout == "42\n"


async def test_cancelled_initialize_closes_the_session_it_opened(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  opened, release = _held_open(client, session)
  task = asyncio.create_task(env.initialize())
  await asyncio.to_thread(opened.wait, 5)

  task.cancel()
  await asyncio.sleep(0.05)
  # The cancelled call waits for its open: no one else would close what it
  # opens.
  assert not task.done()
  release.set()
  with pytest.raises(asyncio.CancelledError):
    await task

  session.close.assert_called_once()
  assert env.is_initialized is False
  assert env.working_dir is None
  # No caller was given that sandbox, so the next call may open one.
  await env.initialize()
  assert client.open_session.call_count == 2


async def test_an_initialize_cancelled_after_its_open_finished_closes_it(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
):
  # The open's thread finishes while the event loop is busy, and the caller
  # is cancelled before it resumes: no one took the sandbox.
  waiting, finished = threading.Event(), threading.Event()

  def root():
    # Not before the call waits for this thread: from Python 3.13 on, a call
    # whose thread has finished by then does not wait at all.
    waiting.wait(5)
    finished.set()  # the last step of the open
    return _ROOT

  type(workspace).root = mock.PropertyMock(side_effect=root)
  task = asyncio.create_task(env.initialize())
  await asyncio.sleep(0)
  waiting.set()
  assert finished.wait(5)  # blocks the loop, so the call cannot resume
  time.sleep(0.1)
  task.cancel()

  with pytest.raises(asyncio.CancelledError):
    await task

  session.close.assert_called_once()
  assert env.is_initialized is False
  assert env.working_dir is None


def test_an_open_in_flight_when_the_event_loop_shuts_down_is_closed(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  opened, release = _held_open(client, session)

  async def main():
    task = asyncio.create_task(env.initialize())
    await asyncio.to_thread(opened.wait, 5)
    # The open finishes while asyncio.run tears the loop down. It cancels the
    # call, which waits for its open and closes what it opened.
    threading.Timer(0.2, release.set).start()
    return task

  task = asyncio.run(main())

  assert task.cancelled()
  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_cancelled_waiter_leaves_the_open_under_way_alone(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  opened, release = _held_open(client, session)
  first = asyncio.create_task(env.initialize())
  await asyncio.to_thread(opened.wait, 5)
  second = asyncio.create_task(env.initialize())
  await asyncio.sleep(0.05)

  second.cancel()
  with pytest.raises(asyncio.CancelledError):
    await second
  release.set()
  await first

  client.open_session.assert_called_once()
  session.close.assert_not_called()
  assert env.is_initialized is True


async def test_an_initialize_waiting_behind_a_cancelled_one_opens_its_own(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  opened, release = _held_open(client, session)
  first = asyncio.create_task(env.initialize())
  await asyncio.to_thread(opened.wait, 5)
  second = asyncio.create_task(env.initialize())
  await asyncio.sleep(0.05)

  first.cancel()
  release.set()
  await second
  with pytest.raises(asyncio.CancelledError):
    await first

  # The cancelled call closed the sandbox it opened, and the call waiting
  # behind it opened another: it never returns without a sandbox.
  assert client.open_session.call_count == 2
  session.close.assert_called_once()
  assert env.is_initialized is True
  assert (await env.execute("echo 42")).stdout == "42\n"


async def test_a_cancelled_open_whose_close_fails_is_closed_later(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  opened, release = _held_open(client, session)
  session.close.side_effect = [OSError("daemon gone"), None]
  task = asyncio.create_task(env.initialize())
  await asyncio.to_thread(opened.wait, 5)
  task.cancel()
  release.set()
  with pytest.raises(asyncio.CancelledError):
    await task
  session.close.assert_called_once()

  await env.close()

  assert session.close.call_count == 2
  assert env.is_initialized is False
  # No caller was given that sandbox, so this close refuses no reopen.
  client.open_session.side_effect = None
  await env.initialize()
  assert client.open_session.call_count == 2


async def test_the_environment_is_initialized_while_a_cancelled_open_is_closed(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  # A toolset closes only an initialized environment, so it must not miss a
  # sandbox whose close is under way and then fails.
  opened, release = _held_open(client, session)
  closing, fail = threading.Event(), threading.Event()
  attempts = []

  def close():
    attempts.append(True)
    if len(attempts) == 1:
      closing.set()
      fail.wait(5)
      raise OSError("no answer")

  session.close.side_effect = close
  toolset = EnvironmentToolset(environment=env)
  task = asyncio.create_task(env.initialize())
  await asyncio.to_thread(opened.wait, 5)
  task.cancel()
  release.set()
  assert await asyncio.to_thread(closing.wait, 5)

  assert env.is_initialized is True
  closed = asyncio.create_task(toolset.close())
  await asyncio.sleep(0.05)
  assert not closed.done()
  fail.set()
  await closed
  with pytest.raises(asyncio.CancelledError):
    await task

  assert len(attempts) == 2
  assert env.is_initialized is False


async def test_marking_the_environment_uninitialized_hides_no_session(
    env: PlimsollEnvironment, session: mock.MagicMock
):
  session.close.side_effect = [OSError("no answer"), None]
  await env.initialize()
  with pytest.raises(OSError, match="no answer"):
    await env.close()

  env.is_initialized = False

  assert env.is_initialized is True
  await env.close()
  assert env.is_initialized is False


async def test_an_initialize_cancelled_while_it_retries_a_close_opens_nothing(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  started, release = threading.Event(), threading.Event()
  attempts = []

  def close():
    attempts.append(True)
    if len(attempts) == 1:
      raise OSError("no answer")
    started.set()
    release.wait(5)

  session.close.side_effect = close
  await env.initialize()
  with pytest.raises(OSError, match="no answer"):
    await env.close()
  task = asyncio.create_task(env.initialize())
  await asyncio.to_thread(started.wait, 5)

  task.cancel()
  release.set()
  with pytest.raises(asyncio.CancelledError):
    await task

  client.open_session.assert_called_once()
  assert env.is_initialized is False


@pytest.mark.parametrize("reopen_after_close", [False, True])
async def test_close_during_an_open_waits_then_closes_what_it_opened(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
    reopen_after_close: bool,
):
  del workspace_class
  env = PlimsollEnvironment(
      client=client, reopen_after_close=reopen_after_close
  )
  opened, release = _held_open(client, session)
  task = asyncio.create_task(env.initialize())
  await asyncio.to_thread(opened.wait, 5)
  closing = asyncio.create_task(env.close())
  await asyncio.sleep(0.05)
  assert not closing.done()
  release.set()

  # The open was under way when close() was called, so it runs to its end,
  # and the close then closes the sandbox it opened.
  await task
  await closing

  client.open_session.assert_called_once()
  session.close.assert_called_once()
  assert env.is_initialized is False
  assert env.working_dir is None
  # Nothing opens after the close returned unless a new call asks for it.
  if reopen_after_close:
    await env.initialize()
    assert client.open_session.call_count == 2
  else:
    with pytest.raises(RuntimeError, match="was closed"):
      await env.initialize()


async def test_a_call_made_during_a_close_is_refused(
    env: PlimsollEnvironment, session: mock.MagicMock, workspace: mock.MagicMock
):
  started, release = threading.Event(), threading.Event()
  session.close.side_effect = _blocking(release, started)
  await env.initialize()
  closing = asyncio.create_task(env.close())
  await asyncio.to_thread(started.wait, 5)
  call = asyncio.create_task(env.execute("true"))
  await asyncio.sleep(0.05)
  release.set()

  await closing
  with pytest.raises(RuntimeError, match="was closed"):
    await call

  workspace.run.assert_not_called()


@pytest.mark.parametrize("reopen_after_close", [False, True])
@pytest.mark.parametrize("close_first", [False, True])
async def test_calls_waiting_when_close_is_called_take_their_turn(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
    workspace_class: mock.MagicMock,
    reopen_after_close: bool,
    close_first: bool,
):
  # A close takes its turn like every other operation. A call that gets its
  # turn before the close runs in the sandbox; one that gets it after the
  # close finds what any later call finds.
  del workspace_class
  env = PlimsollEnvironment(
      client=client, reopen_after_close=reopen_after_close
  )
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(
      release, started, _outcome(stdout=b"1\n")
  )
  await env.initialize()
  calls = ["call", "read", "init"]
  env._lock = _InOrder(
      "first", *(["close"] + calls if close_first else calls + ["close"])
  )
  first = asyncio.create_task(env.execute("sleep 9"), name="first")
  await asyncio.to_thread(started.wait, 5)
  waiting = [
      asyncio.create_task(env.execute("true"), name="call"),
      asyncio.create_task(env.read_file("a.txt"), name="read"),
      asyncio.create_task(env.initialize(), name="init"),
  ]
  await asyncio.sleep(0.05)
  closing = asyncio.create_task(env.close(), name="close")
  await asyncio.sleep(0.05)
  release.set()

  results = await asyncio.wait_for(
      asyncio.gather(first, closing, *waiting, return_exceptions=True), 5
  )

  assert results[0].stdout == "1\n"
  assert results[1] is None
  session.close.assert_called_once()
  if not close_first:
    # They ran in the sandbox, which the close then closed.
    assert results[2].stdout == "1\n"
    assert results[3] == b"data"
    assert results[4] is None
    assert client.open_session.call_count == 1
    assert env.is_initialized is False
  elif not reopen_after_close:
    for result in results[2:]:
      assert isinstance(result, RuntimeError)
      assert "was closed" in str(result)
    assert workspace.run.call_count == 1
    assert client.open_session.call_count == 1
    assert env.is_initialized is False
  else:
    # No sandbox for the two calls, and a new, empty one for initialize().
    for result in results[2:4]:
      assert isinstance(result, RuntimeError)
      assert "not started" in str(result)
    assert results[4] is None
    assert workspace.run.call_count == 1
    assert client.open_session.call_count == 2
    assert env.is_initialized is True


async def test_a_close_cancelled_before_its_turn_changes_nothing(
    env: PlimsollEnvironment, session: mock.MagicMock, workspace: mock.MagicMock
):
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(
      release, started, _outcome(stdout=b"1\n")
  )
  await env.initialize()
  first = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  waiting = asyncio.create_task(env.execute("true"))
  await asyncio.sleep(0.05)
  closing = asyncio.create_task(env.close())
  await asyncio.sleep(0.05)

  closing.cancel()
  with pytest.raises(asyncio.CancelledError):
    await closing
  release.set()

  # The close never had its turn: the call that waited beside it is made.
  assert (await first).stdout == "1\n"
  assert (await waiting).stdout == "1\n"
  session.close.assert_not_called()
  assert env.is_initialized is True


async def test_an_initialize_between_two_closes_opens_a_sandbox_of_its_own(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  # Each close closes the sandbox it finds when it has its turn. An
  # initialize() that gets its turn between two closes opens a sandbox, which
  # the second close closes, as a close() called after it would.
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(release, started, _outcome())
  await env.initialize()
  env._lock = _InOrder("first", "close 1", "init", "close 2")
  first = asyncio.create_task(env.execute("sleep 9"), name="first")
  await asyncio.to_thread(started.wait, 5)
  between = asyncio.create_task(env.initialize(), name="init")
  await asyncio.sleep(0.05)
  closes = [
      asyncio.create_task(env.close(), name="close 1"),
      asyncio.create_task(env.close(), name="close 2"),
  ]
  await asyncio.sleep(0.05)
  release.set()

  await asyncio.wait_for(asyncio.gather(first, between, *closes), 5)

  assert client.open_session.call_count == 2
  assert session.close.call_count == 2
  assert env.is_initialized is False


async def test_close_waits_for_a_lost_sandbox_s_close_and_retries_it(
    env: PlimsollEnvironment, session: mock.MagicMock, workspace: mock.MagicMock
):
  # The cut call closes the lost sandbox before it ends; that close is held,
  # then fails. The Runner's close meanwhile waits for it and tries again.
  started, closing, release = (threading.Event() for _ in range(3))
  attempts = []

  def close():
    attempts.append(True)
    if len(attempts) == 1:
      closing.set()
      release.wait(5)
      raise OSError("no answer")

  session.close.side_effect = close
  workspace.run.side_effect = _cut_when_cancelled(session, started)
  toolset = EnvironmentToolset(environment=env)
  await env.initialize()
  call = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  call.cancel()
  assert await asyncio.to_thread(closing.wait, 5)

  closed = asyncio.create_task(toolset.close())
  await asyncio.sleep(0.1)
  assert not closed.done()
  release.set()
  await closed
  with pytest.raises(asyncio.CancelledError):
    await call

  assert len(attempts) == 2
  assert env.is_initialized is False


async def test_a_lost_sandbox_is_closed_with_a_single_worker_thread(
    env: PlimsollEnvironment, session: mock.MagicMock, workspace: mock.MagicMock
):
  # One call loses the sandbox while another waits, with one worker thread
  # for the calls and the close: nothing may wait in it for the other call.
  asyncio.get_running_loop().set_default_executor(
      concurrent.futures.ThreadPoolExecutor(max_workers=1)
  )
  started = threading.Event()
  workspace.run.side_effect = _cut_when_cancelled(session, started)
  await env.initialize()
  first = asyncio.create_task(env.execute("sleep 9"))
  while not started.is_set():
    await asyncio.sleep(0.01)
  second = asyncio.create_task(env.execute("true"))
  await asyncio.sleep(0.05)

  first.cancel()
  results = await asyncio.wait_for(
      asyncio.gather(first, second, return_exceptions=True), 5
  )

  assert isinstance(results[0], asyncio.CancelledError)
  assert isinstance(results[1], RuntimeError)
  assert "lost its sandbox" in str(results[1])
  await asyncio.wait_for(env.close(), 5)
  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_concurrent_closes_close_once(
    env: PlimsollEnvironment, session: mock.MagicMock
):
  started, release = threading.Event(), threading.Event()
  session.close.side_effect = _blocking(release, started)
  await env.initialize()
  first = asyncio.create_task(env.close())
  await asyncio.to_thread(started.wait, 5)
  # A close cancelled while its delete runs, then closes after it.
  first.cancel()
  others = [asyncio.create_task(env.close()) for _ in range(2)]
  await asyncio.sleep(0.05)
  assert not first.done()
  release.set()

  await asyncio.gather(*others)
  with pytest.raises(asyncio.CancelledError):
    await first

  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_close_waiting_for_another_retries_what_it_left(
    env: PlimsollEnvironment, session: mock.MagicMock
):
  started, release = threading.Event(), threading.Event()
  attempts = []

  def close():
    attempts.append(True)
    if len(attempts) == 1:
      started.set()
      release.wait(5)
      raise OSError("no answer")

  session.close.side_effect = close
  await env.initialize()
  first = asyncio.create_task(env.close())
  await asyncio.to_thread(started.wait, 5)
  second = asyncio.create_task(env.close())
  await asyncio.sleep(0.05)
  release.set()

  with pytest.raises(OSError, match="no answer"):
    await first
  await second

  assert len(attempts) == 2
  assert env.is_initialized is False


@pytest.mark.parametrize(
    "error",
    [
        plimsoll_client.ChainError("the daemon counts 1 call"),
        plimsoll_client.StaleOwnerError(
            "another worker", not_dispatched="request"
        ),
        _not_found(),
    ],
)
async def test_a_final_close_error_is_raised_to_the_close_that_met_it(
    env: PlimsollEnvironment, session: mock.MagicMock, error
):
  # Closes take turns: the second one runs after the first, finds nothing
  # left to close, and returns as any close of a closed environment does.
  started, release = threading.Event(), threading.Event()
  session.close.side_effect = _blocking(release, started, error)
  await env.initialize()
  first = asyncio.create_task(env.close())
  await asyncio.to_thread(started.wait, 5)
  second = asyncio.create_task(env.close())
  await asyncio.sleep(0.05)
  release.set()

  with pytest.raises(type(error)):
    await first
  await second

  session.close.assert_called_once()
  assert env.is_initialized is False


@pytest.mark.parametrize(
    "error, mark",
    [
        (
            plimsoll_client.ChainError("the daemon counts 1 call"),
            {"ended": SimpleNamespace(reason="closed", detail="")},
        ),
        (
            plimsoll_client.StaleOwnerError(
                "another worker", not_dispatched="request"
            ),
            {"stopped": "another worker attached the session"},
        ),
    ],
)
async def test_a_close_raises_the_error_that_marks_its_own_session(
    env: PlimsollEnvironment, session: mock.MagicMock, error, mark
):
  # As the client does, the failing close itself marks the session ended or
  # stopped. That says nothing of why the close was asked for: the session
  # was in good standing, so a call this client did not make ran in it.
  def close():
    for name, value in mark.items():
      setattr(session, name, value)
    raise error

  session.close.side_effect = close
  await env.initialize()

  with pytest.raises(type(error)):
    await env.close()
  await env.close()

  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_worker_thread_that_cannot_start_wedges_nothing(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  def no_thread():
    return mock.patch.object(
        asyncio.get_running_loop(),
        "run_in_executor",
        side_effect=RuntimeError("can't start new thread"),
    )

  with no_thread():
    with pytest.raises(RuntimeError, match="can't start new thread"):
      await env.initialize()
  assert env.is_initialized is False
  await asyncio.wait_for(env.initialize(), 5)

  with no_thread():
    with pytest.raises(RuntimeError, match="can't start new thread"):
      await env.close()
  # The session is kept for the next close.
  assert env.is_initialized is True
  session.close.assert_not_called()
  await asyncio.wait_for(env.close(), 5)

  client.open_session.assert_called_once()
  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_work_whose_thread_could_not_start_never_runs(
    env: PlimsollEnvironment,
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
):
  # A thread pool queues work before it starts a thread for it: when the
  # start fails, the work is still in the queue, and a worker that is busy
  # now takes it later. No one would wait for that client call.
  loop = asyncio.get_running_loop()
  free = threading.Event()

  def one_busy_worker():
    # A new pool each time, so its one thread is the busy one and the next
    # piece of work needs a thread started for it.
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(4))
    return loop.run_in_executor(None, free.wait, 5)

  def no_thread():
    return mock.patch.object(
        threading.Thread,
        "start",
        side_effect=RuntimeError("can't start new thread"),
    )

  async def let_the_busy_worker_go(busy):
    free.set()
    await busy
    free.clear()
    await asyncio.sleep(0.1)  # time for it to take what is in the queue

  busy = one_busy_worker()
  with no_thread():
    with pytest.raises(RuntimeError, match="can't start new thread"):
      await env.initialize()
  await let_the_busy_worker_go(busy)
  client.open_session.assert_not_called()
  assert env.is_initialized is False

  await env.initialize()
  busy = one_busy_worker()
  with no_thread():
    with pytest.raises(RuntimeError, match="can't start new thread"):
      await env.execute("true")
    with pytest.raises(RuntimeError, match="can't start new thread"):
      await env.close()
  await let_the_busy_worker_go(busy)
  workspace.run.assert_not_called()
  session.close.assert_not_called()
  # The session is kept for the next close.
  assert env.is_initialized is True

  await env.close()
  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_work_that_a_thread_took_although_its_start_failed_is_waited_for(
    env: PlimsollEnvironment, session: mock.MagicMock, workspace: mock.MagicMock
):
  # The other order: a worker takes the work from the queue before the
  # failure is raised. The call's thread runs, so the call waits for it.
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(
      release, started, _outcome(stdout=b"1\n")
  )
  await env.initialize()

  def taken_then_failed(executor, work):
    del executor
    threading.Thread(target=work).start()
    assert started.wait(5)
    raise RuntimeError("can't start new thread")

  with mock.patch.object(
      asyncio.get_running_loop(),
      "run_in_executor",
      side_effect=taken_then_failed,
  ):
    call = asyncio.create_task(env.execute("sleep 9"))
    await asyncio.sleep(0.1)
    assert not call.done()
  closing = asyncio.create_task(env.close())
  await asyncio.sleep(0.05)
  session.close.assert_not_called()
  release.set()

  assert (await call).stdout == "1\n"
  await closing
  session.close.assert_called_once()


def _on_a_loop_of_its_own(main, seconds: float = 10):
  """Runs ``main()`` on an event loop in a thread of its own.

  An operation that never ends would hold the test's own loop at teardown,
  which waits for what is still running: here the test fails instead.
  """
  outcome: concurrent.futures.Future = concurrent.futures.Future()

  def run():
    try:
      outcome.set_result(asyncio.run(main()))
    except BaseException as e:  # pylint: disable=broad-exception-caught
      outcome.set_exception(e)

  threading.Thread(target=run, daemon=True).start()
  return outcome.result(seconds)


def test_work_the_executor_cancels_while_queued_ends_the_operation(
    env: PlimsollEnvironment,
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
):
  # shutdown(cancel_futures=True) cancels the work still in an executor's
  # queue. No thread will run it, so the operation ends and gives up its
  # turn.
  free = threading.Event()

  async def cancelled_while_queued(operation):
    loop = asyncio.get_running_loop()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    busy = loop.run_in_executor(None, free.wait, 5)
    task = asyncio.create_task(operation())
    await asyncio.sleep(0.1)  # it has its turn, and its work is queued
    pool.shutdown(wait=False, cancel_futures=True)
    free.set()
    await busy
    free.clear()
    with pytest.raises(RuntimeError, match="so it never ran"):
      await task
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(4))

  async def main():
    await cancelled_while_queued(env.initialize)
    client.open_session.assert_not_called()
    assert env.is_initialized is False
    await env.initialize()

    await cancelled_while_queued(lambda: env.execute("true"))
    workspace.run.assert_not_called()
    assert (await env.execute("true")).stdout == "42\n"

    await cancelled_while_queued(env.close)
    session.close.assert_not_called()
    # The session is kept for the next close.
    assert env.is_initialized is True
    await env.close()

  _on_a_loop_of_its_own(main)

  client.open_session.assert_called_once()
  workspace.run.assert_called_once()
  session.close.assert_called_once()
  assert env.is_initialized is False


def test_work_queued_in_an_executor_whose_initializer_fails_ends_the_operation(
    env: PlimsollEnvironment,
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
):
  # A thread pool whose initializer raises fails the work in its queue, and
  # starts no thread for it.
  def no_worker():
    raise OSError("the initializer failed")

  async def failed_while_queued(operation):
    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        concurrent.futures.ThreadPoolExecutor(4, initializer=no_worker)
    )
    with pytest.raises(concurrent.futures.BrokenExecutor):
      await operation()
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(4))

  async def main():
    await failed_while_queued(env.initialize)
    client.open_session.assert_not_called()
    assert env.is_initialized is False
    await env.initialize()

    await failed_while_queued(lambda: env.execute("true"))
    workspace.run.assert_not_called()
    assert (await env.execute("true")).stdout == "42\n"

    await failed_while_queued(env.close)
    session.close.assert_not_called()
    # The session is kept for the next close.
    assert env.is_initialized is True
    await env.close()

  _on_a_loop_of_its_own(main)

  client.open_session.assert_called_once()
  workspace.run.assert_called_once()
  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_close_that_dies_in_its_thread_keeps_the_session(
    env: PlimsollEnvironment, session: mock.MagicMock
):
  session.close.side_effect = [_Fatal("the worker died"), None]
  await env.initialize()

  with pytest.raises(_Fatal):
    await env.close()

  assert env.is_initialized is True
  await env.close()
  assert session.close.call_count == 2
  assert env.is_initialized is False


# is_initialized is true for as long as the daemon has the session.


async def test_the_environment_is_initialized_while_its_open_is_under_way(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  # The daemon has opened the session, and the open goes on. A toolset closes
  # only an initialized environment, so its close must not pass this one by.
  reached, release = threading.Event(), threading.Event()
  workspace_class.side_effect = _blocking(release, reached, workspace)
  toolset = EnvironmentToolset(environment=env)
  task = asyncio.create_task(env.initialize())
  assert await asyncio.to_thread(reached.wait, 5)

  assert env.is_initialized is True
  closing = asyncio.create_task(toolset.close())
  await asyncio.sleep(0.05)
  assert not closing.done()
  release.set()
  await task
  await closing

  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_the_environment_is_initialized_while_the_client_opens_a_session(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  # The client's open has not returned, and the daemon may have made the
  # session already. A toolset closes only an initialized environment, so its
  # close must wait for this open and close what it made.
  opened, release = _held_open(client, session)
  toolset = EnvironmentToolset(environment=env)
  task = asyncio.create_task(env.initialize())
  assert await asyncio.to_thread(opened.wait, 5)

  closing = asyncio.create_task(toolset.close())
  await asyncio.sleep(0.05)
  assert env.is_initialized is True
  assert not closing.done()
  session.close.assert_not_called()
  release.set()
  await task
  await closing

  client.open_session.assert_called_once()
  session.close.assert_called_once()
  assert env.is_initialized is False


async def test_a_close_that_waited_for_an_open_that_failed_closes_nothing(
    env: PlimsollEnvironment, client: mock.MagicMock, session: mock.MagicMock
):
  started, release = threading.Event(), threading.Event()
  client.open_session.side_effect = _blocking(
      release, started, OSError("no daemon")
  )
  toolset = EnvironmentToolset(environment=env)
  task = asyncio.create_task(env.initialize())
  assert await asyncio.to_thread(started.wait, 5)

  closing = asyncio.create_task(toolset.close())
  await asyncio.sleep(0.05)
  assert env.is_initialized is True
  assert not closing.done()
  release.set()
  with pytest.raises(OSError, match="no daemon"):
    await task
  await closing

  # No session came of the open, so the close took no sandbox and refuses
  # nothing afterwards.
  session.close.assert_not_called()
  assert env.is_initialized is False
  client.open_session.side_effect = None
  await env.initialize()
  assert env.is_initialized is True


async def test_an_environment_pickled_while_it_opens_is_a_copy_never_opened(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
):
  del workspace_class
  env = PlimsollEnvironment(url="http://127.0.0.1:1")
  opened, release = _held_open(client, session)
  with mock.patch.object(plimsoll_client, "Client", return_value=client):
    task = asyncio.create_task(env.initialize())
    assert await asyncio.to_thread(opened.wait, 5)
    restored = pickle.loads(pickle.dumps(env))
    release.set()
    await task

  assert restored.is_initialized is False
  assert env.is_initialized is True
  await env.close()


async def _open_and_close(env: PlimsollEnvironment, session: mock.MagicMock):
  del session
  await env.initialize()
  await env.execute("true")
  await env.close()


async def _lose_the_sandbox(env: PlimsollEnvironment, session: mock.MagicMock):
  await env.initialize()
  env._workspace.run.side_effect = _cut_when_cancelled(
      session, started := threading.Event()
  )
  task = asyncio.create_task(env.execute("sleep 9"))
  await asyncio.to_thread(started.wait, 5)
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task
  await env.close()


async def _open_below_the_floor(
    env: PlimsollEnvironment, session: mock.MagicMock
):
  session.isolation = "container"
  with pytest.raises(plimsoll_client.InsufficientIsolationError):
    await env.initialize()


async def _close_at_the_second_try(
    env: PlimsollEnvironment, session: mock.MagicMock
):
  del session
  await env.initialize()
  with pytest.raises(OSError, match="no answer"):
    await env.close()
  await env.close()


@pytest.mark.parametrize(
    "steps, close_errors",
    [
        (_open_and_close, []),
        # The lost session's own close fails, then the daemon answers the
        # next one with a count the client did not see.
        (
            _lose_the_sandbox,
            [OSError("no answer"), plimsoll_client.ChainError("1 call")],
        ),
        (_open_below_the_floor, []),
        (_close_at_the_second_try, [OSError("no answer")]),
    ],
)
async def test_the_environment_is_initialized_at_every_step(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
    steps,
    close_errors,
):
  # Another thread can read is_initialized between any two changes of the
  # environment's state: none of them may leave it false while the daemon
  # has the session.
  del workspace_class
  env, seen = _watched(client, session, *close_errors)

  await steps(env, session)

  assert seen
  assert [change for change in seen if not change[1]] == []
  assert env.is_initialized is False


# A cancelled close, and a cancel that fails.


@pytest.mark.parametrize(
    "error",
    [
        plimsoll_client.ChainError("the daemon counts 1 call"),
        plimsoll_client.StaleOwnerError(
            "another worker", not_dispatched="request"
        ),
        _not_found(),
    ],
)
async def test_a_cancelled_close_logs_the_final_error_it_met(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
    error,
):
  # The cancelled close raises CancelledError, as every cancelled operation
  # does. The session is dropped, so no later close raises the error: it is
  # logged at error level.
  started, release = threading.Event(), threading.Event()
  session.close.side_effect = _blocking(release, started, error)
  await env.initialize()
  closing = asyncio.create_task(env.close())
  await asyncio.to_thread(started.wait, 5)

  closing.cancel()
  release.set()
  with pytest.raises(asyncio.CancelledError):
    await closing

  logged = [r for r in caplog.records if r.levelno == logging.ERROR]
  assert [r.exc_info[1] for r in logged] == [error]
  assert env.is_initialized is False
  await env.close()
  session.close.assert_called_once()


async def test_a_cancelled_close_of_a_lost_session_logs_its_error_as_a_warning(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
):
  # A lost session's close is logged at warning level whenever it fails,
  # cancelled or not, and never at error level as well. The session is kept,
  # so the next close() tries again.
  await env.initialize()
  await _cancel_a_call(env, session, OSError("no answer"))
  caplog.clear()
  started, release = threading.Event(), threading.Event()
  error = OSError("still no answer")
  session.close.side_effect = _blocking(release, started, error)
  closing = asyncio.create_task(env.close())
  await asyncio.to_thread(started.wait, 5)

  closing.cancel()
  release.set()
  with pytest.raises(asyncio.CancelledError):
    await closing

  assert [(r.levelno, r.exc_info[1]) for r in caplog.records] == [
      (logging.WARNING, error)
  ]
  assert env.is_initialized is True
  session.close.side_effect = None
  await env.close()
  assert env.is_initialized is False


async def test_a_close_that_raises_its_error_does_not_log_it(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
):
  session.close.side_effect = plimsoll_client.ChainError("1 call")
  await env.initialize()

  with pytest.raises(plimsoll_client.ChainError):
    await env.close()

  assert caplog.records == []


async def test_an_initialize_cancelled_while_it_retries_a_close_logs_its_error(
    client: mock.MagicMock,
    session: mock.MagicMock,
    workspace_class: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
):
  # The close that initialize() tries again, of a session in good standing,
  # fails for good while the call is cancelled: the same rule as for close().
  del workspace_class
  env = PlimsollEnvironment(client=client, reopen_after_close=True)
  error = plimsoll_client.ChainError("the daemon counts 1 call")
  started, release = threading.Event(), threading.Event()
  session.close.side_effect = OSError("no answer")
  await env.initialize()
  with pytest.raises(OSError, match="no answer"):
    await env.close()
  session.close.side_effect = _blocking(release, started, error)
  task = asyncio.create_task(env.initialize())
  await asyncio.to_thread(started.wait, 5)

  task.cancel()
  release.set()
  with pytest.raises(asyncio.CancelledError):
    await task

  logged = [r for r in caplog.records if r.levelno == logging.ERROR]
  assert [r.exc_info[1] for r in logged] == [error]
  client.open_session.assert_called_once()
  assert env.is_initialized is False


@pytest.mark.parametrize(
    "error",
    [
        OSError("no cut"),
        # Errors that no ``except Exception`` catches.
        _Fatal("no cut"),
        asyncio.CancelledError("no cut"),
    ],
)
async def test_a_cancel_handle_that_raises_releases_nothing(
    env: PlimsollEnvironment,
    session: mock.MagicMock,
    workspace: mock.MagicMock,
    caplog: pytest.LogCaptureFixture,
    error: BaseException,
):
  # The request could not be cut, so the call's thread still uses the
  # session: the call keeps its turn until the thread ends, and a close
  # waits for it. The caller's cancellation is raised then, whatever the
  # handle raised.
  started, release = threading.Event(), threading.Event()
  workspace.run.side_effect = _blocking(release, started, _outcome())
  await env.initialize()
  with mock.patch.object(
      plimsoll_client.CancelHandle, "cancel", side_effect=error
  ):
    call = asyncio.create_task(env.execute("sleep 9"))
    await asyncio.to_thread(started.wait, 5)
    call.cancel()
    closing = asyncio.create_task(env.close())
    await asyncio.sleep(0.1)

    assert not call.done()
    assert not closing.done()
    session.close.assert_not_called()
    release.set()
    with pytest.raises(asyncio.CancelledError):
      await call
    await closing

  logged = [r for r in caplog.records if r.levelno == logging.ERROR]
  assert [str(r.exc_info[1]) for r in logged] == ["no cut"]
  session.close.assert_called_once()
  assert env.is_initialized is False
