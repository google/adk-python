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

"""Plimsoll self-hosted sandbox environment."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Mapping
import concurrent.futures
import contextlib
import contextvars
import logging
import math
import os
from pathlib import Path
from pathlib import PurePath
import re
import threading
from typing import Any
from typing import TYPE_CHECKING
from typing import TypeVar

from typing_extensions import override

from ...environment._base_environment import BaseEnvironment
from ...environment._base_environment import ExecutionResult
from ...environment._base_environment import resolve_sandbox_path
from ...features import experimental
from ...features import FeatureName

if TYPE_CHECKING:
  from plimsoll_client import CancelHandle
  from plimsoll_client import Client
  from plimsoll_client import Session
  from plimsoll_client import Workspace

  from ...agents.context import Context

logger = logging.getLogger("google_adk." + __name__)

_T = TypeVar("_T")

_DEFAULT_URL = "http://127.0.0.1:8746"
_DEFAULT_TIMEOUT = 120.0
_TIERS = ("process", "container", "kernel", "vm")
# The names the Plimsoll workspace accepts for a command's variables.
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Seconds: the daemon counts a command's budget in whole milliseconds.
_SHORTEST_BUDGET = 0.001
# Seconds between two tries for the environment's turn, as ADK's toolsets
# poll for theirs.
_POLL = 0.01
_CLOSED = (
    "This PlimsollEnvironment was closed, and its sandbox and files with it;"
    " it does not open an empty sandbox in their place. ADK closes an"
    " environment when a Runner that holds it closes, an AgentTool's nested"
    " Runner included: give each Runner that closes on its own a"
    " PlimsollEnvironment of its own, or pass reopen_after_close=True to"
    " accept a new, empty sandbox after a close."
)

_LOST = (
    "This PlimsollEnvironment lost its sandbox, and the files in it: {reason}."
    " With reopen_after_close=True, the next initialize() opens a new, empty"
    " sandbox. Without it the environment opens none, because the agent would"
    " take an empty sandbox for the one holding its files: give the agent a"
    " new PlimsollEnvironment."
)


@experimental(FeatureName.PLIMSOLL_ENVIRONMENT)
class PlimsollEnvironment(BaseEnvironment):
  """A persistent workspace in a self-hosted Plimsoll sandbox.

  ``initialize()`` opens one Plimsoll session: a sandbox kept for many calls,
  at or above ``minimum_isolation``. Every ``execute``, ``read_file`` and
  ``write_file`` is a call of that session, so files persist between calls.
  ``close()`` closes the session, and the sandbox and its files are gone.

  The isolation floor is checked twice: the daemon refuses to open a session
  below it, and the environment checks the tier the session states before
  any call. ``kernel`` (the default) refuses a plain Docker daemon and accepts
  Docker under gVisor; ``vm`` needs a microVM provider. Pass ``container`` only
  for code you trust on a machine you own.

  Each command runs in a new ``sh`` in the working directory: files persist
  from one command to the next, a ``cd`` or an ``export`` does not. The
  sandbox is lost when the daemon ends the session (its lifetime, a restart,
  or another end the daemon reports), or when a call ends without an answer
  the client can check, as a call cancelled after it was sent does: ADK
  cancels the other calls of a parallel batch when one of them fails. The
  call that found it raises its own error and closes the session, and from
  then on every ``initialize()`` and call raises ``RuntimeError`` saying the
  sandbox was lost, until ``close()``. The environment opens no fresh sandbox
  in its place, because the agent would take an empty sandbox for the one
  holding its files. For the same reason ``initialize()`` raises
  ``RuntimeError`` after a ``close()`` that took a sandbox callers were
  given, open or lost: ADK initializes before every tool call, and closes
  the environment with any Runner that holds it. So don't share one
  environment between Runners that close on their own, such as an agent and
  the agent an ``AgentTool`` wraps. A ``close()`` that found no such sandbox,
  as on an environment never opened, refuses nothing.

  ``reopen_after_close`` accepts the empty sandbox in both cases:
  ``initialize()`` then refuses nothing. After a ``close()`` it opens a new
  sandbox. After a loss, the call that found it has raised, and a call that
  gets its turn before the next ``initialize()`` raises ``RuntimeError``;
  that ``initialize()`` closes what is left of the lost session and opens a
  new sandbox, so a host that keeps one environment and never closes it goes
  on.

  The environment does one thing at a time: ``initialize()``, ``close()`` and
  every call wait for their turn, as the calls of one session do in the
  Plimsoll client, and those waiting get it in no fixed order. A cancelled
  operation still waits for the client call it has in a worker thread, then
  raises ``CancelledError``: a command or a file call is cut at once, an open
  or a close runs to its end, and an ``initialize()`` cancelled while it opens
  a sandbox closes that sandbox. ``asyncio.run`` cancels what is still running
  when it ends, and waits for it the same way.

  One environment holds one sandbox for every agent run that uses it. Give
  each end user an environment of their own.

  Requires the ``plimsoll`` extra: ``pip install google-adk[plimsoll]``.
  """

  def __init__(
      self,
      *,
      url: str | None = None,
      token: str | None = None,
      client: Client | None = None,
      minimum_isolation: str = "kernel",
      timeout: float = _DEFAULT_TIMEOUT,
      env_vars: Mapping[str, str] | None = None,
      lifetime: float | None = None,
      idle_timeout: float | None = None,
      owner: str | None = None,
      reopen_after_close: bool = False,
  ):
    """Create a Plimsoll environment. Nothing is contacted until initialize().

    Args:
      url: The Plimsoll daemon's address. Defaults to the ``PLIMSOLL_URL``
        environment variable, then ``http://127.0.0.1:8746``.
      token: The caller token. Defaults to the ``PLIMSOLL_TOKEN`` environment
        variable.
      client: A ``plimsoll_client.Client`` to use instead of ``url`` and
        ``token``, for example one with a custom TLS context. It is pickled
        with the environment.
      minimum_isolation: The weakest isolation tier the sandbox may have:
        ``process``, ``container``, ``kernel`` or ``vm``.
      timeout: Seconds a file call may take, capped at the daemon's own
        limit. A command run with no timeout of its own gets the daemon's
        limit, or this when the daemon states none.
      env_vars: Variables added to every command's environment. They enter
        the sandbox, so never put a credential here.
      lifetime: Seconds the session may live, a positive number. May only
        shorten the daemon's. The sandbox ends when it has passed.
      idle_timeout: Seconds the session may sit unused before the daemon
        suspends its sandbox, a positive number. May only shorten the
        daemon's.
      owner: The end user the session is for, a non-empty string, which a
        daemon can cap.
      reopen_after_close: Whether ``initialize()`` opens a new, empty sandbox
        after a ``close()`` that took one, and after the sandbox was lost,
        instead of raising ``RuntimeError``.

    Raises:
      ValueError: If a configuration value is invalid.
    """
    if client is not None and (url is not None or token is not None):
      raise ValueError("client cannot be combined with url or token")
    if minimum_isolation not in _TIERS:
      raise ValueError("minimum_isolation must be one of " + ", ".join(_TIERS))
    seconds = _seconds(timeout)
    if seconds is None or seconds <= 0:
      raise ValueError("timeout must be a positive number of seconds")
    variables = dict(env_vars or {})
    for name, value in variables.items():
      if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
        raise ValueError(f"env_vars: {name!r} is not a shell variable name")
      if not isinstance(value, str) or "\x00" in value:
        raise ValueError(f"env_vars: the value of {name} must be text")
    for name, limit in (("lifetime", lifetime), ("idle_timeout", idle_timeout)):
      if limit is not None and (_seconds(limit) or 0) <= 0:
        raise ValueError(f"{name} must be a positive number of seconds")
    if owner is not None and (not isinstance(owner, str) or not owner):
      raise ValueError("owner must be a non-empty string")

    self._url = url
    self._token = token
    self._client = client
    # Whether initialize() builds the client from url and token.
    self._builds_client = client is None
    self._minimum_isolation = minimum_isolation
    self._timeout = seconds
    self._env_vars = variables
    self._open_options: dict[str, Any] = {
        "lifetime": lifetime,
        "idle_timeout": idle_timeout,
        "owner": owner,
    }
    self._reopen_after_close = reopen_after_close
    self._session: Session | None = None
    self._workspace: Workspace | None = None
    self._working_dir: Path | None = None
    # The budget of a command given none, while a session is open.
    self._budget: float | None = None
    # Whether a close took a sandbox that callers were given.
    self._closed = False
    # Why the sandbox was lost, until close() or a new sandbox in its place.
    self._lost: str | None = None
    # The session this environment has on the daemon, from the moment it is
    # opened until a close of it succeeds or fails for good, with whether
    # that close is quiet (see _close_session). It is set while an open is
    # still under way, while _session holds it, and while its close is under
    # way or failed and is to be tried again.
    self._unclosed: tuple[Session, bool] | None = None
    # Whether a client open is under way: the daemon may have made a session
    # that _unclosed does not hold yet.
    self._opening = False
    # Held by the operation under way: only its holder, or the worker thread
    # it waits for, changes the fields above. A threading.Lock that waiters
    # poll, not an asyncio.Lock: tool calls can run on several event loops,
    # as with ADK's tool thread pool.
    self._lock = threading.Lock()

  def __getstate__(self) -> dict[str, Any]:
    # A sandbox belongs to the process that opened it: a copy carries the
    # configuration only, not that a sandbox was open, lost or closed, and
    # opens a sandbox of its own.
    state = self.__dict__.copy()
    del state["_lock"]
    state.update(
        _session=None,
        _workspace=None,
        _working_dir=None,
        _budget=None,
        _closed=False,
        _lost=None,
        _unclosed=None,
        _opening=False,
    )
    if self._builds_client:
      state["_client"] = None
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    self.__dict__.update(state)
    self._lock = threading.Lock()

  @property
  @override
  def working_dir(self) -> Path | None:
    """The sandbox's working directory (``/work`` on Docker).

    ``None`` while no sandbox is open, so before ``initialize()`` and after a
    close or a loss: the daemon's provider decides the path.
    """
    return self._working_dir

  @property
  def isolation(self) -> str | None:
    """The isolation tier the open session states, ``None`` without one.

    The tier is the provider's configuration and evidence plus the daemon's
    startup check, not a runtime attestation.
    """
    session = self._session
    return session.isolation if session is not None else None

  @property
  @override
  def is_initialized(self) -> bool:
    """Whether ``close()`` has something to do.

    True from the moment ``initialize()`` asks the client for a session, since
    the daemon may make one before the client's open returns, until that open
    fails or a close of its session succeeds or fails for good; so also while
    the close is under way, and after one that failed and is to be tried
    again. True as well after a sandbox was lost, until ``close()`` or a new
    sandbox in its place. A toolset closes only an initialized environment,
    so its close never passes over a session: one that comes while the open
    is under way waits for its turn, then closes what the open made.
    """
    # Each field is set before the one read before it here is cleared: an
    # open stores its session in _unclosed before _opening is cleared, and a
    # loss is recorded in _lost before its session's close can clear
    # _unclosed. So a reader in another thread never finds all three empty
    # while a session exists.
    return self._opening or self._unclosed is not None or self._lost is not None

  @is_initialized.setter
  def is_initialized(self, value: bool) -> None:
    # Derived from what the environment holds: a value set from outside could
    # hide a session that is still to close.
    del value

  @contextlib.asynccontextmanager
  async def _turn(self) -> AsyncIterator[_Turn]:
    """Holds the environment for one operation, from its turn to its end.

    Every operation waits the same way, a close included, and those waiting
    get the turn in no fixed order. A waiter that is cancelled holds nothing.
    A cancellation that comes once the operation has its turn is raised when
    the turn ends, after the client call it has in a worker thread
    (``_Turn.run``), in place of any error the operation raised.
    """
    while not self._lock.acquire(blocking=False):
      await asyncio.sleep(_POLL)
    turn = _Turn()
    try:
      yield turn
    finally:
      self._lock.release()
      if turn.cancelled is not None:
        raise turn.cancelled

  def _refuse(self) -> None:
    """Raises when the sandbox is gone for the operation that has the turn."""
    if self._lost is not None:
      raise RuntimeError(_LOST.format(reason=self._lost))
    if self._closed and not self._reopen_after_close:
      raise RuntimeError(_CLOSED)

  @override
  async def initialize(self, *, ctx: Context | None = None) -> None:
    """Opens the session; opens nothing while one is open.

    Like every operation it first waits for its turn, so behind a command
    that is running.

    With ``reopen_after_close``, a sandbox that was closed or lost is
    replaced by a new, empty one, and a loss is reported until that open
    succeeds; without it, the call raises ``RuntimeError``.

    A session whose close failed is closed first, since it still holds one
    of the daemon's places. When the open fails once the client has the
    session, or the call is cancelled meanwhile, no caller was given the
    sandbox, so it is closed before the call ends; a close of it that fails
    is tried again by the next ``close()`` or ``initialize()``. An open whose
    answer never reached the client leaves nothing here to close: the daemon
    closes a session that no request names by its first idle timeout.
    """
    del ctx
    async with self._turn() as turn:
      if not self._reopen_after_close:
        self._refuse()
      if self._workspace is not None:
        return
      error = await self._close_session(turn)
      if error is not None:
        raise error
      if turn.cancelled is not None:
        return  # the turn raises the cancellation
      # Set before the worker thread is asked to open, and cleared once the
      # open stored its session in _unclosed or failed.
      self._opening = True
      try:
        session, workspace, root, budget = await turn.run(self._open)
        if turn.cancelled is not None:
          raise turn.cancelled
      except BaseException:
        # If a session was opened, no caller was given it.
        await self._close_session(turn)
        raise
      finally:
        self._opening = False
      # Callers are given the sandbox: its close is no longer quiet, and it
      # takes the place of one that was lost.
      self._unclosed = (session, False)
      self._lost = None
      self._session = session
      self._workspace = workspace
      self._working_dir = Path(root)
      self._budget = budget

  def _open(self) -> tuple[Session, Workspace, str, float]:
    """In a worker thread: opens a session, kept in ``_unclosed`` at once.

    Returns the session, its workspace, its working directory and the budget
    of a command given none. A failure after the session opened leaves the
    session in ``_unclosed``, for the caller to close.
    """
    try:
      import plimsoll_client
    except ImportError as e:
      raise ImportError(
          "PlimsollEnvironment requires the plimsoll-client package. "
          "Install it with `pip install google-adk[plimsoll]`."
      ) from e

    client = self._client
    if client is None:
      client = plimsoll_client.Client(
          self._url or os.environ.get("PLIMSOLL_URL") or _DEFAULT_URL,
          token=self._token or os.environ.get("PLIMSOLL_TOKEN"),
      )
      self._client = client
    info = client.describe()
    if not info.supports_sessions:
      raise plimsoll_client.UnsupportedError(
          f"the Plimsoll daemon ({info.provider}) offers no sessions, which"
          " PlimsollEnvironment needs; nothing ran",
          not_dispatched="unsupported",
      )
    limit_ms = info.session_environment.max_timeout_ms
    ceiling = limit_ms / 1000 if limit_ms > 0 else None
    session = client.open_session(
        minimum_isolation=self._minimum_isolation, **self._open_options
    )
    # Kept the moment the client has it, with a quiet close: no caller was
    # given the sandbox yet.
    self._unclosed = (session, True)
    if not plimsoll_client.meets(session.isolation, self._minimum_isolation):
      stated = session.isolation or "no tier"
      raise plimsoll_client.InsufficientIsolationError(
          f"the session states {stated}, below the required"
          f" {self._minimum_isolation}; nothing ran",
          not_dispatched="isolation",
      )
    workspace = plimsoll_client.Workspace(
        session, timeout=self._timeout, max_timeout=ceiling, confined=False
    )
    return session, workspace, workspace.root, ceiling or self._timeout

  @override
  async def close(self) -> None:
    """Closes the session: the sandbox and its files are gone. Idempotent.

    The close takes its turn like every other operation: it waits for the
    operation under way, and a call that was waiting when ``close()`` was
    called runs before it if it gets its turn first. A call that gets its
    turn after the close finds no sandbox, as any later call does. A second
    ``close()`` runs after the first: it returns without an error when the
    first left nothing to close, and closes again what the first could not.

    A close that fails raises its error. It keeps the session and
    ``is_initialized`` stays true, so the next ``close()`` tries again,
    unless the error says that the session is gone for this client: the
    daemon closed it, or no longer has it, as after a restart, or another
    worker holds it. That close would fail the same way again, so the error
    is raised once and the session is dropped. For a sandbox that was lost
    already, such an error is expected: it is logged, not raised.

    A cancelled ``close()`` raises ``CancelledError`` once the session's close
    has ended, as every cancelled operation does, whatever that close raised:
    its error is logged instead, at error level, or at warning level for a
    session that was lost or that no caller was given, whose close is logged
    so whenever it fails.

    ``initialize()`` is refused afterwards (see ``reopen_after_close``) only
    when the close found a sandbox that callers were given, open or lost: a
    ``close()`` of an environment never opened changes nothing.
    """
    async with self._turn() as turn:
      if self._session is not None or self._lost is not None:
        # Set before the session is closed, so a close that fails still
        # refuses a reopen.
        self._closed = True
      self._session = self._workspace = self._working_dir = self._budget = None
      # The lost sandbox is closed with the environment: from here on the
      # rule for a closed environment applies, reopen_after_close included.
      self._lost = None
      error = await self._close_session(turn)
      if error is not None:
        raise error

  async def _close_session(self, turn: _Turn) -> Exception | None:
    """Closes the session in ``_unclosed``, if any.

    Returns the error for the operation to raise. Whether the close is quiet
    was decided before it is tried and is kept with the session: its sandbox
    was lost, or no caller was ever given it. A quiet close's errors are
    logged, and one that says the session is gone for this client
    (``_close_is_final``) is expected of a lost session and is not
    returned. The same error from the close of a session in good standing is
    returned: the session ended, or was used, in a way this environment did
    not see. When the operation was cancelled meanwhile, the turn raises
    ``CancelledError`` in place of the returned error, so that error is
    logged at error level; a quiet close's error is in the log already, at
    warning level.

    The session stays in ``_unclosed``, and the environment initialized,
    until a close of it succeeds or fails for good.
    """
    if self._unclosed is None:
      return None
    session, quiet = self._unclosed
    try:
      await turn.run(session.close)
    except Exception as e:  # pylint: disable=broad-exception-caught
      final = _close_is_final(e)
      if final:
        self._unclosed = None
      if quiet:
        logger.warning("Failed to close the Plimsoll session", exc_info=True)
        return None if final else e
      if turn.cancelled is not None:
        logger.error("Failed to close the Plimsoll session", exc_info=True)
      return e
    self._unclosed = None
    return None

  @override
  async def execute(
      self,
      command: str,
      *,
      timeout: float | None = None,
      ctx: Context | None = None,
  ) -> ExecutionResult:
    """Runs ``command`` in a new ``sh`` in the working directory.

    A non-zero exit is a result, not an error, and so is a command that ran
    out of time (``timed_out``). ``timeout`` ``None`` gets the daemon's
    longest budget, or the environment's ``timeout`` when the daemon states
    none; a larger one is cut to the daemon's; ``0`` sends the shortest budget
    the daemon takes, one millisecond, as ``OpenSandboxEnvironment`` does. When
    the daemon cut a stream at its output limit, a ``plimsoll:`` line at the
    end of ``stderr`` says so.

    Raises:
      ValueError: If ``timeout`` is negative, not finite, or not a number.
    """
    del ctx
    budget: float | None = None
    if timeout is not None:
      seconds = _seconds(timeout)
      if seconds is None or seconds < 0:
        raise ValueError("timeout must be a non-negative number of seconds")
      budget = max(seconds, _SHORTEST_BUDGET)
    out = await self._call(
        lambda workspace, cancel: workspace.run(
            ["sh", "-c", command],
            env=self._env_vars,
            timeout=self._budget if budget is None else budget,
            cancel=cancel,
        )
    )
    stderr = out.stderr_text
    notes = [
        f"plimsoll: the daemon cut {name} at its output limit"
        for name, cut in (
            ("stdout", out.stdout_truncated),
            ("stderr", out.stderr_truncated),
        )
        if cut
    ]
    if notes:
      if stderr and not stderr.endswith("\n"):
        stderr += "\n"
      stderr += "\n".join(notes) + "\n"
    record = out.result.record
    logger.debug(
        "Plimsoll command ran behind %s, run record %s",
        out.result.isolation,
        record.sha256 if record is not None else "none",
    )
    return ExecutionResult(
        exit_code=out.exit_code,
        stdout=out.stdout_text,
        stderr=stderr,
        timed_out=out.timed_out,
    )

  @override
  async def read_file(
      self, path: Path | str, *, ctx: Context | None = None
  ) -> bytes:
    del ctx
    name = _posix(path)
    return await self._call(
        lambda workspace, cancel: workspace.read_whole(
            _in_sandbox(workspace, name), cancel=cancel
        )
    )

  @override
  async def write_file(
      self,
      path: Path | str,
      content: str | bytes,
      *,
      ctx: Context | None = None,
  ) -> None:
    del ctx
    if isinstance(content, str):
      content = content.encode("utf-8")
    elif not isinstance(content, (bytes, bytearray)):
      raise TypeError(
          f"content must be str or bytes, not {type(content).__name__}"
      )
    name, data = _posix(path), bytes(content)
    await self._call(
        lambda workspace, cancel: workspace.write(
            _in_sandbox(workspace, name), data, cancel=cancel
        )
    )

  async def _call(self, call: Callable[[Workspace, CancelHandle], _T]) -> _T:
    """Makes one blocking call of the session, in a worker thread.

    Cancelling the await cuts the request in flight. A call that came back
    without a usable answer is raised as a RuntimeError naming only its
    outcome, never the sandbox's text: the command may have run.

    After the call, however it ended, the sandbox is let go if the session
    can take no more calls: the client sends nothing more on a session once
    a call ended without an answer it could check, a cut call included, and
    the daemon takes nothing more once it ended the session. The environment
    then says so on every call rather than open an empty sandbox the agent
    would take for its own, until ``close()``, or an ``initialize()`` under
    ``reopen_after_close``.
    """
    async with self._turn() as turn:
      self._refuse()
      session, workspace = self._session, self._workspace
      if session is None or workspace is None:
        raise RuntimeError("Sandbox is not started. Call initialize() first.")
      from plimsoll_client import CancelHandle
      from plimsoll_client import WorkspaceCallError

      handle = CancelHandle()
      try:
        return await turn.run(call, workspace, handle, on_cancel=handle.cancel)
      except WorkspaceCallError as e:
        raise RuntimeError(
            f"the Plimsoll call ended {e.result.outcome} without a usable"
            " answer; it may have run, so check its effects before repeating"
            " it"
        ) from None
      finally:
        reason = _loss(session)
        if reason is not None:
          # The loss is recorded before the session is let go. Its close is
          # quiet: it raises ChainError when a cut call ran all the same,
          # since the daemon then counts a call this client did not see.
          self._lost = reason
          self._unclosed = (session, True)
          self._session = self._workspace = None
          self._working_dir = self._budget = None
          await self._close_session(turn)


class _Turn:
  """One operation's hold on the environment."""

  def __init__(self) -> None:
    # The cancellation that came while run() waited for a worker thread,
    # which the turn raises when it ends.
    self.cancelled: asyncio.CancelledError | None = None

  async def run(
      self,
      fn: Callable[..., _T],
      *args: Any,
      on_cancel: Callable[[], None] | None = None,
  ) -> _T:
    """Runs ``fn`` in a worker thread and waits for it to end.

    A cancelled caller waits too, so the operation never leaves a thread
    behind that still uses the session: the cancellation is kept in
    ``cancelled`` and ``on_cancel`` is called, which can cut the call short.
    Whatever ``on_cancel`` raises, a ``BaseException`` included, is logged and
    the wait goes on. The thread's result or error comes back either way.

    When no worker thread will run ``fn``, an error is raised and ``fn`` never
    runs, later either: the error of a submission the executor refused, the
    error an executor that failed gave its queued work, or a ``RuntimeError``
    when the executor cancelled the work while it was queued, as
    ``shutdown(cancel_futures=True)`` does.
    """
    context = contextvars.copy_context()
    # An executor queues work before it starts a thread for it, so work whose
    # submission raised can still run once another thread is free, and work
    # it accepted can be dropped from its queue. This future decides: a
    # worker takes it and runs fn, or whoever finds that none will cancels
    # it, whichever comes first.
    result: concurrent.futures.Future[_T] = concurrent.futures.Future()
    # Why the executor dropped the work from its queue, when it did.
    dropped: list[BaseException] = []

    def in_thread() -> None:
      if result.set_running_or_notify_cancel():
        try:
          result.set_result(context.run(fn, *args))
        except BaseException as e:  # pylint: disable=broad-exception-caught
          result.set_exception(e)

    def on_queued_done(queued: asyncio.Future[None]) -> None:
      # The executor's own future ends cancelled or with an error only for
      # work no worker took, since in_thread raises nothing: without this,
      # the wait below would never end.
      error = None if queued.cancelled() else queued.exception()
      if (queued.cancelled() or error is not None) and result.cancel():
        dropped.append(
            error
            or RuntimeError(
                "the executor cancelled the Plimsoll call while it was"
                " queued for a worker thread, so it never ran"
            )
        )

    try:
      queued = asyncio.get_running_loop().run_in_executor(None, in_thread)
      queued.add_done_callback(on_queued_done)
    except BaseException:  # pylint: disable=broad-exception-caught
      if result.cancel():
        raise
      # A worker took fn all the same: it is waited for like any other.
    # A future, not a task: asyncio.run cancels every task when it ends, and
    # the thread would go on without anyone waiting for it.
    work = asyncio.wrap_future(result)
    while not work.done():
      try:
        await asyncio.wait([work])
      except asyncio.CancelledError as e:
        self.cancelled = e
        if on_cancel is not None:
          try:
            on_cancel()
          except BaseException:  # pylint: disable=broad-exception-caught
            logger.exception(
                "Failed to cut the Plimsoll call short; waiting for it to end"
            )
    if dropped:
      raise dropped[0]
    return work.result()


def _seconds(value: Any) -> float | None:
  """``value`` as seconds, or ``None`` when it is not a finite number."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return None
  try:
    seconds = float(value)
  except OverflowError:
    return None
  return seconds if math.isfinite(seconds) else None


def _loss(session: Session) -> str | None:
  """Why ``session`` can take no more calls, ``None`` while it can."""
  ended = session.ended
  if ended is not None:
    return f"the daemon ended its session ({ended.reason})"
  if session.stopped is not None:
    return (
        "a call ended without an answer the client could check, as a"
        " cancelled call does once it was sent, so the client sends"
        " nothing more on its session"
    )
  return None


def _close_is_final(error: Exception) -> bool:
  """Whether a close that raised ``error`` would raise it again.

  The client raises ``ChainError`` when the daemon answered the close (the
  session is closed there, and its count shows a call this client did not
  see, as a cut call may be), ``StaleOwnerError`` when another worker holds
  the session, and ``SessionEndedError`` when the daemon says the session
  has ended: for one it no longer has, as after a restart, it says so
  (``not_found``) each time the close is sent. Each is final; any other
  error, such as a close that got no answer, is sent again by the next
  close.
  """
  import plimsoll_client

  return isinstance(
      error,
      (
          plimsoll_client.ChainError,
          plimsoll_client.StaleOwnerError,
          plimsoll_client.SessionEndedError,
      ),
  )


def _in_sandbox(workspace: Workspace, path: str) -> str:
  """``path`` resolved against the working directory, before any call.

  As for ADK's other sandbox environments: a relative path, or an absolute
  path under the working directory, whose ``..`` leads out of it raises
  ``ValueError``; any other absolute path is used as given.
  """
  return resolve_sandbox_path(path, workspace_root=workspace.root)


def _posix(path: Path | str) -> str:
  """The path as POSIX text, so a Windows host's separators never reach it."""
  if isinstance(path, PurePath):
    return path.as_posix()
  if isinstance(path, str):
    return path
  raise TypeError(f"path must be str or a path, not {type(path).__name__}")
