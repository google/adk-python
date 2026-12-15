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

"""Private runner and execution utility functions."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
from typing import Any
from typing import AsyncGenerator
from typing import AsyncIterator
from typing import Awaitable
from typing import Callable
from typing import cast
from typing import Generator
from typing import TYPE_CHECKING
from typing import TypeVar

from ..errors._session_persistence_error import SessionPersistenceError
from ..errors._stale_session_error import StaleSessionError
from ..events._branch_path import _BranchPath
from ..events._interrupts import index_open_interrupts
from ..sessions._buffered_session_service import BufferedSessionService
from ..sessions.base_session_service import BaseSessionService
from ..sessions.session import Session
from ._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from ._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME

if TYPE_CHECKING:
  from ..agents.invocation_context import InvocationContext
  from ..plugins.plugin_manager import PluginManager

logger = logging.getLogger("google_adk." + __name__)

_T = TypeVar("_T")

# Sentinel cancellation message indicating synchronous run() caller stopped
# iterating early.
_CALLER_CLOSED_EARLY_MSG = "adk-runner-caller-closed-early"


async def _stream_in_caller_scope(
    agen: AsyncGenerator[_T, None],
) -> AsyncGenerator[_T, None]:
  """Iterates `agen`, running it only in its own copy of the caller context.

  An async generator borrows the context of whoever resumes it, so what it
  attaches across a yield leaks into its consumer, and a detach run by a
  different resumer (another task, the GC) fails. Running it in its own
  context, like a Task, fixes both.
  """
  ctx = contextvars.copy_context()
  try:
    while True:
      try:
        item = await _InContext(ctx, agen.__anext__())
      except StopAsyncIteration:
        return
      yield item
  finally:
    await _InContext(ctx, agen.aclose())


class _InContext(Awaitable[_T]):
  """`await _InContext(ctx, x)` is `await x`, but every piece of x runs in `ctx`.

  `ctx.run` is synchronous, so it cannot stay entered across an await without
  every other task running in `ctx` too. Instead each piece of `x`, up to the
  next future it waits on, runs in `ctx`, as asyncio does for a Task.
  """

  def __init__(self, ctx: contextvars.Context, awaitable: Awaitable[_T]):
    self._ctx = ctx
    self._awaitable = awaitable

  def __await__(self) -> Generator[Any, Any, _T]:
    coro = self._awaitable.__await__()
    value: Any = None
    error: BaseException | None = None
    while True:
      try:
        if error is None:
          waiting_on = self._ctx.run(coro.send, value)
        else:
          waiting_on = self._ctx.run(coro.throw, error)
      except StopIteration as done:
        return cast(_T, done.value)
      try:
        value, error = (yield waiting_on), None
      except BaseException as e:  # pylint: disable=broad-exception-caught
        # Cancelled while waiting: deliver it inside `ctx`.
        value, error = None, e


async def _notify_run_error(
    plugin_manager: PluginManager,
    invocation_context: InvocationContext,
    error: Exception,
) -> None:
  """Best-effort on_run_error notification; never masks the original error.

  on_run_error_callback is notification-only: the triggering exception is
  always re-raised by the caller, so any exception from the callback itself
  (or from a test double that does not implement it) is logged and suppressed.
  """
  try:
    await plugin_manager.run_on_run_error_callback(
        invocation_context=invocation_context, error=error
    )
  except Exception:  # pylint: disable=broad-except
    logger.exception(
        "on_run_error_callback raised; suppressing so the original run error"
        " propagates."
    )


@contextlib.asynccontextmanager
async def notify_run_error_on_exception(
    invocation_context: InvocationContext,
) -> AsyncIterator[None]:
  """Runs on_run_error_callback for an `Exception` raised in the block.

  For runner setup steps outside `_run_invocation_lifecycle`; the exception
  is re-raised unchanged.

  Args:
    invocation_context: Context whose plugin manager is notified.

  Yields:
    Control to the wrapped block.
  """
  try:
    yield
  except Exception as e:
    await _notify_run_error(
        invocation_context.plugin_manager, invocation_context, e
    )
    raise


def _guarded_call_ids(invocation_context: InvocationContext) -> frozenset[str]:
  """Returns the ids of the calls an open interrupt still waits on.

  These are each open interrupt's own call, the call a confirmation or
  credential request was raised for, and the calls whose branch it was raised
  on.

  Args:
    invocation_context: The invocation whose events are searched.

  Returns:
    The guarded call ids.
  """
  if invocation_context.session is None:
    return frozenset()
  events = [
      e
      for e in invocation_context.session.events
      if e.invocation_id == invocation_context.invocation_id
  ]
  open_ids = index_open_interrupts(events)
  guarded = set(open_ids)
  for event in events:
    for fc in event.get_function_calls():
      if fc.id not in open_ids:
        continue
      if event.branch:
        guarded.update(_BranchPath.from_string(event.branch).ordered_run_ids)
      args = fc.args or {}
      if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
        original = args.get("originalFunctionCall")
        if isinstance(original, dict) and original.get("id"):
          guarded.add(original["id"])
      elif fc.name == REQUEST_EUC_FUNCTION_CALL_NAME and args.get(
          "functionCallId"
      ):
        guarded.add(args["functionCallId"])
  return frozenset(guarded)


def _is_stale_write_error(error: BaseException) -> bool:
  """Returns whether `error` reports a write of a stale session snapshot.

  Direct stores raise `StaleSessionError` on the write itself. Buffering
  session services report the same rejection later as the `__cause__` of a
  `SessionPersistenceError`.

  Args:
    error: Exception raised by a session flush or write.
  """
  if isinstance(error, StaleSessionError):
    return True
  return isinstance(error, SessionPersistenceError) and isinstance(
      error.__cause__, StaleSessionError
  )


def _overrides_flush_session(session_service: BaseSessionService) -> bool:
  """Returns whether `session_service`'s class overrides `flush_session`.

  Checks the class attribute rather than the instance because mocks answer any
  attribute lookup and `BaseSessionService.flush_session` defaults to
  `self.flush()`, which can trigger an expensive cross-session flush on
  services that only override `flush()`.

  Args:
    session_service: Session service to inspect.
  """
  service_flush_session = getattr(type(session_service), "flush_session", None)
  return (
      service_flush_session is not None
      and service_flush_session is not BaseSessionService.flush_session
  )


async def flush_session_for_abort_seal(
    invocation_context: InvocationContext,
) -> None:
  """Flushes pending writes for one session before abort sealing reads history.

  No-ops when the invocation has no session with a non-blank id, or when the
  session service does not override `BaseSessionService.flush_session`.

  Args:
    invocation_context: Active invocation context whose session to flush.
  """
  session: Session | None = getattr(invocation_context, "session", None)
  if session is None:
    return
  session_id = getattr(session, "id", None)
  if not isinstance(session_id, str) or not session_id.strip():
    return
  session_service: BaseSessionService | None = getattr(
      invocation_context, "session_service", None
  )
  if session_service is None or not _overrides_flush_session(session_service):
    return
  if (
      isinstance(session_service, BufferedSessionService)
      and type(session_service).flush_session
      is BufferedSessionService.flush_session
  ):
    await session_service._flush_live_session(session)  # pylint: disable=protected-access
    return
  await session_service.flush_session(
      app_name=session.app_name,
      user_id=session.user_id,
      session_id=session_id,
  )


async def _seal_aborted_invocation(
    invocation_context: InvocationContext,
    synthesize_abort_events: Callable[
        [InvocationContext, frozenset[str]], Awaitable[Any]
    ],
    *,
    preserve_guarded_calls: bool = False,
) -> None:
  """Flushes pending writes and seals dangling calls on abort.

  Skips sealing at `INFO` when a newer turn updated the session before abort
  cleanup completed (`StaleSessionError`, or a `SessionPersistenceError` caused
  by one). Logs any other flush or seal error at `ERROR` so cleanup never masks
  the triggering cancellation or exception.

  Args:
    invocation_context: Active invocation context for the aborted run.
    synthesize_abort_events: Callback that seals dangling calls on abort.
    preserve_guarded_calls: Whether to leave open interrupt calls unsealed.
  """
  abort_state = getattr(invocation_context, "_abort_state", None)
  event_synthesized = (
      getattr(abort_state, "event_synthesized", False)
      if abort_state is not None
      else False
  )
  if isinstance(event_synthesized, bool) and event_synthesized:
    return
  try:
    await flush_session_for_abort_seal(invocation_context)
    keep_open = (
        _guarded_call_ids(invocation_context)
        if preserve_guarded_calls
        else frozenset()
    )
    await synthesize_abort_events(invocation_context, keep_open)
  except Exception as e:  # pylint: disable=broad-exception-caught
    if _is_stale_write_error(e):
      # Match Runner._run_post_invocation_compaction: if a newer turn has
      # already updated the session while the aborted turn wound down, skip
      # sealing.
      logger.info(
          "Skipping abort seal for invocation %s; a newer turn updated the"
          " session before abort cleanup completed.",
          invocation_context.invocation_id,
      )
    else:
      logger.error(
          "Failed to seal aborted invocation %s.",
          invocation_context.invocation_id,
          exc_info=True,
      )


@contextlib.asynccontextmanager
async def _run_invocation_lifecycle(
    *,
    invocation_context: InvocationContext,
    plugin_manager: PluginManager,
    synthesize_abort_events: Callable[
        [InvocationContext, frozenset[str]], Awaitable[Any]
    ],
    is_live_call: bool = False,
    post_run_compaction: (
        Callable[[InvocationContext], Awaitable[None]] | None
    ) = None,
) -> AsyncIterator[None]:
  """Manages runner cancellation, abort sealing, after_run, and compaction.

  Exit policy across the five completion paths:
    - Normal return: runs `after_run_callback`, then `post_run_compaction`
      (unless aborted).
    - `GeneratorExit` or `_CALLER_CLOSED_EARLY_MSG`: no abort mark, no seal
      (keeps paused long-running calls resumable), runs `after_run_callback`,
      no compaction.
    - Other `asyncio.CancelledError`: marks `_abort_state.aborted = True` and
      seals; if `is_aborted` was not already `True`, calls an open interrupt
      still waits on stay unsealed so the invocation can resume.
      `after_run_callback` runs only if `is_aborted` was already `True` before
      cancellation, no compaction.
    - `Exception`: runs `on_run_error_callback`, seals if aborted, no
      `after_run_callback`.
    - Other `BaseException`: seals if aborted, no `after_run_callback`.
  Before checking open interrupts or sealing, pending session writes are
  flushed on session services whose class overrides `flush_session`. If
  flushing or sealing raises `StaleSessionError`, or a
  `SessionPersistenceError` caused by one, because a newer turn updated the
  session while the aborted turn wound down, sealing is skipped at `INFO`.

  Args:
    invocation_context: Active invocation context for the run.
    plugin_manager: Plugin manager notified for error and post-run hooks.
    synthesize_abort_events: Callback that seals dangling calls on abort, except
      the calls whose ids it is given.
    is_live_call: Whether this lifecycle wraps a live streaming run.
    post_run_compaction: Optional post-invocation compaction coroutine.

  Yields:
    Control to the wrapped execution block.
  """
  run_error: BaseException | None = None
  closing_early = False
  preserve_guarded_calls = False
  abort_state = getattr(invocation_context, "_abort_state", None)
  bind_root_task = isinstance(getattr(abort_state, "aborted", None), bool)
  if bind_root_task and abort_state is not None:
    abort_state.root_task = asyncio.current_task()
  try:
    yield
  except GeneratorExit:
    closing_early = True
    raise
  except Exception as e:
    run_error = e
    await _notify_run_error(plugin_manager, invocation_context, e)
    raise
  except asyncio.CancelledError as e:
    if e.args and e.args[0] == _CALLER_CLOSED_EARLY_MSG:
      closing_early = True
    else:
      was_aborted = invocation_context.is_aborted
      # Mark this invocation (and its model_copy clones) aborted for sealing
      # without tripping _abort_state.signal, which may be a caller-owned
      # Event or a parent AgentTool's _abort_signal.
      invocation_context._abort_state.aborted = True  # pylint: disable=protected-access
      # Only cooperative aborts (signal set before cancel) run after_run;
      # unrequested external task cancellation skips after_run_callback.
      if was_aborted:
        closing_early = True
      else:
        run_error = e
        # Defer _guarded_call_ids until after flush_session_for_abort_seal runs
        # in finally so pending interrupt writes commit before guard checks.
        preserve_guarded_calls = True
    raise
  except BaseException as e:
    run_error = e
    raise
  finally:
    if bind_root_task and abort_state is not None:
      abort_state.root_task = None
    if not is_live_call and invocation_context.is_aborted:
      await _seal_aborted_invocation(
          invocation_context,
          synthesize_abort_events,
          preserve_guarded_calls=preserve_guarded_calls,
      )
    if run_error is None:
      try:
        await plugin_manager.run_after_run_callback(
            invocation_context=invocation_context
        )
        if (
            post_run_compaction is not None
            and not invocation_context.is_aborted
            and not closing_early
        ):
          await post_run_compaction(invocation_context)
      except Exception as e:  # pylint: disable=broad-exception-caught
        await _notify_run_error(plugin_manager, invocation_context, e)
        if closing_early:
          logger.error(
              "after_run callback failed while closing invocation %s early.",
              invocation_context.invocation_id,
              exc_info=True,
          )
        else:
          raise
