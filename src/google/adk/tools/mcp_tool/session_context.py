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

import asyncio
from contextlib import AbstractAsyncContextManager
from contextlib import AsyncExitStack
from datetime import timedelta
import functools
import logging
from types import TracebackType
from typing import Any
from typing import Coroutine
from typing import TypeVar

from ...dependencies._mcp import ClientSession
from ...dependencies._mcp import ElicitationFnT
from ...dependencies._mcp import IS_MCP_SDK_V2
from ...dependencies._mcp import MessageHandlerFnT
from ...dependencies._mcp import negotiate_auto
from ...dependencies._mcp import SamplingCapability
from ...dependencies._mcp import SamplingFnT
from ...dependencies._mcp import types
from ...features import FeatureName
from ...features import is_feature_enabled
from ...version import __version__

logger = logging.getLogger('google_adk.' + __name__)

_T = TypeVar('_T')

# Who ADK says it is when it connects. Left unset, the SDK sends its own
# default -- `mcp` / `0.1.0` -- so a server sees no difference between an ADK
# agent and any other script built on the SDK.
_CLIENT_INFO = types.Implementation(name='google-adk', version=__version__)


async def _connect(session: ClientSession) -> None:
  """Connects ``session`` using the newest protocol both sides support.

  When enabled, tries the modern protocol (``server/discover``) first, which
  needs no ``Mcp-Session-Id`` and sends ``clientInfo`` on every request. Falls
  back to ``initialize`` for older servers.

  Args:
    session: The session to bring up.
  """
  # pylint: disable-next=protected-access
  if not is_feature_enabled(FeatureName._MCP_MODERN_PROTOCOL):
    await session.initialize()
  elif negotiate_auto is None:
    _warn_probe_unavailable()
    await session.initialize()
  else:
    await negotiate_auto(session)


# Cached so it only logs once.
@functools.cache
def _warn_probe_unavailable() -> None:
  logger.warning(
      'MCP_MODERN_PROTOCOL is enabled, but the installed MCP SDK has no era'
      ' probe ADK can use; MCP connections will use the legacy handshake.'
  )


_CANCEL_DRAIN_TIMEOUT: float = 5.0
# Shorter drain bound after SessionContext.close() inner timeout so
# self._timeout (default 5.0s) + drain stays well within
# Runner._cleanup_toolsets' 10.0s wait_for budget.
_CLOSE_CANCEL_DRAIN_TIMEOUT: float = 2.0


async def _cancel_and_drain(
    task: asyncio.Future[Any],
    *,
    timeout: float | None = None,
) -> None:
  """Cancels an in-flight call and waits for it to actually stop.

  Returning before the call has unwound would let it keep reading the
  transport after the caller believes it is finished. A timeout bound
  prevents a call that does not unwind promptly from turning a
  cancellation into an indefinite hang.
  """
  task.cancel()
  if timeout is None:
    timeout = _CANCEL_DRAIN_TIMEOUT
  try:
    done, _ = await asyncio.wait([task], timeout=timeout)
    if task in done:
      if not task.cancelled():
        task.exception()
    else:
      task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
      logger.warning(
          'Timed out after %ss waiting for cancelled task to unwind',
          timeout,
      )
  except BaseException:
    if not task.done():
      task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
    raise


def _read_timeout(seconds: float | None) -> float | timedelta | None:
  """Converts a timeout in seconds to the type ``ClientSession`` expects.

  ADK carries every timeout as float seconds. MCP SDK 1.x wants a
  ``timedelta`` here, while 2.x wants the float. Neither accepts the other, and
  the wrong one does not fail at the call: it fails later, in arithmetic the
  SDK does on the value. Converting in one place keeps that difference to a
  single function.

  Args:
    seconds: The timeout in seconds, or None for no timeout.

  Returns:
    The timeout in the form the installed SDK expects, or None.
  """
  if seconds is None:
    return None
  if IS_MCP_SDK_V2:
    return seconds
  return timedelta(seconds=seconds)


def _format_exception(exc: BaseException | None) -> str:
  """Formats an exception into a readable string representation.

  This handles `ExceptionGroup` (by flattening inner exceptions) and optionally
  extracts HTTP response bodies for network-related errors, truncating them
  to 1000 characters to prevent log/context overflow.

  Args:
    exc: The exception to format.

  Returns:
    A formatted string representing the exception and its pertinent details.
  """
  if exc is None:
    return 'None'
  if hasattr(exc, 'exceptions') and getattr(exc, 'exceptions'):
    return ' | '.join(_format_exception(e) for e in exc.exceptions)
  if hasattr(exc, 'response') and exc.response is not None:
    try:
      response_text = exc.response.text
      if len(response_text) > 1000:
        response_text = response_text[:1000] + '... [truncated]'
      return f'{exc} (Response: {response_text})'
    except Exception:
      pass
  return str(exc)


class SessionContext:
  """Represents the context of a single MCP session within a dedicated task.

  AnyIO's TaskGroup/CancelScope requires that the start and end of a scope
  occur within the same task. Since MCP clients use AnyIO internally, we need
  to ensure that the client's entire lifecycle (creation, usage, and cleanup)
  happens within a single dedicated task.

  This class spawns a background task that:
  1. Enters the MCP client's async context and initializes the session
  2. Signals readiness via an asyncio.Event
  3. Waits for a close signal
  4. Cleans up the client within the same task

  This ensures CancelScope constraints are satisfied regardless of which
  task calls start() or close().

  Can be used in two ways:
  1. Direct method calls: start() and close()
  2. As an async context manager: async with lifecycle as session: ...
  """

  def __init__(
      self,
      client: AbstractAsyncContextManager[Any],
      timeout: float | None,
      sse_read_timeout: float | None,
      is_stdio: bool = False,
      *,
      sampling_callback: SamplingFnT | None = None,
      sampling_capabilities: SamplingCapability | None = None,
      elicitation_callback: ElicitationFnT | None = None,
      message_handler: MessageHandlerFnT | None = None,
  ):
    """Initializes SessionContext.

    Args:
      client: An MCP client context manager (e.g., from streamablehttp_client,
        sse_client, or stdio_client).
      timeout: Timeout in seconds for connection and initialization. This is the
        budget for the whole bring-up -- entering the client's context and
        running ``initialize()`` -- not a separate allowance for each step.
      sse_read_timeout: Timeout in seconds for reading data from the MCP SSE
        server.
      is_stdio: Whether this is a stdio connection (affects read timeout).
      sampling_callback: Optional callback to handle sampling requests from the
        MCP server.
      sampling_capabilities: Optional capabilities for sampling.
      elicitation_callback: Optional callback to handle elicitation requests
        from the MCP server (``elicitation/create``).
      message_handler: Optional async callback for incoming MCP messages,
        including server notifications. On MCP SDK 1.x it runs inside the
        session's receive loop, so it must not await requests on this
        session; offload follow-up work with ``asyncio.create_task(...)``.
    """
    self._client = client
    self._timeout = timeout
    self._sse_read_timeout = sse_read_timeout
    self._is_stdio = is_stdio
    self._session: ClientSession | None = None
    self._ready_event = asyncio.Event()
    self._close_event = asyncio.Event()
    self._task: asyncio.Task[None] | None = None
    self._task_lock = asyncio.Lock()
    self._sampling_callback = sampling_callback
    self._sampling_capabilities = sampling_capabilities
    self._elicitation_callback = elicitation_callback
    self._message_handler = message_handler

  @property
  def session(self) -> ClientSession | None:
    """Get the managed ClientSession, if available."""
    return self._session

  @property
  def _is_task_alive(self) -> bool:
    """Whether the background session task is currently running.

    Returns True only when the task has been started and has not yet completed.
    Returns False if the task has not been started or has finished.
    """
    return self._task is not None and not self._task.done()

  def _on_task_done(self, task: asyncio.Task[None]) -> None:
    """Retrieves background task exceptions and unblocks readiness waiters."""
    if not task.cancelled():
      task.exception()
    # Unblock waiters even if `_task` was cancelled before `_run()`'s
    # first tick (where `_run()`'s `finally:` never executes).
    self._ready_event.set()
    self._close_event.set()

  async def start(self) -> ClientSession:
    """Start the runner and wait for the session to be ready.

    The wait is bounded by ``timeout``, which covers connecting and
    initializing together. A connect that eats most of the budget therefore
    leaves ``initialize()`` less of it.

    Returns:
        The initialized ClientSession.

    Raises:
        ConnectionError: If session creation fails.
        asyncio.CancelledError: If the calling task is cancelled while waiting.
          The connect task is cancelled and drained for up to
          `_CANCEL_DRAIN_TIMEOUT` before the cancellation propagates. The
          context is left closed, so a later `start()` raises
          `ConnectionError`.
    """
    async with self._task_lock:
      if self._close_event.is_set():
        raise ConnectionError(
            'Failed to create MCP session: session already closed'
        )

      if self._session:
        logger.debug(
            'Session has already been created, returning existing session'
        )
        return self._session

      if not self._task:
        self._task = asyncio.create_task(self._run())
        self._task.add_done_callback(self._on_task_done)

    try:
      if (
          # pylint: disable-next=protected-access
          is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING)
          and self._timeout is not None
      ):
        # `_ready_event` is a plain asyncio.Event, so bounding this wait only
        # cancels a bare future waiter and never crosses an AnyIO cancel
        # scope. The scopes live inside `self._task` and are unwound there,
        # in the task that entered them -- the same thing `close()` does for
        # an abandoned start. `asyncio.timeout` rather than `wait_for`: on
        # Python 3.11, `wait_for` drops a cancel that lands as the wait ends.
        try:
          async with asyncio.timeout(self._timeout):
            await self._ready_event.wait()
        except asyncio.TimeoutError as e:
          self._task.cancel()
          raise ConnectionError(
              'Failed to create MCP session: timed out after'
              f' {self._timeout}s waiting for the session to become ready'
          ) from e
      else:
        await self._ready_event.wait()
    except asyncio.CancelledError:
      # The caller gave up on this start, so nothing will call `close()` for
      # it: an exit stack only registers `__aexit__` once `__aenter__` has
      # returned. Left running, the connect finishes later and holds the
      # connection open with no owner, so stop it here. This assumes one
      # caller per SessionContext: the task is shared, so a concurrent
      # `start()` caller sees the stop as a ConnectionError. The context is
      # marked closed before the drain so a later `start()` cannot return a
      # session the drain is tearing down, and so `_run()` exits at once if
      # it swallows the cancel: on Python 3.11 with the flag off, its
      # `asyncio.wait_for(_connect(...))` can drop the cancel and finish the
      # connect after the drain gives up. `_run()` then leaves `_session`
      # unset on the closed context; the `finally` clears it as a backstop.
      self._close_event.set()
      self._session = None
      try:
        await _cancel_and_drain(self._task)
      finally:
        self._session = None
      raise

    if self._task.cancelled():
      raise ConnectionError('Failed to create MCP session: task cancelled')

    if self._task.done() and self._task.exception():
      raise ConnectionError(
          'Failed to create MCP session:'
          f' {_format_exception(self._task.exception())}'
      ) from self._task.exception()

    # `_run()` leaves `_session` unset once the context is closed, so a start
    # that raced `close()` or a cancel would otherwise return no session.
    if self._close_event.is_set():
      raise ConnectionError(
          'Failed to create MCP session: session already closed'
      )

    # Pre-fix code returned `self._session` here directly (typed as
    # ClientSession even though it could in theory be None). Adding an
    # explicit None check is safer but introduces a new exception path,
    # so we gate it behind the feature flag to keep flag-OFF byte-for-byte
    # compatible with pre-fix behavior.
    if (
        is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING)  # pylint: disable=protected-access
        and self._session is None
    ):
      raise ConnectionError('Failed to create MCP session: unknown error')

    return self._session  # type: ignore[return-value]

  async def _run_guarded(self, coro: Coroutine[Any, Any, _T]) -> _T:
    """Run a coroutine while monitoring the background session task.

    Races the given coroutine against the background task. If the task
    dies first (e.g. transport crash from a non-2xx HTTP response), the
    coroutine is cancelled and the original error is raised immediately
    instead of hanging until a read timeout expires.

    Args:
        coro: The coroutine to run (e.g. session.call_tool(...)).

    Returns:
        The result of the coroutine.

    Raises:
        ConnectionError: If the background task has already died or dies
            during execution, wrapping the original exception.
    """
    if self._task is None:
      coro.close()
      raise ConnectionError('MCP session task has not been started')

    if self._task.done():
      exc = self._task.exception() if not self._task.cancelled() else None
      # Close the coroutine to avoid "was never awaited" warnings.
      coro.close()
      raise ConnectionError(
          f'MCP session task has already terminated: {_format_exception(exc)}'
      ) from exc

    coro_task = asyncio.ensure_future(coro)

    try:
      done, _ = await asyncio.wait(
          [coro_task, self._task],
          return_when=asyncio.FIRST_COMPLETED,
      )
    except BaseException:
      # asyncio.wait does not own what it waits on, so it leaves the call
      # running when this frame is cancelled. The caller's `finally` then
      # releases the session back to the pool while that call is still
      # reading the transport, and the pool is free to evict it underneath.
      await _cancel_and_drain(coro_task)
      raise

    if coro_task in done:
      # If the coroutine itself raised, the exception propagates as-is
      # (not wrapped in ConnectionError). This is intentional so callers
      # can distinguish tool-level errors (McpError) from transport-level
      # crashes (ConnectionError).
      return coro_task.result()

    # The background task finished first, indicating a transport crash.
    # Cancel the in-flight tool call and surface the original error.
    await _cancel_and_drain(coro_task)

    exc = self._task.exception() if not self._task.cancelled() else None
    raise ConnectionError(
        f'MCP session connection lost: {_format_exception(exc)}'
    ) from exc

  async def close(self) -> None:
    """Signal the context task to close and wait for cleanup.

    On caller cancellation (or if the session task does not finish unwinding
    within `_CLOSE_CANCEL_DRAIN_TIMEOUT` after an inner `self._timeout`),
    `self._task` is cancelled and may continue unwinding in the background after
    `close()` exits; the done callback attached in `start()` retrieves any
    background exception.

    Raises:
      asyncio.CancelledError: If the calling task is cancelled while waiting
        for cleanup. Cancellation of `self._task` itself is absorbed.
      BaseException: Propagates any non-`Exception` `BaseException` raised by
        `self._task` if `self._task` finishes before `close()` exits early
        (otherwise the done callback attached in `start()` retrieves it
        silently).
    """
    # Set the close event to signal the task to close.
    # Even if start has not been called, we need to set the close event
    # to signal the task to close right away.
    async with self._task_lock:
      self._close_event.set()

    # If start has not been called, only set the close event and return
    if not self._task:
      return

    if not self._ready_event.is_set():
      self._task.cancel()

    try:
      done, _ = await asyncio.wait([self._task], timeout=self._timeout)
      if not done:
        logger.warning('Failed to close MCP session: task timed out')
        self._task.cancel()
        done, _ = await asyncio.wait(
            [self._task], timeout=_CLOSE_CANCEL_DRAIN_TIMEOUT
        )
        if not done:
          logger.warning(
              'Timed out after %ss waiting for cancelled MCP session task to'
              ' unwind',
              _CLOSE_CANCEL_DRAIN_TIMEOUT,
          )
    except BaseException:
      # Prioritize caller responsiveness over draining teardown; the done
      # callback attached in start() retrieves any background exception.
      self._task.cancel()
      raise
    if done and not self._task.cancelled():
      exc = self._task.exception()
      if isinstance(exc, Exception):
        logger.warning('Failed to close MCP session: %s', exc)
      elif exc is not None:
        raise exc

  async def __aenter__(self) -> ClientSession:
    return await self.start()

  async def __aexit__(
      self,
      exc_type: type[BaseException] | None,
      exc_val: BaseException | None,
      exc_tb: TracebackType | None,
  ) -> None:
    await self.close()

  async def _run(self) -> None:
    """Run the complete session context within a single task."""
    try:
      async with AsyncExitStack() as exit_stack:
        if is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING):  # pylint: disable=protected-access
          # Post-fix: do NOT wrap in asyncio.wait_for. The MCP client uses
          # AnyIO TaskGroup/CancelScope internally, which must be entered
          # and exited in the same task. asyncio.wait_for runs its target
          # in a nested task and can cancel from a different task on
          # timeout, producing "Attempted to exit cancel scope in a
          # different task" errors. The connection-establishment timeout
          # is enforced by `start()`, which bounds its wait on
          # `_ready_event` -- an asyncio.Event, so bounding it never
          # cancels across a cancel scope. (create_session's outer
          # asyncio.wait_for only exists on the flag-off path.)
          transports = await exit_stack.enter_async_context(self._client)
        else:
          # Pre-fix behavior: wrap with asyncio.wait_for so the inner
          # context entry has its own timeout. Callers that depend on
          # this inner timeout firing rely on this path; without it,
          # mocks that delay `__aenter__` cause tests to time out at the
          # test framework limit instead of the configured per-step timeout.
          transports = await asyncio.wait_for(
              exit_stack.enter_async_context(self._client),
              timeout=self._timeout,
          )
        # The streamable http client returns a GetSessionCallback in addition
        # to the read/write MemoryObjectStreams needed to build the
        # ClientSession. We limit to the first two values to be compatible
        # with all clients.
        read_stream, write_stream = transports[:2]
        if self._is_stdio:
          session = await exit_stack.enter_async_context(
              ClientSession(
                  read_stream,
                  write_stream,
                  # MCP SDK 1.x declares a timedelta here and 2.x a float.
                  read_timeout_seconds=_read_timeout(self._timeout),  # type: ignore[arg-type]
                  sampling_callback=self._sampling_callback,
                  sampling_capabilities=self._sampling_capabilities,
                  elicitation_callback=self._elicitation_callback,
                  message_handler=self._message_handler,
                  client_info=_CLIENT_INFO,
              )
          )
        else:
          # For SSE and Streamable HTTP clients, use the sse_read_timeout
          # instead of the connection timeout as the read_timeout for the session.
          session = await exit_stack.enter_async_context(
              ClientSession(
                  read_stream,
                  write_stream,
                  # MCP SDK 1.x declares a timedelta here and 2.x a float.
                  read_timeout_seconds=_read_timeout(self._sse_read_timeout),  # type: ignore[arg-type]
                  sampling_callback=self._sampling_callback,
                  sampling_capabilities=self._sampling_capabilities,
                  elicitation_callback=self._elicitation_callback,
                  message_handler=self._message_handler,
                  client_info=_CLIENT_INFO,
              )
          )
        # pylint: disable-next=protected-access
        if is_feature_enabled(FeatureName._MCP_GRACEFUL_ERROR_HANDLING):
          # Use anyio.fail_after to keep the handshake within the AnyIO
          # cancel scope instead of asyncio.wait_for which runs in a nested
          # task.
          import anyio

          with anyio.fail_after(self._timeout):
            await _connect(session)
        else:
          await asyncio.wait_for(_connect(session), timeout=self._timeout)
        logger.debug('Session has been successfully initialized')

        # A cancelled `start()` may have closed the context while this
        # connect outlived its drain; never expose that session.
        if not self._close_event.is_set():
          self._session = session
        self._ready_event.set()

        # Wait for close signal - the session remains valid while we wait
        await self._close_event.wait()
    except Exception as e:
      logger.warning('Error on session runner task: %s', e)
      raise
    finally:
      self._ready_event.set()
      self._close_event.set()
