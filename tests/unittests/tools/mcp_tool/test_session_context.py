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
from contextlib import AsyncExitStack
from datetime import timedelta
import logging
import time
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.tools.mcp_tool.session_context import _cancel_and_drain
from google.adk.tools.mcp_tool.session_context import _connect
from google.adk.tools.mcp_tool.session_context import _format_exception
from google.adk.tools.mcp_tool.session_context import _read_timeout
from google.adk.tools.mcp_tool.session_context import _warn_probe_unavailable
from google.adk.tools.mcp_tool.session_context import SessionContext
from google.adk.version import __version__
import httpx
from mcp import ClientSession
import pytest


class MockClientSession:
  """Mock ClientSession for testing."""

  def __init__(self, *args, **kwargs):
    self._initialized = False
    self._args = args
    self._kwargs = kwargs

  async def initialize(self):
    """Mock initialize method."""
    self._initialized = True
    return self

  async def __aenter__(self):
    return self

  async def __aexit__(self, exc_type, exc_val, exc_tb):
    return False


class MockClient:
  """Mock MCP client."""

  def __init__(
      self,
      transports=None,
      raise_on_enter=None,
      delay_on_enter=0,
  ):
    self._transports = transports or ('read_stream', 'write_stream')
    self._raise_on_enter = raise_on_enter
    self._delay_on_enter = delay_on_enter
    self._entered = False
    self._exited = False

  async def __aenter__(self):
    if self._delay_on_enter > 0:
      await asyncio.sleep(self._delay_on_enter)
    if self._raise_on_enter:
      raise self._raise_on_enter
    self._entered = True
    return self._transports

  async def __aexit__(self, exc_type, exc_val, exc_tb):
    self._exited = True
    return False


class _SlowExitMockClient(MockClient):
  """Mock MCP client whose __aexit__ waits on release_exit."""

  def __init__(
      self,
      *,
      exit_started: asyncio.Event,
      release_exit: asyncio.Event,
  ):
    super().__init__()
    self._exit_started = exit_started
    self._release_exit = release_exit

  async def __aexit__(self, exc_type, exc_val, exc_tb):
    self._exit_started.set()
    await self._release_exit.wait()
    self._exited = True
    return False


class TestSessionContext:
  """Test suite for SessionContext class."""

  @pytest.mark.asyncio
  async def test_start_success_ready_event_set_and_session_returned(self):
    """Test that start() sets _ready_event and returns session."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Mock ClientSession
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      session = await session_context.start()

      # Verify ready_event was set
      assert session_context._ready_event.is_set()

      # Verify session was returned
      assert session == mock_session
      assert session_context.session == mock_session

      # Verify initialize was called
      assert mock_session._initialized

      # Verify task was created and is still running (waiting for close)
      assert session_context._task is not None
      assert not session_context._task.done()

      # Clean up
      await session_context.close()

  @pytest.mark.asyncio
  async def test_start_raises_connection_error_on_exception(self):
    """Test that start() raises ConnectionError when exception occurs."""
    test_exception = ValueError('Connection failed')
    mock_client = MockClient(raise_on_enter=test_exception)
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with pytest.raises(ConnectionError) as exc_info:
      await session_context.start()

    # Verify ConnectionError message contains original exception
    assert 'Failed to create MCP session' in str(exc_info.value)
    assert 'Connection failed' in str(exc_info.value)

    # Verify ready_event was set (in finally block)
    assert session_context._ready_event.is_set()

  @pytest.mark.asyncio
  async def test_start_raises_connection_error_on_cancelled_error(self):
    """Test that start() raises ConnectionError when CancelledError occurs."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Mock session that will cause cancellation
    mock_session = MockClientSession()

    # Make initialize raise CancelledError
    async def cancelled_initialize():
      raise asyncio.CancelledError('Task cancelled')

    mock_session.initialize = cancelled_initialize

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      # Should raise ConnectionError (not CancelledError directly)
      with pytest.raises(ConnectionError) as exc_info:
        await session_context.start()

      # Verify it's a ConnectionError about cancellation
      assert 'Failed to create MCP session' in str(exc_info.value)
      assert 'task cancelled' in str(exc_info.value)

      # Verify ready_event was set
      assert session_context._ready_event.is_set()

  @pytest.mark.asyncio
  @pytest.mark.parametrize('flag_on', [True, False])
  async def test_start_closes_connection_when_caller_is_cancelled(
      self, flag_on
  ):
    """A start abandoned mid-connect must not leave the connection open."""

    class _YieldingExitClient(MockClient):

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        # Yields so only a drained connect has closed the client by the time
        # the cancellation reaches the caller.
        await asyncio.sleep(0)
        return await super().__aexit__(exc_type, exc_val, exc_tb)

    mock_client = _YieldingExitClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    handshake_started = asyncio.Event()
    release_handshake = asyncio.Event()
    mock_session = MockClientSession()

    async def slow_initialize():
      handshake_started.set()
      await release_handshake.wait()

    mock_session.initialize = slow_initialize

    with (
        temporary_feature_override(
            FeatureName._MCP_GRACEFUL_ERROR_HANDLING, flag_on
        ),
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession'
        ) as mock_session_class,
    ):
      mock_session_class.return_value = mock_session

      caller = asyncio.create_task(session_context.start())
      await handshake_started.wait()
      caller.cancel()
      with pytest.raises(asyncio.CancelledError):
        await caller

      assert mock_client._entered
      assert mock_client._exited
      assert session_context._task.done()
      assert session_context.session is None

  @pytest.mark.asyncio
  @pytest.mark.parametrize('flag_on', [True, False])
  async def test_start_after_cancel_past_ready_raises(self, flag_on):
    """A cancel landing after the session is ready leaves it unusable."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    mock_session = MockClientSession()
    caller = None

    async def initialize_then_cancel_caller():
      # The caller is cancelled in the same step that marks the session
      # ready, so it resumes with `_session` already set.
      caller.cancel()

    mock_session.initialize = initialize_then_cancel_caller

    with (
        temporary_feature_override(
            FeatureName._MCP_GRACEFUL_ERROR_HANDLING, flag_on
        ),
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession'
        ) as mock_session_class,
    ):
      mock_session_class.return_value = mock_session

      caller = asyncio.create_task(session_context.start())
      with pytest.raises(asyncio.CancelledError):
        await caller

      assert mock_client._exited
      assert session_context.session is None
      with pytest.raises(ConnectionError, match='already closed'):
        await session_context.start()

  @pytest.mark.asyncio
  @pytest.mark.parametrize('flag_on', [True, False])
  async def test_start_after_connect_outlives_cancel_drain_raises(
      self, flag_on
  ):
    """A connect that outlives the cancel drain never exposes its session."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    handshake_started = asyncio.Event()
    release_handshake = asyncio.Event()
    mock_session = MockClientSession()

    async def initialize_ignoring_cancel():
      handshake_started.set()
      try:
        await release_handshake.wait()
      except asyncio.CancelledError:
        # Swallows the drain's cancel, as `wait_for` can on Python 3.11.
        await release_handshake.wait()

    mock_session.initialize = initialize_ignoring_cancel

    with (
        temporary_feature_override(
            FeatureName._MCP_GRACEFUL_ERROR_HANDLING, flag_on
        ),
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession'
        ) as mock_session_class,
        patch(
            'google.adk.tools.mcp_tool.session_context._CANCEL_DRAIN_TIMEOUT',
            0.01,
        ),
    ):
      mock_session_class.return_value = mock_session

      caller = asyncio.create_task(session_context.start())
      await handshake_started.wait()
      caller.cancel()
      with pytest.raises(asyncio.CancelledError):
        await caller
      assert not session_context._task.done()

      release_handshake.set()
      await asyncio.wait([session_context._task], timeout=1.0)

      assert session_context._task.done()
      assert mock_client._exited
      assert session_context.session is None
      with pytest.raises(ConnectionError, match='already closed'):
        await session_context.start()

  @pytest.mark.asyncio
  @pytest.mark.parametrize('flag_on', [True, False])
  async def test_start_racing_close_raises(self, flag_on):
    """A start() that races close() raises instead of returning no session."""
    # On Python 3.11, bounded `wait_for` only drops `CancelledError` when its
    # child task is already done and otherwise re-raises even if swallowed;
    # `timeout=None` awaits inline while keeping `start()` on the flag-off path.
    session_context = SessionContext(
        MockClient(),
        timeout=5.0 if flag_on else None,
        sse_read_timeout=None,
    )
    handshake_started = asyncio.Event()
    mock_session = MockClientSession()

    async def initialize_ignoring_cancel():
      handshake_started.set()
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        # Swallows close()'s cancel, as `wait_for` can on Python 3.11.
        pass

    mock_session.initialize = initialize_ignoring_cancel

    with (
        temporary_feature_override(
            FeatureName._MCP_GRACEFUL_ERROR_HANDLING, flag_on
        ),
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession'
        ) as mock_session_class,
    ):
      mock_session_class.return_value = mock_session

      caller = asyncio.create_task(session_context.start())
      await handshake_started.wait()
      await session_context.close()

      with pytest.raises(ConnectionError, match='already closed'):
        await caller

  @pytest.mark.asyncio
  async def test_start_after_close_raises(self):
    """start() on a closed context raises instead of returning its session."""
    session_context = SessionContext(
        MockClient(), timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      await session_context.close()

      with pytest.raises(ConnectionError, match='already closed'):
        await session_context.start()

  @pytest.mark.asyncio
  async def test_close_cleans_up_task(self):
    """Test that close() properly cleans up the task."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Mock ClientSession
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      # Start the session context
      await session_context.start()

      # Verify task is running
      assert session_context._task is not None
      assert not session_context._task.done()

      # Close the session context
      await session_context.close()

      # Wait a bit for cleanup
      await asyncio.sleep(0.1)

      # Verify close_event was set
      assert session_context._close_event.is_set()

      # Verify task completed (may take a moment)
      # The task should finish after close_event is set
      assert session_context._task.done()

  @pytest.mark.asyncio
  async def test_session_exception_does_not_break_event_loop(self):
    """Test that session exceptions don't break the event loop."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Mock ClientSession that raises exception during use
    mock_session = MockClientSession()

    async def failing_operation():
      raise RuntimeError('Session operation failed')

    mock_session.failing_operation = failing_operation

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      # Start the session context
      session = await session_context.start()

      # Use session and trigger exception
      with pytest.raises(RuntimeError, match='Session operation failed'):
        await session.failing_operation()

      # Close the session context - should not break event loop
      await session_context.close()

      # Verify event loop is still healthy by running another task
      result = await asyncio.sleep(0.01)
      assert result is None

  @pytest.mark.asyncio
  async def test_async_context_manager(self):
    """Test using SessionContext as async context manager."""
    mock_client = MockClient()
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      async with SessionContext(
          mock_client, timeout=5.0, sse_read_timeout=None
      ) as session:
        assert session == mock_session
        # Verify initialize was called by checking _initialized flag
        assert session._initialized

  @pytest.mark.asyncio
  async def test_timeout_during_connection(self):
    """Test timeout during client connection."""
    # Client that takes longer than timeout
    mock_client = MockClient(delay_on_enter=10.0)
    session_context = SessionContext(
        mock_client, timeout=0.1, sse_read_timeout=None
    )

    started = time.monotonic()
    with pytest.raises(ConnectionError) as exc_info:
      await session_context.start()
    elapsed = time.monotonic() - started

    assert 'Failed to create MCP session' in str(exc_info.value)
    assert elapsed < 1.0, f'start() took {elapsed:.1f}s; timeout was 0.1s'

  @pytest.mark.asyncio
  async def test_timeout_during_initialization(self):
    """Test timeout during session initialization."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=0.1, sse_read_timeout=None
    )

    # Mock ClientSession with slow initialize
    mock_session = MockClientSession()

    async def slow_initialize():
      await asyncio.sleep(1.0)
      return mock_session

    mock_session.initialize = slow_initialize

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      with pytest.raises(ConnectionError) as exc_info:
        await session_context.start()

      assert 'Failed to create MCP session' in str(exc_info.value)

  @pytest.mark.asyncio
  async def test_timeout_during_initialization_with_flag_on(self):
    """Test timeout during session initialization with flag ON.

    Verifies that session initialization uses `anyio.fail_after` under the
    graceful error handling feature flag.
    """
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=0.1, sse_read_timeout=None
    )

    # Mock ClientSession with slow initialize
    mock_session = MockClientSession()

    async def slow_initialize():
      await asyncio.sleep(1.0)
      return mock_session

    mock_session.initialize = slow_initialize

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      with temporary_feature_override(
          FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
      ):
        with pytest.raises(ConnectionError) as exc_info:
          await session_context.start()

      assert 'Failed to create MCP session' in str(exc_info.value)

  @pytest.mark.asyncio
  async def test_timeout_during_initialization_with_flag_off(self):
    """Test timeout during session initialization with flag OFF.

    Verifies that session initialization falls back to `asyncio.wait_for`
    when graceful error handling is disabled.
    """
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=0.1, sse_read_timeout=None
    )

    # Mock ClientSession with slow initialize
    mock_session = MockClientSession()

    async def slow_initialize():
      await asyncio.sleep(1.0)
      return mock_session

    mock_session.initialize = slow_initialize

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      with temporary_feature_override(
          FeatureName._MCP_GRACEFUL_ERROR_HANDLING, False
      ):
        with pytest.raises(ConnectionError) as exc_info:
          await session_context.start()

      assert 'Failed to create MCP session' in str(exc_info.value)

  @pytest.mark.asyncio
  async def test_uses_anyio_fail_after_when_flag_on(self):
    """Test that session initialization structurally uses anyio.fail_after.

    Asserts that the session runner enters `anyio.fail_after` context
    with the timeout limit when graceful error handling is enabled.
    """
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=2.5, sse_read_timeout=None
    )
    mock_session = MockClientSession()

    with (
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession'
        ) as mock_session_class,
        patch('anyio.fail_after') as mock_fail_after,
    ):
      mock_session_class.return_value = mock_session
      # Configure mock_fail_after synchronous context manager to do nothing
      mock_fail_after.return_value.__enter__ = Mock()
      mock_fail_after.return_value.__exit__ = Mock(return_value=False)

      with temporary_feature_override(
          FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
      ):
        await session_context.start()

        # Verify anyio.fail_after was called with the correct timeout
        mock_fail_after.assert_called_once_with(2.5)

      await session_context.close()

  @pytest.mark.asyncio
  async def test_stdio_client_with_read_timeout(self):
    """Test stdio client includes read_timeout_seconds parameter."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None, is_stdio=True
    )

    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      await session_context.start()

      # _read_timeout, not a literal: TestReadTimeout owns the concrete type.
      call_args = mock_session_class.call_args
      assert 'read_timeout_seconds' in call_args.kwargs
      assert call_args.kwargs['read_timeout_seconds'] == _read_timeout(5.0)

      await session_context.close()

  @pytest.mark.asyncio
  async def test_extra_transport_values_are_ignored(self):
    """Extra transport values are ignored.

    The streamable HTTP client yields a session-id callback after the read
    and write streams, so the session takes only the first two values.
    """
    mock_client = MockClient(
        transports=('read_stream', 'write_stream', 'get_session_id')
    )
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None, is_stdio=False
    )

    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      session = await session_context.start()

      assert session == mock_session
      assert mock_session_class.call_args.args == (
          'read_stream',
          'write_stream',
      )

      await session_context.close()

  @pytest.mark.asyncio
  async def test_non_stdio_client_without_read_timeout(self):
    """Test non-stdio client does not include read_timeout_seconds."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None, is_stdio=False
    )

    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      await session_context.start()

      # Verify ClientSession was called with read_timeout_seconds=None for non-stdio
      # when sse_read_timeout is None
      call_args = mock_session_class.call_args
      assert 'read_timeout_seconds' in call_args.kwargs
      assert call_args.kwargs['read_timeout_seconds'] is None

      await session_context.close()

  @pytest.mark.asyncio
  async def test_sse_read_timeout_passed_to_client_session(self):
    """Test that sse_read_timeout is passed to ClientSession for non-stdio."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=300.0, is_stdio=False
    )

    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      await session_context.start()

      # _read_timeout again, for the same reason.
      call_args = mock_session_class.call_args
      assert 'read_timeout_seconds' in call_args.kwargs
      assert call_args.kwargs['read_timeout_seconds'] == _read_timeout(300.0)

      await session_context.close()

  @pytest.mark.asyncio
  async def test_close_multiple_times(self):
    """Test that close() can be called multiple times safely."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      await session_context.start()

      # Close multiple times
      await session_context.close()
      await session_context.close()
      await session_context.close()

      # Should not raise exception
      assert session_context._close_event.is_set()

  @pytest.mark.asyncio
  async def test_close_before_start(self):
    """Test that close() works even if start() was never called."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Close before starting should not raise
    await session_context.close()

    assert session_context._close_event.is_set()

  @pytest.mark.asyncio
  async def test_close_before_start_ends(self):
    """Test that close() before start() ends the task."""
    # Client has enough time to delay the start task
    mock_client = MockClient(delay_on_enter=10.0)
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    start_task = asyncio.create_task(session_context.start())
    await asyncio.sleep(0.1)
    assert not start_task.done()

    # Call close before start() ends the task
    await session_context.close()
    await asyncio.sleep(0.1)

    assert start_task.done()
    assert isinstance(
        start_task.exception(), ConnectionError
    ) and 'task cancelled' in str(start_task.exception())

  @pytest.mark.asyncio
  @pytest.mark.parametrize('graceful_flag', [False, True])
  async def test_close_before_runner_first_tick_unblocks_start(
      self, graceful_flag: bool
  ):
    """Closing before _run() starts unblocks start() immediately."""

    class _TrackingMockClient(MockClient):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.enter_started = False

      async def __aenter__(self):
        self.enter_started = True
        return await super().__aenter__()

    mock_client = _TrackingMockClient(delay_on_enter=10.0)
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, graceful_flag  # pylint: disable=protected-access
    ):
      start_task = asyncio.create_task(session_context.start())
      close_task = asyncio.create_task(session_context.close())
      try:
        await close_task
        with pytest.raises(ConnectionError, match='task cancelled'):
          await asyncio.wait_for(start_task, timeout=1.0)
      finally:
        if not start_task.done():
          start_task.cancel()
          await asyncio.gather(start_task, return_exceptions=True)

      assert not mock_client.enter_started

  @pytest.mark.asyncio
  async def test_external_task_cancel_before_first_tick_marks_session_closed(
      self,
  ):
    """Cancelling _task directly before first tick closes the session."""

    class _TrackingMockClient(MockClient):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.enter_started = False

      async def __aenter__(self):
        self.enter_started = True
        return await super().__aenter__()

    mock_client = _TrackingMockClient(delay_on_enter=10.0)
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    async def _cancel_runner_task() -> None:
      task = session_context._task  # pylint: disable=protected-access
      assert task is not None
      task.cancel()

    start_task = asyncio.create_task(session_context.start())
    cancel_task = asyncio.create_task(_cancel_runner_task())
    try:
      await cancel_task
      with pytest.raises(ConnectionError, match='task cancelled'):
        await asyncio.wait_for(start_task, timeout=1.0)
    finally:
      if not start_task.done():
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)

    assert not mock_client.enter_started
    with pytest.raises(ConnectionError, match='session already closed'):
      await session_context.start()

  @pytest.mark.asyncio
  async def test_close_before_start_called(self):
    """Test that close() before start() called sets the close event."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Call close() before start() called
    await session_context.close()
    await asyncio.sleep(0.1)

    assert session_context._task is None
    assert session_context._close_event.is_set()

    with pytest.raises(ConnectionError) as exc_info:
      await session_context.start()

    assert 'session already closed' in str(exc_info.value)
    assert session_context._task is None

  @pytest.mark.asyncio
  async def test_session_property(self):
    """Test that session property returns the managed session."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Initially None
    assert session_context.session is None

    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session

      await session_context.start()

      # Should return the session
      assert session_context.session == mock_session

      await session_context.close()

  @pytest.mark.asyncio
  async def test_client_cleanup_on_exception(self):
    """Test that client is properly cleaned up even when exception occurs."""
    test_exception = RuntimeError('Test error')
    mock_client = MockClient(raise_on_enter=test_exception)
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with pytest.raises(ConnectionError):
      await session_context.start()

    # Wait a bit for cleanup
    await asyncio.sleep(0.1)

    # Verify task completed
    assert session_context._task.done()

  @pytest.mark.asyncio
  async def test_close_handles_cancelled_error(self):
    """Test that close() handles CancelledError gracefully."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    mock_session = MockClientSession()

    with (
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession'
        ) as mock_session_class,
        patch(
            'google.adk.tools.mcp_tool.session_context.logger'
        ) as mock_logger,
    ):
      mock_session_class.return_value = mock_session

      await session_context.start()

      # Cancel the task
      if session_context._task:
        session_context._task.cancel()

      # Close should handle CancelledError gracefully
      await session_context.close()

      # Should not raise exception
      assert session_context._close_event.is_set()

      # Verify no warning logs were generated
      mock_logger.warning.assert_not_called()

  @pytest.mark.asyncio
  async def test_close_propagates_caller_cancellation(self):
    """Test that close() propagates cancellation of the calling task."""
    exit_started = asyncio.Event()
    release_exit = asyncio.Event()
    mock_client = _SlowExitMockClient(
        exit_started=exit_started, release_exit=release_exit
    )
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session
      await session_context.start()

      close_task = asyncio.create_task(session_context.close())
      await asyncio.wait_for(exit_started.wait(), timeout=2.0)

      close_task.cancel()
      with pytest.raises(asyncio.CancelledError):
        await close_task

      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None
      await asyncio.wait_for(
          asyncio.gather(session_task, return_exceptions=True),
          timeout=2.0,
      )
      assert session_task.cancelled()

  @pytest.mark.asyncio
  async def test_close_absorbs_inner_task_cancel_while_unwinding_cancel(self):
    """Test that close() in finally absorbs pre-cancelled inner task."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    mock_session = MockClientSession()
    post_close_ran = False

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      entered = asyncio.Event()

      async def _run_and_close_in_finally():
        nonlocal post_close_ran
        try:
          entered.set()
          await asyncio.sleep(10)
        finally:
          session_task.cancel()
          await session_context.close()
          post_close_ran = True

      outer_task = asyncio.create_task(_run_and_close_in_finally())
      await asyncio.wait_for(entered.wait(), timeout=2.0)
      outer_task.cancel()

      with pytest.raises(asyncio.CancelledError):
        await outer_task

      assert post_close_ran
      assert session_task.cancelled()

  @pytest.mark.asyncio
  async def test_close_propagates_second_caller_cancel_while_unwinding_cancel(
      self,
  ):
    """Test that a second caller cancel during finally propagates out."""
    exit_started = asyncio.Event()
    release_exit = asyncio.Event()
    entered = asyncio.Event()
    post_close_ran = False
    mock_client = _SlowExitMockClient(
        exit_started=exit_started, release_exit=release_exit
    )
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      async def _run_and_close_in_finally():
        nonlocal post_close_ran
        try:
          entered.set()
          await asyncio.sleep(10)
        finally:
          await session_context.close()
          post_close_ran = True

      outer_task = asyncio.create_task(_run_and_close_in_finally())
      await asyncio.wait_for(entered.wait(), timeout=2.0)
      outer_task.cancel()
      await asyncio.wait_for(exit_started.wait(), timeout=2.0)

      # Second cancellation while unwinding the first (`cancelling()` 1 -> 2).
      outer_task.cancel()
      with pytest.raises(asyncio.CancelledError):
        await outer_task

      assert not post_close_ran
      await asyncio.wait_for(
          asyncio.gather(session_task, return_exceptions=True),
          timeout=2.0,
      )
      assert session_task.cancelled()

  @pytest.mark.asyncio
  async def test_close_propagates_timeout_cancellation_from_caller(self):
    """Test that outer asyncio.wait_for timeout is not swallowed by close()."""
    exit_started = asyncio.Event()
    release_exit = asyncio.Event()
    mock_client = _SlowExitMockClient(
        exit_started=exit_started, release_exit=release_exit
    )
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session
      await session_context.start()

      with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(session_context.close(), timeout=0.05)

      assert exit_started.is_set()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None
      await asyncio.wait_for(
          asyncio.gather(session_task, return_exceptions=True),
          timeout=2.0,
      )
      assert session_task.cancelled()

  @pytest.mark.asyncio
  async def test_close_propagates_synchronously_queued_caller_cancellation(
      self,
  ):
    """Test that a cancel queued synchronously before close() propagates."""
    exit_started = asyncio.Event()
    release_exit = asyncio.Event()
    mock_client = _SlowExitMockClient(
        exit_started=exit_started, release_exit=release_exit
    )
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      async def _queue_cancel_then_close():
        curr = asyncio.current_task()
        assert curr is not None
        curr.cancel()
        await session_context.close()

      caller_task = asyncio.create_task(_queue_cancel_then_close())
      with pytest.raises(asyncio.CancelledError):
        await caller_task

      await asyncio.wait_for(
          asyncio.gather(session_task, return_exceptions=True),
          timeout=2.0,
      )
      assert session_task.cancelled()

  @pytest.mark.asyncio
  async def test_close_propagates_timeout_when_client_exit_stalls_on_cancel(
      self,
  ):
    """Test that close() returns promptly when __aexit__ ignores cancel."""
    exit_started = asyncio.Event()
    cancel_seen = asyncio.Event()
    release_exit = asyncio.Event()

    class StubbornExitMockClient(MockClient):
      """Mock client whose __aexit__ absorbs CancelledError briefly."""

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        exit_started.set()
        try:
          await release_exit.wait()
        except asyncio.CancelledError:
          cancel_seen.set()
          try:
            await asyncio.wait_for(release_exit.wait(), timeout=1.0)
          except asyncio.TimeoutError:
            pass
        self._exited = True
        return False

    mock_client = StubbornExitMockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )
    mock_session = MockClientSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = mock_session
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      try:
        with pytest.raises(asyncio.TimeoutError):
          await asyncio.wait_for(session_context.close(), timeout=0.05)

        assert exit_started.is_set()
        await asyncio.wait_for(cancel_seen.wait(), timeout=2.0)
        assert not session_task.done()
        assert not mock_client._exited  # pylint: disable=protected-access
      finally:
        release_exit.set()
        await asyncio.wait_for(
            asyncio.gather(session_task, return_exceptions=True),
            timeout=2.0,
        )

  @pytest.mark.asyncio
  async def test_close_propagates_base_exception_from_session_task(self):
    """Test that non-Exception BaseExceptions from _task propagate out."""

    class _CustomBaseError(BaseException):
      """Custom BaseException subclass for propagation check."""

    class BaseErrorMockSession(MockClientSession):
      """Mock session whose __aexit__ raises _CustomBaseError."""

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        raise _CustomBaseError('fatal')

    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = BaseErrorMockSession()
      await session_context.start()

      with pytest.raises(_CustomBaseError, match='fatal'):
        await session_context.close()

  @pytest.mark.asyncio
  async def test_close_inner_timeout_logs_warning_and_cancels_session_task(
      self, caplog
  ):
    """Test that inner close timeout logs a warning and cancels _task."""
    exit_started = asyncio.Event()
    release_exit = asyncio.Event()
    mock_client = _SlowExitMockClient(
        exit_started=exit_started, release_exit=release_exit
    )
    session_context = SessionContext(
        mock_client, timeout=0.05, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      try:
        with caplog.at_level('WARNING'):
          result = await session_context.close()

        assert result is None
        assert exit_started.is_set()
        assert 'Failed to close MCP session: task timed out' in caplog.text
        assert session_task.done()
        assert session_task.cancelled()
      finally:
        release_exit.set()

  @pytest.mark.asyncio
  async def test_close_inner_timeout_logs_exception_during_cancel_unwind(
      self, caplog
  ):
    """Test that inner-timeout drain logs an Exception raised during unwind."""
    release_exit = asyncio.Event()

    class RaisingOnCancelMockClient(MockClient):
      """Mock client whose __aexit__ raises RuntimeError when cancelled."""

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
          await release_exit.wait()
        except asyncio.CancelledError:
          raise RuntimeError('unwind boom') from None
        return False

    mock_client = RaisingOnCancelMockClient()
    session_context = SessionContext(
        mock_client, timeout=0.05, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      try:
        with caplog.at_level('WARNING'):
          result = await session_context.close()

        assert result is None
        assert session_task.done()
        assert 'Failed to close MCP session: task timed out' in caplog.text
        assert 'Failed to close MCP session: unwind boom' in caplog.text
      finally:
        release_exit.set()

  @pytest.mark.asyncio
  async def test_close_inner_timeout_returns_when_cancel_drain_times_out(
      self, caplog
  ):
    """Test that inner-timeout drain expiration logs a warning and returns."""
    exit_started = asyncio.Event()
    cancel_seen = asyncio.Event()
    release_exit = asyncio.Event()

    class StubbornDrainMockClient(MockClient):
      """Mock client whose __aexit__ suppresses cancel until released."""

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        exit_started.set()
        try:
          await release_exit.wait()
        except asyncio.CancelledError:
          cancel_seen.set()
          await release_exit.wait()
        self._exited = True
        return False

    mock_client = StubbornDrainMockClient()
    session_context = SessionContext(
        mock_client, timeout=0.05, sse_read_timeout=None
    )

    with (
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession',
            return_value=MockClientSession(),
        ),
        patch(
            'google.adk.tools.mcp_tool.session_context.'
            '_CLOSE_CANCEL_DRAIN_TIMEOUT',
            0.05,
        ),
    ):
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      try:
        with caplog.at_level('WARNING'):
          assert (
              await asyncio.wait_for(session_context.close(), timeout=2.0)
              is None
          )
        assert exit_started.is_set()
        assert cancel_seen.is_set()
        assert 'Failed to close MCP session: task timed out' in caplog.text
        assert (
            'Timed out after 0.05s waiting for cancelled MCP session task to'
            ' unwind'
            in caplog.text
        )
        assert not session_task.done()
      finally:
        release_exit.set()
        await asyncio.wait_for(
            asyncio.gather(session_task, return_exceptions=True),
            timeout=2.0,
        )

  @pytest.mark.asyncio
  async def test_close_caller_base_exception_cancels_session_task(self):
    """Test that caller-side non-Exception BaseException cancels _task."""

    class _CallerBaseError(BaseException):
      """Custom BaseException subclass thrown into a suspended close()."""

    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      session_task = session_context._task  # pylint: disable=protected-access
      assert session_task is not None

      coro = session_context.close()
      try:
        # Advance close() until it suspends inside asyncio.wait().
        coro.send(None)
        with pytest.raises(_CallerBaseError, match='caller fatal'):
          coro.throw(_CallerBaseError('caller fatal'))

        assert session_task.cancelling() > 0 or session_task.cancelled()
      finally:
        coro.close()
        session_task.cancel()
        await asyncio.wait_for(
            asyncio.gather(session_task, return_exceptions=True),
            timeout=2.0,
        )

  @pytest.mark.asyncio
  async def test_close_handles_exception_during_cleanup(self, caplog):
    """Test that close() handles exceptions during cleanup gracefully."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    # Create a mock session that raises during exit
    class FailingMockSession(MockClientSession):

      async def __aexit__(self, exc_type, exc_val, exc_tb):
        raise RuntimeError('Cleanup failed')

    failing_session = FailingMockSession()

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = failing_session

      await session_context.start()

      # Close should handle the exception gracefully and log a warning
      with caplog.at_level(logging.WARNING):
        await session_context.close()

      # Should not raise exception
      assert session_context._close_event.is_set()
      assert 'Failed to close MCP session: Cleanup failed' in caplog.text

  @pytest.mark.asyncio
  async def test_passes_elicitation_callback_to_client_session(self):
    """Elicitation callback is forwarded to ClientSession."""

    async def elicitation_callback(context, params):
      del context, params
      return {'action': 'decline'}

    mock_client = MockClient()
    context = SessionContext(
        client=mock_client,
        timeout=5.0,
        sse_read_timeout=None,
        elicitation_callback=elicitation_callback,
    )
    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession',
        autospec=True,
    ) as mock_client_session_class:
      mock_client_session = mock_client_session_class.return_value
      mock_client_session.initialize = AsyncMock()
      mock_client_session.send_ping = AsyncMock()
      async with context:
        pass
      _, kwargs = mock_client_session_class.call_args
      assert kwargs['elicitation_callback'] is elicitation_callback

  @pytest.mark.asyncio
  @pytest.mark.parametrize('is_stdio', [False, True])
  async def test_names_adk_in_client_info(self, is_stdio):
    """ADK identifies itself rather than leaving the SDK's `mcp` default."""
    context = SessionContext(
        client=MockClient(),
        timeout=5.0,
        sse_read_timeout=None,
        is_stdio=is_stdio,
    )
    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession',
        autospec=True,
    ) as mock_client_session_class:
      mock_client_session = mock_client_session_class.return_value
      mock_client_session.initialize = AsyncMock()
      async with context:
        pass
      _, kwargs = mock_client_session_class.call_args
      assert kwargs['client_info'].name == 'google-adk'
      assert kwargs['client_info'].version == __version__


class TestConnect:
  """Tests for `_connect`."""

  @pytest.fixture(autouse=True)
  def _reset_probe_warning(self):
    _warn_probe_unavailable.cache_clear()

  @pytest.mark.asyncio
  async def test_uses_handshake_by_default(self):
    """Uses `initialize` when the flag is off."""
    session = Mock()
    session.initialize = AsyncMock()
    probe = AsyncMock()

    with patch(
        'google.adk.tools.mcp_tool.session_context.negotiate_auto', probe
    ):
      await _connect(session)

    session.initialize.assert_awaited_once()
    probe.assert_not_awaited()

  @pytest.mark.asyncio
  async def test_probes_when_enabled(self):
    """Uses `negotiate_auto` when the flag is on."""
    session = Mock()
    session.initialize = AsyncMock()
    probe = AsyncMock()

    with (
        patch(
            'google.adk.tools.mcp_tool.session_context.negotiate_auto', probe
        ),
        temporary_feature_override(FeatureName._MCP_MODERN_PROTOCOL, True),
    ):
      await _connect(session)

    probe.assert_awaited_once_with(session)
    session.initialize.assert_not_awaited()

  @pytest.mark.asyncio
  async def test_falls_back_when_probe_unavailable(self, caplog):
    """Falls back to `initialize` and warns once if the SDK lacks the probe."""
    session = Mock()
    session.initialize = AsyncMock()

    with (
        patch('google.adk.tools.mcp_tool.session_context.negotiate_auto', None),
        temporary_feature_override(FeatureName._MCP_MODERN_PROTOCOL, True),
        caplog.at_level(logging.WARNING),
    ):
      await _connect(session)
      await _connect(session)

    assert session.initialize.await_count == 2
    assert caplog.text.count('no era probe') == 1

  @pytest.mark.asyncio
  async def test_no_probe_warning_when_disabled(self, caplog):
    """No warning about a missing probe when the flag is off."""
    session = Mock()
    session.initialize = AsyncMock()

    with (
        patch('google.adk.tools.mcp_tool.session_context.negotiate_auto', None),
        caplog.at_level(logging.WARNING),
    ):
      await _connect(session)

    session.initialize.assert_awaited_once()
    assert 'no era probe' not in caplog.text


class TestSessionContextIsTaskAlive:
  """Tests for the SessionContext._is_task_alive property."""

  def test_is_task_alive_false_before_start(self):
    """Before start(), there is no task and the property returns False."""
    session_context = SessionContext(
        MockClient(), timeout=5.0, sse_read_timeout=None
    )
    assert session_context._is_task_alive is False

  @pytest.mark.asyncio
  async def test_is_task_alive_true_while_session_running(self):
    """After start(), the background task is alive until close()."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      try:
        assert session_context._is_task_alive is True
      finally:
        await session_context.close()

      assert session_context._is_task_alive is False


class TestSessionContextRunGuarded:
  """Tests for SessionContext._run_guarded.

  This is the heart of the 5-minute-hang fix: the method races a
  coroutine against the background session task and surfaces transport
  crashes immediately.
  """

  @pytest.mark.asyncio
  async def test_run_guarded_raises_when_task_not_started(self):
    """If start() was never called, _run_guarded refuses to run the coro."""
    session_context = SessionContext(
        MockClient(), timeout=5.0, sse_read_timeout=None
    )

    async def coro():
      return 'should never run'

    with pytest.raises(ConnectionError, match='task has not been started'):
      await session_context._run_guarded(coro())

  @pytest.mark.asyncio
  async def test_run_guarded_returns_result_on_success(self):
    """When the coroutine completes first, its result is returned."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      try:

        async def coro():
          return 'expected_result'

        result = await session_context._run_guarded(coro())
        assert result == 'expected_result'
      finally:
        await session_context.close()

  @pytest.mark.asyncio
  async def test_run_guarded_propagates_coro_exception(self):
    """A coroutine-level exception propagates as-is (not wrapped).

    This is intentional: callers (McpTool) need to distinguish a
    tool-level failure (McpError) from a transport-level failure
    (ConnectionError).
    """
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      try:

        async def coro():
          raise ValueError('tool error')

        with pytest.raises(ValueError, match='tool error'):
          await session_context._run_guarded(coro())
      finally:
        await session_context.close()

  @pytest.mark.asyncio
  async def test_run_guarded_raises_when_task_died_before_call(self):
    """If the background task already died, surface ConnectionError immediately."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()
      # Simulate a transport crash by closing the session.
      await session_context.close()

      async def coro():
        return 'should not run'

      with pytest.raises(ConnectionError, match='already terminated'):
        await session_context._run_guarded(coro())

  @pytest.mark.asyncio
  async def test_run_guarded_cancels_coro_when_task_dies_first(self):
    """If the background task dies mid-flight, cancel the coro and raise.

    This is the regression test for the 5-minute hang: when the MCP
    transport crashes (e.g. AGW returns 403), the background task ends
    quickly, and the in-flight call must be cancelled rather than
    waiting for sse_read_timeout.
    """
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()

      coro_started = asyncio.Event()
      coro_was_cancelled = False

      async def slow_coro():
        nonlocal coro_was_cancelled
        coro_started.set()
        try:
          # Pretend we're awaiting a 5-minute SSE read.
          await asyncio.sleep(300)
          return 'should never reach here'
        except asyncio.CancelledError:
          coro_was_cancelled = True
          raise

      async def kill_background_task():
        await coro_started.wait()
        # Simulate a transport crash by closing the session, which ends
        # the background task quickly.
        await session_context.close()

      killer = asyncio.create_task(kill_background_task())

      try:
        with pytest.raises(ConnectionError, match='connection lost'):
          await session_context._run_guarded(slow_coro())

        assert coro_was_cancelled is True
      finally:
        await killer

  @pytest.mark.asyncio
  async def test_run_guarded_cancels_coro_when_caller_is_cancelled(self):
    """Cancelling the caller also cancels the in-flight tool call.

    asyncio.wait does not own the futures it waits on, so a cancelled
    caller would leave the call running against a session that
    McpTool._run_async_impl has already released back to the pool.
    """
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      await session_context.start()

      coro_started = asyncio.Event()
      coro_was_cancelled = False

      async def slow_coro():
        nonlocal coro_was_cancelled
        coro_started.set()
        try:
          await asyncio.sleep(300)
          return 'should never reach here'
        except asyncio.CancelledError:
          coro_was_cancelled = True
          raise

      caller = asyncio.create_task(session_context._run_guarded(slow_coro()))
      await coro_started.wait()
      caller.cancel()

      with pytest.raises(asyncio.CancelledError):
        await caller

      assert coro_was_cancelled is True

  @pytest.mark.asyncio
  async def test_cancel_and_drain_bounds_wait_when_task_does_not_unwind(
      self, caplog: pytest.LogCaptureFixture
  ):
    """If a task does not unwind promptly, drain gives up after the timeout bound."""
    coro_started = asyncio.Event()

    async def stubborn_coro():
      coro_started.set()
      try:
        await asyncio.sleep(300)
      except asyncio.CancelledError:
        # Deliberately ignore prompt unwinding
        await asyncio.sleep(300)

    task = asyncio.create_task(stubborn_coro())
    await coro_started.wait()

    start = time.monotonic()
    with caplog.at_level(logging.WARNING, logger='google_adk'):
      await _cancel_and_drain(task, timeout=0.05)
    elapsed = time.monotonic() - start

    assert elapsed < 1.0
    assert not task.done()
    assert (
        'Timed out after 0.05s waiting for cancelled task to unwind'
        in caplog.text
    )

    # Clean up stubborn task
    task.cancel()
    try:
      await task
    except asyncio.CancelledError:
      pass

  @pytest.mark.asyncio
  async def test_cancel_and_drain_attaches_done_callback_on_timeout(self):
    """When drain times out, a done callback is attached to retrieve later exceptions."""
    coro_started = asyncio.Event()
    task_done = asyncio.Event()

    async def stubborn_failing_coro():
      coro_started.set()
      try:
        await asyncio.sleep(300)
      except asyncio.CancelledError:
        try:
          await asyncio.sleep(0.02)
          raise RuntimeError('belated failure')
        finally:
          task_done.set()

    task = asyncio.create_task(stubborn_failing_coro())
    await coro_started.wait()

    with patch.object(
        task, 'add_done_callback', wraps=task.add_done_callback
    ) as mock_add_callback:
      await _cancel_and_drain(task, timeout=0.005)
      callbacks = [call.args[0] for call in mock_add_callback.call_args_list]
      assert any(cb.__name__ == '<lambda>' for cb in callbacks)

    await task_done.wait()
    assert task.done()
    assert isinstance(task.exception(), RuntimeError)

  @pytest.mark.asyncio
  async def test_cancel_and_drain_bounds_wait_when_timeout_is_zero(self):
    """If timeout is zero, drain polls completion immediately without awaiting unbounded."""
    coro_started = asyncio.Event()

    async def stubborn_coro():
      coro_started.set()
      try:
        await asyncio.sleep(300)
      except asyncio.CancelledError:
        await asyncio.sleep(300)

    task = asyncio.create_task(stubborn_coro())
    await coro_started.wait()

    drain_task = asyncio.create_task(_cancel_and_drain(task, timeout=0.0))
    await asyncio.sleep(0.05)
    try:
      assert drain_task.done(), (
          'drain with timeout=0.0 hung on stubborn task instead of returning'
          ' immediately'
      )
    finally:
      drain_task.cancel()
      task.cancel()
      await asyncio.gather(drain_task, task, return_exceptions=True)

  @pytest.mark.asyncio
  async def test_run_guarded_unwinds_when_caller_cancelled_even_if_coro_hangs(
      self,
  ):
    """Caller cancellation unwinds promptly even if the coro does not unwind."""
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with (
        patch(
            'google.adk.tools.mcp_tool.session_context.ClientSession'
        ) as mock_session_class,
        patch(
            'google.adk.tools.mcp_tool.session_context._CANCEL_DRAIN_TIMEOUT',
            0.05,
        ),
    ):
      mock_session_class.return_value = MockClientSession()
      await session_context.start()

      coro_started = asyncio.Event()

      async def stubborn_coro():
        coro_started.set()
        try:
          await asyncio.sleep(300)
        except asyncio.CancelledError:
          await asyncio.sleep(300)

      caller = asyncio.create_task(
          session_context._run_guarded(stubborn_coro())
      )
      await coro_started.wait()

      start = time.monotonic()
      caller.cancel()

      with pytest.raises(asyncio.CancelledError):
        await caller
      elapsed = time.monotonic() - start

      assert elapsed < 1.0

  @pytest.mark.asyncio
  async def test_cancel_and_drain_propagates_cancellation_to_caller(self):
    """Cancelling the task executing _cancel_and_drain must raise CancelledError."""
    coro_started = asyncio.Event()

    async def stubborn_coro():
      coro_started.set()
      try:
        await asyncio.sleep(300)
      except asyncio.CancelledError:
        await asyncio.sleep(300)

    task = asyncio.create_task(stubborn_coro())
    await coro_started.wait()

    drain_caller = asyncio.create_task(_cancel_and_drain(task, timeout=5.0))
    await asyncio.sleep(0.01)
    drain_caller.cancel()

    try:
      with pytest.raises(asyncio.CancelledError):
        await drain_caller
    finally:
      task.cancel()
      try:
        await task
      except asyncio.CancelledError:
        pass


class TestSessionContextFlagOffPreservesPreFixBehavior:
  """Pin down that flag=OFF reproduces pre-fix behavior exactly.

  These tests guard against accidental changes leaking into the flag=OFF
  path, which is the default. An earlier unconditional version of this
  fix caused existing callers to hit a 3-minute hang because behavior
  changes were applied to the default path. We must keep flag=OFF
  byte-for-byte equivalent to pre-fix.
  """

  @pytest.mark.asyncio
  async def test_inner_wait_for_is_used_when_flag_off(self):
    """The inner asyncio.wait_for around enter_async_context must run.

    Pre-fix code wrapped client entry in `asyncio.wait_for(..., timeout)`.
    Callers that depend on that inner timeout firing for hanging mocks
    rely on this behavior. With the flag OFF we must restore it.
    """
    delayed_client = MockClient(delay_on_enter=10.0)
    session_context = SessionContext(
        delayed_client, timeout=0.2, sse_read_timeout=None
    )

    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, False
    ):
      with pytest.raises(ConnectionError):
        # The inner wait_for should fire at ~timeout=0.2s, surfacing as
        # ConnectionError from start(). If the inner wait_for is missing
        # (the AnyIO fix being applied unconditionally), this test would
        # block until the OUTER timeout cancels - which doesn't exist
        # here because we're calling start() directly.
        await asyncio.wait_for(session_context.start(), timeout=2.0)

    # And confirm: this would NOT raise quickly with the flag ON
    # because the inner wait_for is removed. We don't actually run the
    # flag-on case here because there's no outer timeout in this direct
    # call - that's tested at the McpTool integration level.

  @pytest.mark.asyncio
  async def test_no_extra_none_check_when_flag_off(self):
    """The 'session is None' raise must NOT happen when flag is off.

    Pre-fix code returned `self._session` directly, even if it was
    somehow None. Our new None check is gated to preserve that.
    """
    mock_client = MockClient()
    session_context = SessionContext(
        mock_client, timeout=5.0, sse_read_timeout=None
    )

    with patch(
        'google.adk.tools.mcp_tool.session_context.ClientSession'
    ) as mock_session_class:
      mock_session_class.return_value = MockClientSession()
      with temporary_feature_override(
          FeatureName._MCP_GRACEFUL_ERROR_HANDLING, False
      ):
        # In normal flow, _session is set; the gated None check is moot.
        # This test exists primarily to document and guard the flag-OFF
        # code path.
        result = await session_context.start()
        try:
          assert result is not None
        finally:
          await session_context.close()


class TestFormatException:
  """Test suite for _format_exception helper."""

  def test_format_exception_normal(self):
    exc = ValueError('normal error')
    assert _format_exception(exc) == 'normal error'

  def test_format_exception_http_status_error(self):
    request = httpx.Request('GET', 'http://test')
    response = httpx.Response(403, request=request, text='Forbidden access')
    exc = httpx.HTTPStatusError(
        '403 Forbidden', request=request, response=response
    )

    formatted = _format_exception(exc)
    assert '403 Forbidden' in formatted
    assert 'Forbidden access' in formatted

  def test_format_exception_group(self):
    class MockExceptionGroup(Exception):

      def __init__(self, message, exceptions):
        super().__init__(message)
        self.exceptions = exceptions

    request = httpx.Request('GET', 'http://test')
    response = httpx.Response(403, request=request, text='Forbidden access')
    exc1 = httpx.HTTPStatusError(
        '403 Forbidden', request=request, response=response
    )
    exc2 = ValueError('another error')

    eg = MockExceptionGroup('Group', [exc1, exc2])
    formatted = _format_exception(eg)

    assert '403 Forbidden' in formatted
    assert 'Forbidden access' in formatted
    assert 'another error' in formatted


_SDK_FLAG = 'google.adk.tools.mcp_tool.session_context.IS_MCP_SDK_V2'


class TestReadTimeout:
  """ADK carries timeouts as float seconds and converts at the SDK boundary.

  The flag is patched rather than read. Mirroring it in the expectation would
  make every assertion hold whichever way the production branch went, and the
  2.x branch would never execute where the lock resolves 1.x.
  """

  def test_none_stays_none(self):
    assert _read_timeout(None) is None

  # 0 is here because it is a real timeout, not a missing one, and 0.5 because
  # sub-second timeouts must not be rounded away.
  @pytest.mark.parametrize('seconds', [30, 0, 0.5])
  def test_1x_gets_a_timedelta(self, seconds):
    with patch(_SDK_FLAG, False):
      converted = _read_timeout(seconds)

    assert converted == timedelta(seconds=seconds)
    # The two majors accept disjoint types here, so pin the type itself:
    # handing a 2.x SDK a `timedelta` fails much later, in its own arithmetic.
    assert isinstance(converted, timedelta)

  @pytest.mark.parametrize('seconds', [30, 0, 0.5])
  def test_2x_gets_plain_seconds(self, seconds):
    with patch(_SDK_FLAG, True):
      converted = _read_timeout(seconds)

    assert converted == seconds
    assert isinstance(converted, (int, float))
    assert not isinstance(converted, timedelta)
