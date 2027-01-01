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

"""Unit tests for _runner_utils module in utils package."""

from __future__ import annotations

import asyncio
import contextvars
import logging
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

from google.adk.agents.invocation_context import InvocationContext
from google.adk.errors import SessionPersistenceError
from google.adk.errors import StaleSessionError
from google.adk.events.event import Event
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.sessions._buffered_session_service import BufferedSessionService
from google.adk.sessions._buffered_session_service import BufferedSessionServiceConfig
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.utils._runner_utils import _notify_run_error
from google.adk.utils._runner_utils import _seal_aborted_invocation
from google.adk.utils._runner_utils import _stream_in_caller_scope
from google.adk.utils._runner_utils import flush_session_for_abort_seal
from google.genai import types
import pytest

_VAR = contextvars.ContextVar("_VAR", default="caller")


async def _set_var_across_yields(seen_in_finally: list[str]):
  """Holds a token across yields, like `start_as_current_span`."""
  token = _VAR.set("gen")
  try:
    yield 1
    yield 2
  finally:
    seen_in_finally.append(_VAR.get())
    _VAR.reset(token)  # ValueError if run in another context than set()


@pytest.mark.asyncio
async def test_stream_in_caller_scope_does_not_leak_into_consumer():
  seen_in_finally = []
  seen_by_consumer = []

  async for _ in _stream_in_caller_scope(
      _set_var_across_yields(seen_in_finally)
  ):
    seen_by_consumer.append(_VAR.get())

  assert seen_by_consumer == ["caller", "caller"]
  assert seen_in_finally == ["gen"]
  assert _VAR.get() == "caller"


@pytest.mark.asyncio
async def test_stream_in_caller_scope_closes_from_another_task():
  seen_in_finally = []
  agen = _stream_in_caller_scope(_set_var_across_yields(seen_in_finally))

  await asyncio.create_task(agen.__anext__())
  await asyncio.create_task(agen.aclose())  # would raise ValueError unwrapped

  assert seen_in_finally == ["gen"]


@pytest.mark.asyncio
async def test_notify_run_error_calls_callback():
  pm = MagicMock(spec=PluginManager)
  pm.run_on_run_error_callback = AsyncMock()
  ic = MagicMock(spec=InvocationContext)
  error = RuntimeError("test error")

  await _notify_run_error(pm, ic, error)
  pm.run_on_run_error_callback.assert_awaited_once_with(
      invocation_context=ic, error=error
  )


@pytest.mark.asyncio
async def test_notify_run_error_suppresses_callback_exception():
  pm = MagicMock(spec=PluginManager)
  pm.run_on_run_error_callback = AsyncMock(
      side_effect=Exception("callback failed")
  )
  ic = MagicMock(spec=InvocationContext)
  error = RuntimeError("test error")

  # Should not raise
  await _notify_run_error(pm, ic, error)


class _RecordingFlushService(InMemorySessionService):
  """Session service overriding `flush_session` to run an optional hook."""

  def __init__(self, on_flush=None):
    super().__init__()
    self._on_flush = on_flush
    self.flush_calls: list[tuple[str, str, str]] = []

  async def flush_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    self.flush_calls.append((app_name, user_id, session_id))
    if self._on_flush is not None:
      self._on_flush()


class _FlushOnlyService(InMemorySessionService):
  """Session service overriding only `flush`, not `flush_session`."""

  def __init__(self):
    super().__init__()
    self.flush_calls = 0

  async def flush(self) -> None:
    self.flush_calls += 1


def _make_invocation_context(
    session: Session | None, session_service: InMemorySessionService
) -> InvocationContext:
  if session is None:
    ic = MagicMock(spec=InvocationContext)
    ic.invocation_id = "inv_1"
    ic.session = None
    ic.session_service = session_service
    return ic
  return InvocationContext(
      invocation_id="inv_1",
      session=session,
      session_service=session_service,
      plugin_manager=PluginManager(),
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session",
    [
        None,
        Session(id="", app_name="app", user_id="user"),
        Session(id="   ", app_name="app", user_id="user"),
    ],
    ids=["none_session", "empty_id", "whitespace_id"],
)
async def test_flush_session_for_abort_seal_skips_missing_or_blank_session_id(
    session: Session | None,
):
  """Skips `flush_session` when session is None or session.id is blank."""
  service = _RecordingFlushService()
  ic = _make_invocation_context(session, service)

  await flush_session_for_abort_seal(ic)

  assert not service.flush_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_cls",
    [InMemorySessionService, _FlushOnlyService],
    ids=["base_default", "flush_only"],
)
async def test_flush_session_for_abort_seal_skips_non_overriding_services(
    service_cls: type[InMemorySessionService],
):
  """Skips services that inherit `BaseSessionService.flush_session`."""
  service = service_cls()
  session = Session(id="s1", app_name="app", user_id="user")
  ic = _make_invocation_context(session, service)

  await flush_session_for_abort_seal(ic)

  if isinstance(service, _FlushOnlyService):
    assert service.flush_calls == 0


@pytest.mark.asyncio
async def test_seal_aborted_invocation_flushes_before_guarded_calls_and_seal():
  """Flushes pending interrupt writes before guarded-call checks and seal."""
  order: list[str] = []
  session = Session(id="s1", app_name="app", user_id="user")
  confirm_fc = types.FunctionCall(
      id="confirm_1",
      name="adk_request_confirmation",
      args={"originalFunctionCall": {"id": "orig_1", "name": "pay"}},
  )
  pending_event = Event(
      invocation_id="inv_1",
      author="agent",
      content=types.Content(
          role="model", parts=[types.Part(function_call=confirm_fc)]
      ),
  )

  def _commit_pending() -> None:
    order.append("flush_session")
    session.events.append(pending_event)

  service = _RecordingFlushService(on_flush=_commit_pending)
  ic = _make_invocation_context(session, service)
  captured_keep_open: list[frozenset[str]] = []

  async def _synthesize(
      ctx: InvocationContext, keep_open: frozenset[str]
  ) -> None:
    del ctx
    order.append("synthesize_abort_events")
    captured_keep_open.append(keep_open)

  await _seal_aborted_invocation(ic, _synthesize, preserve_guarded_calls=True)

  assert order == ["flush_session", "synthesize_abort_events"]
  assert service.flush_calls == [("app", "user", "s1")]
  assert captured_keep_open == [frozenset({"confirm_1", "orig_1"})]


def _stale_persistence_error() -> SessionPersistenceError:
  err = SessionPersistenceError("Buffered write failed.")
  err.__cause__ = StaleSessionError("Session updated by newer turn")
  return err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_level", "expected_msg", "unexpected_msg"),
    [
        (
            StaleSessionError("Session updated by newer turn"),
            logging.INFO,
            "Skipping abort seal for invocation",
            "Failed to seal aborted invocation",
        ),
        (
            _stale_persistence_error(),
            logging.INFO,
            "Skipping abort seal for invocation",
            "Failed to seal aborted invocation",
        ),
        (
            RuntimeError("Storage outage"),
            logging.ERROR,
            "Failed to seal aborted invocation",
            "Skipping abort seal for invocation",
        ),
    ],
    ids=["stale_session", "stale_persistence_error", "runtime_error"],
)
async def test_seal_aborted_invocation_handles_flush_errors(
    error: Exception,
    expected_level: int,
    expected_msg: str,
    unexpected_msg: str,
    caplog: pytest.LogCaptureFixture,
):
  """Handles flush errors during abort sealing without calling seal."""

  def _raise() -> None:
    raise error

  service = _RecordingFlushService(on_flush=_raise)
  session = Session(id="s1", app_name="app", user_id="user")
  ic = _make_invocation_context(session, service)
  synthesize = AsyncMock()

  with caplog.at_level(logging.INFO):
    await _seal_aborted_invocation(ic, synthesize, preserve_guarded_calls=True)

  synthesize.assert_not_awaited()
  assert unexpected_msg not in caplog.text
  assert any(
      r.levelno == expected_level and expected_msg in r.getMessage()
      for r in caplog.records
  )


@pytest.mark.asyncio
async def test_seal_aborted_invocation_skips_when_already_synthesized():
  """Skips flushing and sealing when the invocation was already sealed."""
  service = _RecordingFlushService()
  session = Session(id="s1", app_name="app", user_id="user")
  ic = _make_invocation_context(session, service)
  ic._abort_state.event_synthesized = True  # pylint: disable=protected-access
  synthesize = AsyncMock()

  await _seal_aborted_invocation(ic, synthesize)

  assert not service.flush_calls
  synthesize.assert_not_awaited()


@pytest.mark.asyncio
async def test_seal_aborted_buffered_prior_stale_still_seals_fresh_handle(
    caplog: pytest.LogCaptureFixture,
):
  """A prior handle's StaleSessionError does not skip sealing a fresh handle."""

  class _VersionedStore(InMemorySessionService):

    async def append_event(self, session: Session, event: Event) -> Event:
      stored = self.sessions[session.app_name][session.user_id][session.id]
      if session.last_update_time < stored.last_update_time:
        raise StaleSessionError("Session updated by newer turn")
      return await super().append_event(session=session, event=event)

  store = _VersionedStore()
  service = BufferedSessionService(
      store,
      config=BufferedSessionServiceConfig(max_write_delay=0.0),
  )
  try:
    await service.create_session(
        app_name="app", user_id="user", session_id="s1"
    )
    older = await service.get_session(
        app_name="app", user_id="user", session_id="s1"
    )
    newer = await service.get_session(
        app_name="app", user_id="user", session_id="s1"
    )
    assert older is not None and newer is not None

    # Advance storage via newer, then let older fail with StaleSessionError.
    base_ts = newer.last_update_time
    e1 = Event(invocation_id="inv_1", author="agent", timestamp=base_ts + 10.0)
    await service.append_event(newer, e1)
    await service.flush_session(app_name="app", user_id="user", session_id="s1")

    stale_ev = Event(
        invocation_id="inv_old", author="agent", timestamp=base_ts + 5.0
    )
    await service.append_event(older, stale_ev)
    # Append a fresh event on newer without flushing older's failure first.
    e2 = Event(invocation_id="inv_2", author="agent", timestamp=base_ts + 20.0)
    await service.append_event(newer, e2)

    fresh_ic = _make_invocation_context(newer, service)
    fresh_synthesize = AsyncMock()
    await _seal_aborted_invocation(fresh_ic, fresh_synthesize)
    fresh_synthesize.assert_awaited_once_with(fresh_ic, frozenset())

    # The stale older handle itself still skips sealing at INFO.
    stale_ic = _make_invocation_context(older, service)
    stale_synthesize = AsyncMock()
    with caplog.at_level(logging.INFO):
      await _seal_aborted_invocation(stale_ic, stale_synthesize)
    stale_synthesize.assert_not_awaited()
    assert "Skipping abort seal for invocation" in caplog.text
  finally:
    await service.aclose()
