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

"""Unit tests for client-side A2A task cancellation in RemoteA2aAgent."""

from __future__ import annotations

import asyncio
import types
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import a2a.types as a2a_types
import anyio
from google.adk.a2a import _compat
from google.adk.a2a.agent._remote_a2a_agent import RemoteA2aAgent
from google.adk.a2a.agent.config import A2aRemoteAgentConfig
from google.adk.a2a.agent.config import RequestInterceptor
from google.adk.a2a.converters.utils import A2A_CLIENT_ERROR_CODE
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm.task import _finish_task_tool
from google.adk.events.event import Event
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.utils._runner_utils import _CALLER_CLOSED_EARLY_MSG
from google.adk.utils.context_utils import Aclosing
from google.genai import types as genai_types
import pytest


def _make_card(name: str = "remote_agent"):
  return _compat.build_agent_card(
      name=name,
      description="Test remote agent",
      version="1.0.0",
      url="https://example.com/a2a",
      protocol_binding=_compat.TP_JSONRPC,
  )


def _make_task(task_id: str, state, *, text: str | None = None):
  msg = None
  if text is not None:
    msg = _compat.make_message(
        message_id=f"msg-{task_id}",
        role="agent",
        parts=[_compat.make_text_part(text)],
    )
  return _compat.make_task(
      id=task_id,
      context_id="ctx-1",
      status=_compat.make_task_status(state, message=msg),
  )


def _wrap_task(task):
  if _compat.IS_A2A_V1:
    from a2a.types import StreamResponse

    resp = StreamResponse()
    resp.task.CopyFrom(task)
    return resp
  return (task, None)


def _wrap_status(task, state, *, text: str | None = None, final: bool = False):
  msg = None
  if text is not None:
    msg = _compat.make_message(
        message_id=f"msg-{task.id}",
        role="agent",
        parts=[_compat.make_text_part(text)],
    )
  status = _compat.make_task_status(state, message=msg)
  update = _compat.make_task_status_update_event(
      task_id=task.id,
      context_id=task.context_id,
      status=status,
      final=final,
  )
  if _compat.IS_A2A_V1:
    from a2a.types import StreamResponse

    resp = StreamResponse()
    resp.status_update.CopyFrom(update)
    return resp
  updated_task = _compat.make_task(
      id=task.id,
      context_id=task.context_id,
      status=status,
  )
  return (updated_task, update)


def _make_ctx(agent: RemoteA2aAgent, *, text: str = "hello"):
  user_event = Event(
      author="user",
      invocation_id="inv-1",
      content=genai_types.Content(
          role="user", parts=[genai_types.Part(text=text)]
      ),
  )
  session = Session(
      id="sess-1",
      app_name="test-app",
      user_id="user-1",
      events=[user_event],
  )
  return InvocationContext(
      invocation_id="inv-1",
      agent=agent,
      session=session,
      session_service=InMemorySessionService(),
  )


class _FakeA2AClient:

  def __init__(self, stream_fn, cancel_fn=None):
    self._stream_fn = stream_fn
    self._cancel_fn = cancel_fn
    self.cancel_calls: list[tuple] = []
    self.send_called = 0

  async def send_message(self, *args, **kwargs):
    self.send_called += 1
    async with Aclosing(self._stream_fn(*args, **kwargs)) as stream:
      async for item in stream:
        yield item

  async def cancel_task(self, request, *, context=None):
    self.cancel_calls.append((request, context))
    if self._cancel_fn is not None:
      return await self._cancel_fn(request, context=context)
    return _make_task(request.id, _compat.TS_CANCELED)


def _make_agent(
    client,
    *,
    timeout: float | None = 600.0,
    mode: str | None = None,
    config: A2aRemoteAgentConfig | None = None,
    meta_provider=None,
) -> RemoteA2aAgent:
  agent = RemoteA2aAgent(
      name="remote_agent",
      agent_card=_make_card(),
      timeout=timeout,
      mode=mode,
      config=config,
      a2a_request_meta_provider=meta_provider,
  )
  agent._a2a_client = client
  agent._is_resolved = True
  return agent


@pytest.mark.asyncio
async def test_cooperative_abort_cancels_working_task_without_error_event():
  started = asyncio.Event()
  gate = asyncio.Event()

  async def _stream(*args, **kwargs):
    del args, kwargs
    with anyio.CancelScope():
      yield _wrap_task(_make_task("task-coop", _compat.TS_WORKING, text="wip"))
      started.set()
      await gate.wait()

  client = _FakeA2AClient(_stream)
  agent = _make_agent(client, mode="task")
  ctx = _make_ctx(agent)

  events: list[Event] = []

  async def _consume():
    async for ev in agent._run_async_impl(ctx):
      events.append(ev)

  runner = asyncio.create_task(_consume())
  await started.wait()
  ctx.abort()
  await runner

  assert [req.id for req, _ in client.cancel_calls] == ["task-coop"]
  assert not any(ev.error_code == A2A_CLIENT_ERROR_CODE for ev in events)
  assert not any(ev.actions and ev.actions.agent_state for ev in events)


@pytest.mark.asyncio
async def test_same_tick_abort_still_cancels_raw_observed_task():
  async def _stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-race", _compat.TS_SUBMITTED))
    ctx.abort()
    await asyncio.Event().wait()

  client = _FakeA2AClient(_stream)
  agent = _make_agent(client)
  ctx = _make_ctx(agent)

  events = [ev async for ev in agent._run_async_impl(ctx)]

  assert [req.id for req, _ in client.cancel_calls] == ["task-race"]
  assert not any(ev.error_code == A2A_CLIENT_ERROR_CODE for ev in events)


@pytest.mark.asyncio
async def test_timeout_signal_wakes_stream_and_cancels_task():
  started = asyncio.Event()

  async def _stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-tsig", _compat.TS_WORKING, text="go"))
    started.set()
    await asyncio.Event().wait()

  client = _FakeA2AClient(_stream)
  agent = _make_agent(client)
  ctx = _make_ctx(agent)
  timeout_signal = asyncio.Event()
  ctx._abort_state.timeout_signal = timeout_signal

  events: list[Event] = []

  async def _consume():
    async for ev in agent._run_async_impl(ctx):
      events.append(ev)

  task = asyncio.create_task(_consume())
  await started.wait()
  timeout_signal.set()
  await task

  assert [req.id for req, _ in client.cancel_calls] == ["task-tsig"]
  assert not any(ev.error_code == A2A_CLIENT_ERROR_CODE for ev in events)


@pytest.mark.asyncio
async def test_resumed_task_aborted_before_first_chunk_and_pre_aborted_ctx(
    monkeypatch,
):
  entered = asyncio.Event()

  async def _slow_stream(*args, **kwargs):
    del args, kwargs
    entered.set()
    await asyncio.Event().wait()
    if False:
      yield  # pragma: no cover

  client = _FakeA2AClient(_slow_stream)
  agent = _make_agent(client)
  monkeypatch.setattr(
      agent, "_get_resumable_task_id", lambda *_a, **_kw: "task-resumed"
  )
  ctx = _make_ctx(agent)

  async def _consume():
    async for _ in agent._run_async_impl(ctx):
      pass

  task = asyncio.create_task(_consume())
  await entered.wait()
  ctx.abort()
  await task
  assert [req.id for req, _ in client.cancel_calls] == ["task-resumed"]

  # Pre-aborted ctx skips send_message and cancel_task entirely.
  c2 = _FakeA2AClient(_slow_stream)
  a2 = _make_agent(c2)
  ctx2 = _make_ctx(a2)
  ctx2.abort()
  events = [ev async for ev in a2._run_async_impl(ctx2)]
  assert not events
  assert c2.send_called == 0
  assert not c2.cancel_calls


@pytest.mark.asyncio
async def test_cancelled_error_closes_anyio_scope_in_same_task_and_cancels():
  started = asyncio.Event()
  scope_exit_errors: list[Exception] = []

  async def _stream(*args, **kwargs):
    del args, kwargs
    try:
      with anyio.CancelScope():
        yield _wrap_task(_make_task("task-ce", _compat.TS_WORKING, text="wip"))
        started.set()
        await asyncio.Event().wait()
    except RuntimeError as exc:
      scope_exit_errors.append(exc)
      raise

  client = _FakeA2AClient(_stream)
  agent = _make_agent(client)
  ctx = _make_ctx(agent)

  async def _consume():
    async for _ in agent._run_async_impl(ctx):
      pass

  task = asyncio.create_task(_consume())
  await started.wait()
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task

  assert not scope_exit_errors
  assert [req.id for req, _ in client.cancel_calls] == ["task-ce"]


@pytest.mark.asyncio
async def test_double_cancelled_error_self_bounded_zero_unretrieved():
  loop = asyncio.get_running_loop()
  loop_errors: list[dict] = []
  prev_handler = loop.get_exception_handler()
  loop.set_exception_handler(lambda _loop, info: loop_errors.append(info))

  stream_started = asyncio.Event()
  cancel_entered = asyncio.Event()

  async def _stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-dbl", _compat.TS_WORKING, text="wip"))
    stream_started.set()
    await asyncio.Event().wait()

  async def _failing_slow_cancel(request, *, context=None):
    del request, context
    cancel_entered.set()
    await asyncio.sleep(0.05)
    raise RuntimeError("remote cancel failed")

  client = _FakeA2AClient(_stream, cancel_fn=_failing_slow_cancel)
  agent = _make_agent(client, timeout=0.2)
  ctx = _make_ctx(agent)

  async def _consume():
    async for _ in agent._run_async_impl(ctx):
      pass

  try:
    task = asyncio.create_task(_consume())
    await stream_started.wait()
    task.cancel()
    await cancel_entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task
    # Allow the self-bounded background rpc_task to finish and handle its error.
    await asyncio.sleep(0.1)
    assert [req.id for req, _ in client.cancel_calls] == ["task-dbl"]
    assert not loop_errors
  finally:
    loop.set_exception_handler(prev_handler)


@pytest.mark.asyncio
async def test_generator_exit_cancels_working_but_not_completed():
  async def _working_stream(*args, **kwargs):
    del args, kwargs
    with anyio.CancelScope():
      yield _wrap_task(_make_task("task-ge", _compat.TS_WORKING, text="chunk"))
      await asyncio.Event().wait()

  client = _FakeA2AClient(_working_stream)
  agent = _make_agent(client)
  ctx = _make_ctx(agent)
  async with Aclosing(agent._run_async_impl(ctx)) as agen:
    first = await agen.__anext__()
    assert first is not None
  assert [req.id for req, _ in client.cancel_calls] == ["task-ge"]

  async def _done_stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-ok", _compat.TS_COMPLETED, text="done"))
    await asyncio.Event().wait()

  done_client = _FakeA2AClient(_done_stream)
  done_agent = _make_agent(done_client)
  done_ctx = _make_ctx(done_agent)
  async with Aclosing(done_agent._run_async_impl(done_ctx)) as agen:
    await agen.__anext__()
  assert not done_client.cancel_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "paused_state", [_compat.TS_INPUT_REQUIRED, _compat.TS_AUTH_REQUIRED]
)
async def test_paused_task_never_canceled_on_close_or_unrequested_cancel(
    paused_state,
):
  async def _paused_stream(*args, **kwargs):
    del args, kwargs
    t = _make_task("task-pause", paused_state, text="need input")
    yield _wrap_task(t)
    await asyncio.Event().wait()

  # 1) GeneratorExit (early close)
  c1 = _FakeA2AClient(_paused_stream)
  a1 = _make_agent(c1)
  async with Aclosing(a1._run_async_impl(_make_ctx(a1))) as agen:
    await agen.__anext__()
  assert not c1.cancel_calls

  # 2) _CALLER_CLOSED_EARLY_MSG CancelledError
  c2 = _FakeA2AClient(_paused_stream)
  a2 = _make_agent(c2)
  yielded = asyncio.Event()

  async def _consume_early_close():
    async with Aclosing(a2._run_async_impl(_make_ctx(a2))) as agen:
      await agen.__anext__()
      yielded.set()
      await asyncio.Event().wait()

  t2 = asyncio.create_task(_consume_early_close())
  await yielded.wait()
  t2.cancel(_CALLER_CLOSED_EARLY_MSG)
  with pytest.raises(asyncio.CancelledError):
    await t2
  assert not c2.cancel_calls

  # 3) Unrequested external CancelledError (ctx not aborted)
  c3 = _FakeA2AClient(_paused_stream)
  a3 = _make_agent(c3)
  yielded3 = asyncio.Event()

  async def _consume_ext_cancel():
    async with Aclosing(a3._run_async_impl(_make_ctx(a3))) as agen:
      await agen.__anext__()
      yielded3.set()
      await asyncio.Event().wait()

  t3 = asyncio.create_task(_consume_ext_cancel())
  await yielded3.wait()
  t3.cancel()
  with pytest.raises(asyncio.CancelledError):
    await t3
  assert not c3.cancel_calls

  # 4) Explicit ctx.abort() on a paused task DOES cancel
  c4 = _FakeA2AClient(_paused_stream)
  a4 = _make_agent(c4)
  ctx4 = _make_ctx(a4)
  async with Aclosing(a4._run_async_impl(ctx4)) as agen:
    await agen.__anext__()
    ctx4.abort()
  assert [req.id for req, _ in c4.cancel_calls] == ["task-pause"]


@pytest.mark.asyncio
async def test_task_mode_finish_task_early_close_does_not_cancel(monkeypatch):
  async def _stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-fin", _compat.TS_WORKING, text="done"))
    await asyncio.Event().wait()

  client = _FakeA2AClient(_stream)
  agent = _make_agent(client, mode="task")
  ctx = _make_ctx(agent)
  fr_event = Event(
      author="remote_agent",
      invocation_id=ctx.invocation_id,
      content=genai_types.Content(
          role="model",
          parts=[
              genai_types.Part(
                  function_response=genai_types.FunctionResponse(
                      name=_finish_task_tool.FINISH_TASK_TOOL_NAME,
                      response={
                          "result": _finish_task_tool.FINISH_TASK_SUCCESS_RESULT
                      },
                  )
              )
          ],
      ),
  )
  monkeypatch.setattr(
      agent, "_handle_a2a_response", AsyncMock(return_value=fr_event)
  )

  # Close immediately at `yield event` before line 2405 runs.
  async with Aclosing(agent._run_async_impl(ctx)) as agen:
    got = await agen.__anext__()
    assert got is fr_event

  assert not client.cancel_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout_val", [None, float("nan"), float("inf"), 0.0, -2.0]
)
async def test_non_finite_or_none_timeout_never_breaks_cancel(timeout_val):
  async def _stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-to", _compat.TS_WORKING, text="wip"))
    await asyncio.Event().wait()

  client = _FakeA2AClient(_stream)
  agent = _make_agent(client, timeout=timeout_val)
  ctx = _make_ctx(agent)
  async with Aclosing(agent._run_async_impl(ctx)) as agen:
    await agen.__anext__()
  assert [req.id for req, _ in client.cancel_calls] == ["task-to"]


@pytest.mark.asyncio
async def test_small_positive_timeout_bounds_hanging_cancel_rpc():
  async def _stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-hang", _compat.TS_WORKING, text="wip"))
    await asyncio.Event().wait()

  async def _hanging_cancel(request, *, context=None):
    del request, context
    await asyncio.Event().wait()

  client = _FakeA2AClient(_stream, cancel_fn=_hanging_cancel)
  agent = _make_agent(client, timeout=0.05)
  ctx = _make_ctx(agent)

  async with asyncio.timeout(1.0):
    async with Aclosing(agent._run_async_impl(ctx)) as agen:
      await agen.__anext__()

  assert [req.id for req, _ in client.cancel_calls] == ["task-hang"]


@pytest.mark.asyncio
async def test_cancel_preserves_auth_metadata_and_per_invocation_client():
  async def _before_request(ctx, request, params):
    del ctx
    call_ctx = _compat.ClientCallContext()
    if _compat.IS_A2A_V1:
      call_ctx.service_parameters = {"Authorization": "Bearer tok-1"}
    else:
      call_ctx.state = {
          "http_kwargs": {"headers": {"Authorization": "Bearer tok-1"}}
      }
    params.client_call_context = call_ctx
    params.request_metadata = {"trace_id": "tr-42"}
    return request, params

  async def _mutating_stream(*args, **kwargs):
    del args
    ctx_obj = kwargs.get("context")
    # Mutate send_message's context in-place to prove cancel uses shallow copy.
    if _compat.IS_A2A_V1:
      ctx_obj.service_parameters["Authorization"] = "CORRUPTED"
    else:
      ctx_obj.state["http_kwargs"]["headers"]["Authorization"] = "CORRUPTED"
    yield _wrap_task(_make_task("task-auth", _compat.TS_WORKING, text="wip"))
    await asyncio.Event().wait()

  per_inv_client = _FakeA2AClient(_mutating_stream)
  config = A2aRemoteAgentConfig(
      request_interceptors=[RequestInterceptor(before_request=_before_request)]
  )
  agent = RemoteA2aAgent(
      name="remote_agent",
      agent_card=_make_card(),
      config=config,
  )
  # Simulate per_invocation_card: shared self._a2a_client stays None.
  agent._ensure_resolved = AsyncMock(return_value=per_inv_client)
  ctx = _make_ctx(agent)

  async with Aclosing(agent._run_async_impl(ctx)) as agen:
    await agen.__anext__()

  assert len(per_inv_client.cancel_calls) == 1
  req, cancel_ctx = per_inv_client.cancel_calls[0]
  assert req.id == "task-auth"
  assert _compat.meta_to_dict(req.metadata) == {"trace_id": "tr-42"}
  if _compat.IS_A2A_V1:
    assert cancel_ctx.service_parameters["Authorization"] == "Bearer tok-1"
  else:
    headers = cancel_ctx.state["http_kwargs"]["headers"]
    assert headers["Authorization"] == "Bearer tok-1"


@pytest.mark.asyncio
async def test_magicmock_ctx_and_foreign_loop_are_safe():
  async def _stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-ok", _compat.TS_COMPLETED, text="hi"))

  client = _FakeA2AClient(_stream)
  agent = _make_agent(client)
  mock_ctx = MagicMock()
  mock_ctx.invocation_id = "inv-mock"
  mock_ctx.branch = None
  mock_ctx.session = Session(
      id="s1",
      app_name="a",
      user_id="u",
      events=[
          Event(
              author="user",
              invocation_id="inv-mock",
              content=genai_types.Content(
                  role="user", parts=[genai_types.Part(text="hello")]
              ),
          )
      ],
  )
  events = [ev async for ev in agent._run_async_impl(mock_ctx)]
  assert len(events) == 1
  assert not client.cancel_calls

  # Foreign-loop abort state must not raise cross-loop RuntimeError.
  foreign_loop = asyncio.new_event_loop()
  try:
    ctx2 = _make_ctx(agent)
    ctx2._abort_state.loop = foreign_loop
    events2 = [ev async for ev in agent._run_async_impl(ctx2)]
    assert len(events2) == 1
    assert not client.cancel_calls
  finally:
    foreign_loop.close()


@pytest.mark.asyncio
async def test_lockstep_zero_readahead_and_parallel_isolation():
  pulled = 0

  async def _lockstep_stream(*args, **kwargs):
    nonlocal pulled
    del args, kwargs
    pulled += 1
    yield _wrap_task(_make_task("task-ls", _compat.TS_WORKING, text="one"))
    pulled += 1
    yield _wrap_task(_make_task("task-ls", _compat.TS_COMPLETED, text="two"))

  c_ls = _FakeA2AClient(_lockstep_stream)
  a_ls = _make_agent(c_ls)
  async with Aclosing(a_ls._run_async_impl(_make_ctx(a_ls))) as agen:
    await agen.__anext__()
    await asyncio.sleep(0)
    assert pulled == 1
  assert [req.id for req, _ in c_ls.cancel_calls] == ["task-ls"]

  # K-way parallel clones on same RemoteA2aAgent instance stay isolated.
  b1_started = asyncio.Event()
  b2_release = asyncio.Event()
  call_num = 0

  async def _parallel_stream(*args, **kwargs):
    nonlocal call_num
    del args, kwargs
    call_num += 1
    tid = f"task-p{call_num}"
    yield _wrap_task(_make_task(tid, _compat.TS_WORKING, text=tid))
    if tid == "task-p1":
      b1_started.set()
      await asyncio.Event().wait()
    else:
      await b2_release.wait()
      yield _wrap_task(_make_task(tid, _compat.TS_COMPLETED, text="ok"))

  c_par = _FakeA2AClient(_parallel_stream)
  a_par = _make_agent(c_par)
  ctx1 = _make_ctx(a_par)
  ctx2 = _make_ctx(a_par)

  async def _run(c):
    return [ev async for ev in a_par._run_async_impl(c)]

  t1 = asyncio.create_task(_run(ctx1))
  t2 = asyncio.create_task(_run(ctx2))
  await b1_started.wait()
  ctx1.abort()
  await t1
  b2_release.set()
  ev2 = await t2

  assert [req.id for req, _ in c_par.cancel_calls] == ["task-p1"]
  assert len(ev2) == 2


@pytest.mark.asyncio
async def test_in_process_remote_a2a_agent_executor_loopback_cancellation():
  """End-to-end loopback: RemoteA2aAgent abort cancels A2aAgentExecutor run."""
  server_started = asyncio.Event()
  server_aborted = asyncio.Event()

  class _FakeRunner:
    app_name = "loopback-app"

    def __init__(self):
      self.session_service = types.SimpleNamespace(
          get_session=AsyncMock(return_value=None),
          create_session=AsyncMock(
              return_value=Session(
                  id="srv-sess", app_name="loopback-app", user_id="u1"
              )
          ),
      )

    def _new_invocation_context(self, **kwargs):
      return types.SimpleNamespace(**kwargs)

    async def run_async(self, *, abort_signal=None, **kwargs):
      del kwargs
      server_started.set()
      assert abort_signal is not None
      await abort_signal.wait()
      server_aborted.set()
      if False:
        yield  # pragma: no cover

  runner = _FakeRunner()
  executor = A2aAgentExecutor(runner=lambda: runner, use_legacy=True)

  class _InMemoryEventQueue:

    def __init__(self):
      self._q: asyncio.Queue = asyncio.Queue()
      self._children: tuple = ()

    async def enqueue_event(self, ev):
      self._q.put_nowait(ev)

    async def dequeue_event(self):
      return await self._q.get()

  server_queues: dict[str, _InMemoryEventQueue] = {}
  server_tasks: dict[str, asyncio.Task] = {}

  class _LoopbackClient:

    async def send_message(self, request, *, context=None, **kwargs):
      del context, kwargs
      msg = getattr(request, "message", request)
      task_id = "loopback-task-1"
      ctx_id = "loopback-ctx-1"
      req_ctx = types.SimpleNamespace(
          task_id=task_id,
          context_id=ctx_id,
          message=msg,
          current_task=None,
          requested_extensions=[],
          metadata={},
          call_context=None,
      )
      eq = _InMemoryEventQueue()
      server_queues[task_id] = eq
      server_tasks[task_id] = asyncio.create_task(executor.execute(req_ctx, eq))
      with anyio.CancelScope():
        while True:
          ev = await eq.dequeue_event()
          if isinstance(ev, a2a_types.Task):
            yield _wrap_task(ev)
          elif isinstance(ev, a2a_types.TaskStatusUpdateEvent):
            t = _make_task(ev.task_id, ev.status.state)
            if _compat.IS_A2A_V1:
              from a2a.types import StreamResponse

              sr = StreamResponse()
              sr.status_update.CopyFrom(ev)
              yield sr
            else:
              yield (t, ev)
            if ev.status.state in (
                _compat.TS_COMPLETED,
                _compat.TS_FAILED,
                _compat.TS_CANCELED,
            ):
              break

    async def cancel_task(self, request, *, context=None):
      del context
      eq = server_queues[request.id]
      req_ctx = types.SimpleNamespace(
          task_id=request.id,
          context_id="loopback-ctx-1",
      )
      await executor.cancel(req_ctx, eq)
      return _make_task(request.id, _compat.TS_CANCELED)

  agent = _make_agent(_LoopbackClient())
  client_ctx = _make_ctx(agent)

  events: list[Event] = []

  async def _run_client():
    async for ev in agent._run_async_impl(client_ctx):
      events.append(ev)

  client_task = asyncio.create_task(_run_client())
  await server_started.wait()
  client_ctx.abort()
  await asyncio.wait_for(client_task, timeout=2.0)
  await asyncio.wait_for(server_tasks["loopback-task-1"], timeout=2.0)

  assert server_aborted.is_set()
  assert not any(ev.error_code == A2A_CLIENT_ERROR_CODE for ev in events)


@pytest.mark.asyncio
async def test_duck_typed_abort_signal_without_abort_state():
  async def _paused_stream(*args, **kwargs):
    del args, kwargs
    t = _make_task("task-duck", _compat.TS_WORKING)
    yield _wrap_task(t)
    yield _wrap_status(t, _compat.TS_INPUT_REQUIRED, text="need input")
    await asyncio.Event().wait()

  def _make_duck_ctx(signal: asyncio.Event):
    return types.SimpleNamespace(
        invocation_id="inv-duck",
        branch=None,
        session=Session(
            id="s-duck",
            app_name="a",
            user_id="u",
            events=[
                Event(
                    author="user",
                    invocation_id="inv-duck",
                    content=genai_types.Content(
                        role="user", parts=[genai_types.Part(text="hello")]
                    ),
                )
            ],
        ),
        _abort_signal=signal,
    )

  # 1) Pre-set _abort_signal skips send_message and cancel_task.
  pre_sig = asyncio.Event()
  pre_sig.set()
  c1 = _FakeA2AClient(_paused_stream)
  a1 = _make_agent(c1)
  events = [ev async for ev in a1._run_async_impl(_make_duck_ctx(pre_sig))]
  assert not events
  assert c1.send_called == 0
  assert not c1.cancel_calls

  # 2) Setting _abort_signal on a paused task followed by close cancels it.
  live_sig = asyncio.Event()
  c2 = _FakeA2AClient(_paused_stream)
  a2 = _make_agent(c2)
  async with Aclosing(a2._run_async_impl(_make_duck_ctx(live_sig))) as agen:
    await agen.__anext__()
    live_sig.set()
  assert [req.id for req, _ in c2.cancel_calls] == ["task-duck"]

  # 3) Unbound _abort_state.loop stays unbound across _run_async_impl.
  async def _done_stream(*args, **kwargs):
    del args, kwargs
    yield _wrap_task(_make_task("task-ub", _compat.TS_COMPLETED, text="ok"))

  c3 = _FakeA2AClient(_done_stream)
  a3 = _make_agent(c3)
  real_ctx = _make_ctx(a3)
  real_ctx._abort_state.loop = None
  done_events = [ev async for ev in a3._run_async_impl(real_ctx)]
  assert len(done_events) == 1
  assert real_ctx._abort_state.loop is None
