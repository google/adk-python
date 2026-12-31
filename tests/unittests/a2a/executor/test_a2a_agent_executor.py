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

import asyncio
import inspect
from typing import Any
from typing import AsyncGenerator
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

from a2a.server.agent_execution import RequestContext
from a2a.server.events import Event as A2AEvent
from a2a.server.events.event_queue import EventQueue
from a2a.types import Message
from a2a.types import Task
from a2a.types import TaskArtifactUpdateEvent
from a2a.types import TaskStatusUpdateEvent
from google.adk.a2a import _compat
from google.adk.a2a.agent.interceptors.new_integration_extension import _NEW_A2A_ADK_INTEGRATION_EXTENSION
from google.adk.a2a.converters.part_converter import A2APartToGenAIPartConverter
from google.adk.a2a.converters.request_converter import A2ARequestToAgentRunRequestConverter
from google.adk.a2a.converters.request_converter import AgentRunRequest
from google.adk.a2a.executor import interceptors
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutorConfig
from google.adk.a2a.executor.config import ExecuteInterceptor
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.artifacts import InMemoryArtifactService
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import RunConfig
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.utils._error_reporting import ENV_DEBUG_ERRORS
from google.adk.workflow import BaseNode
from google.adk.workflow import JoinNode
from google.adk.workflow import RetryConfig
from google.adk.workflow import START
from google.adk.workflow import Workflow
from google.genai import types
from google.genai.types import Content
from google.genai.types import FunctionCall
from google.genai.types import FunctionResponse
from google.genai.types import Part
import pytest

from tests.unittests import testing_utils


class _StubLlm(BaseLlm):
  """Minimal deterministic LLM stub for real Runner tests."""

  model: str = "stub-llm"
  responses: list[Part] = []

  async def generate_content_async(self, llm_request, stream=False):
    del llm_request, stream
    part = self.responses.pop(0) if self.responses else Part(text="done")
    yield LlmResponse(content=Content(role="model", parts=[part]))


_SECRET_ERROR = "Test error: [Errno 2] No such file: '/home/victim/.adk/key'"
"""An exception message shaped like the ones that leak host detail."""


def _part_text(part):
  """Return a text part's text, version-correctly."""
  return part.text if _compat.IS_A2A_V1 else part.root.text


def _get_meta_val(metadata, key):
  """Get a value from metadata, handling both dict (0.3) and proto Struct (1.x)."""
  if hasattr(metadata, "DESCRIPTOR"):
    from google.protobuf.json_format import MessageToDict  # pylint: disable=g-import-not-at-top

    return MessageToDict(metadata).get(key)
  if metadata is None:
    return None
  return metadata.get(key)


def _assert_final(event):
  """Assert a status-update event is terminal, version-correctly.

  0.3.x: ``TaskStatusUpdateEvent`` has a ``final: bool`` field -> assert True.
  1.x:   the ``final`` field was removed (finality is inferred from stream end)
         -> assert the field is genuinely absent.
  """
  if _compat.IS_A2A_V1:
    assert not hasattr(event, "final")
  else:
    assert event.final is True


def _assert_not_final(event):
  """Assert a status-update event is non-terminal, version-correctly.

  0.3.x: assert ``final is False``. 1.x: assert the ``final`` field is absent.
  """
  if _compat.IS_A2A_V1:
    assert not hasattr(event, "final")
  else:
    assert event.final is False


def _final_events(call_args_list):
  """Return the enqueued events considered terminal, version-correctly.

  0.3.x: events whose ``final`` field is True. 1.x: the ``final`` field is gone,
  so the terminal event is the last one enqueued (finality is inferred from
  stream end).
  """
  events = [call[0][0] for call in call_args_list]
  if _compat.IS_A2A_V1:
    return events[-1:]
  return [e for e in events if getattr(e, "final", False)]


def _text_event(author, branch, *extra, scope=None):
  return Event(
      author=author,
      invocation_id="inv",
      branch=branch,
      isolation_scope=scope,
      content=Content(role="model", parts=[Part(text="kept"), *extra]),
  )


def _finish_event(author, branch, scope=None):
  return Event(
      author=author,
      invocation_id="inv",
      branch=branch,
      isolation_scope=scope,
      content=Content(
          role="user",
          parts=[
              Part(
                  function_response=FunctionResponse(
                      id="fc",
                      name="finish_task",
                      response={"result": "Task completed."},
                  )
              )
          ],
      ),
  )


class TestA2aAgentExecutor:
  """Test suite for A2aAgentExecutor class."""

  def setup_method(self):
    """Set up test fixtures."""
    self.mock_runner = Mock(spec=Runner)
    self.mock_runner.app_name = "test-app"
    self.mock_runner.session_service = Mock()
    self.mock_runner._new_invocation_context = Mock()
    self.mock_runner.run_async = AsyncMock()

    self.mock_a2a_part_converter = Mock()
    self.mock_gen_ai_part_converter = Mock()
    self.mock_request_converter = Mock()
    self.mock_event_converter = Mock()
    self.mock_config = A2aAgentExecutorConfig(
        a2a_part_converter=self.mock_a2a_part_converter,
        gen_ai_part_converter=self.mock_gen_ai_part_converter,
        request_converter=self.mock_request_converter,
        event_converter=self.mock_event_converter,
    )
    self.executor = A2aAgentExecutor(
        runner=self.mock_runner, config=self.mock_config
    )

    self.mock_context = Mock(spec=RequestContext)
    self.mock_context.message = Message(
        message_id="test-message-id",
        role=_compat.ROLE_AGENT,
        parts=[_compat.make_text_part("test")],
    )
    self.mock_context.current_task = None
    self.mock_context.task_id = "test-task-id"
    self.mock_context.context_id = "test-context-id"
    self.mock_context.requested_extensions = []

    self.mock_event_queue = Mock(spec=EventQueue)

  async def _create_async_generator(self, items):
    """Helper to create async generator from items."""
    for item in items:
      yield item

  @pytest.mark.asyncio
  async def test_execute_success_new_task(self):
    """Test successful execution of a new task."""
    # Setup
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )
    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with proper async generator
    mock_event = Mock(spec=Event)

    # Configure run_async to return the async generator when awaited
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator([mock_event]):
        yield item

    self.mock_runner.run_async = mock_run_async
    self.mock_event_converter.return_value = []

    # Execute
    await self.executor.execute(self.mock_context, self.mock_event_queue)

    # Verify request converter was called with proper arguments
    self.mock_request_converter.assert_called_once_with(
        self.mock_context, self.mock_a2a_part_converter
    )

    # Verify event converter was called with proper arguments
    self.mock_event_converter.assert_called_once_with(
        mock_event,
        mock_invocation_context,
        self.mock_context.task_id,
        self.mock_context.context_id,
        self.mock_gen_ai_part_converter,
    )

    # Verify the submitted signal was enqueued first.
    assert self.mock_event_queue.enqueue_event.call_count >= 2
    enqueued = [
        call[0][0]
        for call in self.mock_event_queue.enqueue_event.call_args_list
    ]
    # The "submitted" signal differs by SDK version:
    #   - 1.x: a leading ``Task`` (in SUBMITTED state) is enqueued and there is
    #     NO separate submitted ``TaskStatusUpdateEvent`` (avoids the redundant
    #     double-submit; the leading Task is required by 1.x strict validation).
    #   - 0.3.x: a submitted ``TaskStatusUpdateEvent`` is enqueued.
    if _compat.IS_A2A_V1:

      assert isinstance(enqueued[0], Task)
      assert enqueued[0].status.state == _compat.TS_SUBMITTED
      # No standalone submitted status-update should follow the leading Task.
      assert not any(
          getattr(getattr(e, "status", None), "state", None)
          == _compat.TS_SUBMITTED
          and not isinstance(e, Task)
          for e in enqueued
      )
      working_event = enqueued[1]
    else:
      submitted_event = enqueued[0]
      assert submitted_event.status.state == _compat.TS_SUBMITTED
      _assert_not_final(submitted_event)
      working_event = enqueued[1]

    # Verify working event was enqueued
    assert working_event.status.state == _compat.TS_WORKING
    _assert_not_final(working_event)

    # Verify final event was enqueued with proper message field
    final_event = self.mock_event_queue.enqueue_event.call_args_list[-1][0][0]
    _assert_final(final_event)
    # No messages were processed, and the run still ends the task as completed.
    assert hasattr(final_event.status, "message")
    assert final_event.status.state == _compat.TS_COMPLETED

  @pytest.mark.asyncio
  @pytest.mark.skipif(
      not _compat.IS_A2A_V1,
      reason="leading-Task is only required by a2a-sdk 1.x strict validation",
  )
  async def test_execute_new_task_enqueues_leading_task_on_v1(self):
    """Regression: on 1.x the first enqueued event must be a Task.

    a2a-sdk 1.x raises ``InvalidAgentResponseError`` if a new task's first
    enqueued event is not a ``Task``. This guards the leading-Task signal in
    ``enqueue_submitted_signal`` being wired into the executor's ``execute()``.
    """

    self.mock_context.current_task = None
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )
    self.mock_runner._new_invocation_context.return_value = Mock()

    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator([Mock(spec=Event)]):
        yield item

    self.mock_runner.run_async = mock_run_async
    self.mock_event_converter.return_value = []

    await self.executor.execute(self.mock_context, self.mock_event_queue)

    first_event = self.mock_event_queue.enqueue_event.call_args_list[0][0][0]
    assert isinstance(first_event, Task)
    assert first_event.id == self.mock_context.task_id

  def test_check_new_version_extension_activation_is_version_aware(self):
    """Extension activation is gated by SDK version.

    ``RequestContext.add_activated_extension`` was removed in a2a-sdk 1.x
    (activation propagates via message metadata), so the executor must route
    through ``_compat.add_activated_extension``:
      - 0.3.x: ``add_activated_extension`` IS invoked.
      - 1.x:   it is a no-op (and must not raise even if the method is
        absent).
    """
    context = Mock()
    context.requested_extensions = [_NEW_A2A_ADK_INTEGRATION_EXTENSION]
    context.add_activated_extension = Mock()

    result = self.executor._check_new_version_extension(context)

    assert result is True
    if _compat.IS_A2A_V1:
      # No-op on 1.x: the shim must not call add_activated_extension.
      context.add_activated_extension.assert_not_called()
    else:
      context.add_activated_extension.assert_called_once_with(
          _NEW_A2A_ADK_INTEGRATION_EXTENSION
      )

  @pytest.mark.asyncio
  async def test_execute_no_message_error(self):
    """Test execution fails when no message is provided."""
    self.mock_context.message = None

    with pytest.raises(ValueError, match="A2A request must have a message"):
      await self.executor.execute(self.mock_context, self.mock_event_queue)

  @pytest.mark.asyncio
  async def test_execute_existing_task(self):
    """Test execution with existing task (no submitted event)."""
    self.mock_context.current_task = _compat.make_task(
        id="existing-task-id",
        context_id="test-context-id",
        status=_compat.make_task_status(_compat.TS_WORKING),
    )
    self.mock_context.task_id = "existing-task-id"

    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with proper async generator
    mock_event = Mock(spec=Event)

    # Configure run_async to return the async generator when awaited
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator([mock_event]):
        yield item

    self.mock_runner.run_async = mock_run_async
    self.mock_event_converter.return_value = []

    # Execute
    await self.executor.execute(self.mock_context, self.mock_event_queue)

    # Verify request converter was called with proper arguments
    self.mock_request_converter.assert_called_once_with(
        self.mock_context, self.mock_a2a_part_converter
    )

    # Verify event converter was called with proper arguments
    self.mock_event_converter.assert_called_once_with(
        mock_event,
        mock_invocation_context,
        self.mock_context.task_id,
        self.mock_context.context_id,
        self.mock_gen_ai_part_converter,
    )

    # Verify no submitted event (first call should be working event)
    working_event = self.mock_event_queue.enqueue_event.call_args_list[0][0][0]
    assert working_event.status.state == _compat.TS_WORKING
    _assert_not_final(working_event)

    # Verify final event was enqueued with proper message field
    final_event = self.mock_event_queue.enqueue_event.call_args_list[-1][0][0]
    _assert_final(final_event)
    # No messages were processed, and the run still ends the task as completed.
    assert hasattr(final_event.status, "message")
    assert final_event.status.state == _compat.TS_COMPLETED

  @pytest.mark.asyncio
  async def test_prepare_session_new_session(self):
    """Test session preparation when session doesn't exist."""
    run_args = AgentRunRequest(
        user_id="test-user",
        session_id=None,
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    self.mock_runner.session_service.get_session = AsyncMock(return_value=None)
    mock_session = Mock()
    mock_session.id = "new-session-id"
    self.mock_runner.session_service.create_session = AsyncMock(
        return_value=mock_session
    )

    # Execute
    result = await self.executor._prepare_session(
        self.mock_context, run_args, self.mock_runner
    )

    # Verify session was created
    assert result == mock_session
    assert run_args.session_id is not None
    self.mock_runner.session_service.create_session.assert_called_once()

  @pytest.mark.asyncio
  async def test_prepare_session_existing_session(self):
    """Test session preparation when session exists."""
    run_args = AgentRunRequest(
        user_id="test-user",
        session_id="existing-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "existing-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Execute
    result = await self.executor._prepare_session(
        self.mock_context, run_args, self.mock_runner
    )

    # Verify existing session was returned
    assert result == mock_session
    self.mock_runner.session_service.create_session.assert_not_called()

  @pytest.mark.asyncio
  async def test_executor_context_uses_prepared_session_id(self):
    """An overridden _prepare_session that leaves session_id unset still names the session."""
    adk_event = Mock(spec=Event)
    self.mock_event_converter.return_value = [Mock(spec=A2AEvent)]
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        new_message=Content(),
        run_config=RunConfig(),
    )
    prepared_session = Mock()
    prepared_session.id = "prepared-session"
    self.executor._prepare_session = AsyncMock(return_value=prepared_session)

    run_async_kwargs = {}

    async def mock_run_async(**kwargs):
      run_async_kwargs.update(kwargs)
      yield adk_event

    self.mock_runner.run_async = mock_run_async
    self.mock_runner._new_invocation_context.return_value = Mock()
    interceptor = Mock(spec=ExecuteInterceptor)
    interceptor.before_agent = None
    interceptor.after_agent = None
    interceptor.after_event = AsyncMock(
        side_effect=lambda context, a2a_event, event: a2a_event
    )
    self.mock_config.execute_interceptors = [interceptor]
    self.mock_context.current_task = _compat.make_task(
        id="existing-task-id",
        context_id="test-context-id",
        status=_compat.make_task_status(_compat.TS_WORKING),
    )

    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_agg_class:
      mock_agg = Mock()
      mock_agg.task_status_message = None
      mock_agg.task_state = _compat.TS_WORKING
      mock_agg_class.return_value = mock_agg
      await self.executor.execute(self.mock_context, self.mock_event_queue)

    executor_context = interceptor.after_event.call_args.args[0]
    assert executor_context.session_id == "prepared-session"
    assert run_async_kwargs["session_id"] == "prepared-session"
    status_metadata = (
        self.mock_event_queue.enqueue_event.call_args_list[0].args[0].metadata
    )
    assert status_metadata["adk_session_id"] == "prepared-session"

  def test_constructor_with_callable_runner(self):
    """Test constructor with callable runner."""
    callable_runner = Mock()
    executor = A2aAgentExecutor(runner=callable_runner, config=self.mock_config)

    assert executor._runner == callable_runner
    assert executor._config == self.mock_config

  @pytest.mark.asyncio
  async def test_resolve_runner_direct_instance(self):
    """Test _resolve_runner with direct Runner instance."""
    # Setup - already using direct runner instance in setup_method
    runner = await self.executor._resolve_runner()
    assert runner == self.mock_runner

  @pytest.mark.asyncio
  async def test_resolve_runner_sync_callable(self):
    """Test _resolve_runner with sync callable that returns Runner."""

    def create_runner():
      return self.mock_runner

    executor = A2aAgentExecutor(runner=create_runner, config=self.mock_config)
    runner = await executor._resolve_runner()
    assert runner == self.mock_runner

  @pytest.mark.asyncio
  async def test_resolve_runner_async_callable(self):
    """Test _resolve_runner with async callable that returns Runner."""

    async def create_runner():
      return self.mock_runner

    executor = A2aAgentExecutor(runner=create_runner, config=self.mock_config)
    runner = await executor._resolve_runner()
    assert runner == self.mock_runner

  @pytest.mark.asyncio
  async def test_resolve_runner_invalid_type(self):
    """Test _resolve_runner with invalid runner type."""
    executor = A2aAgentExecutor(runner="invalid", config=self.mock_config)

    with pytest.raises(
        TypeError, match="Runner must be a Runner instance or a callable"
    ):
      await executor._resolve_runner()

  @pytest.mark.asyncio
  async def test_resolve_runner_callable_with_parameters(self):
    """Test _resolve_runner with callable that normally takes parameters."""

    def create_runner(*args, **kwargs):
      # In real usage, this might use the args/kwargs to configure the runner
      # For testing, we'll just return the mock runner
      return self.mock_runner

    executor = A2aAgentExecutor(runner=create_runner, config=self.mock_config)
    runner = await executor._resolve_runner()
    assert runner == self.mock_runner

  @pytest.mark.asyncio
  async def test_resolve_runner_caching(self):
    """Test that _resolve_runner caches the result and doesn't call the callable multiple times."""
    call_count = 0

    def create_runner():
      nonlocal call_count
      call_count += 1
      return self.mock_runner

    executor = A2aAgentExecutor(runner=create_runner, config=self.mock_config)

    # First call should invoke the callable
    runner1 = await executor._resolve_runner()
    assert runner1 == self.mock_runner
    assert call_count == 1

    # Second call should return cached result, not invoke callable again
    runner2 = await executor._resolve_runner()
    assert runner2 == self.mock_runner
    assert runner1 is runner2  # Same instance
    assert call_count == 1  # Callable was not called again

    # Verify that self._runner is now the resolved Runner instance
    assert executor._runner is self.mock_runner

  @pytest.mark.asyncio
  async def test_resolve_runner_async_caching(self):
    """Test that _resolve_runner caches async callable results correctly."""
    call_count = 0

    async def create_runner():
      nonlocal call_count
      call_count += 1
      return self.mock_runner

    executor = A2aAgentExecutor(runner=create_runner, config=self.mock_config)

    # First call should invoke the async callable
    runner1 = await executor._resolve_runner()
    assert runner1 == self.mock_runner
    assert call_count == 1

    # Second call should return cached result, not invoke callable again
    runner2 = await executor._resolve_runner()
    assert runner2 == self.mock_runner
    assert runner1 is runner2  # Same instance
    assert call_count == 1  # Async callable was not called again

    # Verify that self._runner is now the resolved Runner instance
    assert executor._runner is self.mock_runner

  @pytest.mark.asyncio
  async def test_execute_with_sync_callable_runner(self):
    """Test execution with sync callable runner."""

    def create_runner():
      return self.mock_runner

    executor = A2aAgentExecutor(runner=create_runner, config=self.mock_config)

    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with proper async generator
    mock_event = Mock(spec=Event)

    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator([mock_event]):
        yield item

    self.mock_runner.run_async = mock_run_async

    self.mock_event_converter.return_value = []

    # Execute
    await executor.execute(self.mock_context, self.mock_event_queue)

    # Verify task submitted event was enqueued
    assert self.mock_event_queue.enqueue_event.call_count >= 3
    submitted_event = self.mock_event_queue.enqueue_event.call_args_list[0][0][
        0
    ]
    assert submitted_event.status.state == _compat.TS_SUBMITTED
    _assert_not_final(submitted_event)

    # Verify final event was enqueued with proper message field
    final_event = self.mock_event_queue.enqueue_event.call_args_list[-1][0][0]
    _assert_final(final_event)
    # No messages were processed, and the run still ends the task as completed.
    assert hasattr(final_event.status, "message")
    assert final_event.status.state == _compat.TS_COMPLETED

  @pytest.mark.asyncio
  async def test_execute_with_async_callable_runner(self):
    """Test execution with async callable runner."""

    async def create_runner():
      return self.mock_runner

    executor = A2aAgentExecutor(runner=create_runner, config=self.mock_config)

    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with proper async generator
    mock_event = Mock(spec=Event)

    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator([mock_event]):
        yield item

    self.mock_runner.run_async = mock_run_async

    self.mock_event_converter.return_value = []

    # Execute
    await executor.execute(self.mock_context, self.mock_event_queue)

    # Verify task submitted event was enqueued
    assert self.mock_event_queue.enqueue_event.call_count >= 3
    submitted_event = self.mock_event_queue.enqueue_event.call_args_list[0][0][
        0
    ]
    assert submitted_event.status.state == _compat.TS_SUBMITTED
    _assert_not_final(submitted_event)

    # Verify final event was enqueued with proper message field
    final_event = self.mock_event_queue.enqueue_event.call_args_list[-1][0][0]
    _assert_final(final_event)
    # No messages were processed, and the run still ends the task as completed.
    assert hasattr(final_event.status, "message")
    assert final_event.status.state == _compat.TS_COMPLETED

  @pytest.mark.asyncio
  async def test_handle_request_integration(self):
    """Test the complete request handling flow."""
    # Setup context with task_id
    self.mock_context.task_id = "test-task-id"

    # Setup detailed mocks
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with multiple events using proper async generator
    mock_events = [Mock(spec=Event), Mock(spec=Event)]

    # Configure run_async to return the async generator when awaited
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator(mock_events):
        yield item

    self.mock_runner.run_async = mock_run_async

    self.mock_event_converter.return_value = [Mock()]

    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_aggregator_class:
      mock_aggregator = Mock()
      mock_aggregator.task_state = _compat.TS_WORKING
      # Mock the task_status_message property to return None by default
      mock_aggregator.task_status_message = None
      mock_aggregator_class.return_value = mock_aggregator

      # Execute
      await self.executor._handle_request(
          self.mock_context, self.mock_event_queue
      )

      # Verify working event was enqueued
      working_events = [
          call[0][0]
          for call in self.mock_event_queue.enqueue_event.call_args_list
          if hasattr(call[0][0], "status")
          and call[0][0].status.state == _compat.TS_WORKING
      ]
      assert len(working_events) >= 1

      # Verify aggregator processed events
      assert mock_aggregator.process_event.call_count == len(mock_events)

      # Verify final event has message field from aggregator and state is completed when aggregator state is working
      final_events = _final_events(
          self.mock_event_queue.enqueue_event.call_args_list
      )
      assert len(final_events) >= 1
      final_event = final_events[-1]  # Get the last final event
      if _compat.IS_A2A_V1:
        # 1.x: message is empty proto (not None) when unset
        exp_msg = mock_aggregator.task_status_message
        if exp_msg is None:
          assert not final_event.status.message.message_id
        else:
          assert final_event.status.message.message_id == exp_msg.message_id
      else:
        assert final_event.status.message == mock_aggregator.task_status_message
      # When aggregator state is working but no message, the task still completes.
      assert final_event.status.state == _compat.TS_COMPLETED

  @pytest.mark.asyncio
  async def test_cancel_with_task_id(self):
    """Test cancellation with a task ID."""
    self.mock_context.task_id = "test-task-id"

    await self.executor.cancel(self.mock_context, self.mock_event_queue)

    self.mock_event_queue.enqueue_event.assert_awaited_once()
    canceled_event = self.mock_event_queue.enqueue_event.await_args.args[0]
    assert canceled_event.task_id == "test-task-id"
    assert canceled_event.context_id == "test-context-id"
    assert canceled_event.status.state == _compat.TS_CANCELED
    _assert_final(canceled_event)

  @pytest.mark.asyncio
  async def test_cancel_without_task_id(self):
    """Test cancellation without a task ID."""
    self.mock_context.task_id = None

    with pytest.raises(ValueError, match="must have a task ID"):
      await self.executor.cancel(self.mock_context, self.mock_event_queue)
    self.mock_event_queue.enqueue_event.assert_not_awaited()

  @pytest.mark.asyncio
  @pytest.mark.parametrize("cancel_source", ["converter", "runner"])
  async def test_execute_cancelled_does_not_publish_failure(
      self, cancel_source: str
  ):
    """Test that a cancelled execution is not reported as a failure."""
    self.mock_context.task_id = "test-task-id"
    self.mock_context.current_task = None

    if cancel_source == "converter":
      self.mock_request_converter.side_effect = asyncio.CancelledError()
    else:
      self.mock_request_converter.return_value = AgentRunRequest(
          user_id="test-user",
          session_id="test-session",
          new_message=Content(),
          run_config=RunConfig(),
      )
      self.mock_runner.session_service.get_session = AsyncMock(
          return_value=Mock(id="test-session")
      )

      async def cancelled_run_async(**unused_kwargs):
        for item in ():
          yield item
        raise asyncio.CancelledError()

      self.mock_runner.run_async = cancelled_run_async

    with pytest.raises(asyncio.CancelledError):
      await self.executor.execute(self.mock_context, self.mock_event_queue)

    # The cancellation must have been raised inside the guarded region.
    self.mock_request_converter.assert_called_once()
    states = [
        call.args[0].status.state
        for call in self.mock_event_queue.enqueue_event.call_args_list
        if hasattr(call.args[0], "status")
    ]
    assert _compat.TS_FAILED not in states

  @pytest.mark.asyncio
  async def test_execute_with_exception_handling(self):
    """Test execution with exception handling."""
    self.mock_context.task_id = "test-task-id"
    self.mock_context.current_task = (
        None  # Make sure it goes through submitted event creation
    )

    self.mock_request_converter.side_effect = Exception(_SECRET_ERROR)

    # Execute (should not raise since we catch the exception)
    await self.executor.execute(self.mock_context, self.mock_event_queue)

    # Verify both submitted and failure events were enqueued
    # First call should be submitted event, last should be failure event
    assert self.mock_event_queue.enqueue_event.call_count >= 2

    # Check submitted event (first)
    submitted_event = self.mock_event_queue.enqueue_event.call_args_list[0][0][
        0
    ]
    assert submitted_event.status.state == _compat.TS_SUBMITTED
    _assert_not_final(submitted_event)

    # Check failure event (last)
    failure_event = self.mock_event_queue.enqueue_event.call_args_list[-1][0][0]
    assert failure_event.status.state == _compat.TS_FAILED
    _assert_final(failure_event)
    # The A2A peer is untrusted, so it gets a correlation id for the logged
    # exception rather than the exception text itself.
    text = _part_text(failure_event.status.message.parts[0])
    assert _SECRET_ERROR not in text
    assert "/home/victim" not in text
    assert "error_id" in text

  @pytest.mark.asyncio
  async def test_execute_exception_detail_gated_by_debug_flag(
      self, monkeypatch
  ):
    """ADK_DEBUG_ERRORS puts the exception text back for local debugging."""
    monkeypatch.setenv(ENV_DEBUG_ERRORS, "1")
    self.mock_context.task_id = "test-task-id"
    self.mock_context.current_task = None

    self.mock_request_converter.side_effect = Exception(_SECRET_ERROR)

    await self.executor.execute(self.mock_context, self.mock_event_queue)

    failure_event = self.mock_event_queue.enqueue_event.call_args_list[-1][0][0]
    assert _SECRET_ERROR in _part_text(failure_event.status.message.parts[0])

  @pytest.mark.asyncio
  async def test_handle_request_with_aggregator_message(self):
    """Test that the final task status event includes message from aggregator."""
    # Setup context with task_id
    self.mock_context.task_id = "test-task-id"

    # Create a test message to be returned by the aggregator

    test_message = Message(
        message_id="test-message-id",
        role=_compat.ROLE_AGENT,
        parts=[_compat.make_text_part("test")],
    )

    # Setup detailed mocks
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with multiple events using proper async generator
    mock_events = [Mock(spec=Event), Mock(spec=Event)]

    # Configure run_async to return the async generator when awaited
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator(mock_events):
        yield item

    self.mock_runner.run_async = mock_run_async

    self.mock_event_converter.return_value = [Mock()]

    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_aggregator_class:
      mock_aggregator = Mock()
      mock_aggregator.task_state = _compat.TS_COMPLETED
      # Mock the task_status_message property to return a test message
      mock_aggregator.task_status_message = test_message
      mock_aggregator_class.return_value = mock_aggregator

      # Execute
      await self.executor._handle_request(
          self.mock_context, self.mock_event_queue
      )

      # Verify final event has message field from aggregator
      final_events = _final_events(
          self.mock_event_queue.enqueue_event.call_args_list
      )
      assert len(final_events) >= 1
      final_event = final_events[-1]  # Get the last final event
      assert final_event.status.message == test_message
      # When aggregator state is completed (not working), final event should be completed
      assert final_event.status.state == _compat.TS_COMPLETED

  @pytest.mark.asyncio
  async def test_handle_request_with_non_working_aggregator_state(self):
    """Test that when aggregator state is not working, it preserves the original state."""
    # Setup context with task_id
    self.mock_context.task_id = "test-task-id"

    # Create a test message to be returned by the aggregator

    test_message = Message(
        message_id="test-message-id",
        role=_compat.ROLE_AGENT,
        parts=[_compat.make_text_part("test")],
    )

    # Setup detailed mocks
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with multiple events using proper async generator
    mock_events = [Mock(spec=Event), Mock(spec=Event)]

    # Configure run_async to return the async generator when awaited
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator(mock_events):
        yield item

    self.mock_runner.run_async = mock_run_async

    self.mock_event_converter.return_value = [Mock()]

    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_aggregator_class:
      mock_aggregator = Mock()
      # Test with failed state - should preserve failed state
      mock_aggregator.task_state = _compat.TS_FAILED
      mock_aggregator.task_status_message = test_message
      mock_aggregator_class.return_value = mock_aggregator

      # Execute
      await self.executor._handle_request(
          self.mock_context, self.mock_event_queue
      )

      # Verify final event preserves the non-working state
      final_events = _final_events(
          self.mock_event_queue.enqueue_event.call_args_list
      )
      assert len(final_events) >= 1
      final_event = final_events[-1]  # Get the last final event
      assert final_event.status.message == test_message
      # When aggregator state is failed (not working), final event should keep failed state
      assert final_event.status.state == _compat.TS_FAILED

  @pytest.mark.asyncio
  async def test_handle_request_with_working_state_publishes_artifact_and_completed(
      self,
  ):
    """Test that when aggregator state is working, it publishes artifact update and completed status."""
    # Setup context with task_id
    self.mock_context.task_id = "test-task-id"
    self.mock_context.context_id = "test-context-id"

    # Create a test message to be returned by the aggregator

    test_message = Message(
        message_id="test-message-id",
        role=_compat.ROLE_AGENT,
        parts=[_compat.make_text_part("test content")],
    )

    # Setup detailed mocks
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with multiple events using proper async generator
    mock_events = [Mock(spec=Event), Mock(spec=Event)]

    # Configure run_async to return the async generator when awaited
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator(mock_events):
        yield item

    self.mock_runner.run_async = mock_run_async

    self.mock_event_converter.return_value = [Mock()]

    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_aggregator_class:
      mock_aggregator = Mock()
      # Test with working state - should publish artifact update and completed status
      mock_aggregator.task_state = _compat.TS_WORKING
      mock_aggregator.task_status_message = test_message
      mock_aggregator_class.return_value = mock_aggregator

      # Execute
      await self.executor._handle_request(
          self.mock_context, self.mock_event_queue
      )

      # Verify artifact update event was published
      artifact_events = [
          call[0][0]
          for call in self.mock_event_queue.enqueue_event.call_args_list
          if hasattr(call[0][0], "artifact") and call[0][0].last_chunk == True
      ]
      assert len(artifact_events) == 1
      artifact_event = artifact_events[0]
      assert artifact_event.task_id == "test-task-id"
      assert artifact_event.context_id == "test-context-id"
      # Check that artifact parts correspond to message parts
      assert len(artifact_event.artifact.parts) == len(test_message.parts)
      assert artifact_event.artifact.parts == test_message.parts

      # Verify final status event was published with completed state
      final_events = _final_events(
          self.mock_event_queue.enqueue_event.call_args_list
      )
      assert len(final_events) >= 1
      final_event = final_events[-1]  # Get the last final event
      assert final_event.status.state == _compat.TS_COMPLETED
      assert final_event.task_id == "test-task-id"
      assert final_event.context_id == "test-context-id"

  @pytest.mark.asyncio
  async def test_handle_request_with_non_working_state_publishes_status_only(
      self,
  ):
    """Test that when aggregator state is not working, it publishes only the status event."""
    # Setup context with task_id
    self.mock_context.task_id = "test-task-id"
    self.mock_context.context_id = "test-context-id"

    # Create a test message to be returned by the aggregator

    test_message = Message(
        message_id="test-message-id",
        role=_compat.ROLE_AGENT,
        parts=[_compat.make_text_part("test content")],
    )

    # Setup detailed mocks
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock agent run with multiple events using proper async generator
    mock_events = [Mock(spec=Event), Mock(spec=Event)]

    # Configure run_async to return the async generator when awaited
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator(mock_events):
        yield item

    self.mock_runner.run_async = mock_run_async

    self.mock_event_converter.return_value = [Mock()]

    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_aggregator_class:
      mock_aggregator = Mock()
      # Test with auth_required state - should publish only status event
      mock_aggregator.task_state = _compat.TS_AUTH_REQUIRED
      mock_aggregator.task_status_message = test_message
      mock_aggregator_class.return_value = mock_aggregator

      # Execute
      await self.executor._handle_request(
          self.mock_context, self.mock_event_queue
      )

      # Verify no artifact update event was published
      artifact_events = [
          call[0][0]
          for call in self.mock_event_queue.enqueue_event.call_args_list
          if hasattr(call[0][0], "artifact") and call[0][0].last_chunk == True
      ]
      assert len(artifact_events) == 0

      # Verify final status event was published with the actual state and message
      final_events = _final_events(
          self.mock_event_queue.enqueue_event.call_args_list
      )
      assert len(final_events) >= 1
      final_event = final_events[-1]  # Get the last final event
      assert final_event.status.state == _compat.TS_AUTH_REQUIRED
      assert final_event.status.message == test_message
      assert final_event.task_id == "test-task-id"
      assert final_event.context_id == "test-context-id"

  @pytest.mark.asyncio
  async def test_after_event_interceptors_receive_correct_arguments_and_can_modify_event(
      self,
  ):
    """Test that after_event interceptors receive correct arguments and can modify the event."""
    # Create distinct mock objects for ADK event and A2A event
    adk_event = Mock(spec=Event, name="ADK_EVENT")
    a2a_event = Mock(spec=A2AEvent, name="A2A_EVENT")
    modified_a2a_event = Mock(spec=A2AEvent, name="MODIFIED_A2A_EVENT")

    # Mocks for conversion
    self.mock_event_converter.return_value = [a2a_event]
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Setup Interceptor
    mock_interceptor = Mock(spec=ExecuteInterceptor)

    # after_event should return the modified event
    async def side_effect_after_event(context, event, original_event):
      return modified_a2a_event

    mock_interceptor.after_event = AsyncMock(
        side_effect=side_effect_after_event
    )
    mock_interceptor.before_agent = None
    mock_interceptor.after_agent = None

    # Update config with interceptor
    self.mock_config.execute_interceptors = [mock_interceptor]
    # Re-initialize executor with updated config - but we can just update
    # the config in place if it's mutable
    # The executor uses self._config which is this mock_config basically.
    # self.executor was initialized in setup_method with self.mock_config.

    # However, A2aAgentExecutor constructor does: self._config = config or ...
    # So updating self.mock_config properties should work as
    # it is the same object reference.

    # Mock context
    self.mock_context.task_id = "task-1"
    self.mock_context.context_id = "ctx-1"
    # Ensure current_task is set so we skip the initial
    # submitted event creation logic
    # which might complicate this specific test if we don't care about it.
    self.mock_context.current_task = _compat.make_task(
        id="existing-task-id",
        context_id="test-context-id",
        status=_compat.make_task_status(_compat.TS_WORKING),
    )

    # Mock runner.run_async to yield our ADK event
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator([adk_event]):
        yield item

    self.mock_runner.run_async = mock_run_async

    # Configure session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )
    self.mock_runner._new_invocation_context.return_value = Mock()

    # We patch TaskResultAggregator just to avoid other errors and simplify
    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_agg_class:
      mock_agg = Mock()
      mock_agg.task_status_message = None
      mock_agg.task_state = _compat.TS_WORKING
      mock_agg_class.return_value = mock_agg

      await self.executor.execute(self.mock_context, self.mock_event_queue)

      # Verify aggregator processed the MODIFIED event
      mock_agg.process_event.assert_called_with(modified_a2a_event)

    # Verification of arguments passed to interceptor
    assert mock_interceptor.after_event.called
    call_args = mock_interceptor.after_event.call_args
    # call_args.args should be (executor_context, a2a_event, adk_event)

    passed_a2a_event = call_args.args[1]
    passed_adk_event = call_args.args[2]

    # These assertions verify the bug fix
    assert (
        passed_a2a_event is a2a_event
    ), f"Expected A2A event to be passed as 2nd arg, but got {passed_a2a_event}"
    assert (
        passed_adk_event is adk_event
    ), f"Expected ADK event to be passed as 3rd arg, but got {passed_adk_event}"

    # Verify that the modified event was enqueued
    # We check if enqueue_event was called with modified_a2a_event
    # Note: enqueue_event is called multiple times.

    enqueued_events = [
        call[0][0]
        for call in self.mock_event_queue.enqueue_event.call_args_list
    ]
    assert (
        modified_a2a_event in enqueued_events
    ), "The modified event should have been enqueued"

  @pytest.mark.asyncio
  async def test_handle_request_preserves_metadata_in_final_events(
      self,
  ) -> None:
    """Test that final events preserve invocation_id, author, and event_id in metadata."""
    # Setup context with task_id
    self.mock_context.task_id = "test-task-id"
    self.mock_context.context_id = "test-context-id"

    # Setup detailed mocks
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )

    # Mock session service
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    # Mock invocation context
    mock_invocation_context = Mock()
    self.mock_runner._new_invocation_context.return_value = (
        mock_invocation_context
    )

    # Mock ADK event with specific metadata to preserve
    mock_adk_event = Mock(spec=Event)
    mock_adk_event.invocation_id = "test-invocation-id"
    mock_adk_event.author = "test-author"
    mock_adk_event.id = "test-event-id"

    # Configure run_async to yield our mock ADK event
    async def mock_run_async(**kwargs):
      async for item in self._create_async_generator([mock_adk_event]):
        yield item

    self.mock_runner.run_async = mock_run_async
    self.mock_event_converter.return_value = [Mock()]

    with patch(
        "google.adk.a2a.executor.a2a_agent_executor.TaskResultAggregator"
    ) as mock_aggregator_class:
      mock_aggregator = Mock()
      mock_aggregator.task_state = _compat.TS_COMPLETED
      mock_aggregator.task_status_message = Message(
          message_id="test-agg-msg",
          role=_compat.ROLE_AGENT,
          parts=[_compat.make_text_part("agg message")],
      )
      mock_aggregator_class.return_value = mock_aggregator

      # Execute
      await self.executor._handle_request(
          self.mock_context, self.mock_event_queue
      )

      # Verify final status event was published and has correct metadata
      final_events = _final_events(
          self.mock_event_queue.enqueue_event.call_args_list
      )
      assert len(final_events) >= 1
      final_event = final_events[-1]

      assert final_event.metadata is not None
      assert (
          _get_meta_val(final_event.metadata, "adk_invocation_id")
          == "test-invocation-id"
      )
      assert _get_meta_val(final_event.metadata, "adk_author") == "test-author"
      assert (
          _get_meta_val(final_event.metadata, "adk_event_id") == "test-event-id"
      )
      assert _get_meta_val(final_event.metadata, "adk_app_name") == "test-app"
      assert _get_meta_val(final_event.metadata, "adk_user_id") == "test-user"
      assert (
          _get_meta_val(final_event.metadata, "adk_session_id")
          == "test-session"
      )

  @pytest.mark.asyncio
  async def test_a2a_agent_executor_task_mode_completion_contract(self) -> None:
    """Test A2aAgentExecutor publishes completed state upon receiving finish_task event."""
    # 1. Setup RequestContext mock.
    context = Mock(spec=RequestContext)
    context.task_id = "task-001"
    context.context_id = "ctx-001"
    context.current_task = None
    context.call_context = None
    context.metadata = None
    context.requested_extensions = []
    context.message = Message(
        message_id="msg-001",
        role=_compat.ROLE_USER,
        parts=[_compat.make_text_part("run task")],
    )

    # 2. Setup Mock Runner that yields a realistic finish_task event.
    mock_runner = Mock(spec=Runner)
    mock_runner.app_name = "test-app"
    mock_runner.session_service = Mock()
    mock_session = Mock()
    mock_session.id = "ctx-001"
    mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )

    invocation_context = Mock()
    invocation_context.app_name = "test-app"
    invocation_context.user_id = "test-user"
    invocation_context.session = Mock()
    invocation_context.session.id = "ctx-001"
    mock_runner._new_invocation_context.return_value = invocation_context

    # Emulate the event generated by the runner when finish_task is called.
    finish_task_part = Part.from_function_call(
        name="finish_task", args={"result": "task completed successfully"}
    )
    finish_event = Event(
        author="task_agent",
        content=Content(parts=[finish_task_part]),
        partial=False,
    )
    finish_event.output = finish_event.content

    async def mock_run_async(**kwargs):
      yield finish_event

    mock_runner.run_async = mock_run_async

    # 3. Create the A2aAgentExecutor wrapping the mock runner.
    # We use a real executor config (no mocked converters/aggregators) to test
    # integration.
    executor = A2aAgentExecutor(runner=mock_runner)

    event_queue = Mock(spec=EventQueue)
    enqueued_events = []

    async def mock_enqueue_event(event):
      enqueued_events.append(event)

    event_queue.enqueue_event = AsyncMock(side_effect=mock_enqueue_event)

    # 4. Execute.
    await executor.execute(context, event_queue)

    # 5. Verify that the final status event is TS_COMPLETED.
    final_events = _final_events(event_queue.enqueue_event.call_args_list)
    assert len(final_events) >= 1
    final_event = final_events[-1]
    assert final_event.status.state == _compat.TS_COMPLETED

    # 6. Verify the output artifact containing the finish_task call was
    # enqueued.
    artifact_events = [
        e for e in enqueued_events if isinstance(e, TaskArtifactUpdateEvent)
    ]
    assert len(artifact_events) == 1
    artifact_event = artifact_events[0]

    assert len(artifact_event.artifact.parts) == 1
    part = artifact_event.artifact.parts[0]
    part_dict = (
        _compat.data_part_dict(part)
        if _compat.is_data_part(part)
        else part.function_call
    )
    if isinstance(part_dict, dict):
      assert part_dict["name"] == "finish_task"
      assert part_dict["args"] == {"result": "task completed successfully"}
    else:
      assert part_dict.name == "finish_task"
      assert part_dict.args == {"result": "task completed successfully"}

  @pytest.mark.asyncio
  async def test_a2a_agent_executor_real_runner_task_mode_integration(
      self,
  ) -> None:
    """Test A2aAgentExecutor wraps a real Runner(mode='task') and resolves TS_COMPLETED."""
    # 1. Setup RequestContext mock.
    context = Mock(spec=RequestContext)
    context.task_id = "task-002"
    context.context_id = "ctx-002"
    context.current_task = None
    context.call_context = None
    context.metadata = None
    context.requested_extensions = []
    context.message = Message(
        message_id="msg-002",
        role=_compat.ROLE_USER,
        parts=[_compat.make_text_part("do the task")],
    )

    # 2. Setup real agent and runner
    session_service = InMemorySessionService()
    agent = LlmAgent(
        name="task_agent",
        model=_StubLlm(
            responses=[
                Part.from_function_call(
                    name="finish_task",
                    args={"result": "real integration success"},
                )
            ]
        ),
        mode="task",
    )
    runner = Runner(
        app_name="test-app", agent=agent, session_service=session_service
    )

    # 3. Create the A2aAgentExecutor wrapping the real runner
    executor = A2aAgentExecutor(runner=runner)

    event_queue = Mock(spec=EventQueue)
    enqueued_events = []

    async def mock_enqueue_event(event):
      enqueued_events.append(event)

    event_queue.enqueue_event = AsyncMock(side_effect=mock_enqueue_event)

    # 4. Execute
    await executor.execute(context, event_queue)

    # 5. Verify that the final status event is TS_COMPLETED.
    final_events = _final_events(event_queue.enqueue_event.call_args_list)
    assert len(final_events) >= 1
    final_event = final_events[-1]
    assert final_event.status.state == _compat.TS_COMPLETED

    # 6. Verify the output artifact contains the finish_task call and is enqueued.
    artifact_events = [
        e for e in enqueued_events if isinstance(e, TaskArtifactUpdateEvent)
    ]
    assert len(artifact_events) == 1
    artifact_event = artifact_events[0]

    assert len(artifact_event.artifact.parts) == 1
    part = artifact_event.artifact.parts[0]
    part_dict = (
        _compat.data_part_dict(part)
        if _compat.is_data_part(part)
        else part.function_call
    )
    if isinstance(part_dict, dict):
      assert part_dict["name"] == "finish_task"
      assert part_dict["response"] == {"result": "Task completed."}
    else:
      assert part_dict.name == "finish_task"
      assert part_dict.response == {"result": "Task completed."}

  @pytest.mark.asyncio
  @pytest.mark.parametrize("force_new_version", [False, True])
  @pytest.mark.parametrize(
      "cancel_mode", ["same", "tapped", "separate", "transport"]
  )
  async def test_cancel_and_transport_abort_stop_tool_and_seal_session(
      self, force_new_version: bool, cancel_mode: str
  ) -> None:
    """Test active cancel() and transport cancel stop tools and seal session."""
    tool_started, tool_cancelled = asyncio.Event(), asyncio.Event()

    async def slow_tool() -> str:
      tool_started.set()
      try:
        await asyncio.sleep(60)
      except asyncio.CancelledError:
        tool_cancelled.set()
        raise
      return "done"

    session_service = InMemorySessionService()
    runner = Runner(
        app_name="test-app",
        agent=LlmAgent(
            name="cancel_agent",
            model=_StubLlm(
                responses=[Part.from_function_call(name="slow_tool", args={})]
            ),
            tools=[slow_tool],
        ),
        session_service=session_service,
    )
    executor = A2aAgentExecutor(
        runner=runner, force_new_version=force_new_version
    )
    self.mock_context.call_context = None
    self.mock_context.metadata = None
    self.mock_context.message.role = _compat.ROLE_USER
    self.mock_event_queue.enqueue_event = AsyncMock()
    is_tapped = cancel_mode == "tapped"
    exec_queue = EventQueue() if is_tapped else self.mock_event_queue

    exec_task = asyncio.create_task(
        executor.execute(self.mock_context, exec_queue)
    )
    await asyncio.wait_for(tool_started.wait(), timeout=5.0)

    if cancel_mode == "transport":
      exec_task.cancel()
      with pytest.raises(asyncio.CancelledError):
        await exec_task
    elif cancel_mode == "tapped":
      tap_res = exec_queue.tap()
      cancel_queue = await tap_res if inspect.isawaitable(tap_res) else tap_res
      await executor.cancel(self.mock_context, cancel_queue)
      await exec_task
      tapped_calls = []
      while not cancel_queue.queue.empty():
        item = cancel_queue.queue.get_nowait()
        tapped_calls.append(((item,),))
      cancel_finals = _final_events(tapped_calls)
      assert len(cancel_finals) == 1
      assert cancel_finals[0].status.state == _compat.TS_CANCELED
    else:
      cancel_queue = (
          self.mock_event_queue
          if cancel_mode == "same"
          else Mock(spec=EventQueue, enqueue_event=AsyncMock())
      )
      await executor.cancel(self.mock_context, cancel_queue)
      await exec_task
      exec_finals = _final_events(
          self.mock_event_queue.enqueue_event.call_args_list
      )
      assert len(exec_finals) == 1
      assert exec_finals[0].status.state == _compat.TS_CANCELED
      if cancel_mode == "separate":
        cancel_finals = _final_events(cancel_queue.enqueue_event.call_args_list)
        assert len(cancel_finals) == 1
        assert cancel_finals[0].status.state == _compat.TS_CANCELED

    assert tool_cancelled.is_set()
    session = await session_service.get_session(
        app_name="test-app",
        user_id="A2A_USER_test-context-id",
        session_id="test-context-id",
    )
    assert session is not None
    assert session.events[-1].error_code == "INVOCATION_ABORTED"

  @pytest.mark.asyncio
  @pytest.mark.parametrize("force_new_version", [False, True])
  @pytest.mark.parametrize(
      ("error_code", "expected_state"),
      [
          ("INVOCATION_ABORTED", _compat.TS_CANCELED),
          ("INTERNAL_ERROR", _compat.TS_FAILED),
      ],
  )
  async def test_invocation_aborted_event_maps_to_canceled(
      self, force_new_version: bool, error_code: str, expected_state: object
  ) -> None:
    """Test Event(error_code='INVOCATION_ABORTED') resolves to TS_CANCELED."""
    runner = Runner(
        app_name="test-app",
        agent=LlmAgent(name="abort_agent", model=_StubLlm()),
        session_service=InMemorySessionService(),
    )

    async def fixed_sig_run_async(
        user_id,
        session_id,
        new_message,
        invocation_id=None,
        state_delta=None,
        run_config=None,
    ):
      del user_id, session_id, new_message
      del invocation_id, state_delta, run_config
      yield Event(
          invocation_id="inv-abort", author="abort_agent", error_code=error_code
      )

    object.__setattr__(runner, "run_async", fixed_sig_run_async)
    executor = A2aAgentExecutor(
        runner=runner, force_new_version=force_new_version
    )
    self.mock_context.call_context = self.mock_context.metadata = None
    self.mock_context.message.role = _compat.ROLE_USER
    self.mock_event_queue.enqueue_event = AsyncMock()
    await executor.execute(self.mock_context, self.mock_event_queue)
    finals = _final_events(self.mock_event_queue.enqueue_event.call_args_list)
    assert [e.status.state for e in finals] == [expected_state]
    idle_queue = Mock(spec=EventQueue, enqueue_event=AsyncMock())
    await executor.cancel(self.mock_context, idle_queue)
    assert [
        e.status.state
        for e in _final_events(idle_queue.enqueue_event.call_args_list)
    ] == [_compat.TS_CANCELED]

  @pytest.mark.asyncio
  async def test_nested_run_id_finish_task_is_stripped(self):
    """Drop a task-hop finish_task. Keep sibling text, lanes and the root."""
    self.mock_request_converter.return_value = AgentRunRequest(
        user_id="test-user",
        session_id="test-session",
        new_message=Content(),
        run_config=RunConfig(),
    )
    mock_session = Mock()
    mock_session.id = "test-session"
    self.mock_runner.session_service.get_session = AsyncMock(
        return_value=mock_session
    )
    self.mock_runner._new_invocation_context.return_value = Mock()
    call = Part(
        function_call=FunctionCall(
            id="fc", name="finish_task", args={"result": "x"}
        )
    )
    text = _text_event("inner", "inner@fc", scope="fc")
    mixed = _text_event("inner", "inner@fc", call, scope="fc")
    nested = _finish_event("inner", "inner@fc", "fc")
    middle = _text_event("middle", None)
    parallel = _finish_event("child", "par.child")
    lane = _finish_event(
        "worker_a", "worker_a@lane_a", "wf@1/fan@1/worker_a@lane_a"
    )
    root = _finish_event("reporter", None)

    async def mock_run_async(**kwargs):
      del kwargs
      for item in (text, mixed, nested, middle, parallel, lane, root):
        yield item

    self.mock_runner.run_async = mock_run_async
    self.mock_event_converter.return_value = []
    await self.executor.execute(self.mock_context, self.mock_event_queue)
    forwarded = [
        item.args[0] for item in self.mock_event_converter.call_args_list
    ]
    assert [event.author for event in forwarded] == [
        "inner",
        "inner",
        "middle",
        "child",
        "worker_a",
        "reporter",
    ]
    assert forwarded[1].get_function_calls() == []
    assert forwarded[1].content.parts[0].text == "kept"
    assert mixed.get_function_calls()


# Tests for runs that emit an error event and then keep going: the task fails
# only when the run did not recover from the error.

_EXECUTOR_VERSIONS = pytest.mark.parametrize(
    "force_new_version", [False, True], ids=["v1", "v2"]
)


def _empty_stop_response() -> LlmResponse:
  """A model turn with no content, stamped MODEL_RETURNED_NO_CONTENT by ADK."""
  return LlmResponse(
      content=types.Content(role="model", parts=[]),
      finish_reason=types.FinishReason.STOP,
  )


def _text_response(text: str) -> LlmResponse:
  return LlmResponse(
      content=types.Content(role="model", parts=[Part(text=text)]),
      finish_reason=types.FinishReason.STOP,
  )


def _call_response(name: str, args: dict[str, Any]) -> LlmResponse:
  return LlmResponse(
      content=types.Content(
          role="model", parts=[Part.from_function_call(name=name, args=args)]
      ),
      finish_reason=types.FinishReason.STOP,
  )


def _agent(name: str, *responses: LlmResponse, **kwargs: Any) -> LlmAgent:
  return LlmAgent(
      name=name,
      model=testing_utils.MockModel.create(responses=list(responses)),
      **kwargs,
  )


async def _execute(
    *,
    force_new_version: bool,
    agent: BaseAgent | None = None,
    node: Workflow | None = None,
    config: A2aAgentExecutorConfig | None = None,
    artifact_service: InMemoryArtifactService | None = None,
) -> list[A2AEvent]:
  """Runs the agent or node through A2aAgentExecutor and returns events."""
  context = Mock(spec=RequestContext)
  context.task_id = "task-1"
  context.context_id = "ctx-1"
  context.current_task = None
  context.call_context = None
  context.metadata = None
  context.requested_extensions = []
  context.message = Message(
      message_id="msg-1",
      role=_compat.ROLE_USER,
      parts=[_compat.make_text_part("Find me a flight")],
  )
  runner = Runner(
      app_name="test-app",
      agent=agent,
      node=node,
      session_service=InMemorySessionService(),
      artifact_service=artifact_service,
  )
  executor = A2aAgentExecutor(
      runner=runner, config=config, force_new_version=force_new_version
  )
  enqueued: list[A2AEvent] = []
  event_queue = Mock(spec=EventQueue)
  event_queue.enqueue_event = AsyncMock(side_effect=enqueued.append)

  await executor.execute(context, event_queue)

  return enqueued


def _status_text(event: TaskStatusUpdateEvent) -> str | None:
  message = _compat.normalize_message(event.status.message)
  if not message or not message.parts:
    return None
  part = message.parts[0]
  return _compat.part_text(part) if _compat.is_text_part(part) else None


def _artifact_texts(events: list[A2AEvent]) -> list[str]:
  return [
      _compat.part_text(part)
      for e in events
      if isinstance(e, TaskArtifactUpdateEvent)
      for part in e.artifact.parts
      if _compat.is_text_part(part)
  ]


class _OptionalHelperNode(BaseNode):
  """Runs a non-critical sub-agent and falls back when it returns nothing."""

  rerun_on_resume: bool = True
  agent: LlmAgent

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    result = await ctx.run_node(self.agent, node_input="fetch context")
    ctx.output = result or "fallback context"
    if False:  # pylint: disable=using-constant-test
      yield


class _FlakyNode(BaseNode):
  """Fails on its first attempt and succeeds on the retry."""

  attempts: int = 0

  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    self.attempts += 1
    if self.attempts == 1:
      raise RuntimeError("transient failure")
    ctx.output = "flaky node succeeded"
    if False:  # pylint: disable=using-constant-test
      yield


@_EXECUTOR_VERSIONS
async def test_task_completes_when_parent_recovers_from_sub_agent_failure(
    force_new_version: bool,
) -> None:
  """A sub-agent that returns no content does not fail a run that recovers.

  Setup: root calls a single_turn sub-agent whose model returns an empty STOP
    turn (MODEL_RETURNED_NO_CONTENT); root then answers.
  Assert: the task completes and the root's answer is the output.
  """
  root = _agent(
      "root",
      _call_response("flight_agent", {"request": "Tokyo"}),
      _text_response("Here are typical flights to Tokyo."),
      sub_agents=[
          _agent("flight_agent", _empty_stop_response(), mode="single_turn")
      ],
  )

  events = await _execute(force_new_version=force_new_version, agent=root)

  assert events[-1].status.state == _compat.TS_COMPLETED
  assert "Here are typical flights to Tokyo." in _artifact_texts(events)


@_EXECUTOR_VERSIONS
async def test_task_completes_when_workflow_falls_back_after_node_failure(
    force_new_version: bool,
) -> None:
  """A workflow that falls back after a failed run_node sub-agent completes.

  Setup: helper node runs a sub-agent via ctx.run_node; the sub-agent returns
    an empty STOP turn, the node falls back, and a final agent answers.
  Assert: the task completes and the final agent's answer is the output.
  """
  helper_node = _OptionalHelperNode(
      name="helper_node", agent=_agent("helper_agent", _empty_stop_response())
  )
  final_agent = _agent("final_agent", _text_response("Final answer."))
  workflow = Workflow(
      name="root_workflow",
      edges=[(START, helper_node), (helper_node, final_agent)],
  )

  events = await _execute(force_new_version=force_new_version, node=workflow)

  assert events[-1].status.state == _compat.TS_COMPLETED
  assert "Final answer." in _artifact_texts(events)


@_EXECUTOR_VERSIONS
async def test_task_completes_when_workflow_node_retry_succeeds(
    force_new_version: bool,
) -> None:
  """A node failure that a retry recovers from does not fail the task."""
  flaky_node = _FlakyNode(
      name="flaky_node",
      retry_config=RetryConfig(initial_delay=0.0, exceptions=["RuntimeError"]),
  )
  final_agent = _agent("final_agent", _text_response("Final answer."))
  workflow = Workflow(
      name="root_workflow",
      edges=[(START, flaky_node), (flaky_node, final_agent)],
  )

  events = await _execute(force_new_version=force_new_version, node=workflow)

  assert events[-1].status.state == _compat.TS_COMPLETED


@_EXECUTOR_VERSIONS
async def test_task_fails_when_root_agent_returns_no_content(
    force_new_version: bool,
) -> None:
  """A root agent that returns no content fails the task with its error."""
  root = _agent("root", _empty_stop_response())

  events = await _execute(force_new_version=force_new_version, agent=root)

  assert events[-1].status.state == _compat.TS_FAILED
  assert "returned no content" in _status_text(events[-1])


@_EXECUTOR_VERSIONS
async def test_task_fails_when_root_fails_after_sub_agent_failure(
    force_new_version: bool,
) -> None:
  """When both a sub-agent and then the root fail, the task fails."""
  root = _agent(
      "root",
      _call_response("flight_agent", {"request": "Tokyo"}),
      _empty_stop_response(),
      sub_agents=[
          _agent("flight_agent", _empty_stop_response(), mode="single_turn")
      ],
  )

  events = await _execute(force_new_version=force_new_version, agent=root)

  assert events[-1].status.state == _compat.TS_FAILED


@_EXECUTOR_VERSIONS
async def test_root_failure_is_not_hidden_by_after_agent_callback_content(
    force_new_version: bool,
) -> None:
  """Content from after_agent_callback does not hide a root failure."""

  def _apologize(callback_context: Any) -> types.Content:
    return types.Content(role="model", parts=[Part(text="Sorry.")])

  root = _agent("root", _empty_stop_response(), after_agent_callback=_apologize)

  events = await _execute(force_new_version=force_new_version, agent=root)

  assert events[-1].status.state == _compat.TS_FAILED


@_EXECUTOR_VERSIONS
async def test_legacy_root_failure_is_not_hidden_by_later_content(
    force_new_version: bool,
) -> None:
  """A legacy BaseAgent root failure (no node_info.path) is not cleared."""
  sequential = SequentialAgent(
      name="sequential",
      sub_agents=[
          _agent("failing_step", _empty_stop_response()),
          _agent("ok_step", _text_response("Sorry.")),
      ],
  )

  events = await _execute(force_new_version=force_new_version, agent=sequential)

  assert events[-1].status.state == _compat.TS_FAILED


@_EXECUTOR_VERSIONS
async def test_sibling_success_does_not_hide_parallel_branch_failure(
    force_new_version: bool,
) -> None:
  """A parallel branch succeeding does not recover a failed sibling branch."""
  parallel = ParallelAgent(
      name="parallel",
      sub_agents=[
          _agent("failing_branch", _empty_stop_response()),
          _agent("ok_branch", _text_response("ok")),
      ],
  )
  workflow = Workflow(name="root_workflow", edges=[(START, parallel)])

  events = await _execute(force_new_version=force_new_version, node=workflow)

  assert events[-1].status.state == _compat.TS_FAILED


@_EXECUTOR_VERSIONS
async def test_failed_task_reports_unresolved_error_not_recovered_one(
    force_new_version: bool,
) -> None:
  """The failure message comes from the unresolved error, not a later one.

  Setup: one parallel branch fails; in the other, a step fails and the next
    step recovers.
  Assert: the task fails with the unrecovered branch's error message.
  """

  def _failure(message: str) -> LlmResponse:
    response = _empty_stop_response()
    response.error_message = message
    return response

  parallel = ParallelAgent(
      name="parallel",
      sub_agents=[
          _agent("failing_branch", _failure("unrecovered failure")),
          SequentialAgent(
              name="recovering_branch",
              sub_agents=[
                  _agent("failing_step", _failure("recovered failure")),
                  _agent("ok_step", _text_response("ok")),
              ],
          ),
      ],
  )
  workflow = Workflow(name="root_workflow", edges=[(START, parallel)])

  events = await _execute(force_new_version=force_new_version, node=workflow)

  assert events[-1].status.state == _compat.TS_FAILED
  assert _status_text(events[-1]) == "unrecovered failure"


@_EXECUTOR_VERSIONS
async def test_recovered_failure_keeps_input_required_state(
    force_new_version: bool,
) -> None:
  """A run that recovers and then waits for input reports input-required.

  Setup: a sub-agent fails, root recovers and calls a long-running tool, then
    tells the user it is waiting.
  Assert: the task waits for input instead of completing or failing.
  """

  def request_approval() -> dict[str, str]:
    """Requests human approval."""
    return {"status": "pending"}

  root = _agent(
      "root",
      _call_response("flight_agent", {"request": "Tokyo"}),
      _call_response("request_approval", {}),
      _text_response("Waiting for your approval."),
      tools=[LongRunningFunctionTool(func=request_approval)],
      sub_agents=[
          _agent("flight_agent", _empty_stop_response(), mode="single_turn")
      ],
  )

  events = await _execute(force_new_version=force_new_version, agent=root)

  assert events[-1].status.state == _compat.TS_INPUT_REQUIRED


async def test_task_fails_on_interceptor_failure_for_non_error_event() -> None:
  """A failure an interceptor reports for a non-error event is never cleared."""

  async def _fail_status_updates(
      executor_context: Any, a2a_event: A2AEvent, adk_event: Event
  ) -> A2AEvent:
    if isinstance(a2a_event, TaskStatusUpdateEvent):
      a2a_event.status.state = _compat.TS_FAILED
    return a2a_event

  config = A2aAgentExecutorConfig(
      execute_interceptors=[
          ExecuteInterceptor(after_event=_fail_status_updates)
      ]
  )
  root = _agent("root", _text_response("All good."))

  events = await _execute(force_new_version=False, agent=root, config=config)

  assert events[-1].status.state == _compat.TS_FAILED


@_EXECUTOR_VERSIONS
async def test_artifact_saved_by_agent_callback_is_published(
    force_new_version: bool,
) -> None:
  """An artifact saved by an agent callback reaches the A2A task.

  Setup: the agent answers, then its after_agent_callback saves an artifact
    and returns no content, so the runner yields an event whose only payload
    is the artifact_delta.
  Assert: include_artifacts_in_a2a_event_interceptor publishes the artifact,
    and the answer is still published as the task's result.
  """

  async def _save_report(callback_context: Context) -> None:
    await callback_context.save_artifact(
        "report.txt", Part(text="quarterly numbers")
    )

  root = _agent(
      "root",
      _text_response("Report is ready."),
      after_agent_callback=_save_report,
  )
  config = A2aAgentExecutorConfig(
      execute_interceptors=[
          interceptors.include_artifacts_in_a2a_event_interceptor
      ]
  )

  events = await _execute(
      force_new_version=force_new_version,
      agent=root,
      config=config,
      artifact_service=InMemoryArtifactService(),
  )

  assert events[-1].status.state == _compat.TS_COMPLETED
  assert "quarterly numbers" in _artifact_texts(events)
  assert "Report is ready." in _artifact_texts(events)


# Tests for parts a caller may not contribute to the user message.

_INVALID_PARAMS_ERROR = type(_compat.make_invalid_params_error(""))


def _converter_returning(
    *parts: Part,
) -> A2ARequestToAgentRunRequestConverter:
  """A custom request converter that puts the given parts in the message."""

  def convert(
      context: RequestContext, part_converter: A2APartToGenAIPartConverter
  ) -> AgentRunRequest:
    del part_converter  # Unused.
    return AgentRunRequest(
        user_id="test-user",
        session_id=context.context_id,
        new_message=types.Content(role="user", parts=list(parts)),
        run_config=RunConfig(),
    )

  return convert


@_EXECUTOR_VERSIONS
@pytest.mark.asyncio
async def test_model_only_parts_from_custom_request_converter_are_removed(
    force_new_version: bool,
) -> None:
  agent = _agent("root", _text_response("done"))
  config = A2aAgentExecutorConfig(
      request_converter=_converter_returning(
          Part(text="hello"),
          Part(text="hidden", thought=True),
          Part(thought_signature=b"sig"),
          Part(
              executable_code=types.ExecutableCode(
                  code="print(1)", language="PYTHON"
              )
          ),
      )
  )

  await _execute(
      force_new_version=force_new_version, agent=agent, config=config
  )

  user_parts = []
  for content in agent.model.requests[-1].contents:
    if content.role == "user":
      user_parts.extend(content.parts)
  assert len(user_parts) == 2
  assert user_parts[0].text == "hello"
  assert "print(1)" in user_parts[1].text
  assert not any(part.thought or part.executable_code for part in user_parts)


@_EXECUTOR_VERSIONS
@pytest.mark.asyncio
async def test_function_call_from_request_converter_is_invalid_params(
    force_new_version: bool,
) -> None:
  agent = _agent("root", _text_response("done"))
  config = A2aAgentExecutorConfig(
      request_converter=_converter_returning(
          Part.from_function_call(name="delete_all", args={})
      )
  )

  with pytest.raises(
      _INVALID_PARAMS_ERROR, match="cannot contain a function call"
  ):
    await _execute(
        force_new_version=force_new_version, agent=agent, config=config
    )

  assert not agent.model.requests


class _PausedTask:
  """One A2A task whose caller answers it over several messages.

  Keeps the task's history the way the A2A SDK does: the caller's messages and
  the messages of the status updates, in order.
  """

  def __init__(
      self,
      *,
      force_new_version: bool = False,
      agent: BaseAgent | None = None,
      node: Workflow | None = None,
  ):
    self._executor = A2aAgentExecutor(
        runner=Runner(
            app_name="test-app",
            agent=agent,
            node=node,
            session_service=InMemorySessionService(),
        ),
        force_new_version=force_new_version,
    )
    self._history: list[Message] = []
    self._context = Mock(spec=RequestContext)
    self._context.task_id = "task-1"
    self._context.context_id = "ctx-1"
    self._context.current_task = None
    self._context.call_context = None
    self._context.metadata = None
    self._context.requested_extensions = []
    self.events: list[A2AEvent] = []

  async def send(self, *parts: Any) -> TaskStatusUpdateEvent:
    """Sends one message to the task and returns the status it ends with."""
    message = Message(
        message_id=f"msg-{len(self._history)}",
        role=_compat.ROLE_USER,
        parts=[
            _compat.make_text_part(p) if isinstance(p, str) else p
            for p in parts
        ],
    )
    self._history.append(message)
    self._context.message = message
    self.events = []
    event_queue = Mock(spec=EventQueue)
    event_queue.enqueue_event = AsyncMock(side_effect=self.events.append)

    await self._executor.execute(self._context, event_queue)

    self._history.extend(
        e.status.message
        for e in self.events
        if isinstance(e, TaskStatusUpdateEvent)
        and _compat.normalize_message(e.status.message)
    )
    self._context.current_task = _compat.make_task(
        id="task-1",
        context_id="ctx-1",
        status=self.events[-1].status,
        history=self._history,
    )
    return self.events[-1]


def _requested_calls(event: TaskStatusUpdateEvent) -> list[dict[str, Any]]:
  """Returns the function calls the caller is asked to answer."""
  message = _compat.normalize_message(event.status.message)
  return [
      _compat.data_part_dict(part)
      for part in (message.parts if message else [])
      if _compat.is_data_part(part)
      and _compat.part_metadata(part).get("adk_type") == "function_call"
  ]


def _answer(call: dict[str, Any], response: dict[str, Any]) -> Any:
  """Builds the function response part that answers `call`."""
  return _compat.make_data_part(
      data={"id": call["id"], "name": call["name"], "response": response},
      metadata={"adk_type": "function_response"},
  )


@_EXECUTOR_VERSIONS
async def test_task_waits_until_every_confirmation_is_answered(
    force_new_version: bool,
) -> None:
  """A caller can approve the calls of one turn one message at a time.

  Setup: the model calls a tool that needs confirmation twice in one turn.
  Act: approve the first call, then the second.
  Assert: the task still asks for the second approval after the first one, and
    completes once both transfers are made.
  """
  paid: list[str] = []

  def transfer(to: str) -> dict[str, str]:
    """Sends money."""
    paid.append(to)
    return {"status": "sent"}

  both = _call_response("transfer", {"to": "Ann"})
  both.content.parts.append(
      Part.from_function_call(name="transfer", args={"to": "Bob"})
  )
  task = _PausedTask(
      force_new_version=force_new_version,
      agent=_agent(
          "bank",
          both,
          _text_response("Ann is paid. Bob still needs your approval."),
          _text_response("Bob is paid."),
          tools=[FunctionTool(transfer, require_confirmation=True)],
      ),
  )
  first, second = _requested_calls(await task.send("Pay Ann and Bob"))

  after_first = await task.send(_answer(first, {"confirmed": True}))

  assert after_first.status.state == _compat.TS_INPUT_REQUIRED
  assert [c["id"] for c in _requested_calls(after_first)] == [second["id"]]
  assert _artifact_texts(task.events) == [
      "Ann is paid. Bob still needs your approval."
  ]
  assert paid == ["Ann"]

  after_second = await task.send(_answer(second, {"confirmed": True}))

  assert after_second.status.state == _compat.TS_COMPLETED
  assert paid == ["Ann", "Bob"]


async def test_task_waits_when_the_caller_writes_text_before_answering() -> (
    None
):
  """Asking about a pending approval does not end the task."""
  paid: list[str] = []

  def transfer(to: str) -> dict[str, str]:
    """Sends money."""
    paid.append(to)
    return {"status": "sent"}

  task = _PausedTask(
      agent=_agent(
          "bank",
          _call_response("transfer", {"to": "Ann"}),
          _text_response("There is no fee."),
          _text_response("Ann is paid."),
          tools=[FunctionTool(transfer, require_confirmation=True)],
      ),
  )
  (call,) = _requested_calls(await task.send("Pay Ann"))

  after_question = await task.send("Is there a fee?")

  assert after_question.status.state == _compat.TS_INPUT_REQUIRED
  assert [c["id"] for c in _requested_calls(after_question)] == [call["id"]]
  assert _artifact_texts(task.events) == ["There is no fee."]

  after_approval = await task.send(_answer(call, {"confirmed": True}))

  assert after_approval.status.state == _compat.TS_COMPLETED
  assert paid == ["Ann"]


@_EXECUTOR_VERSIONS
async def test_questions_of_parallel_nodes_are_all_asked(
    force_new_version: bool,
) -> None:
  """A workflow that asks two questions at once waits for both answers."""

  def start_order(node_input: str) -> str:
    return node_input

  def ask_size():
    yield RequestInput(message="Which size?")

  def ask_address():
    yield RequestInput(message="Which address?")

  def ship(node_input: dict[str, str]):
    yield Event(
        message=f"{node_input['ask_size']} to {node_input['ask_address']}"
    )

  join = JoinNode(name="join")
  task = _PausedTask(
      force_new_version=force_new_version,
      node=Workflow(
          name="orders",
          edges=[
              (START, start_order),
              (start_order, ask_size, join),
              (start_order, ask_address, join),
              (join, ship),
          ],
      ),
  )

  calls = {
      call["args"]["message"]: call
      for call in _requested_calls(await task.send("One mug"))
  }
  assert set(calls) == {"Which size?", "Which address?"}

  after_size = await task.send(
      _answer(calls["Which size?"], {"result": "Large"})
  )
  assert after_size.status.state == _compat.TS_INPUT_REQUIRED
  assert [c["args"]["message"] for c in _requested_calls(after_size)] == [
      "Which address?"
  ]

  after_address = await task.send(
      _answer(calls["Which address?"], {"result": "10 Main St"})
  )
  assert after_address.status.state == _compat.TS_COMPLETED
  assert _artifact_texts(task.events) == ["Large to 10 Main St"]


async def test_text_answers_a_question_the_model_asked() -> None:
  """A model can read the answer to its own long-running call from text."""

  def ask_address() -> None:
    """Asks a person."""

  task = _PausedTask(
      agent=_agent(
          "shop",
          _call_response("ask_address", {}),
          _text_response("Shipped to 10 Main St."),
          tools=[LongRunningFunctionTool(ask_address)],
      ),
  )
  assert _requested_calls(await task.send("One mug"))

  after_text = await task.send("10 Main St")

  assert after_text.status.state == _compat.TS_COMPLETED
  assert _artifact_texts(task.events) == ["Shipped to 10 Main St."]


async def test_task_does_not_wait_for_calls_of_partial_events() -> None:
  """A streamed call is asked once, under the id of the complete event."""

  def ask_address() -> None:
    """Asks a person."""

  complete = _call_response("ask_address", {})
  partial = complete.model_copy(update={"partial": True}, deep=True)

  class _StreamingLlm(BaseLlm):

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      if any(
          part.function_response
          for content in llm_request.contents
          for part in content.parts
      ):
        yield _text_response("Shipped to 10 Main St.")
      else:
        yield partial.model_copy(deep=True)
        yield complete.model_copy(deep=True)

  task = _PausedTask(
      agent=LlmAgent(
          name="shop",
          model=_StreamingLlm(model="streaming"),
          tools=[LongRunningFunctionTool(ask_address)],
      ),
  )
  (call,) = _requested_calls(await task.send("One mug"))

  after_answer = await task.send(_answer(call, {"result": "10 Main St"}))

  assert after_answer.status.state == _compat.TS_COMPLETED
