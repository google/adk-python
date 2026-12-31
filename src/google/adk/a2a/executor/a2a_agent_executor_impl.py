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
import inspect
import logging
from typing import Awaitable
from typing import Callable
import uuid

from a2a.server.agent_execution import AgentExecutor
from a2a.server.agent_execution import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.types import Message
from a2a.types import Task
from a2a.types import TaskStatusUpdateEvent
from typing_extensions import override

from .. import _compat
from ...agents.llm.task._finish_task_tool import without_nested_finish_task
from ...events.event import Event
from ...runners import Runner
from ...sessions import base_session_service
from ...utils._error_reporting import report_error
from ..agent.interceptors.new_integration_extension import _NEW_A2A_ADK_INTEGRATION_EXTENSION
from ..converters._file_uri_policy import DisallowedFileUriError
from ..converters._user_parts import DisallowedUserPartError
from ..converters.from_adk_event import create_error_status_event
from ..converters.long_running_functions import handle_user_input
from ..converters.long_running_functions import LongRunningFunctions
from ..converters.request_converter import AgentRunRequest
from ..converters.utils import _get_adk_metadata_key
from .config import A2aAgentExecutorConfig
from .executor_context import ExecutorContext
from .utils import _ActiveTaskRegistry
from .utils import _consume_runner_with_abort
from .utils import _enqueue_canceled_task_event
from .utils import _ErrorRecoveryTracker
from .utils import _is_abort_adk_event
from .utils import _require_request_context
from .utils import _require_user_id
from .utils import execute_after_agent_interceptors
from .utils import execute_after_event_interceptors
from .utils import execute_before_agent_interceptors

logger = logging.getLogger('google_adk.' + __name__)


class _A2aAgentExecutor(AgentExecutor):
  """An AgentExecutor that runs an ADK Agent against an A2A request and

  publishes updates to an event queue.
  """

  def __init__(
      self,
      *,
      runner: Runner | Callable[..., Runner | Awaitable[Runner]],
      config: A2aAgentExecutorConfig | None = None,
      active_tasks: _ActiveTaskRegistry | None = None,
  ):
    super().__init__()
    self._runner = runner
    self._config = config or A2aAgentExecutorConfig()
    self._active_tasks = (
        active_tasks if active_tasks is not None else _ActiveTaskRegistry()
    )

  @override
  async def cancel(
      self, context: RequestContext, event_queue: EventQueue
  ) -> None:
    """Cancel the execution."""
    await self._active_tasks.cancel(context, event_queue)

  async def _publish_failure(
      self,
      task_id: str,
      context_id: str,
      event_queue: EventQueue,
      error: Exception,
  ) -> None:
    # The peer that sent this request is not trusted with the exception text:
    # it names absolute paths, installed modules and echoed payloads. The
    # traceback is logged here, the peer gets the correlation id for it.
    failure_text = report_error(
        logger,
        error,
        summary='Agent execution failed.',
        log_message='Error handling A2A request',
    )
    try:
      await event_queue.enqueue_event(
          _compat.make_task_status_update_event(
              task_id=task_id,
              context_id=context_id,
              status=_compat.make_task_status(
                  _compat.TS_FAILED,
                  message=Message(
                      message_id=str(uuid.uuid4()),
                      role=_compat.ROLE_AGENT,
                      parts=[_compat.make_text_part(failure_text)],
                  ),
              ),
              final=True,
          )
      )
    except Exception as enqueue_error:
      logger.error(
          'Failed to publish failure event: %s', enqueue_error, exc_info=True
      )

  @override
  async def execute(
      self,
      context: RequestContext,
      event_queue: EventQueue,
  ) -> None:
    """Executes an A2A request and publishes updates to the event queue

    specified. It runs as following:
    * Takes the input from the A2A request
    * Convert the input to ADK input content, and runs the ADK agent
    * Collects output events of the underlying ADK Agent
    * Converts the ADK output events into A2A task updates
    * Publishes the updates back to A2A server via event queue
    """
    _require_request_context(context)

    context = await execute_before_agent_interceptors(
        context, self._config.execute_interceptors
    )
    message, task_id, context_id = _require_request_context(context)

    try:
      run_request = self._config._convert_request(context)
    except (DisallowedFileUriError, DisallowedUserPartError) as e:
      raise _compat.make_invalid_params_error(str(e)) from e
    except Exception as e:
      await self._publish_failure(task_id, context_id, event_queue, e)
      return

    runner = await self._resolve_runner()
    active_run = self._active_tasks.start(task_id, event_queue)
    try:
      session_id = await self._resolve_session(run_request, runner)

      executor_context = ExecutorContext(
          app_name=runner.app_name,
          user_id=_require_user_id(run_request),
          session_id=session_id,
          runner=runner,
      )

      # for new task, create a task submitted event
      if not context.current_task:
        await event_queue.enqueue_event(
            Task(
                id=task_id,
                status=_compat.make_task_status(_compat.TS_SUBMITTED),
                context_id=context_id,
                history=[message],
                metadata=self._get_invocation_metadata(executor_context),
            )
        )
      else:
        # Check if the user input is responding to the agent's
        # request for input.
        missing_user_input_event = handle_user_input(context)
        if missing_user_input_event:
          _compat.set_event_metadata(
              missing_user_input_event,
              self._get_invocation_metadata(executor_context),
          )
          await event_queue.enqueue_event(missing_user_input_event)
          return

      await event_queue.enqueue_event(
          _compat.make_task_status_update_event(
              task_id=task_id,
              context_id=context_id,
              status=_compat.make_task_status(_compat.TS_WORKING),
              final=False,
              metadata=self._get_invocation_metadata(executor_context),
          )
      )

      # Handle the request and publish updates to the event queue
      await self._handle_request(
          context,
          executor_context,
          event_queue,
          runner,
          run_request,
      )
    except asyncio.CancelledError:
      if not active_run.terminal_cancel_emitted:
        try:
          await _enqueue_canceled_task_event(context, event_queue)
          active_run.terminal_cancel_emitted = True
        except Exception as enqueue_error:
          logger.error(
              'Failed to publish canceled event: %s',
              enqueue_error,
              exc_info=True,
          )
      raise
    except Exception as e:
      await self._publish_failure(task_id, context_id, event_queue, e)
    finally:
      self._active_tasks.finish(active_run)

  async def _handle_request(
      self,
      context: RequestContext,
      executor_context: ExecutorContext,
      event_queue: EventQueue,
      runner: Runner,
      run_request: AgentRunRequest,
  ) -> None:
    _, task_id, context_id = _require_request_context(context)
    active_run = self._active_tasks.get(task_id)
    agents_artifact: dict[str, str] = {}
    canceled_event: TaskStatusUpdateEvent | None = None
    error_tracker = _ErrorRecoveryTracker()
    long_running_functions = LongRunningFunctions(
        self._config.gen_ai_part_converter
    )
    abort_signal = (
        active_run.abort_signal if active_run is not None else asyncio.Event()
    )

    async def _on_event(adk_event: Event) -> None:
      nonlocal canceled_event
      # A nested finish_task is not this task. Other parts in the event stay.
      forwarded = without_nested_finish_task(adk_event)
      if forwarded is None:
        return
      adk_event = forwarded
      if _is_abort_adk_event(adk_event):
        canceled_event = create_error_status_event(
            adk_event, task_id, context_id
        )
        canceled_event.status.state = _compat.TS_CANCELED
        return
      # Handle error scenarios
      error_tracker.observe(adk_event)

      # Handle long running function calls
      adk_event = long_running_functions.process_event(adk_event)

      for a2a_event in self._config.adk_event_converter(
          adk_event,
          agents_artifact,
          task_id,
          context_id,
          self._config.gen_ai_part_converter,
      ):
        _compat.set_event_metadata(
            a2a_event, self._get_invocation_metadata(executor_context)
        )
        a2a_events = await execute_after_event_interceptors(
            a2a_event,
            executor_context,
            adk_event,
            self._config.execute_interceptors,
        )
        for e in a2a_events:
          await event_queue.enqueue_event(e)

    await _consume_runner_with_abort(
        runner.run_async, run_request, abort_signal, _on_event
    )

    if canceled_event is not None:
      final_event = canceled_event
    elif abort_signal.is_set():
      final_event = _compat.make_task_status_update_event(
          task_id=task_id,
          context_id=context_id,
          status=_compat.make_task_status(_compat.TS_CANCELED),
          final=True,
      )
    # An error the run recovered from (e.g. a failed sub-agent whose parent
    # went on to answer) does not fail the task.
    elif unresolved_error := error_tracker.unresolved_error:
      final_event = create_error_status_event(
          unresolved_error,
          task_id,
          context_id,
      )
    elif long_running_functions.has_long_running_function_calls():
      long_running_event = (
          long_running_functions.create_long_running_function_call_event(
              task_id, context_id
          )
      )
      if long_running_event is None:
        raise RuntimeError(
            'Long-running function calls produced no A2A response parts'
        )
      final_event = long_running_event
    else:
      final_event = _compat.make_task_status_update_event(
          task_id=task_id,
          context_id=context_id,
          status=_compat.make_task_status(_compat.TS_COMPLETED),
          final=True,
      )

    _compat.set_event_metadata(
        final_event, self._get_invocation_metadata(executor_context)
    )
    final_event = await execute_after_agent_interceptors(
        executor_context, final_event, self._config.execute_interceptors
    )
    await event_queue.enqueue_event(final_event)
    if active_run and final_event.status.state == _compat.TS_CANCELED:
      active_run.terminal_cancel_emitted = True

  async def _resolve_runner(self) -> Runner:
    """Resolve the runner, handling cases where it's a callable that returns a Runner."""
    if isinstance(self._runner, Runner):
      return self._runner
    if callable(self._runner):
      result = self._runner()

      if inspect.isawaitable(result):
        resolved_runner = await result
      else:
        resolved_runner = result

      if not isinstance(resolved_runner, Runner):
        raise TypeError(
            'Runner factory must return a Runner instance, got'
            f' {type(resolved_runner)}'
        )
      self._runner = resolved_runner
      return resolved_runner

    raise TypeError(
        'Runner must be a Runner instance or a callable that returns a'
        f' Runner, got {type(self._runner)}'
    )

  async def _resolve_session(
      self,
      run_request: AgentRunRequest,
      runner: Runner,
  ) -> str:
    session_id = run_request.session_id
    # create a new session if not exists
    user_id = _require_user_id(run_request)
    session = None
    if session_id:
      session = await runner.session_service.get_session(
          app_name=runner.app_name,
          user_id=user_id,
          session_id=session_id,
          # Checking existence doesn't require event history.
          config=base_session_service.GetSessionConfig(num_recent_events=0),
      )
    if session is None:
      session = await runner.session_service.create_session(
          app_name=runner.app_name,
          user_id=user_id,
          state={},
          session_id=session_id,
      )
    # Update run_request with the resolved session ID.
    run_request.session_id = session.id
    return session.id

  def _get_invocation_metadata(
      self, executor_context: ExecutorContext
  ) -> dict[str, object]:
    return {
        _get_adk_metadata_key('app_name'): executor_context.app_name,
        _get_adk_metadata_key('user_id'): executor_context.user_id,
        _get_adk_metadata_key('session_id'): executor_context.session_id,
        # TODO: Remove this metadata once the new agent executor
        # is fully adopted.
        _NEW_A2A_ADK_INTEGRATION_EXTENSION: {'adk_agent_executor_v2': True},
    }
