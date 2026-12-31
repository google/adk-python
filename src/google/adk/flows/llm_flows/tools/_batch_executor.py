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

"""Batch execution, parallel dispatch, and event merging for tool calls."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from collections.abc import Coroutine
from itertools import count
import logging
from threading import Lock
from typing import Any
from typing import TYPE_CHECKING
from typing import TypeVar
import warnings

from google.genai import types
from pydantic import ValidationError

from ....agents.llm.task._finish_task_tool import FINISH_TASK_TOOL_NAME
from ....events.event import Event
from ....events.event_actions import EventActions
from ....sessions.state import State
from ....telemetry.tracing import trace_merged_tool_calls
from ....telemetry.tracing import tracer
from ....tools.base_tool import BaseTool
from ....tools.tool_confirmation import ToolConfirmation
from ....workflow._errors import NodeInterruptedError
from ..core._utils import as_llm_agent as _as_llm_agent
from ._caller import execute_single_prepared_call_async
from ._caller import prepare_single
from ._caller import PreparedFunctionCall
from ._caller import STATE_WRITES_ATTR

if TYPE_CHECKING:
  from ....agents.invocation_context import InvocationContext
  from ....agents.llm_agent import LlmAgent

logger = logging.getLogger('google_adk.' + __name__)

_T = TypeVar('_T')


def deep_merge_dicts(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
  """Recursively merges d2 into d1."""
  for key, value in d2.items():
    if key in d1 and isinstance(d1[key], dict) and isinstance(value, dict):
      # Copy so a nested dict shared with session state is not mutated.
      d1[key] = deep_merge_dicts(dict(d1[key]), value)
    else:
      d1[key] = value
  return d1


def _merge_grounding_metadata(
    items: list[Any],
) -> types.GroundingMetadata | None:
  """Merges GroundingMetadata entries from parallel tool calls consistently."""
  normalized: list[types.GroundingMetadata] = []
  for item in items:
    if isinstance(item, types.GroundingMetadata):
      normalized.append(item)
    else:
      try:
        normalized.append(types.GroundingMetadata.model_validate(item))
      except ValidationError as e:
        logger.warning('Ignoring invalid temp:_adk_grounding_metadata: %s', e)
  if not normalized:
    return None
  if len(normalized) == 1:
    return normalized[0]

  grounding_chunks: list[types.GroundingChunk] = []
  grounding_supports: list[types.GroundingSupport] = []
  web_search_queries: list[str] = []
  image_search_queries: list[str] = []
  retrieval_queries: list[str] = []
  source_flagging_uris: list[Any] = []
  search_entry_point = None
  retrieval_metadata = None
  google_maps_widget_context_token = None

  for gm in normalized:
    chunk_offset = len(grounding_chunks)
    if gm.grounding_chunks:
      grounding_chunks.extend(gm.grounding_chunks)
    if gm.grounding_supports:
      for support in gm.grounding_supports:
        if support.grounding_chunk_indices is not None:
          support = support.model_copy(
              update={
                  'grounding_chunk_indices': [
                      idx + chunk_offset
                      for idx in support.grounding_chunk_indices
                  ]
              }
          )
        grounding_supports.append(support)
    if gm.web_search_queries:
      web_search_queries.extend(gm.web_search_queries)
    if gm.image_search_queries:
      image_search_queries.extend(gm.image_search_queries)
    if gm.retrieval_queries:
      retrieval_queries.extend(gm.retrieval_queries)
    if gm.source_flagging_uris:
      source_flagging_uris.extend(gm.source_flagging_uris)
    if gm.search_entry_point is not None:
      search_entry_point = gm.search_entry_point
    if gm.retrieval_metadata is not None:
      retrieval_metadata = gm.retrieval_metadata
    if gm.google_maps_widget_context_token is not None:
      google_maps_widget_context_token = gm.google_maps_widget_context_token

  return types.GroundingMetadata(
      grounding_chunks=grounding_chunks or None,
      grounding_supports=grounding_supports or None,
      web_search_queries=web_search_queries or None,
      image_search_queries=image_search_queries or None,
      retrieval_queries=retrieval_queries or None,
      source_flagging_uris=source_flagging_uris or None,
      search_entry_point=search_entry_point,
      retrieval_metadata=retrieval_metadata,
      google_maps_widget_context_token=google_maps_widget_context_token,
  )


def merge_parallel_function_response_events(
    function_response_events: list[Event],
) -> Event:
  """Merges parallel function response events into a single response event."""
  if not function_response_events:
    raise ValueError('No function response events provided.')

  if len(function_response_events) == 1:
    return function_response_events[0]
  merged_parts = []
  for event in function_response_events:
    if event.content:
      for part in event.content.parts or []:
        merged_parts.append(part)

  # Use the first event as the "base" for common attributes
  base_event = function_response_events[0]

  # Merge actions from all events
  merged_actions_data: dict[str, Any] = {}
  merged_state_delta: dict[str, Any] = {}
  aggregated_ui_widgets = []
  aggregated_grounding_metadata = []
  for event in function_response_events:
    if event.actions:
      # Use `by_alias=True` because it converts the model to a dictionary
      # while respecting field aliases, ensuring that the enum fields are
      # correctly handled without creating a duplicate.
      # state_delta is merged as written: model_dump would turn values such as
      # GroundingMetadata into camelCase dicts that then deep-merge.
      actions_dict = event.actions.model_dump(
          exclude_none=True, by_alias=True, exclude={'state_delta'}
      )
      ui_widgets = actions_dict.pop(
          'renderUiWidgets', None
      ) or actions_dict.pop('render_ui_widgets', None)
      if ui_widgets:
        aggregated_ui_widgets.extend(ui_widgets)

      merged_actions_data = deep_merge_dicts(
          merged_actions_data,
          actions_dict,
      )
      event_state_delta = dict(event.actions.state_delta)
      gm = event_state_delta.pop('temp:_adk_grounding_metadata', None)
      if gm is not None:
        aggregated_grounding_metadata.append(gm)
      merged_state_delta = deep_merge_dicts(
          merged_state_delta, event_state_delta
      )

  if aggregated_ui_widgets:
    merged_actions_data['renderUiWidgets'] = aggregated_ui_widgets
  merged_actions_data['stateDelta'] = merged_state_delta
  if aggregated_grounding_metadata:
    merged_gm = _merge_grounding_metadata(aggregated_grounding_metadata)
    if merged_gm is not None:
      merged_actions_data.setdefault('stateDelta', {})[
          'temp:_adk_grounding_metadata'
      ] = merged_gm

  merged_actions = EventActions.model_validate(merged_actions_data)

  # Create the new merged event
  merged_event = Event(
      invocation_id=base_event.invocation_id,
      author=base_event.author,
      branch=base_event.branch,
      content=types.Content(role='user', parts=merged_parts),
      actions=merged_actions,
      live_session_id=base_event.live_session_id,
  )

  # Use the base_event as the timestamp
  merged_event.timestamp = base_event.timestamp
  return merged_event


_NO_STATE_WRITE = object()


def _apply_latest_state_writes(
    merged_event: Event,
    function_response_events: list[Event],
    session_state: dict[str, Any],
) -> None:
  """Re-applies the latest shared-state values for keys several calls wrote.

  Calls share the session state, so a call that reads a key after another call
  wrote it builds on that write, which merging in call order alone can drop.
  """
  merged_delta = merged_event.actions.state_delta
  latest_writes: dict[str, Any] = {}
  for key in merged_delta:
    writers = [
        event
        for event in function_response_events
        if key in event.actions.state_delta
    ]
    if len(writers) < 2:
      continue
    latest = session_state.get(key)
    if isinstance(latest, (dict, list)) and any(
        event.actions.state_delta[key] is latest for event in writers
    ):
      # State stores the same object in the session and in the call's delta.
      latest_writes[key] = latest
      continue
    latest_write = _latest_scalar_state_write(key, writers)
    if latest_write is not _NO_STATE_WRITE:
      latest_writes[key] = latest_write
  deep_merge_dicts(merged_delta, latest_writes)
  # The merge reuses the original event when only one tool returned a result.
  if hasattr(merged_event, STATE_WRITES_ATTR):
    delattr(merged_event, STATE_WRITES_ATTR)


def _latest_scalar_state_write(key: str, writers: list[Event]) -> object:
  """Returns the latest scalar write when every writer used State."""
  latest_write: tuple[int, Any] | None = None
  for event in writers:
    write = getattr(event, STATE_WRITES_ATTR, {}).get(key)
    # Direct actions.state_delta writes keep their original call-order merge.
    if write is None or write[1] is not event.actions.state_delta[key]:
      return _NO_STATE_WRITE
    if latest_write is None or latest_write[0] < write[0]:
      latest_write = write
  if latest_write is None or isinstance(latest_write[1], (dict, list)):
    return _NO_STATE_WRITE
  return latest_write[1]


def _merge_and_trace_function_response_events(
    invocation_context: InvocationContext,
    function_response_events: list[Event],
) -> Event:
  """Merges the response events of parallel calls into a single event."""
  merged_event = merge_parallel_function_response_events(
      function_response_events
  )
  _apply_latest_state_writes(
      merged_event, function_response_events, invocation_context.session.state
  )

  # this is needed for debug traces of parallel calls
  # individual response with tool.name is traced in __build_response_event
  # (we drop tool.name from span name here as this is merged event)
  if len(function_response_events) > 1:
    with tracer.start_as_current_span('execute_tool (merged)'):
      trace_merged_tool_calls(
          response_event_id=merged_event.id,
          function_response_event=merged_event,
          invocation_context=invocation_context,
      )
  return merged_event


def _start_execute_task(
    prepared_call: PreparedFunctionCall,
    coro: Coroutine[Any, Any, _T],
) -> asyncio.Task[_T]:
  """Starts the execute phase of one call in the context its prepare left behind.

  asyncio hands every new task a copy of the context that was current when the
  task was created, and whatever the task sets stays in that copy. The prepare
  phase runs in a task of its own, so a contextvar a before-tool callback sets
  there -- an auth token, a tracing span -- is not set in an execute task
  created by the caller. Creating that task from inside the prepare phase's
  snapshot gives it a copy of the snapshot instead, so the tool sees what the
  callbacks set. Copying rather than sharing also keeps each call to itself:
  what the tool sets reaches neither its sibling calls nor the caller.
  """
  return prepared_call.contextvars_snapshot.run(asyncio.create_task, coro)


def _cancel_unfinished_tasks(tasks: list[asyncio.Task[Any]]) -> None:
  """Cancels tasks that are still running and not already cancelling."""
  for t in tasks:
    if not t.done() and not t.cancelling():
      t.cancel()


async def _gather_or_cancel(tasks: list[asyncio.Task[_T]]) -> list[_T]:
  """Awaits every task; cancels and awaits the rest if one fails or the caller is cancelled or closed."""
  gatherer = asyncio.gather(*tasks)
  try:
    return list(await gatherer)
  except GeneratorExit:
    gatherer.cancel()
    # Retrieve the exception so the abandoned gather future does not log
    # "Future exception was never retrieved" at GC.
    gatherer.add_done_callback(
        lambda fut: fut.exception() if not fut.cancelled() else None
    )
    raise
  except BaseException:
    _cancel_unfinished_tasks(tasks)
    await asyncio.gather(*tasks, return_exceptions=True)
    raise


async def prepare_function_calls(
    invocation_context: InvocationContext,
    function_calls: list[types.FunctionCall],
    tools_dict: dict[str, BaseTool],
    agent: LlmAgent,
    *,
    filters: set[str] | None = None,
    tool_confirmation_dict: dict[str, ToolConfirmation] | None = None,
) -> list[PreparedFunctionCall]:
  """Prepares every call that the execute phase will run, in parallel."""
  filtered_calls = [
      fc for fc in function_calls if not filters or fc.id in filters
  ]

  if not filtered_calls:
    return []

  tasks = [
      asyncio.create_task(
          prepare_single(
              invocation_context,
              function_call,
              tools_dict,
              agent,
              tool_confirmation_dict.get(function_call.id)
              if tool_confirmation_dict and function_call.id is not None
              else None,
          )
      )
      for function_call in filtered_calls
  ]
  return await _gather_or_cancel(tasks)


_KEPT_FUNCTION_RESPONSE_EVENT_ATTR = '_adk_kept_function_response_event'


async def execute_prepared_function_calls(
    invocation_context: InvocationContext,
    prepared_calls: list[PreparedFunctionCall],
    *,
    call_executor: Callable[
        [PreparedFunctionCall], Coroutine[Any, Any, Event | None]
    ],
    live_session_id: str | None = None,
) -> Event | None:
  """Runs prepared calls in parallel and merges their response events."""
  if not prepared_calls:
    return None

  if len(prepared_calls) > 1:
    lock, sequence = Lock(), count()
    for prepared_call in prepared_calls:
      state = prepared_call.tool_context.state
      # Skip mocked contexts whose state is not a State instance.
      if isinstance(state, State):
        state._track_writes(lock, sequence)  # pylint: disable=protected-access

  # Create tasks for parallel execution
  tasks = [
      _start_execute_task(prepared_call, call_executor(prepared_call))
      for prepared_call in prepared_calls
  ]

  # Wait for all tasks to complete
  try:
    maybe_function_response_events = await _gather_or_cancel(tasks)
  except (Exception, NodeInterruptedError) as e:
    # A call raised and its unfinished siblings were cancelled. Calls that had
    # already finished may have had side effects, so keep their real results:
    # on a normal error yield them in-flow via the postprocessor; when an abort
    # has already landed, stash them for abort sealing to record instead.
    if is_aborting(invocation_context):
      _record_completed_plain_responses_for_abort(invocation_context, tasks)
    elif (
        kept_event := _keep_completed_responses(invocation_context, tasks)
    ) is not None:
      setattr(e, _KEPT_FUNCTION_RESPONSE_EVENT_ATTR, kept_event)
    raise
  except asyncio.CancelledError:
    # Only stash completed results when the invocation itself is aborting or
    # cancelling, never on internal cancellations (e.g. timeouts or sibling
    # escalation).
    if is_aborting(invocation_context):
      _record_completed_plain_responses_for_abort(invocation_context, tasks)
    raise

  # Filter out None results
  function_response_events = [
      event for event in maybe_function_response_events if event is not None
  ]

  if live_session_id is not None:
    for event in function_response_events:
      event.live_session_id = live_session_id

  if not function_response_events:
    return None

  merged_event = _merge_and_trace_function_response_events(
      invocation_context, function_response_events
  )
  abort_state = getattr(invocation_context, '_abort_state', None)
  if (
      abort_state is not None
      and getattr(invocation_context, 'live_request_queue', None) is None
  ):
    plain_events = [
        event for event in function_response_events if _is_plain_result(event)
    ]
    if plain_events:
      plain_event = (
          merged_event
          if len(plain_events) == len(function_response_events)
          else _merge_plain_responses(invocation_context, plain_events)
      )
      if is_aborting(invocation_context):
        abort_state.record_kept_event(plain_event)
      elif plain_event is not merged_event:
        abort_state.register_pending_plain_response(
            merged_event.id, plain_event
        )
  return merged_event


def is_aborting(invocation_context: InvocationContext) -> bool:
  """True when the invocation is aborted or its root task is cancelling."""
  # is True rather than truthiness: mocked contexts return a truthy Mock.
  if getattr(invocation_context, 'is_aborted', False) is True:  # pylint: disable=g-bool-id-comparison
    return True
  abort_state = getattr(invocation_context, '_abort_state', None)
  return getattr(abort_state, 'is_aborting', False) is True


def _merge_plain_responses(
    invocation_context: InvocationContext,
    plain_events: list[Event],
) -> Event:
  """Merges plain response events without emitting an extra merged trace span."""
  merged_event = merge_parallel_function_response_events(plain_events)
  _apply_latest_state_writes(
      merged_event, plain_events, invocation_context.session.state
  )
  return merged_event


def pop_plain_response_event(
    invocation_context: InvocationContext,
    function_response_event: Event,
) -> Event | None:
  """Returns the plain-only response subset for `function_response_event`."""
  if getattr(invocation_context, 'live_request_queue', None) is not None:
    return None
  abort_state = getattr(invocation_context, '_abort_state', None)
  if abort_state is not None:
    popped = abort_state.pop_pending_plain_response(function_response_event.id)
    if isinstance(popped, Event):
      return popped
  if _is_plain_result(function_response_event):
    return function_response_event
  return None


def _record_completed_plain_responses_for_abort(
    invocation_context: InvocationContext,
    tasks: list[asyncio.Task[Event | None]],
) -> None:
  """Stashes completed plain tool responses onto _abort_state for sealing."""
  kept_event = _keep_completed_responses(invocation_context, tasks)
  if kept_event is None:
    return
  abort_state = getattr(invocation_context, '_abort_state', None)
  if abort_state is not None:
    abort_state.record_kept_event(kept_event)


def _keep_completed_responses(
    invocation_context: InvocationContext,
    tasks: list[asyncio.Task[Event | None]],
) -> Event | None:
  """Keeps the responses of calls that finished before their batch ended early.

  Only plain tool results are kept: a call that was cancelled, raised or
  returned no event gets nothing. They are merged as a complete batch would
  be and returned for the flow postprocessor to yield or for abort sealing to
  record. Live mode is skipped.
  """
  if getattr(invocation_context, 'live_request_queue', None) is not None:
    return None
  finished = [
      t.result()
      for t in tasks
      if t.done() and not t.cancelled() and t.exception() is None
  ]
  completed = [
      event
      for event in finished
      if event is not None and _is_plain_result(event)
  ]
  if not completed:
    return None
  return _merge_and_trace_function_response_events(
      invocation_context, completed
  )


def pop_kept_function_response_event(
    error: BaseException,
) -> Event | None:
  """Pops and returns any kept function response event attached to `error`."""
  kept_event = getattr(error, _KEPT_FUNCTION_RESPONSE_EVENT_ATTR, None)
  if isinstance(kept_event, Event):
    delattr(error, _KEPT_FUNCTION_RESPONSE_EVENT_ATTR)
    return kept_event
  return None


def _is_plain_result(event: Event) -> bool:
  """True if the event is a tool result with no control-flow actions.

  Besides the tool's state and artifact deltas, any action (a transfer, an
  escalation, a confirmation or credential request whose tool has not run)
  is an instruction the failed step never carried out, so it is not kept.
  finish_task sets no action and is detected by name.
  """
  actions = event.actions.model_copy(
      update={
          'state_delta': {},
          'artifact_delta': {},
          'skip_summarization': None,
          'render_ui_widgets': None,
      }
  )
  if actions != EventActions():
    return False
  return not any(
      response.name == FINISH_TASK_TOOL_NAME
      for response in event.get_function_responses()
  )


async def _execute_prepared_function_calls_async(
    invocation_context: InvocationContext,
    prepared_calls: list[PreparedFunctionCall],
    agent: LlmAgent,
) -> Event | None:
  """Runs the prepared calls in parallel and merges their response events."""
  return await execute_prepared_function_calls(
      invocation_context,
      prepared_calls,
      call_executor=lambda prepared_call: execute_single_prepared_call_async(
          invocation_context, prepared_call, agent
      ),
  )


async def handle_function_call_list_async(
    invocation_context: InvocationContext,
    function_calls: list[types.FunctionCall],
    tools_dict: dict[str, BaseTool],
    filters: set[str] | None = None,
    tool_confirmation_dict: dict[str, ToolConfirmation] | None = None,
) -> Event | None:
  """Calls the functions and returns the function response event."""
  agent = _as_llm_agent(invocation_context)
  prepared_calls = await prepare_function_calls(
      invocation_context,
      function_calls,
      tools_dict,
      agent,
      filters=filters,
      tool_confirmation_dict=tool_confirmation_dict,
  )
  return await _execute_prepared_function_calls_async(
      invocation_context, prepared_calls, agent
  )


async def handle_function_calls_live(
    invocation_context: InvocationContext,
    function_call_event: Event,
    tools_dict: dict[str, BaseTool],
) -> Event | None:
  """Calls the functions and returns the function response event."""
  warnings.warn(
      'handle_function_calls_live is deprecated: run_live no longer uses it,'
      ' there is no replacement outside run_live, and it will be removed in a'
      ' future version.',
      DeprecationWarning,
      stacklevel=2,
  )
  from . import _live_caller

  return await _live_caller.handle_function_calls_live(
      invocation_context=invocation_context,
      function_call_event=function_call_event,
      tools_dict=tools_dict,
  )
