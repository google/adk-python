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

from typing import Any
import uuid

from a2a.server.agent_execution import RequestContext
from a2a.types import Message
from a2a.types import Part as A2APart
from a2a.types import TaskStatusUpdateEvent
from google.genai import types as genai_types

from .. import _compat
from ...events.event import Event
from ...utils._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from ...utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from .part_converter import A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY
from .part_converter import A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL
from .part_converter import A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE
from .part_converter import A2A_DATA_PART_METADATA_TYPE_KEY
from .part_converter import convert_genai_part_to_a2a_part
from .part_converter import GenAIPartToA2APartConverter
from .utils import _get_adk_metadata_key


class LongRunningFunctions:
  """Keeps track of long running function calls and related responses."""

  def __init__(
      self, part_converter: GenAIPartToA2APartConverter | None = None
  ) -> None:
    self._parts: list[genai_types.Part] = []
    self._long_running_tool_ids: set[str] = set()
    self._part_converter = part_converter or convert_genai_part_to_a2a_part
    self._task_state = _compat.TS_INPUT_REQUIRED

  def has_long_running_function_calls(self) -> bool:
    """Returns True if there are long running function calls."""
    return bool(self._long_running_tool_ids)

  def process_event(self, event: Event) -> Event:
    """Processes parts to extract long running calls and responses.

    Returns a copy of the input event with processed parts removed from
    event.content.parts.

    Args:
      event: The ADK event containing long running tool IDs and content parts.
    """
    event = event.model_copy(deep=True)
    if not event.content or not event.content.parts:
      return event

    kept_parts = []
    for part in event.content.parts:
      should_remove = False
      if part.function_call:
        if (
            event.long_running_tool_ids
            and part.function_call.id in event.long_running_tool_ids
        ):
          if not event.partial:
            self._parts.append(part)
            self._long_running_tool_ids.add(part.function_call.id)
          should_remove = True

      elif part.function_response:
        if part.function_response.id in self._long_running_tool_ids:
          if not event.partial:
            self._parts.append(part)
          should_remove = True

      if not should_remove:
        kept_parts.append(part)

    event.content.parts = kept_parts
    return event

  def create_long_running_function_call_event(
      self,
      task_id: str,
      context_id: str,
  ) -> TaskStatusUpdateEvent | None:
    """Creates a task status update event for the long running function calls."""
    if not self._long_running_tool_ids:
      return None

    a2a_parts = self._return_long_running_parts()
    if not a2a_parts:
      return None

    lr_msg = Message(
        message_id=str(uuid.uuid4()),
        role=_compat.ROLE_AGENT,
        parts=a2a_parts,
    )
    return _compat.make_task_status_update_event(
        task_id=task_id,
        context_id=context_id,
        status=_compat.make_task_status(self._task_state, message=lr_msg),
        final=True,
    )

  def _return_long_running_parts(self) -> list[A2APart]:
    """Converts long-running parts to A2A parts."""
    if not self._long_running_tool_ids:
      return []

    output_parts: list[A2APart] = []
    for part in self._parts:
      a2a_parts = self._part_converter(part)
      if not isinstance(a2a_parts, list):
        a2a_parts = [a2a_parts] if a2a_parts else []
      for a2a_part in a2a_parts:
        self._mark_long_running_function_call(a2a_part)
        output_parts.append(a2a_part)

    return output_parts

  def _mark_long_running_function_call(self, a2a_part: A2APart) -> None:
    """Processes long-running tool metadata for an A2A part.

    Args:
      a2a_part: The A2A part to potentially mark as long-running.
    """

    meta = _compat.part_metadata(a2a_part)
    if (
        _compat.is_data_part(a2a_part)
        and meta
        and meta.get(_get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY))
        == A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL
    ):
      meta[
          _get_adk_metadata_key(A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY)
      ] = True
      _compat.set_part_metadata(a2a_part, meta)
      # If the function is a request for EUC, set the task state to
      # auth_required. Otherwise, set it to input_required. Save the state of
      # the last function call, as it will be the state of the task.
      data = _compat.data_part_dict(a2a_part)
      if data.get("name") == REQUEST_EUC_FUNCTION_CALL_NAME:
        self._task_state = _compat.TS_AUTH_REQUIRED
      else:
        self._task_state = _compat.TS_INPUT_REQUIRED


def long_running_calls(message: Message | None) -> dict[str, A2APart]:
  """Returns the long-running calls in an agent's message, by call id."""
  calls = _adk_data_parts(message, A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL)
  long_running_key = _get_adk_metadata_key(
      A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY
  )
  return {
      call_id: part
      for call_id, part in calls.items()
      if _compat.part_metadata(part).get(long_running_key)
  }


def keep_open_calls(
    final_event: TaskStatusUpdateEvent,
    context: RequestContext,
    run_calls: dict[str, A2APart],
) -> TaskStatusUpdateEvent:
  """Keeps a task paused until the caller has answered all of its calls.

  A run only reports the calls it makes itself, but the caller can answer the
  calls of one pause over several messages.

  Args:
    final_event: The status update the run ends with.
    context: The request the run served.
    run_calls: The long-running calls the run made, by call id.

  Returns:
    `final_event`, or one with a paused status that adds the calls it lacks.
  """
  if final_event.status.state not in (
      _compat.TS_COMPLETED,
      _compat.TS_INPUT_REQUIRED,
      _compat.TS_AUTH_REQUIRED,
  ):
    return final_event

  open_calls = _open_calls(context, run_calls)
  message = _compat.normalize_message(final_event.status.message)
  listed = long_running_calls(message)
  missing = [part for id_, part in open_calls.items() if id_ not in listed]
  if not missing:
    return final_event

  needs_auth = any(
      _compat.data_part_dict(part).get("name") == REQUEST_EUC_FUNCTION_CALL_NAME
      for part in open_calls.values()
  )
  return _compat.make_task_status_update_event(
      task_id=final_event.task_id,
      context_id=final_event.context_id,
      status=_compat.make_task_status(
          _compat.TS_AUTH_REQUIRED if needs_auth else _compat.TS_INPUT_REQUIRED,
          message=Message(
              message_id=str(uuid.uuid4()),
              role=_compat.ROLE_AGENT,
              parts=[*(message.parts if message else ()), *missing],
          ),
      ),
      final=True,
      metadata=final_event.metadata,
  )


def _open_calls(
    context: RequestContext, run_calls: dict[str, A2APart]
) -> dict[str, A2APart]:
  """Returns the calls the caller still has to answer after a run, by id."""
  task = context.current_task
  if not task:
    return run_calls

  unanswered: dict[str, A2APart] = {}
  answers: dict[str, A2APart] = {}
  for message in (*(task.history or ()), task.status.message, context.message):
    message = _compat.normalize_message(message)
    if message and message.role == _compat.ROLE_USER:
      answers = _adk_data_parts(
          message, A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE
      )
      for call_id in answers:
        unanswered.pop(call_id, None)
    elif calls := long_running_calls(message):
      # The status that pauses a task lists every call that is still open.
      unanswered = calls

  if answers:
    # A model can ask again for what is not confirmed yet. Listing both requests
    # would let the caller confirm the same action twice.
    asked_again = [_call_to_confirm(part) for part in run_calls.values()]
    kept = {
        call_id: part
        for call_id, part in unanswered.items()
        if (call := _call_to_confirm(part)) is None or call not in asked_again
    }
    return kept | run_calls

  # The agent has read the caller's text, so what it asks now replaces what it
  # asked before. If it asks nothing the text can have been the answer, but not
  # to these two requests: only a function response settles them.
  return run_calls or {
      call_id: part
      for call_id, part in unanswered.items()
      if _compat.data_part_dict(part).get("name")
      in (
          REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
          REQUEST_EUC_FUNCTION_CALL_NAME,
      )
  }


def _call_to_confirm(part: A2APart) -> tuple[Any, Any] | None:
  """Returns the tool name and arguments a confirmation request is about."""
  args = _compat.data_part_dict(part).get("args") or {}
  call = args.get("originalFunctionCall")
  return (call.get("name"), call.get("args")) if call else None


def _adk_data_parts(
    message: Message | None, part_type: str
) -> dict[str, A2APart]:
  """Returns the data parts of an ADK type in a message, by function call id."""
  message = _compat.normalize_message(message)
  type_key = _get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY)
  parts: dict[str, A2APart] = {}
  for part in message.parts if message else ():
    if (
        _compat.is_data_part(part)
        and _compat.part_metadata(part).get(type_key) == part_type
        and (call_id := _compat.data_part_dict(part).get("id"))
    ):
      parts[call_id] = part
  return parts


def handle_user_input(
    context: RequestContext,
) -> TaskStatusUpdateEvent | None:
  """Processes user input events, validating function responses."""

  if (
      not context.current_task
      or not context.current_task.status
      or (
          context.current_task.status.state != _compat.TS_INPUT_REQUIRED
          and context.current_task.status.state != _compat.TS_AUTH_REQUIRED
      )
  ):
    return None

  # If the task is in input_required or auth_required state, we expect the user
  # to provide a response for the function call. Check if the user input
  # contains a function response.
  message = context.message
  for a2a_part in message.parts if message else []:
    meta = _compat.part_metadata(a2a_part)
    if (
        _compat.is_data_part(a2a_part)
        and meta
        and meta.get(_get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY))
        == A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE
    ):
      return None

  missing_response_msg = Message(
      message_id=str(uuid.uuid4()),
      role=_compat.ROLE_AGENT,
      parts=[
          _compat.make_text_part(
              "It was not provided a function response for the function call."
          )
      ],
  )
  return _compat.make_task_status_update_event(
      task_id=context.task_id,
      context_id=context.context_id,
      status=_compat.make_task_status(
          context.current_task.status.state, message=missing_response_msg
      ),
      final=True,
  )
