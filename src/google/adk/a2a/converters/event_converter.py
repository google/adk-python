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

from collections.abc import Callable
import json
import logging
from typing import Any

from a2a.server.events import Event as A2AEvent
from a2a.types import Message
from a2a.types import Part as A2APart
from a2a.types import Task
from a2a.types import TaskStatusUpdateEvent
from google.adk.platform import uuid as platform_uuid
from google.genai import types as genai_types

from .. import _compat
from ...agents.invocation_context import InvocationContext
from ...events._internal_metadata import public_metadata
from ...events.event import Event
from ...utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from ._file_uri_policy import DisallowedFileUriError
from .part_converter import A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY
from .part_converter import A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL
from .part_converter import A2A_DATA_PART_METADATA_TYPE_KEY
from .part_converter import A2APartToGenAIPartConverter
from .part_converter import convert_a2a_part_to_genai_part
from .part_converter import convert_genai_part_to_a2a_part
from .part_converter import GenAIPartToA2APartConverter
from .utils import _get_adk_metadata_key
from .utils import _is_failed_status
from .utils import A2A_CLIENT_ERROR_CODE
from .utils import A2A_TASK_FAILED_ERROR_CODE
from .utils import A2A_TASK_FAILED_ERROR_MESSAGE

# Constants

ARTIFACT_ID_SEPARATOR = "-"
DEFAULT_ERROR_MESSAGE = "An error occurred during processing"

# Logger
logger = logging.getLogger("google_adk." + __name__)


def _extract_text_from_event(event: Event) -> str:
  """Returns the text content of an ADK event, or an empty string."""
  if event.content and event.content.parts:
    return "".join(part.text or "" for part in event.content.parts if part.text)
  return ""


def _mark_a2a_task_failed(event: Event) -> Event:
  """Marks an event produced from a failed A2A task."""
  if not event.error_code or event.error_code == A2A_CLIENT_ERROR_CODE:
    # A2A_CLIENT_ERROR describes a failure on the caller's own client hop, so a
    # relayed one from a remote agent's nested hop is a remote task failure to
    # this caller.
    event.error_code = A2A_TASK_FAILED_ERROR_CODE
  if not event.error_message:
    event.error_message = (
        _extract_text_from_event(event) or A2A_TASK_FAILED_ERROR_MESSAGE
    )
  return event


AdkEventToA2AEventsConverter = Callable[
    [
        Event,
        InvocationContext,
        str | None,
        str | None,
        GenAIPartToA2APartConverter,
    ],
    list[A2AEvent],
]
"""A callable that converts an ADK Event into a list of A2A events.

This interface allows for custom logic to map ADK's event structure to the
event structure expected by the A2A server.

Args:
    event: The source ADK Event to convert.
    invocation_context: The context of the ADK agent invocation.
    task_id: The ID of the A2A task being processed.
    context_id: The context ID from the A2A request.
    part_converter: A function to convert GenAI content parts to A2A
      parts.

Returns:
    A list of A2A events.
"""


def _serialize_metadata_value(value: object) -> object:
  """Safely serializes metadata values to string format.

  Args:
    value: The value to serialize.

  Returns:
    String representation of the value.
  """
  if hasattr(value, "model_dump"):
    try:
      return value.model_dump(mode="json", exclude_none=True, by_alias=True)
    except Exception as e:
      logger.warning("Failed to serialize metadata value: %s", e)
      return str(value)

  if isinstance(value, (dict, list)):
    try:
      return json.dumps(value)
    except Exception as e:
      logger.warning("Failed to serialize collection to JSON: %s", e)
      return str(value)

  return str(value)


def _get_context_metadata(
    event: Event, invocation_context: InvocationContext
) -> dict[str, object]:
  """Gets the context metadata for the event.

  Args:
    event: The ADK event to extract metadata from.
    invocation_context: The invocation context containing session information.

  Returns:
    A dictionary containing the context metadata.

  Raises:
    ValueError: If required fields are missing from event or context.
  """
  if not event:
    raise ValueError("Event cannot be None")
  if not invocation_context:
    raise ValueError("Invocation context cannot be None")

  try:
    metadata: dict[str, object] = {
        _get_adk_metadata_key("app_name"): invocation_context.app_name,
        _get_adk_metadata_key("user_id"): invocation_context.user_id,
        _get_adk_metadata_key("session_id"): invocation_context.session.id,
        _get_adk_metadata_key("invocation_id"): event.invocation_id,
        _get_adk_metadata_key("author"): event.author,
        _get_adk_metadata_key("event_id"): event.id,
    }

    # Add optional metadata fields if present
    optional_fields = [
        ("branch", event.branch),
        ("grounding_metadata", event.grounding_metadata),
        (
            "custom_metadata",
            public_metadata(event.custom_metadata),
        ),
        ("usage_metadata", event.usage_metadata),
        ("error_code", event.error_code),
        ("actions", event.actions),
    ]

    for field_name, field_value in optional_fields:
      if field_value is not None:
        metadata[_get_adk_metadata_key(field_name)] = _serialize_metadata_value(
            field_value
        )

    return metadata

  except Exception as e:
    logger.error("Failed to create context metadata: %s", e)
    raise


def _create_artifact_id(
    app_name: str, user_id: str, session_id: str, filename: str, version: int
) -> str:
  """Creates a unique artifact ID.

  Args:
    app_name: The application name.
    user_id: The user ID.
    session_id: The session ID.
    filename: The artifact filename.
    version: The artifact version.

  Returns:
    A unique artifact ID string.
  """
  components = [app_name, user_id, session_id, filename, str(version)]
  return ARTIFACT_ID_SEPARATOR.join(components)


def _process_long_running_tool(a2a_part: A2APart, event: Event) -> None:
  """Processes long-running tool metadata for an A2A part.

  Args:
    a2a_part: The A2A part to potentially mark as long-running.
    event: The ADK event containing long-running tool information.
  """
  meta = _compat.part_metadata(a2a_part)
  if (
      _compat.is_data_part(a2a_part)
      and event.long_running_tool_ids
      and meta
      and meta.get(_get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY))
      == A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL
  ):
    data = _compat.data_part_dict(a2a_part)
    if data.get("id") in event.long_running_tool_ids:
      meta[
          _get_adk_metadata_key(A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY)
      ] = True
      _compat.set_part_metadata(a2a_part, meta)


def convert_a2a_task_to_event(
    a2a_task: Task,
    author: str | None = None,
    invocation_context: InvocationContext | None = None,
    part_converter: A2APartToGenAIPartConverter = convert_a2a_part_to_genai_part,
) -> Event:
  """Converts an A2A task to an ADK event.

  Args:
    a2a_task: The A2A task to convert. Must not be None.
    author: The author of the event. Defaults to "a2a agent" if not provided.
    invocation_context: The invocation context containing session information.
      If provided, the branch will be set from the context.
    part_converter: The function to convert A2A part to GenAI part.

  Returns:
    An ADK Event object representing the converted task.

  Raises:
    ValueError: If a2a_task is None.
    RuntimeError: If conversion of the underlying message fails.
  """
  if a2a_task is None:
    raise ValueError("A2A task cannot be None")

  try:
    # Extract message from task status or history
    message = None
    if a2a_task.artifacts:
      # A task carries one artifact per non-partial event the remote agent
      # produced, so reading only the last one drops every earlier output.
      # to_adk_event.convert_a2a_task_to_event flattens them the same way.
      message = Message(
          message_id="",
          role=_compat.ROLE_AGENT,
          parts=[
              part for artifact in a2a_task.artifacts for part in artifact.parts
          ],
      )
    elif (
        a2a_task.status
        and a2a_task.status.message
        and a2a_task.status.message.parts
    ):
      message = a2a_task.status.message
    elif a2a_task.history:
      # Only pick agent-role messages from history; a trailing user
      # message should not be misattributed as agent output.
      agent_messages = [
          m for m in a2a_task.history if m.role == _compat.ROLE_AGENT
      ]
      if agent_messages:
        message = agent_messages[-1]

    # Convert message if available; otherwise create a minimal event.
    if message:
      try:
        event: Event = convert_a2a_message_to_event(
            message, author, invocation_context, part_converter=part_converter
        )
        if (
            getattr(a2a_task.status, "state", None)
            in (
                _compat.TS_COMPLETED,
                _compat.TS_FAILED,
                _compat.TS_CANCELED,
            )
            and event.content
            and event.content.parts
        ):
          event.actions.skip_summarization = True
      except Exception as e:
        logger.error("Failed to convert A2A task message to event: %s", e)
        raise RuntimeError(f"Failed to convert task message: {e}") from e
    else:
      event = Event(
          invocation_id=(
              invocation_context.invocation_id
              if invocation_context
              else platform_uuid.new_uuid()
          ),
          author=author or "a2a agent",
          branch=invocation_context.branch if invocation_context else None,
      )

    if _is_failed_status(a2a_task.status):
      event = _mark_a2a_task_failed(event)

    return event

  except Exception as e:
    logger.error("Failed to convert A2A task to event: %s", e)
    raise


def convert_a2a_message_to_event(
    a2a_message: Message,
    author: str | None = None,
    invocation_context: InvocationContext | None = None,
    part_converter: A2APartToGenAIPartConverter = convert_a2a_part_to_genai_part,
) -> Event:
  """Converts an A2A message to an ADK event.

  Args:
    a2a_message: The A2A message to convert. Must not be None.
    author: The author of the event. Defaults to "a2a agent" if not provided.
    invocation_context: The invocation context containing session information.
      If provided, the branch will be set from the context.
    part_converter: The function to convert A2A part to GenAI part.

  Returns:
    An ADK Event object with converted content and long-running tool metadata.

  Raises:
    ValueError: If a2a_message is None.
    RuntimeError: If conversion of message parts fails.
  """
  if a2a_message is None:
    raise ValueError("A2A message cannot be None")

  genai_role = _compat.role_to_str(a2a_message.role)

  if not a2a_message.parts:
    logger.warning(
        "A2A message has no parts, creating event with empty content"
    )
    return Event(
        invocation_id=(
            invocation_context.invocation_id
            if invocation_context
            else platform_uuid.new_uuid()
        ),
        author=author or "a2a agent",
        branch=invocation_context.branch if invocation_context else None,
        content=genai_types.Content(role=genai_role, parts=[]),
    )

  try:
    output_parts = []
    long_running_tool_ids = set()

    for a2a_part in a2a_message.parts:
      try:
        parts = part_converter(a2a_part)
        if not isinstance(parts, list):
          parts = [parts] if parts else []
        if not parts:
          logger.warning("Skipping an A2A part with no GenAI equivalent")
          continue

        # Check for long-running tools
        pmeta = _compat.part_metadata(a2a_part)
        if (
            pmeta
            and pmeta.get(
                _get_adk_metadata_key(
                    A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY
                )
            )
            is True
        ):
          for part in parts:
            if part.function_call and part.function_call.id is not None:
              long_running_tool_ids.add(part.function_call.id)

        output_parts.extend(parts)

      except DisallowedFileUriError:
        continue
      except Exception as e:
        logger.error("Failed to convert A2A part: %s, error: %s", a2a_part, e)
        # Continue processing other parts instead of failing completely
        continue

    if not output_parts:
      logger.warning("No parts could be converted from A2A message")

    return Event(
        invocation_id=(
            invocation_context.invocation_id
            if invocation_context
            else platform_uuid.new_uuid()
        ),
        author=author or "a2a agent",
        branch=invocation_context.branch if invocation_context else None,
        long_running_tool_ids=long_running_tool_ids
        if long_running_tool_ids
        else None,
        content=genai_types.Content(
            role=genai_role,
            parts=output_parts,
        ),
    )

  except Exception as e:
    logger.error("Failed to convert A2A message to event: %s", e)
    raise RuntimeError(f"Failed to convert message: {e}") from e


def convert_event_to_a2a_message(
    event: Event,
    invocation_context: InvocationContext | None = None,
    role: Any = _compat.ROLE_AGENT,
    part_converter: GenAIPartToA2APartConverter = convert_genai_part_to_a2a_part,
) -> Message | None:
  """Converts an ADK event to an A2A message.

  Args:
    event: The ADK event to convert.
    invocation_context: The invocation context.
    role: The role of the message.
    part_converter: The function to convert GenAI part to A2A part.

  Returns:
    An A2A Message if the event has content, None otherwise.

  Raises:
    ValueError: If required parameters are invalid.
  """
  if not event:
    raise ValueError("Event cannot be None")

  if not event.content or not event.content.parts:
    return None

  try:
    output_parts = []
    for part in event.content.parts:
      a2a_parts = part_converter(part)
      if not isinstance(a2a_parts, list):
        a2a_parts = [a2a_parts] if a2a_parts else []
      for a2a_part in a2a_parts:
        output_parts.append(a2a_part)
        _process_long_running_tool(a2a_part, event)

    if output_parts:
      return Message(
          message_id=platform_uuid.new_uuid(), role=role, parts=output_parts
      )

  except Exception as e:
    logger.error("Failed to convert event to status message: %s", e)
    raise

  return None


def _create_error_status_event(
    event: Event,
    invocation_context: InvocationContext,
    task_id: str | None = None,
    context_id: str | None = None,
) -> TaskStatusUpdateEvent:
  """Creates a TaskStatusUpdateEvent for error scenarios.

  Args:
    event: The ADK event containing error information.
    invocation_context: The invocation context.
    task_id: Optional task ID to use for generated events.
    context_id: Optional Context ID to use for generated events.

  Returns:
    A TaskStatusUpdateEvent with FAILED state.
  """
  error_message = getattr(event, "error_message", None) or DEFAULT_ERROR_MESSAGE

  # Get context metadata and add error code
  event_metadata = _get_context_metadata(event, invocation_context)
  if event.error_code:
    event_metadata[_get_adk_metadata_key("error_code")] = str(event.error_code)

  err_msg_part = Message(
      message_id=platform_uuid.new_uuid(),
      role=_compat.ROLE_AGENT,
      parts=[_compat.make_text_part(error_message)],
      metadata={_get_adk_metadata_key("error_code"): str(event.error_code)}
      if event.error_code
      else {},
  )
  return _compat.make_task_status_update_event(
      task_id=task_id,
      context_id=context_id,
      status=_compat.make_task_status(_compat.TS_FAILED, message=err_msg_part),
      final=True,
      metadata=event_metadata,
  )


def _create_status_update_event(
    message: Message,
    invocation_context: InvocationContext,
    event: Event,
    task_id: str | None = None,
    context_id: str | None = None,
) -> TaskStatusUpdateEvent:
  """Creates a TaskStatusUpdateEvent for running scenarios.

  Args:
    message: The A2A message to include.
    invocation_context: The invocation context.
    event: The ADK event.
    task_id: Optional task ID to use for generated events.
    context_id: Optional Context ID to use for generated events.

  Returns:
    A TaskStatusUpdateEvent with RUNNING state.
  """
  status = _compat.make_task_status(_compat.TS_WORKING, message=message)

  def is_euc_call(p: Any) -> bool:
    m = _compat.part_metadata(p)
    if not m:
      return False
    data = _compat.data_part_dict(p) if _compat.is_data_part(p) else {}
    return (
        m.get(_get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY))
        == A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL
        and m.get(
            _get_adk_metadata_key(A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY)
        )
        is True
        and data.get("name") == REQUEST_EUC_FUNCTION_CALL_NAME
    )

  def is_long_running_call(p: Any) -> bool:
    m = _compat.part_metadata(p)
    if not m:
      return False
    return (
        m.get(_get_adk_metadata_key(A2A_DATA_PART_METADATA_TYPE_KEY))
        == A2A_DATA_PART_METADATA_TYPE_FUNCTION_CALL
        and m.get(
            _get_adk_metadata_key(A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY)
        )
        is True
    )

  if any(is_euc_call(part) for part in message.parts):
    status.state = _compat.TS_AUTH_REQUIRED
  elif any(is_long_running_call(part) for part in message.parts):
    status.state = _compat.TS_INPUT_REQUIRED

  return _compat.make_task_status_update_event(
      task_id=task_id,
      context_id=context_id,
      status=status,
      final=False,
      metadata=_get_context_metadata(event, invocation_context),
  )


def _has_session_delta(event: Event) -> bool:
  """Returns whether the event changes session state or artifacts."""
  actions = event.actions
  return bool(actions and (actions.state_delta or actions.artifact_delta))


def convert_event_to_a2a_events(
    event: Event,
    invocation_context: InvocationContext,
    task_id: str | None = None,
    context_id: str | None = None,
    part_converter: GenAIPartToA2APartConverter = convert_genai_part_to_a2a_part,
) -> list[A2AEvent]:
  """Converts a GenAI event to a list of A2A events.

  Args:
    event: The ADK event to convert.
    invocation_context: The invocation context.
    task_id: Optional task ID to use for generated events.
    context_id: Optional Context ID to use for generated events.
    part_converter: The function to convert GenAI part to A2A part.

  Returns:
    A list of A2A events representing the converted ADK event.

  Raises:
    ValueError: If required parameters are invalid.
  """
  if not event:
    raise ValueError("Event cannot be None")
  if not invocation_context:
    raise ValueError("Invocation context cannot be None")

  a2a_events: list[A2AEvent] = []

  try:
    # Handle error scenarios
    if event.error_code:
      error_event = _create_error_status_event(
          event, invocation_context, task_id, context_id
      )
      a2a_events.append(error_event)

    # Handle regular message content
    message = convert_event_to_a2a_message(
        event,
        invocation_context,
        part_converter=part_converter,
        role=_compat.ROLE_USER
        if event.author == "user"
        else _compat.ROLE_AGENT,
    )
    if message:
      running_event = _create_status_update_event(
          message, invocation_context, event, task_id, context_id
      )
      a2a_events.append(running_event)
    elif not a2a_events and _has_session_delta(event):
      # An event with no content can still change state or save an artifact
      # (e.g. an agent callback or the built-in code executor). Report it as a
      # working update so after_event interceptors and the client see it.
      a2a_events.append(
          _compat.make_task_status_update_event(
              task_id=task_id,
              context_id=context_id,
              status=_compat.make_task_status(_compat.TS_WORKING),
              final=False,
              metadata=_get_context_metadata(event, invocation_context),
          )
      )

  except Exception as e:
    logger.error("Failed to convert event to A2A events: %s", e)
    raise

  return a2a_events
