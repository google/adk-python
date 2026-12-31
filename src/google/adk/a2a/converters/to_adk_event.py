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
from collections.abc import Sequence
import json
import logging
from typing import Any
import uuid

from a2a.types import Message
from a2a.types import Part as A2APart
from a2a.types import Role
from a2a.types import Task
from a2a.types import TaskArtifactUpdateEvent
from a2a.types import TaskState
from a2a.types import TaskStatusUpdateEvent
from google.genai import types as genai_types
from pydantic import ValidationError

from .. import _compat
from ...agents.invocation_context import InvocationContext
from ...events._internal_metadata import without_internal_metadata
from ...events.event import Event
from ...events.event_actions import EventActions
from ._file_uri_policy import DisallowedFileUriError
from .part_converter import A2A_DATA_PART_END_TAG
from .part_converter import A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY
from .part_converter import A2A_DATA_PART_START_TAG
from .part_converter import A2A_DATA_PART_TEXT_MIME_TYPE
from .part_converter import A2APartToGenAIPartConverter
from .part_converter import convert_a2a_part_to_genai_part
from .part_converter import is_file_uri_placeholder
from .utils import _get_adk_metadata_key
from .utils import _is_failed_status
from .utils import A2A_CLIENT_ERROR_CODE
from .utils import A2A_TASK_FAILED_ERROR_CODE
from .utils import A2A_TASK_FAILED_ERROR_MESSAGE

# Logger
logger = logging.getLogger("google_adk." + __name__)

MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_INPUT = (
    "mock_function_call_for_required_user_input"
)
MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_AUTH = (
    "mock_function_call_for_required_user_auth"
)

# These states finish the current interaction, including a deliberate pause.
# Unlike progress updates, a bare boundary still needs a persisted response.
_TASK_RESPONSE_BOUNDARY_STATES = frozenset({
    _compat.TS_INPUT_REQUIRED,
    _compat.TS_AUTH_REQUIRED,
    _compat.TS_COMPLETED,
    _compat.TS_FAILED,
    _compat.TS_CANCELED,
    _compat.TS_REJECTED,
})

A2AMessageToEventConverter = Callable[
    [
        Message,
        str | None,
        InvocationContext | None,
        A2APartToGenAIPartConverter,
    ],
    Event | None,
]
"""A Callable that converts an A2A Message to an ADK Event.

Args:
  Message: The A2A message to convert.
  Optional[str]: The author of the event.
  Optional[InvocationContext]: The invocation context.
  A2APartToGenAIPartConverter: The part converter function.

Returns:
  Optional[Event]: The converted ADK Event.
"""

A2ATaskToEventConverter = Callable[
    [
        Task,
        str | None,
        InvocationContext | None,
        A2APartToGenAIPartConverter,
    ],
    Event | None,
]
"""A Callable that converts an A2A Task to an ADK Event.

Args:
  Task: The A2A task to convert.
  Optional[str]: The author of the event.
  Optional[InvocationContext]: The invocation context.
  A2APartToGenAIPartConverter: The part converter function.

Returns:
  Optional[Event]: The converted ADK Event.
"""

A2AStatusUpdateToEventConverter = Callable[
    [
        TaskStatusUpdateEvent,
        str | None,
        InvocationContext | None,
        A2APartToGenAIPartConverter,
    ],
    Event | None,
]
"""A Callable that converts an A2A TaskStatusUpdateEvent to an ADK Event.

Args:
  TaskStatusUpdateEvent: The A2A status update event to convert.
  Optional[str]: The author of the event.
  Optional[InvocationContext]: The invocation context.
  A2APartToGenAIPartConverter: The part converter function.

Returns:
  Optional[Event]: The converted ADK Event.
"""

A2AArtifactUpdateToEventConverter = Callable[
    [
        TaskArtifactUpdateEvent,
        str | None,
        InvocationContext | None,
        A2APartToGenAIPartConverter,
    ],
    Event | None,
]
"""A Callable that converts an A2A TaskArtifactUpdateEvent to an ADK Event.

Args:
  TaskArtifactUpdateEvent: The A2A artifact update event to convert.
  Optional[str]: The author of the event.
  Optional[InvocationContext]: The invocation context.
  A2APartToGenAIPartConverter: The part converter function.

Returns:
  Optional[Event]: The converted ADK Event.
"""


def _convert_a2a_parts_to_adk_parts(
    a2a_parts: Sequence[A2APart],
    part_converter: A2APartToGenAIPartConverter = convert_a2a_part_to_genai_part,
) -> tuple[list[genai_types.Part], set[str]]:
  """Converts a list of A2A parts to a list of ADK parts."""
  output_parts: list[genai_types.Part] = []
  long_running_function_ids: set[str] = set()

  for a2a_part in a2a_parts:
    try:
      parts = part_converter(a2a_part)
      if not isinstance(parts, list):
        parts = [parts] if parts else []
      if not parts:
        logger.warning("Skipping an A2A part with no GenAI equivalent")
        continue

      # Check for long-running functions
      pmeta = _compat.part_metadata(a2a_part)
      if (
          pmeta
          and pmeta.get(
              _get_adk_metadata_key(A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY)
          )
          is True
      ):
        for part in parts:
          if part.function_call and part.function_call.id is not None:
            long_running_function_ids.add(part.function_call.id)

      output_parts.extend(parts)

    except DisallowedFileUriError:
      continue
    except Exception as e:
      logger.error("Failed to convert A2A part: %s, error: %s", a2a_part, e)
      # Continue processing other parts instead of failing completely
      continue

  if not output_parts:
    logger.warning("No parts could be converted from A2A message")

  return output_parts, long_running_function_ids


def _create_event(
    output_parts: list[genai_types.Part],
    invocation_context: InvocationContext | None,
    author: str | None,
    actions: EventActions | None = None,
    long_running_function_ids: set[str] | None = None,
    partial: bool = False,
    content_role: str = "model",
    grounding_metadata: Any = None,
    custom_metadata: Any = None,
    usage_metadata: Any = None,
    error_code: Any = None,
    error_message: Any = None,
    citation_metadata: Any = None,
    allow_empty_event: bool = False,
) -> Event | None:
  """Creates an ADK event from parts and metadata."""
  event_actions = actions or EventActions()
  if (
      not allow_empty_event
      and not output_parts
      and not error_code
      and event_actions == EventActions()
  ):
    return None

  event = Event(
      invocation_id=(
          invocation_context.invocation_id
          if invocation_context
          else str(uuid.uuid4())
      ),
      author=author or "a2a agent",
      branch=invocation_context.branch if invocation_context else None,
      actions=event_actions,
      long_running_tool_ids=(
          long_running_function_ids if long_running_function_ids else None
      ),
      content=(
          genai_types.Content(
              role=content_role,
              parts=output_parts,
          )
          if output_parts
          else None
      ),
      partial=partial,
      grounding_metadata=grounding_metadata,
      custom_metadata=custom_metadata,
      usage_metadata=usage_metadata,
      error_code=error_code,
      error_message=error_message,
      citation_metadata=citation_metadata,
  )

  return event


def _extract_text_from_event(event: Event) -> str:
  """Returns the text content of an ADK event, or an empty string."""
  if event.content and event.content.parts:
    return "".join(part.text or "" for part in event.content.parts if part.text)
  return ""


def _mark_a2a_task_failed(event: Event | None) -> Event | None:
  """Marks an event produced from a failed A2A task."""
  if event is None:
    return None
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


def _a2a_role_to_content_role(role: Role | None) -> str:
  """Maps an A2A Role to the corresponding GenAI content role."""
  return _compat.role_to_str(role)


def _parse_adk_metadata_value(value: Any) -> Any:
  """Parses ADK metadata values serialized through A2A."""
  if not isinstance(value, str):
    return value

  try:
    return json.loads(value)
  except json.JSONDecodeError:
    return value


def _extract_genai_metadata(
    metadata_dict: dict[str, Any], key: str, model_class: Any
) -> Any:
  raw = metadata_dict.get(_get_adk_metadata_key(key))
  if raw is None:
    return None
  parsed = _parse_adk_metadata_value(raw)
  if model_class is dict:
    return parsed if isinstance(parsed, dict) else None
  if not isinstance(parsed, dict) and model_class:
    return None
  if not model_class:
    return parsed
  try:
    return model_class.model_validate(parsed)
  except ValidationError as error:
    logger.warning(
        "Ignoring invalid ADK %s metadata: %d validation errors",
        key,
        error.error_count(),
    )
    return None


_PEER_SETTABLE_ACTION_FIELDS = frozenset({
    "escalate",
    "skip_summarization",
    "skipSummarization",
})
"""EventActions fields a remote A2A peer may set on the event we emit for it.

Every other field either mutates the caller's own session (state and artifact
deltas, requested auth configs and tool confirmations) or drives the caller's
control flow and persistence (agent transfer, agent state, compaction, rewind),
so it must never be rebuilt from metadata the peer controls. Serialized
metadata uses the camelCase aliases, so both spellings are listed.
"""


_STATE_DELTA_ACTION_FIELDS = frozenset({"state_delta", "stateDelta"})
"""Both spellings of ``EventActions.state_delta`` in serialized metadata."""


def _warn_if_peer_state_delta(parsed_actions: dict[str, Any]) -> None:
  """Warns that a non-empty peer state delta will not reach caller state."""
  if any(parsed_actions.get(key) for key in _STATE_DELTA_ACTION_FIELDS):
    logger.warning(
        "Ignoring a session state delta from a remote A2A peer. Session state"
        " is local to each agent; return values needed by the caller as event"
        " content or task output instead."
    )


def _warn_if_peer_metadata_has_state_delta(a2a_object: Any) -> None:
  """Warns when a peer's task, update or message metadata has a state delta.

  The legacy response path never rebuilds ``EventActions`` from peer metadata,
  so it calls this to surface the dropped delta the same way
  ``_extract_event_actions`` does.
  """
  metadata = _compat.meta_to_dict(getattr(a2a_object, "metadata", None))
  raw_actions = metadata.get(_get_adk_metadata_key("actions"))
  if raw_actions is None:
    return
  parsed_actions = _parse_adk_metadata_value(raw_actions)
  if isinstance(parsed_actions, dict):
    _warn_if_peer_state_delta(parsed_actions)


def _extract_event_actions(metadata: Any) -> EventActions:
  """Extracts ADK event actions from A2A metadata.

  ``metadata`` is the A2A object's raw metadata: a plain ``dict`` on 0.3.x or a
  ``google.protobuf.Struct`` on 1.x. ``_compat.meta_to_dict`` normalizes both to
  a plain ``dict`` (empty when there is nothing to extract).

  The metadata is supplied by the remote peer, so only the inert fields in
  ``_PEER_SETTABLE_ACTION_FIELDS`` are honored; anything else is dropped.
  """
  metadata = _compat.meta_to_dict(metadata)
  if not metadata:
    return EventActions()

  raw_actions = metadata.get(_get_adk_metadata_key("actions"))
  if raw_actions is None:
    return EventActions()

  parsed_actions = _parse_adk_metadata_value(raw_actions)
  if not isinstance(parsed_actions, dict):
    logger.warning(
        "Ignoring invalid ADK actions metadata of type %s",
        type(parsed_actions).__name__,
    )
    return EventActions()

  peer_actions = {
      key: value
      for key, value in parsed_actions.items()
      if key in _PEER_SETTABLE_ACTION_FIELDS
  }
  dropped_fields = set(parsed_actions) - set(peer_actions)
  _warn_if_peer_state_delta(parsed_actions)
  if dropped_fields:
    logger.debug(
        "Dropping ADK actions metadata fields that a peer may not set: %s",
        sorted(dropped_fields),
    )

  try:
    return EventActions.model_validate(peer_actions)
  except ValidationError as error:
    logger.warning("Ignoring invalid ADK actions metadata: %s", error)
    return EventActions()


def _merge_top_level_dicts(
    base: dict[str, Any], new_values: dict[str, Any]
) -> dict[str, Any]:
  """Merges dictionaries while preserving top-level overwrite semantics."""
  merged = dict(base)
  for key, value in new_values.items():
    if (
        key in merged
        and isinstance(merged[key], dict)
        and isinstance(value, dict)
    ):
      merged[key] = {**merged[key], **value}
    else:
      merged[key] = value
  return merged


def _merge_event_actions(
    existing_actions: EventActions, new_actions: EventActions
) -> EventActions:
  """Merges action metadata from multiple A2A sources."""
  merged_actions_data = _merge_top_level_dicts(
      existing_actions.model_dump(exclude_none=True, by_alias=True),
      new_actions.model_dump(exclude_none=True, by_alias=True),
  )
  return EventActions.model_validate(merged_actions_data)


def _extract_user_input_prompt(part: genai_types.Part) -> Any:
  """Extracts a prompt from a converted ADK part."""
  if part.text:
    if is_file_uri_placeholder(part):
      return None
    return part.text

  blob = part.inline_data
  if (
      blob is None
      or blob.data is None
      or blob.mime_type != A2A_DATA_PART_TEXT_MIME_TYPE
      or not blob.data.startswith(A2A_DATA_PART_START_TAG)
      or not blob.data.endswith(A2A_DATA_PART_END_TAG)
  ):
    return None

  raw_json = blob.data[
      len(A2A_DATA_PART_START_TAG) : -len(A2A_DATA_PART_END_TAG)
  ]
  try:
    data_part = json.loads(raw_json)
  except (ValueError, TypeError) as e:
    logger.warning("Failed to parse A2A data part JSON for HITL prompt: %s", e)
    return None

  if not isinstance(data_part, dict):
    logger.warning(
        "Unexpected A2A data part JSON of type %s for HITL prompt",
        type(data_part).__name__,
    )
    return None

  return data_part.get("data")


def _create_mock_function_call_for_required_user_input(
    state: TaskState,
    output_parts: list[genai_types.Part],
    long_running_function_ids: set[str],
) -> tuple[list[genai_types.Part], set[str]]:
  """Creates a mock function call for input/auth-required if applicable.

  This solution allows to unblock the A2A integration with non-ADK agents from
  ADK side by replacing the last text part with a synthetic function call. All
  other parts are preserved. The args key used on the synthetic function call
  differs depending on whether the task is in input-required or auth-required
  state, so downstream consumers can distinguish between the two.
  """
  if long_running_function_ids:
    return output_parts, long_running_function_ids

  if state == _compat.TS_INPUT_REQUIRED:
    args_key = "input_required"
    function_name = MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_INPUT
  elif state == _compat.TS_AUTH_REQUIRED:
    args_key = "auth_required"
    function_name = MOCK_FUNCTION_CALL_FOR_REQUIRED_USER_AUTH
  else:
    return output_parts, long_running_function_ids

  # Find the last part with a usable prompt from the bottom to replace it with a
  # function call. In case of input-required / auth-required events, the LLM
  # should stop the production of other parts.
  for i in range(len(output_parts) - 1, -1, -1):
    prompt = _extract_user_input_prompt(output_parts[i])
    if prompt:
      function_call_id = str(uuid.uuid4())
      function_call = genai_types.FunctionCall(
          id=function_call_id,
          name=function_name,
          args={args_key: prompt},
      )
      long_running_function_ids = set()
      long_running_function_ids.add(function_call_id)
      output_parts[i] = genai_types.Part(function_call=function_call)
      break
  return output_parts, long_running_function_ids


def _extract_all_metadata_fields(metadata: Any) -> dict[str, Any]:
  """Extracts all GenAI metadata fields from A2A metadata."""
  metadata_dict = _compat.meta_to_dict(metadata)
  if not metadata_dict:
    return {}
  # An error code is plain text. Parsing it as JSON would turn a code such as
  # "429" into a number, which Event rejects.
  error_code = metadata_dict.get(_get_adk_metadata_key("error_code"))
  if not isinstance(error_code, str):
    error_code = None
  if error_code == A2A_CLIENT_ERROR_CODE:
    # A2A_CLIENT_ERROR describes a failure on the caller's own client hop, so a
    # peer must not propagate it through metadata; failed task boundaries map
    # it to A2A_TASK_FAILED_ERROR_CODE via _mark_a2a_task_failed.
    error_code = None
  fields = {
      "grounding_metadata": _extract_genai_metadata(
          metadata_dict, "grounding_metadata", genai_types.GroundingMetadata
      ),
      "custom_metadata": without_internal_metadata(
          _extract_genai_metadata(metadata_dict, "custom_metadata", dict)
      ),
      "usage_metadata": _extract_genai_metadata(
          metadata_dict,
          "usage_metadata",
          genai_types.GenerateContentResponseUsageMetadata,
      ),
      "error_code": error_code,
      "citation_metadata": _extract_genai_metadata(
          metadata_dict, "citation_metadata", genai_types.CitationMetadata
      ),
  }
  return {k: v for k, v in fields.items() if v is not None}


def convert_a2a_task_to_event(
    a2a_task: Task,
    author: str | None = None,
    invocation_context: InvocationContext | None = None,
    part_converter: A2APartToGenAIPartConverter = convert_a2a_part_to_genai_part,
) -> Event | None:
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
    event_actions = EventActions()
    output_parts: list[genai_types.Part] = []
    long_running_function_ids: set[str] = set()
    metadata_fields: dict[str, Any] = {}
    status_message = _compat.normalize_message(a2a_task.status.message)
    has_source_parts = False
    artifact_parts: list[A2APart] = []
    if a2a_task.artifacts:
      artifact_parts = [
          part for artifact in a2a_task.artifacts for part in artifact.parts
      ]
      has_source_parts = bool(artifact_parts)
      for artifact in a2a_task.artifacts:
        event_actions = _merge_event_actions(
            event_actions, _extract_event_actions(artifact.metadata)
        )
        if not metadata_fields:
          metadata_fields = _extract_all_metadata_fields(artifact.metadata)
      output_parts, ids = _convert_a2a_parts_to_adk_parts(
          artifact_parts, part_converter
      )
      long_running_function_ids.update(ids)
    if status_message and (
        a2a_task.status.state
        in (
            _compat.TS_INPUT_REQUIRED,
            _compat.TS_AUTH_REQUIRED,
        )
        or _is_failed_status(a2a_task.status)
        or (
            not artifact_parts
            and a2a_task.status.state in _TASK_RESPONSE_BOUNDARY_STATES
        )
    ):
      has_source_parts = has_source_parts or bool(status_message.parts)
      event_actions = _merge_event_actions(
          event_actions,
          _extract_event_actions(status_message.metadata),
      )
      if not metadata_fields:
        metadata_fields = _extract_all_metadata_fields(status_message.metadata)
      parts, ids = _convert_a2a_parts_to_adk_parts(
          status_message.parts, part_converter
      )
      output_parts.extend(parts)
      long_running_function_ids.update(ids)
    elif status_message and not metadata_fields:
      metadata_fields = _extract_all_metadata_fields(status_message.metadata)

    output_parts, long_running_function_ids = (
        _create_mock_function_call_for_required_user_input(
            a2a_task.status.state, output_parts, long_running_function_ids
        )
    )
    if (
        getattr(a2a_task.status, "state", None)
        in (
            _compat.TS_COMPLETED,
            _compat.TS_FAILED,
            _compat.TS_CANCELED,
        )
        and output_parts
    ):
      event_actions.skip_summarization = True

    event = _create_event(
        output_parts,
        invocation_context,
        author,
        event_actions,
        long_running_function_ids,
        allow_empty_event=(
            not has_source_parts
            and a2a_task.status.state in _TASK_RESPONSE_BOUNDARY_STATES
        ),
        **metadata_fields,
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
) -> Event | None:
  """Converts an A2A message to an ADK event.

  Args:
    a2a_message: The A2A message to convert. Must not be None.
    author: The author of the event. Defaults to "a2a agent" if not provided.
    invocation_context: The invocation context containing session information.
      If provided, the branch will be set from the context.
    part_converter: The function to convert A2A part to GenAI part.

  Returns:
    An ADK Event object with converted content and long-running function
    metadata.

  Raises:
    ValueError: If a2a_message is None.
    RuntimeError: If conversion of message parts fails.
  """
  if a2a_message is None:
    raise ValueError("A2A message cannot be None")

  try:
    output_parts, long_running_function_ids = _convert_a2a_parts_to_adk_parts(
        a2a_message.parts, part_converter
    )
    content_role = _a2a_role_to_content_role(getattr(a2a_message, "role", None))
    metadata_fields = _extract_all_metadata_fields(a2a_message.metadata)
    event = _create_event(
        output_parts,
        invocation_context,
        author,
        _extract_event_actions(a2a_message.metadata),
        long_running_function_ids,
        content_role=content_role,
        allow_empty_event=any(metadata_fields.values()),
        **metadata_fields,
    )
    return event

  except Exception as e:
    logger.error("Failed to convert A2A message to event: %s", e)
    raise RuntimeError(f"Failed to convert message: {e}") from e


def convert_a2a_status_update_to_event(
    a2a_status_update: TaskStatusUpdateEvent,
    author: str | None = None,
    invocation_context: InvocationContext | None = None,
    part_converter: A2APartToGenAIPartConverter = convert_a2a_part_to_genai_part,
) -> Event | None:
  """Converts an A2A task status update to an ADK event.

  Args:
    a2a_status_update: The A2A task status update to convert.
    author: The author of the event. Defaults to "a2a agent" if not provided.
    invocation_context: The invocation context containing session information.
    part_converter: The function to convert A2A part to GenAI part.

  Returns:
    An ADK Event object representing the converted status update.
  """
  if a2a_status_update is None:
    raise ValueError("A2A status update cannot be None")

  try:
    output_parts = []
    long_running_function_ids = set()
    event_actions = EventActions()
    metadata_fields = {}
    status_message = _compat.normalize_message(a2a_status_update.status.message)
    if status_message:
      event_actions = _extract_event_actions(status_message.metadata)
      metadata_fields = _extract_all_metadata_fields(status_message.metadata)
      parts, ids = _convert_a2a_parts_to_adk_parts(
          status_message.parts, part_converter
      )
      output_parts.extend(parts)
      long_running_function_ids.update(ids)

    output_parts, long_running_function_ids = (
        _create_mock_function_call_for_required_user_input(
            a2a_status_update.status.state,
            output_parts,
            long_running_function_ids,
        )
    )

    event = _create_event(
        output_parts,
        invocation_context,
        author,
        event_actions,
        long_running_function_ids,
        allow_empty_event=(
            (status_message is None or not status_message.parts)
            and a2a_status_update.status.state in _TASK_RESPONSE_BOUNDARY_STATES
        ),
        **metadata_fields,
    )
    if _is_failed_status(a2a_status_update.status):
      event = _mark_a2a_task_failed(event)
    return event
  except Exception as e:
    logger.error("Failed to convert A2A status update to event: %s", e)
    raise RuntimeError(f"Failed to convert status update: {e}") from e


def _artifact_event_id(
    artifact_id: str, invocation_context: InvocationContext | None
) -> str | None:
  """The event id shared by every chunk of one A2A artifact.

  ADK's own streaming gives the partial chunks of one model response and the
  complete response that closes them a single event id, which is how a
  consumer knows the complete response replaces the chunks instead of adding
  to them. Over A2A the chunks of one response are the updates of one
  artifact, closed by a ``last_chunk`` update that replaces it whole
  (``append=False``), so the artifact id plays that role. It is scoped to the
  invocation, so an artifact id a peer reuses in another invocation does not
  collide with it in the session.

  Returns None when there is no artifact id or invocation to derive it from,
  so the event keeps a fresh id.
  """
  if not artifact_id or invocation_context is None:
    return None
  key = f"{invocation_context.invocation_id}:{artifact_id}"
  return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


# TODO: Add support for non-ADK Artifact Updates.
def convert_a2a_artifact_update_to_event(
    a2a_artifact_update: TaskArtifactUpdateEvent,
    author: str | None = None,
    invocation_context: InvocationContext | None = None,
    part_converter: A2APartToGenAIPartConverter = convert_a2a_part_to_genai_part,
) -> Event | None:
  """Converts an A2A task artifact update to an ADK event.

  Args:
    a2a_artifact_update: The A2A task artifact update to convert.
    author: The author of the event. Defaults to "a2a agent" if not provided.
    invocation_context: The invocation context containing session information.
    part_converter: The function to convert A2A part to GenAI part.

  Returns:
    An ADK Event object representing the converted artifact update.
  """
  if a2a_artifact_update is None:
    raise ValueError("A2A artifact update cannot be None")

  try:
    output_parts, long_running_function_ids = _convert_a2a_parts_to_adk_parts(
        a2a_artifact_update.artifact.parts, part_converter
    )
    metadata_fields = _extract_all_metadata_fields(
        a2a_artifact_update.artifact.metadata
    )
    event = _create_event(
        output_parts,
        invocation_context,
        author,
        _extract_event_actions(a2a_artifact_update.artifact.metadata),
        long_running_function_ids,
        partial=not a2a_artifact_update.last_chunk,
        **metadata_fields,
    )
    if event is not None:
      event_id = _artifact_event_id(
          a2a_artifact_update.artifact.artifact_id, invocation_context
      )
      if event_id:
        event.id = event_id
    return event
  except Exception as e:
    logger.error("Failed to convert A2A artifact update to event: %s", e)
    raise RuntimeError(f"Failed to convert artifact update: {e}") from e
