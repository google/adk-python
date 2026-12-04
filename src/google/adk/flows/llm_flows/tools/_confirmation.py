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
import logging
from typing import Any
from typing import AsyncGenerator
from typing import cast
from typing import TYPE_CHECKING

from google.genai import types
from typing_extensions import override

from ....agents.invocation_context import InvocationContext
from ....agents.readonly_context import ReadonlyContext
from ....errors._session_persistence_error import SessionPersistenceError
from ....errors._stale_session_error import StaleSessionError
from ....events._internal_metadata import CONFIRMATION_CLAIM_ATTEMPT_KEY
from ....events._internal_metadata import CONFIRMATION_CLAIM_KEY
from ....events._internal_metadata import CONFIRMATION_CLAIM_RELEASE_KEY
from ....events._internal_metadata import CONFIRMATION_RESULT_KEY
from ....events.event import Event
from ....models.llm_request import LlmRequest
from ....sessions._session_util import capture_confirmation_read_baseline
from ....sessions._session_util import clear_confirmation_read_baseline
from ....sessions._session_util import get_confirmation_read_baseline
from ....sessions._session_util import is_stale_conflict
from ....sessions._session_util import rebase_state_delta
from ....sessions._session_util import rebind_session
from ....sessions._session_util import with_rebased_delta
from ....tools.base_tool import BaseTool
from ....tools.tool_confirmation import ToolConfirmation
from ....tools.tool_context import ToolContext
from ....utils._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from .._base_llm_processor import BaseLlmRequestProcessor
from ..agent_transfer import _build_transfer_tool
from ..agent_transfer import _get_transfer_targets
from ._batch_executor import _current_task_cancelling
from ._batch_executor import _function_response_ids
from ._batch_executor import _pop_kept_function_response_event
from ._batch_executor import _pop_started_function_call_ids

if TYPE_CHECKING:
  from ....agents.llm_agent import LlmAgent

logger = logging.getLogger("google_adk." + __name__)


def _log_release_failure(session_id: str, error: BaseException) -> None:
  """Logs that a confirmation claim could not be released."""
  logger.warning(
      "Could not release the confirmation claim for session %s: %s",
      session_id,
      error,
      stacklevel=2,
  )


def _log_store_failure(session_id: str, error: BaseException) -> None:
  """Logs that a confirmed result could not be stored."""
  logger.warning(
      "Could not store the confirmed result for session %s: %s",
      session_id,
      error,
      stacklevel=2,
  )


def _log_claimed_by_other_request(session_id: str) -> None:
  """Logs that confirmed tools were already claimed by another request."""
  logger.info(
      "Ending invocation: the confirmed tools were already claimed by"
      " another request for session %s.",
      session_id,
      stacklevel=2,
  )


def _parse_tool_confirmation(response: dict[str, Any]) -> ToolConfirmation:
  """Parses ToolConfirmation from a function response dict."""
  return ToolConfirmation.from_response_dict(response)


def _get_original_function_call_args(
    function_call: types.FunctionCall,
) -> dict[str, Any] | None:
  """Returns the raw ``originalFunctionCall`` payload of a confirmation call.

  Both the dedup pre-pass and ``_resolve_confirmation_targets`` read the
  original function call out of an ``adk_request_confirmation`` call's args.
  They must agree on what counts as a well-formed payload, otherwise a
  confirmation could be skipped by one and processed by the other.

  Args:
    function_call: An ``adk_request_confirmation`` function call.

  Returns:
    The ``originalFunctionCall`` dict, or ``None`` if it is absent or malformed.
  """
  args = function_call.args
  if not args:
    return None
  original_function_call = args.get("originalFunctionCall")
  if not isinstance(original_function_call, dict):
    return None
  return original_function_call


async def _resolve_confirmation_targets(
    invocation_context: InvocationContext,
    events: list[Event],
    confirmation_fc_ids: set[str],
    confirmations_by_fc_id: dict[str, ToolConfirmation],
    tools_dict: dict[str, BaseTool],
) -> tuple[dict[str, ToolConfirmation], dict[str, types.FunctionCall]]:
  """Find original function calls for confirmed tools and validate them.

  Scans events for ``adk_request_confirmation`` function calls whose IDs
  are in *confirmation_fc_ids*, extracts the ``originalFunctionCall`` from
  their args, validates that they are registered, actually require confirmation,
  and match the original function calls in history, and maps each confirmation
  to the original FC ID.

  Args:
    invocation_context: Current invocation context.
    events: Session events to scan.
    confirmation_fc_ids: IDs of ``adk_request_confirmation`` function calls.
    confirmations_by_fc_id: Mapping of confirmation FC ID ->
      ``ToolConfirmation``.
    tools_dict: Dictionary of registered tools.

  Returns:
    Tuple of ``(tool_confirmation_dict, original_fcs_dict)`` where both
    are keyed by the ORIGINAL function call IDs.

  Raises:
    ValueError: If validation of any confirmation target fails.
  """
  tool_confirmation_dict: dict[str, ToolConfirmation] = {}
  original_fcs_dict: dict[str, types.FunctionCall] = {}

  history_fcs = {
      fc.id: (fc, ev)
      for ev in events
      for fc in ev.get_function_calls()
      if fc.id and fc.name != REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
  }
  # IDs of function calls for which a tool dynamically requested confirmation.
  # This accumulates over ALL events rather than keeping one event per ID: once
  # the confirmed tool is re-executed it emits a second function response with
  # the same ID and no `requested_tool_confirmations`, which would otherwise
  # shadow the original request.
  dynamically_requested_fc_ids: set[str] = set()
  for ev in events:
    requested_tool_confirmations = ev.actions.requested_tool_confirmations or {}
    if not requested_tool_confirmations:
      continue
    for fr in ev.get_function_responses():
      if fr.id and fr.id in requested_tool_confirmations:
        dynamically_requested_fc_ids.add(fr.id)

  for event in events:
    # If this confirmation request was authored by another agent, skip it to let that
    # agent's processor handle it.
    agent = invocation_context.agent
    if agent and event.author and event.author != agent.name:
      continue

    event_function_calls = event.get_function_calls()
    if not event_function_calls:
      continue

    for function_call in event_function_calls:
      if not function_call.id or function_call.id not in confirmation_fc_ids:
        continue
      if function_call.name != REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
        continue

      original_function_call_args = _get_original_function_call_args(
          function_call
      )
      if original_function_call_args is None:
        continue
      original_function_call = types.FunctionCall(**original_function_call_args)
      if not original_function_call.id:
        raise ValueError("Original function call ID is missing.")
      tool_name = original_function_call.name
      if not tool_name:
        raise ValueError("Original function call name is missing.")

      # Check 1: Is the tool registered?
      original_fc_info = history_fcs.get(original_function_call.id)
      if not original_fc_info:
        raise ValueError(
            f"Original function call for ID '{original_function_call.id}' not"
            " found in session history."
        )
      original_fc_in_history, original_fc_event = original_fc_info

      # If this tool call was authored by another agent, skip it to let that
      # agent's processor handle it.
      agent = invocation_context.agent
      if agent and original_fc_event.author != agent.name:
        continue

      tool = tools_dict.get(tool_name)
      if not tool:
        raise ValueError(
            f"Tool '{original_function_call.name}' is not registered."
        )

      # Check 2: Does the tool require confirmation for these arguments?
      # We check if it is either statically required, or if it was dynamically
      # requested in the session history.
      temp_tool_context = ToolContext(
          invocation_context=invocation_context,
          function_call_id=original_function_call.id,
      )
      requires_confirmation = await tool.check_require_confirmation(
          original_function_call.args or {}, temp_tool_context
      )

      requested_in_history = (
          original_function_call.id in dynamically_requested_fc_ids
      )

      if not requires_confirmation and not requested_in_history:
        raise ValueError(
            f"Tool '{original_function_call.name}' does not require"
            " confirmation."
        )

      # Check 3: Does the original function call match name and arguments?
      if original_fc_in_history.name != original_function_call.name:
        raise ValueError(
            f"Function call name mismatch for ID '{original_function_call.id}':"
            f" history has '{original_fc_in_history.name}', confirmation has"
            f" '{original_function_call.name}'."
        )

      hist_args = original_fc_in_history.args or {}
      conf_args = original_function_call.args or {}
      if hist_args != conf_args:
        raise ValueError(
            "Function call arguments mismatch for ID"
            f" '{original_function_call.id}'."
        )

      tool_confirmation_dict[original_function_call.id] = (
          confirmations_by_fc_id[function_call.id]
      )
      original_fcs_dict[original_function_call.id] = original_function_call

  return tool_confirmation_dict, original_fcs_dict


def _map_confirmation_to_original_fc_ids(
    events: list[Event],
    confirmation_fc_ids: set[str],
) -> dict[str, str]:
  """Maps each confirmation function call ID to its original function call ID.

  This is a cheap, validation-free pre-pass so that already-consumed
  confirmations can be dropped *before* the expensive and strict
  ``_resolve_confirmation_targets``.

  Args:
    events: Session events to scan.
    confirmation_fc_ids: IDs of ``adk_request_confirmation`` function calls.

  Returns:
    Mapping of confirmation FC ID -> original FC ID. Confirmations whose
    original function call cannot be determined are omitted.
  """
  mapping: dict[str, str] = {}
  for event in events:
    for function_call in event.get_function_calls():
      if not function_call.id or function_call.id not in confirmation_fc_ids:
        continue
      original_function_call_args = _get_original_function_call_args(
          function_call
      )
      # Mirror the `is None` check in `_resolve_confirmation_targets`: an empty
      # payload must reach the strict validation there and be rejected, not be
      # quietly dropped here (dropping it would skip the dedup and produce a
      # confusing downstream error instead).
      if original_function_call_args is None:
        continue
      original_fc_id = original_function_call_args.get("id")
      if original_fc_id:
        mapping[function_call.id] = original_fc_id
  return mapping


def _metadata_value(event: Event, key: str) -> Any:
  """Returns the value recorded under `key` on `event`, if any."""
  return (event.custom_metadata or {}).get(key)


def _metadata_fc_ids(event: Event, key: str) -> list[str]:
  """Returns the original function call IDs listed under `key` on `event`.

  Only string IDs from a list or tuple value count: claim and release events
  are written by this module, so anything else is malformed or planted and
  is ignored rather than crashing the scan.
  """
  listed = _metadata_value(event, key)
  if not isinstance(listed, (list, tuple)):
    return []
  return [fc_id for fc_id in listed if isinstance(fc_id, str)]


def _claimed_original_fc_ids(event: Event) -> list[str]:
  """Returns the original function call IDs a claim event claims."""
  return _metadata_fc_ids(event, CONFIRMATION_CLAIM_KEY)


def _released_original_fc_ids(event: Event) -> list[str]:
  """Returns the original function call IDs a release event releases."""
  return _metadata_fc_ids(event, CONFIRMATION_CLAIM_RELEASE_KEY)


def _metadata_attempt_id(event: Event) -> str | None:
  """Returns the attempt id recorded on a claim or release event, if any."""
  attempt_id = _metadata_value(event, CONFIRMATION_CLAIM_ATTEMPT_KEY)
  return attempt_id if isinstance(attempt_id, str) else None


def _is_attempt_claim(
    event: Event, invocation_id: str, attempt_id: str
) -> bool:
  """Returns whether `event` is a claim this attempt stored.

  A claim on a user-authored event is ignored: claims are written by this
  module with the agent as author, so one on a user event can only be
  planted.
  """
  return (
      event.invocation_id == invocation_id
      and _metadata_attempt_id(event) == attempt_id
      and event.author != "user"
      and bool(_claimed_original_fc_ids(event))
  )


_REBASED_EVENT_ATTR = "_adk_rebased_event"


def _attach_rebased_event(event: Event, rebased_event: Event) -> None:
  """Attaches the latest rebased event to the event the caller yielded.

  The runner rebases a result's state delta against storage before
  retrying a stale write; recovery must persist that event, not the
  original, or the dropped keys come back and overwrite the concurrent
  writer's update. It rides on the yielded event itself: the persistence
  error never reaches the caller, the event does.
  """
  object.__setattr__(event, _REBASED_EVENT_ATTR, rebased_event)


def _pop_rebased_event(event: Event) -> Event | None:
  """Returns and clears the rebased event attached to an event."""
  rebased_event = getattr(event, _REBASED_EVENT_ATTR, None)
  if isinstance(rebased_event, Event):
    object.__delattr__(event, _REBASED_EVENT_ATTR)
    return rebased_event
  return None


def _rebased_or_original(event: Event) -> Event:
  """Returns the rebased event attached to `event`, or the event itself."""
  return _pop_rebased_event(event) or event


def _mark_confirmed_result(event: Event) -> Event:
  """Marks a function-response event for confirmed calls, in place.

  The runner uses the mark to force the result write through before
  yielding the event: a buffering service reports a stale write only at
  flush time, so without it a confirmed result can be yielded without
  becoming durable.
  """
  event.custom_metadata = {
      **(event.custom_metadata or {}),
      CONFIRMATION_RESULT_KEY: True,
  }
  return event


def owns_confirmation_claim(
    events: list[Event], invocation_id: str, attempt_id: str
) -> bool:
  """Returns whether this attempt stored a confirmation claim in `events`.

  The durable claim is the proof an invocation owns confirmed calls, so
  the runner can tell a confirmation resume from a plain turn without a
  per-invocation flag. A claim on a user-authored event is ignored: claims
  are written by this module with the agent as author. The attempt id must
  match too: overlapping requests resuming the same invocation share its
  invocation id, so a claim from another attempt grants no stale retry.
  """
  return any(
      _is_attempt_claim(event, invocation_id, attempt_id) for event in events
  )


def _owns_result_claims(
    events: list[Event],
    invocation_id: str,
    attempt_id: str,
    branch: str | None,
    fc_ids: list[str],
) -> bool:
  """Returns whether this attempt still owns every result call id.

  A call is owned when this attempt claimed it in this branch and no
  release cancels that claim: a release from the same attempt cancels it
  at any position, and a release from another attempt cancels it when it
  sorts after the claim. A claim from an earlier attempt, or from another
  branch, does not count: the claim alone only proves this attempt once
  claimed something somewhere in the session, not that it still owns
  these calls.
  """
  for fc_id in fc_ids:
    claim_indices = [
        i
        for i, event in enumerate(events)
        if _is_attempt_claim(event, invocation_id, attempt_id)
        and event.branch == branch
        and fc_id in _claimed_original_fc_ids(event)
    ]
    if not claim_indices:
      return False
    latest_claim = max(claim_indices)
    for i, event in enumerate(events):
      if event.author == "user":
        continue
      if fc_id not in _released_original_fc_ids(event):
        continue
      release_attempt_id = _metadata_attempt_id(event)
      if release_attempt_id == attempt_id:
        return False
      if release_attempt_id is None or i > latest_claim:
        return False
  return True


def _drop_consumed_confirmations(
    events: list[Event],
    confirmations_by_fc_id: dict[str, ToolConfirmation],
    last_user_event_index: int,
) -> tuple[dict[str, ToolConfirmation], bool]:
  """Drops confirmations that have already been consumed.

  A confirmation counts as consumed once a function response for the
  original call, or a claim event for it, follows the user event that
  answered it. The "requires confirmation" placeholder result is emitted
  before that answer, so it does not count. The same confirmation response
  can also arrive again in a later user event (a client retry, a resubmitted
  form), so results are looked for after the first user event that answered
  each confirmation instead.

  Claims are resolved in a separate pass so the order of the claim relative
  to the answering user event does not matter. A claim on a user-authored
  event is ignored: claims are written by this module with the agent as
  author, so one on a user event can only be planted.

  Args:
    events: Session events to scan.
    confirmations_by_fc_id: Confirmations parsed from the last user event.
    last_user_event_index: Index of the last user event in *events*.

  Returns:
    Tuple of (unconsumed confirmations, whether a confirmation was consumed
    in the current turn).
  """
  confirmation_to_original_fc_id = _map_confirmation_to_original_fc_ids(
      events, set(confirmations_by_fc_id.keys())
  )
  original_to_confirmation_fc_id = {
      original_fc_id: confirmation_fc_id
      for confirmation_fc_id, original_fc_id in (
          confirmation_to_original_fc_id.items()
      )
  }
  answered_confirmation_fc_ids: set[str] = set()
  consumed_confirmation_fc_ids: set[str] = set()
  consumed_in_current_turn = False
  for i, event in enumerate(events):
    for function_response in event.get_function_responses():
      if not function_response.id:
        continue
      if event.author == "user":
        if function_response.id in confirmations_by_fc_id:
          answered_confirmation_fc_ids.add(function_response.id)
      elif (
          confirmation_fc_id := original_to_confirmation_fc_id.get(
              function_response.id
          )
      ) and confirmation_fc_id in answered_confirmation_fc_ids:
        consumed_confirmation_fc_ids.add(confirmation_fc_id)
        if i > last_user_event_index:
          consumed_in_current_turn = True

  # A claim event appended by another request also consumes the
  # confirmation: the claim is stored before the tool runs, so a request
  # that loads the session while the tool runs still sees it. A release
  # appended after the claim cancels it, since the claimed call failed
  # instead of producing a result; a claim stored after the release
  # consumes again. A release cancels only the claim it was issued for:
  # claims and releases both record their attempt id. A release from
  # the same attempt cancels its claim at any position, since storage
  # order is not commit order under clock skew. An untagged release
  # cancels any claim after it, as before; a release on a user event is ignored.
  releases_by_fc_id: dict[str, list[tuple[int, str | None]]] = {}
  for i, event in enumerate(events):
    if event.author == "user":
      continue
    for original_fc_id in _released_original_fc_ids(event):
      releases_by_fc_id.setdefault(original_fc_id, []).append(
          (i, _metadata_attempt_id(event))
      )
  for i, event in enumerate(events):
    if event.author == "user":
      continue
    claim_attempt_id = _metadata_attempt_id(event)
    for original_fc_id in _claimed_original_fc_ids(event):
      if any(
          (
              release_attempt_id is not None
              and release_attempt_id == claim_attempt_id
          )
          or (
              release_index > i
              and (release_attempt_id is None or claim_attempt_id is None)
          )
          for release_index, release_attempt_id in releases_by_fc_id.get(
              original_fc_id, ()
          )
      ):
        continue
      confirmation_fc_id = original_to_confirmation_fc_id.get(original_fc_id)
      if (
          confirmation_fc_id
          and confirmation_fc_id in answered_confirmation_fc_ids
      ):
        consumed_confirmation_fc_ids.add(confirmation_fc_id)
        if i > last_user_event_index:
          consumed_in_current_turn = True

  return {
      confirmation_fc_id: confirmation
      for confirmation_fc_id, confirmation in confirmations_by_fc_id.items()
      if confirmation_fc_id not in consumed_confirmation_fc_ids
  }, consumed_in_current_turn


def _last_user_event_index(
    events: list[Event],
    confirmations_by_fc_id: dict[str, ToolConfirmation],
) -> int:
  """Returns the index of the last user event answering a confirmation."""
  for i in range(len(events) - 1, -1, -1):
    event = events[i]
    if event.author != "user":
      continue
    if any(
        function_response.id in confirmations_by_fc_id
        for function_response in event.get_function_responses()
        if function_response.id
    ):
      return i
  return -1


def _confirmation_metadata_event(
    invocation_context: InvocationContext,
    custom_metadata: dict[str, Any],
) -> Event:
  """Builds a claim or release event for the confirmed calls."""
  agent = invocation_context.agent
  return Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name if agent else "agent",
      branch=invocation_context.branch,
      custom_metadata=custom_metadata,
  )


async def _append_durable_event(
    invocation_context: InvocationContext, event: Event
) -> None:
  """Appends a claim or release event and waits until it is durable.

  `flush_session` is a no-op for services that persist synchronously, and
  the durability barrier for services that buffer writes: without it, a
  second replica could start the tool before the claim reaches storage, or
  retry an approval before the release reaches it.
  """
  session_service = invocation_context.session_service
  session = invocation_context.session
  await session_service.append_event(session, event)
  await session_service.flush_session(
      app_name=session.app_name,
      user_id=session.user_id,
      session_id=session.id,
  )


async def _reload_session_and_check_stored(
    invocation_context: InvocationContext, event: Event
) -> bool:
  """Reloads the session and returns whether `event` is stored in it.

  A write can commit before the flush reports the conflict, so a stale
  error after an append does not prove the event is missing. The
  reloaded session replaces the invocation context's session, so later
  writes go to the fresh object. Returns False when the session cannot
  be reloaded.
  """
  session_service = invocation_context.session_service
  session = invocation_context.session
  try:
    fresh_session = await session_service.get_session(
        app_name=session.app_name,
        user_id=session.user_id,
        session_id=session.id,
    )
  except Exception:  # pylint: disable=broad-exception-caught
    return False
  if fresh_session is None:
    return False
  invocation_context.session = rebind_session(session, fresh_session)
  return any(
      stored_event.id == event.id for stored_event in fresh_session.events
  )


async def _release_confirmation_claim(
    invocation_context: InvocationContext,
    original_fc_ids: list[str],
) -> None:
  """Releases a claim whose tool call failed instead of producing a result.

  Best effort: the release only unblocks a retried approval, so a failure
  to store it is logged and never masks the tool error that triggered it.
  A stale conflict retries once after a reload; any other failure is
  logged as-is.
  """
  session = invocation_context.session
  release_event = _confirmation_metadata_event(
      invocation_context,
      {
          CONFIRMATION_CLAIM_RELEASE_KEY: sorted(original_fc_ids),
          CONFIRMATION_CLAIM_ATTEMPT_KEY: invocation_context.attempt_id,
      },
  )
  try:
    await _append_durable_event(invocation_context, release_event)
    return
  except (StaleSessionError, SessionPersistenceError) as error:
    if not is_stale_conflict(error):
      _log_release_failure(session.id, error)
      return
  except Exception as error:  # pylint: disable=broad-exception-caught
    _log_release_failure(session.id, error)
    return
  try:
    if await _reload_session_and_check_stored(
        invocation_context, release_event
    ):
      # The release's own write committed before the flush reported the
      # conflict. Appending it again would store the release twice.
      return
    try:
      await _append_durable_event(invocation_context, release_event)
    except (StaleSessionError, SessionPersistenceError) as retry_error:
      if not is_stale_conflict(retry_error):
        raise
      if await _reload_session_and_check_stored(
          invocation_context, release_event
      ):
        # The retry's write committed before the flush reported the
        # conflict.
        return
      raise retry_error
  except Exception as error:  # pylint: disable=broad-exception-caught
    _log_release_failure(session.id, error)


def _is_result_durable(
    invocation_context: InvocationContext, event: Event
) -> bool:
  """Returns whether the result event is already in the live session.

  The runner appends the event to the session before the yield returns,
  so a resumed yield usually means the event is stored. When a plugin
  marks the response partial the runner skips the append while still
  yielding, so a resumed yield is not proof of durability on its own.
  """
  return any(
      stored_event.id == event.id
      for stored_event in invocation_context.session.events
  )


async def _result_is_durable(
    invocation_context: InvocationContext, event: Event
) -> bool:
  """Returns whether a result event just appended is actually durable.

  The live session usually carries the event the append just stored; a
  partial event is skipped by every service, so it never appears there.
  When the live session does not have it, storage is read once: a service
  may store to a different session object than the one the caller holds.
  """
  if _is_result_durable(invocation_context, event):
    return True
  return await _reload_session_and_check_stored(invocation_context, event)


async def _prepare_result_retry(
    invocation_context: InvocationContext,
    event: Event,
    stale_events: list[Event],
) -> tuple[Event | None, bool]:
  """Reloads and decides whether storing a result may proceed.

  The session is reloaded before any write: the result may already be
  durable, and the claim may have moved to another attempt. A stored
  result needs no retry; a claim this attempt no longer owns is no
  longer ours to store. Otherwise the delta is rebased onto the
  reload, so the retry never overwrites a concurrent writer's update.
  Returns ``(event, False)`` with the event to store, ``(None, True)``
  when already durable, and ``(None, False)`` otherwise.
  """
  session_service = invocation_context.session_service
  session = invocation_context.session
  try:
    fresh_session = await session_service.get_session(
        app_name=session.app_name,
        user_id=session.user_id,
        session_id=session.id,
    )
  except Exception:  # pylint: disable=broad-exception-caught
    # Retried once: a transient read error must not lose the result. A
    # second failure refuses instead of appending blind, since without
    # the reload there is no proof this attempt still owns the calls.
    try:
      fresh_session = await session_service.get_session(
          app_name=session.app_name,
          user_id=session.user_id,
          session_id=session.id,
      )
    except Exception as error:  # pylint: disable=broad-exception-caught
      logger.warning(
          "Could not reload the session to store the confirmed result for"
          " session %s: %s",
          session.id,
          error,
      )
      return None, False
  if fresh_session is None:
    return None, False
  invocation_context.session = rebind_session(session, fresh_session)
  if any(stored_event.id == event.id for stored_event in fresh_session.events):
    return None, True
  result_fc_ids = [
      response.id for response in event.get_function_responses() if response.id
  ]
  if not _owns_result_claims(
      fresh_session.events,
      invocation_context.invocation_id,
      invocation_context.attempt_id,
      invocation_context.branch,
      result_fc_ids,
  ):
    logger.warning(
        "Not storing the confirmed result for session %s: this attempt no"
        " longer owns the confirmation claim.",
        session.id,
    )
    return None, False
  if event.actions and event.actions.state_delta:
    rebased_delta = rebase_state_delta(
        event.actions.state_delta,
        stale_events,
        fresh_session.events,
        fresh_state=fresh_session.state,
        retried_event_id=event.id,
        before_state=get_confirmation_read_baseline(invocation_context.session),
    )
    if rebased_delta != event.actions.state_delta:
      event = with_rebased_delta(event, rebased_delta)
  return event, False


async def _append_and_check_durable(
    invocation_context: InvocationContext, event: Event
) -> bool:
  """Appends `event` and returns whether it is durable afterwards."""
  await _append_durable_event(invocation_context, event)
  return await _result_is_durable(invocation_context, event)


async def _persist_result_event(
    invocation_context: InvocationContext, event: Event
) -> bool:
  """Best-effort stores a result event the yield could not store.

  Returns True when the result is durable, False otherwise. The
  session is reloaded before writing: the event may already be stored,
  and a stale conflict retries once after a reload with the same
  checks. Without this the completed calls would stay claimed with no
  durable response, and a retried approval would never show their
  result. Any other failure is logged and returns False.
  """
  session_service = invocation_context.session_service
  session = invocation_context.session
  stale_events = list(session.events)
  prepared, already_durable = await _prepare_result_retry(
      invocation_context, event, stale_events
  )
  if already_durable:
    return True
  if prepared is None:
    return False
  try:
    return await _append_and_check_durable(invocation_context, prepared)
  except (StaleSessionError, SessionPersistenceError) as error:
    if not is_stale_conflict(error):
      _log_store_failure(session.id, error)
      return False
  except Exception as error:  # pylint: disable=broad-exception-caught
    _log_store_failure(session.id, error)
    return False
  try:
    prepared, already_durable = await _prepare_result_retry(
        invocation_context, prepared, stale_events
    )
    if already_durable:
      return True
    if prepared is None:
      return False
    return await _append_and_check_durable(invocation_context, prepared)
  except Exception as error:  # pylint: disable=broad-exception-caught
    _log_store_failure(session.id, error)
    return False


async def _store_confirmation_claim(
    invocation_context: InvocationContext,
    confirmations_by_fc_id: dict[str, ToolConfirmation],
    original_fc_ids: list[str],
) -> list[str] | None:
  """Stores a durable claim for the confirmed calls.

  Returns the original function call IDs this request owns and may run, or
  None when another request already claimed or completed them all. Raises
  the underlying error when the claim cannot be stored for another reason.

  A stale conflict alone does not prove another request claimed these calls:
  an unrelated event may have advanced the session instead. On a conflict
  the session is reloaded and the confirmations are re-checked against
  storage. When only some calls are still unconsumed, the claim is retried
  for those calls alone, so an already-claimed call is never dispatched
  again. A second conflict propagates instead of silently dropping the
  approval.

  The reloaded session replaces the invocation context's session: services
  that reject a failed write by session-object identity refuse the stale
  object, so refreshing it in place is not enough. All reads of the
  current session go through the invocation context.
  """
  session_service = invocation_context.session_service
  session = invocation_context.session

  def _claim_event(claimed_fc_ids: list[str]) -> Event:
    return _confirmation_metadata_event(
        invocation_context,
        {
            CONFIRMATION_CLAIM_KEY: sorted(claimed_fc_ids),
            CONFIRMATION_CLAIM_ATTEMPT_KEY: invocation_context.attempt_id,
        },
    )

  claim_event = _claim_event(original_fc_ids)
  try:
    await _append_durable_event(invocation_context, claim_event)
    return original_fc_ids
  except (StaleSessionError, SessionPersistenceError) as error:
    if not is_stale_conflict(error):
      raise
    stale_error = error

  fresh_session = await session_service.get_session(
      app_name=session.app_name,
      user_id=session.user_id,
      session_id=session.id,
  )
  if fresh_session is None:
    raise stale_error
  invocation_context.session = rebind_session(session, fresh_session)
  if any(
      stored_event.id == claim_event.id
      and _metadata_attempt_id(stored_event) == invocation_context.attempt_id
      for stored_event in fresh_session.events
  ):
    # The claim's own write committed before the flush reported the
    # conflict. The approval is ours, not another request's: returning
    # the owned calls without storing the claim again.
    return original_fc_ids
  fresh_events = invocation_context._get_events(current_branch=True)
  remaining, _ = _drop_consumed_confirmations(
      fresh_events,
      confirmations_by_fc_id,
      _last_user_event_index(fresh_events, confirmations_by_fc_id),
  )
  if not remaining:
    _log_claimed_by_other_request(session.id)
    return None
  confirmation_to_original_fc_id = _map_confirmation_to_original_fc_ids(
      fresh_events, set(confirmations_by_fc_id.keys())
  )
  original_to_confirmation_fc_id = {
      original_fc_id: confirmation_fc_id
      for confirmation_fc_id, original_fc_id in (
          confirmation_to_original_fc_id.items()
      )
  }
  remaining_original_fc_ids = [
      original_fc_id
      for original_fc_id in original_fc_ids
      if original_to_confirmation_fc_id.get(original_fc_id) in remaining
  ]
  if not remaining_original_fc_ids:
    _log_claimed_by_other_request(session.id)
    return None
  second_claim_event = _claim_event(remaining_original_fc_ids)
  try:
    await _append_durable_event(invocation_context, second_claim_event)
  except (StaleSessionError, SessionPersistenceError) as error:
    if not is_stale_conflict(error):
      raise
    if await _reload_session_and_check_stored(
        invocation_context, second_claim_event
    ):
      # The second claim's own write committed before the flush reported
      # the conflict. The approval is ours.
      return remaining_original_fc_ids
    raise
  return remaining_original_fc_ids


class _RequestConfirmationLlmRequestProcessor(BaseLlmRequestProcessor):
  """Handles tool confirmation information to build the LLM request."""

  name = "request_confirmation"

  @override
  async def run_async(
      self, invocation_context: InvocationContext, llm_request: LlmRequest
  ) -> AsyncGenerator[Event, None]:

    agent = invocation_context.agent

    # Only look at events in the current branch.
    events = invocation_context._get_events(current_branch=True)
    if not events:
      return

    # Step 1: Find the last user-authored event and parse confirmation
    # responses from it.
    confirmations_by_fc_id: dict[str, ToolConfirmation] = {}
    has_non_confirmation_response = False
    for k in range(len(events) - 1, -1, -1):
      event = events[k]
      if not event.author or event.author != "user":
        continue
      responses = event.get_function_responses()
      if not responses:
        return

      for function_response in responses:
        if function_response.name != REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
          has_non_confirmation_response = True
          continue
        if not function_response.id or function_response.response is None:
          continue
        confirmations_by_fc_id[function_response.id] = _parse_tool_confirmation(
            function_response.response
        )
      break

    if not confirmations_by_fc_id:
      return

    # Step 2: Drop confirmations that have already been consumed.
    #
    # This must happen BEFORE resolving targets. The processor re-runs on every
    # LLM step of the invocation, and the approval stays the last user event for
    # the rest of the turn, so a confirmation the previous step already acted on
    # is seen again here. Re-validating consumed state is not just wasted work:
    # the session and the toolset have moved on since the approval, so the
    # strict checks in `_resolve_confirmation_targets` can now legitimately fail
    # and abort the invocation.
    confirmations_by_fc_id, consumed_in_current_turn = (
        _drop_consumed_confirmations(events, confirmations_by_fc_id, k)
    )

    if not confirmations_by_fc_id:
      if not consumed_in_current_turn and not has_non_confirmation_response:
        invocation_context.end_invocation = True
      return

    # Resolve all canonical tools and build tools_dict. Deliberately after the
    # dedup above so a consumed confirmation does not force a toolset
    # resolution, which can be a remote call for e.g. MCP toolsets.
    tools_dict = {}
    if agent is not None and hasattr(agent, "canonical_tools"):
      tools_dict = {
          tool.name: tool
          for tool in await cast("LlmAgent", agent).canonical_tools(
              ReadonlyContext(invocation_context)
          )
      }

    from ....agents.llm_agent import LlmAgent

    if isinstance(agent, LlmAgent):
      transfer_targets = _get_transfer_targets(agent)
      if transfer_targets:
        transfer_tool = _build_transfer_tool(transfer_targets)
        tools_dict[transfer_tool.name] = transfer_tool

    # Step 3: Resolve confirmation targets using extracted helper.
    confirmation_fc_ids = set(confirmations_by_fc_id.keys())
    tools_to_resume_with_confirmation, tools_to_resume_with_args = (
        await _resolve_confirmation_targets(
            invocation_context,
            events,
            confirmation_fc_ids,
            confirmations_by_fc_id,
            tools_dict,
        )
    )

    if not tools_to_resume_with_confirmation:
      return

    # Step 4: Re-execute the confirmed tools.
    from .. import functions

    # Step 4: Claim the confirmed calls in the session store before running
    # them, so a second request carrying the same confirmation does not run
    # the tool again while this one is still executing. `append_event`
    # locks the session and rejects a stale writer, so of two requests that
    # loaded the session before either claim, only one stores the claim.
    # The claim may come back owning only some of the calls when another
    # request claimed the rest first: dispatch exactly the owned calls.
    owned_original_fc_ids = await _store_confirmation_claim(
        invocation_context,
        confirmations_by_fc_id,
        sorted(tools_to_resume_with_confirmation),
    )
    if owned_original_fc_ids is None:
      invocation_context.end_invocation = True
      return
    owned_original_fc_ids = set(owned_original_fc_ids)

    def _owned_only(mapping):
      return {
          key: value
          for key, value in mapping.items()
          if key in owned_original_fc_ids
      }

    tools_to_resume_with_confirmation = _owned_only(
        tools_to_resume_with_confirmation
    )
    tools_to_resume_with_args = _owned_only(tools_to_resume_with_args)
    if not tools_to_resume_with_confirmation:
      return

    # A dispatch that raises leaves no function response for the failed
    # calls, so without a release the claim would consume the confirmation
    # forever and a retried approval would be silently ignored. Release
    # only the calls that did not complete: a sibling that finished keeps
    # its response, which is yielded first and stored before the release
    # lands, so a retried approval must not run it again. Interruptions
    # are not caught here, so a paused invocation keeps its claim.
    # Snapshot the effective state the confirmed batch reads, before the
    # tools can mutate it, so a later rebase compares each delta against
    # this snapshot instead of trusting event order.
    capture_confirmation_read_baseline(invocation_context.session)
    try:
      try:
        function_response_event = (
            await functions.handle_function_call_list_async(
                invocation_context,
                list(tools_to_resume_with_args.values()),
                tools_dict,
                set(tools_to_resume_with_confirmation.keys()),
                tools_to_resume_with_confirmation,
            )
        )
      except (Exception, asyncio.CancelledError) as error:
        if (
            isinstance(error, asyncio.CancelledError)
            and _current_task_cancelling()
        ):
          # The invocation itself was cancelled: no recovery work, let the
          # cancellation unwind as one.
          raise
        kept_event = _pop_kept_function_response_event(error)
        completed_ids = _function_response_ids(kept_event)
        completed_ids |= _pop_started_function_call_ids(error)
        completed_ids &= set(owned_original_fc_ids)
        failed_ids = sorted(set(owned_original_fc_ids) - completed_ids)
        kept_yield_error = None
        kept_yielded = False
        if kept_event is not None:
          try:
            yield _mark_confirmed_result(kept_event)
            kept_yielded = True
          except BaseException as error_from_yield:
            kept_yield_error = error_from_yield
        # Recovery runs whether or not any call failed: an all-completed
        # batch whose result write failed still leaves the approval
        # consumed with nothing durable. A resumed yield is not proof the
        # result reached storage: a plugin can mark the response partial,
        # so the runner skips the append while still yielding. The failed
        # calls are released only once the completed result is durable.
        if kept_event is not None:
          if not kept_yielded:
            recovery_event = _rebased_or_original(kept_event)
            kept_durable = await _persist_result_event(
                invocation_context, recovery_event
            )
          elif not _is_result_durable(invocation_context, kept_event):
            kept_durable = await _persist_result_event(
                invocation_context, kept_event
            )
          else:
            kept_durable = True
        else:
          kept_durable = True
        if failed_ids:
          if kept_durable:
            await _release_confirmation_claim(invocation_context, failed_ids)
          else:
            logger.warning(
                "Keeping the confirmation claim for session %s: the kept"
                " result could not be stored, so the failed calls stay"
                " claimed until the completed call has a durable response.",
                invocation_context.session.id,
            )
        if kept_yield_error is not None and not isinstance(
            kept_yield_error, Exception
        ):
          # An interruption (close, cancellation) stays one: the batch
          # error must not replace it. Raising the batch error here would
          # deadlock: the runner's consumer already died on the failed
          # write, and the node runner turns a raised Exception into an
          # error event that blocks until that dead consumer appends it.
          raise kept_yield_error
        if kept_yield_error is not None and not kept_durable:
          # Recovery could not store the result, so the write failure is
          # the operative error, not the tool failure it masked.
          raise kept_yield_error
        raise
      if function_response_event:
        try:
          yield _mark_confirmed_result(function_response_event)
        except BaseException as error_from_yield:
          # The yield did not complete, so the result may not be durable.
          # Persist it directly: the calls stay claimed either way, and a
          # later approval must find their response in history.
          recovery_event = _rebased_or_original(function_response_event)
          await _persist_result_event(invocation_context, recovery_event)
          raise
        if not _is_result_durable(invocation_context, function_response_event):
          # The yield completed, but the runner never stored the event: a
          # plugin marked the response partial, so persistence was
          # skipped while the generator resumed. Persist it directly,
          # and fail the invocation when it cannot be stored: the calls
          # are consumed, so a silent success would leave no durable
          # response for them.
          if not await _persist_result_event(
              invocation_context, function_response_event
          ):
            raise SessionPersistenceError(
                "Could not store the confirmed result for session"
                f" {invocation_context.session.id}."
            )
    finally:
      # The baseline belongs to this batch alone: a later event's rebase
      # must compare against its own read, not this batch's.
      clear_confirmation_read_baseline(invocation_context.session)
    return


request_processor = _RequestConfirmationLlmRequestProcessor()
