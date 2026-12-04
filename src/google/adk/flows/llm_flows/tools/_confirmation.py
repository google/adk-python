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
from ....events.event import Event
from ....models.llm_request import LlmRequest
from ....sessions._session_util import is_stale_conflict
from ....sessions._session_util import rebind_session
from ....tools.base_tool import BaseTool
from ....tools.tool_confirmation import ToolConfirmation
from ....tools.tool_context import ToolContext
from ....utils._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from .._base_llm_processor import BaseLlmRequestProcessor
from ..agent_transfer import _build_transfer_tool
from ..agent_transfer import _get_transfer_targets
from ._batch_executor import _function_response_ids

if TYPE_CHECKING:
  from ....agents.llm_agent import LlmAgent

logger = logging.getLogger("google_adk." + __name__)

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
def _rebased_or_original(event: Event) -> Event:
  """Returns the rebased event attached to `event`, or the event itself."""
  return _pop_rebased_event(event) or event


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
    tools_to_resume_with_confirmation = {
        original_fc_id: confirmation
        for original_fc_id, confirmation in (
            tools_to_resume_with_confirmation.items()
        )
        if original_fc_id in owned_original_fc_ids
    }
    tools_to_resume_with_args = {
        original_fc_id: function_call
        for original_fc_id, function_call in tools_to_resume_with_args.items()
        if original_fc_id in owned_original_fc_ids
    }
    if not tools_to_resume_with_confirmation:
      return

    if function_response_event := await functions.handle_function_call_list_async(
        invocation_context,
        list(tools_to_resume_with_args.values()),
        tools_dict,
        set(tools_to_resume_with_confirmation.keys()),
        tools_to_resume_with_confirmation,
    ):
      yield function_response_event
    return


request_processor = _RequestConfirmationLlmRequestProcessor()
