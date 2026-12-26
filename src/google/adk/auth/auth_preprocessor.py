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

from typing_extensions import override

from ..agents.invocation_context import InvocationContext
from ..agents.readonly_context import ReadonlyContext
from ..events._abort_events import is_abort_event
from ..events._rewind_events import get_active_events
from ..events.event import Event
from ..flows.llm_flows._base_llm_processor import BaseLlmRequestProcessor
from ..flows.llm_flows.tools import _toolset_auth
from ..flows.llm_flows.tools._functions import handle_function_calls_async
from ..models.llm_request import LlmRequest
from ..sessions.state import State
from ..utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME

# Prefix used by toolset auth credential IDs.
# Auth requests with this prefix are for toolset authentication (before tool
# listing) and don't require resuming a function call.
TOOLSET_AUTH_CREDENTIAL_ID_PREFIX = "_adk_toolset_auth_"

logger = logging.getLogger("google_adk." + __name__)


def _is_abort_event_safe(event: Event) -> bool:
  """Returns whether ``event`` is an abort-sealing event.

  Uses ``getattr`` because unit tests pass ``Mock(spec=Event)`` instances
  without setting Pydantic fields like ``error_code``.
  """
  return getattr(event, "error_code", None) is not None and is_abort_event(
      event
  )


def _collect_abort_sealed_fc_ids(events: list[Event]) -> set[str]:
  """Returns function call IDs sealed by active (non-rewound) abort events."""
  if not any(_is_abort_event_safe(event) for event in events):
    return set()
  has_rewind = any(
      (actions := getattr(event, "actions", None)) is not None
      and getattr(actions, "rewind_before_invocation_id", None)
      for event in events
  )
  active_events = get_active_events(events) if has_rewind else events
  return {
      function_response.id
      for event in active_events
      if _is_abort_event_safe(event)
      for function_response in event.get_function_responses()
      if function_response.id
  }


def _has_non_auth_part(event: Event) -> bool:
  """Returns whether an event carries parts other than auth responses."""
  content = event.content
  parts = getattr(content, "parts", None) if content else None
  if not parts or not isinstance(parts, (list, tuple)):
    return False
  return any(
      part.function_response is None
      or part.function_response.name != REQUEST_EUC_FUNCTION_CALL_NAME
      for part in parts
  )


async def _process_auth_responses(
    events: list[Event],
    auth_fc_ids: set[str],
    auth_responses: dict[str, Any],
    state: State,
    *,
    sealed_fc_ids: set[str] | None = None,
) -> tuple[set[str], bool]:
  """Stores non-aborted auth responses and returns resume targets.

  Returns:
    Tuple of ``(tools_to_resume, all_skipped_due_to_abort)`` where
    ``all_skipped_due_to_abort`` is True when at least one auth response was
    rejected because it (or its original call) was abort-sealed and no
    non-aborted auth response was present.
  """
  # Deferred so an LlmAgent's first turn skips the OAuth stack.
  from ._auth_resume import find_requested_auth_configs
  from ._auth_resume import store_auth_response

  if sealed_fc_ids is None:
    sealed_fc_ids = _collect_abort_sealed_fc_ids(events)

  had_abort_skip = False
  had_other_auth_response = False
  active_auth_fc_ids: set[str] = set()
  for fc_id in sorted(auth_fc_ids):
    if fc_id not in auth_responses:
      continue
    if fc_id in sealed_fc_ids:
      logger.warning(
          "Ignoring auth response for abort-sealed function call ID %r.",
          fc_id,
      )
      had_abort_skip = True
      continue
    active_auth_fc_ids.add(fc_id)

  requested_by_id = (
      find_requested_auth_configs(events, active_auth_fc_ids)
      if active_auth_fc_ids
      else {}
  )

  authorized_keys: set[str] = set()
  tools_to_resume: set[str] = set()
  for fc_id in sorted(active_auth_fc_ids):
    requested_args = requested_by_id.get(fc_id)
    if requested_args is None:
      logger.warning(
          "Ignoring auth response for function call ID %r, which this session"
          " never requested.",
          fc_id,
      )
      had_other_auth_response = True
      continue
    if requested_args.function_call_id in sealed_fc_ids:
      logger.warning(
          "Ignoring auth response for function call ID %r because its original"
          " call ID %r was sealed by an abort event.",
          fc_id,
          requested_args.function_call_id,
      )
      had_abort_skip = True
      continue

    had_other_auth_response = True
    stored_config = await store_auth_response(
        requested=requested_args.auth_config,
        response=auth_responses[fc_id],
        state=state,
        interrupt_id=fc_id,
    )
    if stored_config is None:
      continue
    if stored_config.credential_key:
      authorized_keys.add(stored_config.credential_key)
    if not requested_args.function_call_id.startswith(
        TOOLSET_AUTH_CREDENTIAL_ID_PREFIX
    ):
      tools_to_resume.add(requested_args.function_call_id)

  matching_events: list[Event] = []
  for event in events:
    actions = getattr(event, "actions", None)
    if actions and actions.requested_auth_configs:
      if any(
          fc_id in actions.requested_auth_configs for fc_id in tools_to_resume
      ):
        matching_events.append(event)

  for event in matching_events:
    actions = getattr(event, "actions", None)
    if actions and actions.requested_auth_configs:
      for (
          original_fc_id,
          config,
      ) in actions.requested_auth_configs.items():
        if (
            original_fc_id not in sealed_fc_ids
            and config.credential_key in authorized_keys
        ):
          tools_to_resume.add(original_fc_id)

  all_skipped_due_to_abort = had_abort_skip and not had_other_auth_response
  return tools_to_resume, all_skipped_due_to_abort


async def _store_auth_and_collect_resume_targets(
    events: list[Event],
    auth_fc_ids: set[str],
    auth_responses: dict[str, Any],
    state: State,
    *,
    sealed_fc_ids: set[str] | None = None,
) -> set[str]:
  """Store auth credentials and return original function call IDs to resume.

  Scans session events for ``adk_request_credential`` function calls whose
  IDs are in *auth_fc_ids*, pins each client response (`AuthConfig` or
  `AuthCredential` dict) against the server-issued request via
  ``store_auth_response``, and returns the set of original function call IDs
  that should be re-executed (excluding toolset auth and abort-sealed calls).

  Args:
    events: Session events to scan.
    auth_fc_ids: IDs of ``adk_request_credential`` function calls to match.
    auth_responses: Mapping of FC ID -> auth response payload from the client.
    state: Session state for temporary credential storage.
    sealed_fc_ids: Optional precomputed set of abort-sealed function call IDs.

  Returns:
    Set of original function call IDs to resume.
  """
  tools_to_resume, _ = await _process_auth_responses(
      events,
      auth_fc_ids,
      auth_responses,
      state,
      sealed_fc_ids=sealed_fc_ids,
  )
  return tools_to_resume


class _AuthLlmRequestProcessor(BaseLlmRequestProcessor):
  """Handles auth information to build the LLM request."""

  name = "auth"

  @override
  async def run_async(
      self, invocation_context: InvocationContext, llm_request: LlmRequest
  ) -> AsyncGenerator[Event, None]:
    agent = invocation_context.agent
    if agent is None or not hasattr(agent, "canonical_tools"):
      return
    events = invocation_context._get_events(current_branch=True)
    if not events:
      return

    # Find the last user-authored event with function responses to
    # identify adk_request_credential responses.
    last_event_with_content = None
    for i in range(len(events) - 1, -1, -1):
      event = events[i]
      if event.content is not None:
        last_event_with_content = event
        break

    if not last_event_with_content or last_event_with_content.author != "user":
      return

    responses = last_event_with_content.get_function_responses()
    if not responses:
      return

    # Collect adk_request_credential function response IDs and their
    # response dicts.
    auth_fc_ids: set[str] = set()
    auth_responses: dict[str, Any] = {}
    for function_call_response in responses:
      if (
          function_call_response.name != REQUEST_EUC_FUNCTION_CALL_NAME
          or function_call_response.id is None
      ):
        continue
      auth_fc_ids.add(function_call_response.id)
      auth_responses[function_call_response.id] = (
          function_call_response.response
      )

    if not auth_fc_ids:
      return

    # Collect abort-sealed IDs from all active (non-rewound) session events,
    # not just the current branch: after an abort on a sub-branch, routing
    # falls back to root (branch=None) where branch-scoped history omits the
    # sub-branch abort event.
    all_events = (
        invocation_context.session.events
        if invocation_context.session is not None
        else None
    ) or events
    sealed_fc_ids = _collect_abort_sealed_fc_ids(all_events)

    # Store credentials and collect tools to resume.
    tools_to_resume, all_skipped_due_to_abort = await _process_auth_responses(
        events,
        auth_fc_ids,
        auth_responses,
        State(value=invocation_context.session.state, delta={}),
        sealed_fc_ids=sealed_fc_ids,
    )

    if all_skipped_due_to_abort:
      if not _has_non_auth_part(last_event_with_content):
        invocation_context.end_invocation = True
      return

    if not tools_to_resume:
      return

    # Find the original function call event and re-execute the tools
    # that needed auth.
    for i in range(len(events) - 2, -1, -1):
      event = events[i]
      function_calls = event.get_function_calls()
      if not function_calls:
        continue

      if any([
          function_call.id in tools_to_resume
          for function_call in function_calls
      ]):
        # If this tool call was authored by another agent, skip it to let
        # that agent's own auth processor handle it. Without this check, a
        # shared session's events could cause one agent to resume and
        # execute a different agent's auth-gated tool call using its own
        # (potentially differently-scoped) canonical_tools.
        if event.author != agent.name:
          continue
        # Runs before `toolset_auth`, so put toolset credentials in place
        # before the tools are listed.
        missing_credentials = await _toolset_auth.resolve_toolset_credentials(
            invocation_context, agent
        )
        tools_dict = {
            tool.name: tool
            for tool in await agent.canonical_tools(
                ReadonlyContext(invocation_context)
            )
        }
        if missing_credentials and any(
            function_call.id in tools_to_resume
            and function_call.name not in tools_dict
            for function_call in function_calls
        ):
          logger.warning(
              "Resuming a call whose tool is not listed. Toolsets with no"
              " credential, whose tools may be missing: %s.",
              ", ".join(
                  toolset_id.removeprefix(TOOLSET_AUTH_CREDENTIAL_ID_PREFIX)
                  for toolset_id in missing_credentials
              ),
          )
        if function_response_event := await handle_function_calls_async(
            invocation_context,
            event,
            tools_dict,
            tools_to_resume,
        ):
          yield function_response_event
        return
    return


request_processor = _AuthLlmRequestProcessor()
