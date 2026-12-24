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

"""Helpers for sealing an aborted invocation in session history.

When an invocation is cancelled mid-flight, the function calls it issued
without a matching response are answered with synthetic error responses built
here, and a plain abort event is recorded when there is nothing to answer.
Request building would drop such orphaned calls anyway; sealing them instead
lets the model see that the call was aborted, and gives task-scope resolution,
resume and compaction a consistent history. On resume, a sealed call is not
replayed: the flow continues to the model with the abort error, so a
side-effecting tool is not re-run after the user cancelled.

The sealing events are persisted and visible to callers: they carry
``error_code='INVOCATION_ABORTED'``, and every one is authored by an agent,
either the agent that issued the sealed call or, when nothing is dangling, the
root agent. Readers of session history (task-scope resolution, agent routing)
use ``is_abort_event`` to recognize them rather than their author.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence

from google.genai import types

from ..platform import time as platform_time
from .event import Event

_INVOCATION_ABORTED = 'INVOCATION_ABORTED'
_ABORT_MESSAGE = 'Invocation was aborted by client.'


def is_abort_event(event: Event) -> bool:
  """Returns whether ``event`` was synthesized to seal an aborted invocation."""
  return event.error_code == _INVOCATION_ABORTED


def _is_paused_task_reply(events: list[Event]) -> bool:
  """Whether a task agent paused on the last event to wait for the user."""
  from ..agents.llm.task._finish_task_tool import is_finish_task_terminal_fr

  event = events[-1]
  if not (
      event.isolation_scope
      and event.author != 'user'
      and event.is_final_response()
  ):
    return False
  # A finished task is not paused, even when its after callbacks emit more
  # events in its scope.
  return not any(
      e.isolation_scope == event.isolation_scope
      and is_finish_task_terminal_fr(e)
      for e in events
  )


def build_abort_events(
    events: list[Event],
    *,
    invocation_id: str,
    root_agent_name: str,
    branch: str | None,
    keep_open: frozenset[str] = frozenset(),
    kept_events: Sequence[Event] = (),
) -> list[Event]:
  """Returns the events that seal an aborted invocation.

  Any valid kept plain tool response events from calls that finished before
  the abort are normalized against their persisted issuing function-call event
  and returned first. Each remaining dangling function call gets a synthetic
  error response carrying the author, branch and isolation scope of the event
  that issued it, so the response pairs with its call in the issuing agent's
  own view. Calls sharing those three values are grouped into one event. If
  nothing is dangling, a single content-less abort event authored by the root
  agent is returned after any kept events instead.

  Long-running calls (including confirmation and credential requests) are
  sealed too: the invocation that issued them is gone, so they are not left
  pending for a later turn. When the run task is cancelled without
  `abort_signal` set, the runner passes the calls the invocation is still
  waiting on as `keep_open`, so it can resume.

  Args:
    events: The session history, in chronological order.
    invocation_id: The aborted invocation; only its events are considered.
    root_agent_name: Author of the abort event returned when nothing is
      dangling.
    branch: Branch for calls whose event has no branch, and for the abort
      event returned when nothing is dangling.
    keep_open: Ids of dangling calls to leave unsealed. If every dangling
      call is one of these, no abort event is returned at all (any valid
      `kept_events` are still returned).
    kept_events: Merged plain tool response events stashed when a parallel
      tool batch ended due to abort or cancellation.

  Returns:
    The valid kept events followed by synthetic abort events, in the order
    they should be appended.
  """
  invocation_events = [e for e in events if e.invocation_id == invocation_id]
  if invocation_events and _is_paused_task_reply(invocation_events):
    return []

  normalized_root_branch = branch or None
  call_event_by_id: dict[str, Event] = {}
  answered_call_ids: set[str] = set()
  settled_answered_call_ids: set[str] = set()
  for event in invocation_events:
    for fc in event.get_function_calls():
      if fc.id:
        call_event_by_id[fc.id] = event
    for fr in event.get_function_responses():
      if not fr.id:
        continue
      answered_call_ids.add(fr.id)
      if (
          fr.id not in event.actions.requested_tool_confirmations
          and fr.id not in event.actions.requested_auth_configs
      ):
        settled_answered_call_ids.add(fr.id)

  valid_kept_events: list[Event] = []
  for kept_event in kept_events:
    if kept_event.invocation_id != invocation_id:
      continue
    responses = kept_event.get_function_responses()
    if not responses:
      continue
    response_ids = [fr.id for fr in responses if fr.id]
    if len(response_ids) != len(responses) or len(set(response_ids)) != len(
        response_ids
    ):
      continue
    if any(
        rid not in call_event_by_id or rid in settled_answered_call_ids
        for rid in response_ids
    ):
      continue
    issuing_event = call_event_by_id[response_ids[0]]
    if any(
        call_event_by_id[rid] is not issuing_event for rid in response_ids[1:]
    ):
      continue
    valid_kept_events.append(
        kept_event.model_copy(
            update={
                'author': issuing_event.author,
                'branch': issuing_event.branch or normalized_root_branch,
                'isolation_scope': issuing_event.isolation_scope,
                'node_info': kept_event.node_info.model_copy(
                    update={'path': issuing_event.node_info.path}
                ),
                'actions': kept_event.actions.model_copy(
                    update={'skip_summarization': None}
                ),
                'timestamp': platform_time.get_time(),
            }
        )
    )
    answered_call_ids.update(response_ids)
    settled_answered_call_ids.update(response_ids)

  grouped_calls: dict[
      tuple[str, str | None, str | None], list[types.FunctionCall]
  ] = collections.defaultdict(list)
  kept_open = False
  for event in invocation_events:
    for fc in event.get_function_calls():
      if not fc.id or fc.id in answered_call_ids:
        continue
      if fc.id in keep_open:
        kept_open = True
        continue
      key = (
          event.author,
          event.branch or normalized_root_branch,
          event.isolation_scope,
      )
      grouped_calls[key].append(fc)

  if not grouped_calls:
    if kept_open:
      return valid_kept_events
    return valid_kept_events + [
        Event(
            invocation_id=invocation_id,
            author=root_agent_name,
            branch=normalized_root_branch,
            error_code=_INVOCATION_ABORTED,
            error_message=_ABORT_MESSAGE,
        )
    ]

  return valid_kept_events + [
      Event(
          invocation_id=invocation_id,
          author=author,
          branch=call_branch,
          isolation_scope=isolation_scope,
          content=types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id=fc.id,
                          name=fc.name,
                          response={'error': _ABORT_MESSAGE},
                      )
                  )
                  for fc in calls
              ],
          ),
          error_code=_INVOCATION_ABORTED,
          error_message=_ABORT_MESSAGE,
      )
      for (author, call_branch, isolation_scope), calls in grouped_calls.items()
  ]
