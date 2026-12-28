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

"""Helpers for tracking active and finished isolation-scoped runs."""

from __future__ import annotations

from collections.abc import Sequence

from google.genai import types

from ._abort_events import is_abort_event
from ._interrupts import is_interrupt_event
from ._node_path_builder import join_node_path
from ._node_path_builder import parent_node_path
from .event import Event

# The values an ``LlmResponse`` copies into ``Event.error_code`` when the
# model stops or is blocked. They report a model termination, not an
# unhandled node execution error.
_LLM_RESPONSE_ERROR_CODES = frozenset(
    reason.value
    for reason_type in (types.FinishReason, types.BlockedReason)
    for reason in reason_type
)


def find_finished_scope_runs(
    live_events: Sequence[Event],
) -> set[tuple[str, str]]:
  """Returns ``(isolation_scope, invocation_id)`` runs that have terminated.

  A scoped run ``(scope, invocation_id)`` terminates when:
    * it emits a terminal ``finish_task`` FunctionResponse (``SUCCESS`` or
      ``ERROR``), permanently closing that run even if post-finish status or
      state-flush events follow in the same invocation;
    * a FunctionResponse outside that scope answers ``scope`` (its delegating
      ``fc.id``), permanently closing the delegated task run and every run it
      delegated in turn, by function call or as a task node below its node
      path, that started before that answer;
    * its ``invocation_id`` was aborted; or
    * an isolated node run ends on a terminal outcome (``output``,
      ``message_as_output``, ``route``, or an unhandled execution error) without
      a subsequent non-partial content event in the same run.

  Keying by ``(scope, invocation_id)`` allows workflow task nodes whose
  ``isolation_scope`` is a node path (such as ``wf@1/intake@1``) to open a
  fresh scoped run on a later invocation in the same session.
  """
  from ..agents.llm.task._finish_task_tool import is_finish_task_terminal_fr
  from ..workflow.utils._rehydration_utils import is_terminal_event

  permanently_finished_runs: set[tuple[str, str]] = set()
  completed_or_errored_runs: set[tuple[str, str]] = set()
  aborted_invocations: set[str] = set()
  # Node paths and node-path scopes repeat across invocations, so closing is
  # tracked per (scope, invocation_id) run.
  invocations_by_scope: dict[str, set[str]] = {}
  fc_ids_by_run: dict[tuple[str, str], set[str]] = {}
  node_paths_by_run: dict[tuple[str, str], set[str]] = {}
  call_invocations: dict[str, set[str]] = {}
  answers: list[tuple[int, str, str | None, str]] = []
  for index, event in enumerate(live_events):
    if is_abort_event(event):
      aborted_invocations.add(event.invocation_id)
    if (event.actions and event.actions.compaction) or event.partial:
      continue
    for fc in event.get_function_calls():
      if fc.id:
        call_invocations.setdefault(fc.id, set()).add(event.invocation_id)
    for fr in event.get_function_responses():
      if fr.id and fr.id != event.isolation_scope:
        # The delegated run sits at name@id under the answering node, so its
        # descendants close even when it emitted nothing in its own scope.
        child_path = (
            join_node_path(event.node_info.path, fr.name, fr.id)
            if fr.name
            else None
        )
        answers.append((index, fr.id, child_path, event.invocation_id))
    if event.isolation_scope:
      run = (event.isolation_scope, event.invocation_id)
      invocations_by_scope.setdefault(run[0], set()).add(run[1])
      fc_ids_by_run.setdefault(run, set()).update(
          fc.id for fc in event.get_function_calls() if fc.id
      )
      if event.node_info.path:
        node_paths_by_run.setdefault(run, set()).add(event.node_info.path)
  runs_below: dict[tuple[str, str], set[tuple[str, str]]] = {}
  for run, paths in node_paths_by_run.items():
    for path in paths:
      ancestor = parent_node_path(path)
      while ancestor:
        runs_below.setdefault((ancestor, run[1]), set()).add(run)
        ancestor = parent_node_path(ancestor)

  def _runs_of(fc_id: str) -> list[tuple[str, str]]:
    return [(fc_id, inv) for inv in invocations_by_scope.get(fc_id, ())]

  # Each closed run maps to the index of the answer that closed it; a run of
  # the same scope that starts after that answer stays open.
  closed_before: dict[tuple[str, str], int] = {}
  pending: list[tuple[tuple[str, str], int]] = []
  for answer_index, fc_id, child_path, answer_invocation in answers:
    pending.extend((run, answer_index) for run in _runs_of(fc_id))
    if child_path:
      # A call re-dispatched from an earlier invocation ran there, so look for
      # its nested runs in the call's invocations as well as the answer's.
      for inv in call_invocations.get(fc_id, set()) | {answer_invocation}:
        pending.extend(
            (run, answer_index) for run in runs_below.get((child_path, inv), ())
        )
  while pending:
    closed, answer_index = pending.pop()
    if closed_before.get(closed, -1) < answer_index:
      closed_before[closed] = answer_index
      for fc_id in fc_ids_by_run.get(closed, ()):
        pending.extend((run, answer_index) for run in _runs_of(fc_id))
      for path in node_paths_by_run.get(closed, ()):
        pending.extend(
            (run, answer_index) for run in runs_below.get((path, closed[1]), ())
        )
  for index, event in enumerate(live_events):
    if event.actions and event.actions.compaction:
      continue
    scope = event.isolation_scope
    if not scope:
      continue
    run_key = (scope, event.invocation_id)
    if event.invocation_id in aborted_invocations or index < closed_before.get(
        run_key, -1
    ):
      permanently_finished_runs.add(run_key)
      continue
    if is_finish_task_terminal_fr(event):
      permanently_finished_runs.add(run_key)
      continue

    if (
        is_terminal_event(event)
        and not is_interrupt_event(event)
        and (
            event.output is not None
            or bool(event.node_info and event.node_info.message_as_output)
            or bool(event.actions and event.actions.route is not None)
            or (
                event.finish_reason is None
                and event.error_code not in _LLM_RESPONSE_ERROR_CODES
            )
        )
    ):
      completed_or_errored_runs.add(run_key)
    elif (event.content is not None and not event.partial) or is_terminal_event(
        event
    ):
      completed_or_errored_runs.discard(run_key)

  return permanently_finished_runs | completed_or_errored_runs
