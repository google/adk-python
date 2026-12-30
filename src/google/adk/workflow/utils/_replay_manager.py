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

"""ReplayManager — unified orchestrator for event rehydration, interception, and sequence barriers."""

from __future__ import annotations

import logging

from ...agents.context import Context
from ...events._interrupts import extract_event_interrupt_ids
from ...events._node_path_builder import NodePathBuilder
from ...events._node_path_builder import parent_node_path
from ...events._rewind_events import get_active_events
from ...events.event import Event
from ...flows.llm_flows.tools._functions import collect_function_call_ids
from ._rehydration_utils import _event_has_result
from ._rehydration_utils import _reconstruct_node_states
from ._rehydration_utils import ChildScanState
from ._rehydration_utils import InterruptTracker
from ._rehydration_utils import is_terminal_event
from ._rehydration_utils import is_user_reply
from ._replay_sequence_barrier import ReplaySequenceBarrier

logger = logging.getLogger("google_adk." + __name__)


class ReplayManager:
  """Unifies rehydration, replay interception, and sequence barrier synchronization across static and dynamic nodes."""

  def __init__(self) -> None:
    self._sequence_barrier: ReplaySequenceBarrier | None = None
    self._parent_sequence_barriers: dict[str, ReplaySequenceBarrier] = {}
    self._events_by_parent: dict[str, list[Event]] = {}
    self._transitive_events_by_parent: dict[str, list[Event]] = {}
    self._interrupts = InterruptTracker()
    self._sealed_parents: set[str] = set()
    self._root_user_prompts: list[Event] = []
    # What rehydrating one node reads: the events at or below its path, the
    # events of its parent that bear on interrupts, and the parent's call ids.
    self._events_by_node: dict[str, list[Event]] = {}
    self._shared_events_by_parent: dict[str, list[Event]] = {}
    self._call_ids_by_parent: dict[str, set[str]] = {}
    self._event_order: dict[int, int] = {}
    self._live_events: list[Event] = []
    self._indexed_invocation_id: str | None = None
    self._indexed_event_count: int = 0
    self._indexed_last_event: Event | None = None

  @property
  def sequence_barrier(self) -> ReplaySequenceBarrier | None:
    """Sequence barrier for deterministic replay ordering."""
    return self._sequence_barrier

  def _ensure_index(self, ctx: Context) -> list[Event]:
    """Ensures event indexes are initialized and up-to-date with current session.

    Returns the session events the index now describes. A caller that needs
    those events should use the returned list rather than reading them off
    `ctx` a second time, so the events it works with are the same ones the
    index covers.

    Events are appended to the session as the run proceeds and across turns, so
    the index is extended with whatever arrived since it was last updated.
    Rebuilding it from scratch on every append costs O(N) each time, which is
    quadratic over a run.

    The index is rebuilt only when the events it describes are no longer a
    prefix of the session -- after a compaction or a rewind -- because the
    existing buckets then hold events the session no longer has.

    Only `ctx`'s invocation is indexed. A ReplayManager belongs to one workflow
    run, so every query it answers is for that run's invocation; indexing the
    rest of the session would cost time and memory nothing reads back. An empty
    invocation id indexes everything.
    """
    ic = ctx._invocation_context
    raw_events = ic.session.events
    if (
        self._indexed_event_count > 0
        and self._indexed_invocation_id == ic.invocation_id
        and self._indexed_prefix_is_intact(raw_events)
    ):
      delta = raw_events[self._indexed_event_count :]
      has_new_rewind = any(
          ev.actions and ev.actions.rewind_before_invocation_id for ev in delta
      )
      if not has_new_rewind:
        if delta:
          self._live_events.extend(e for e in delta if self._in_scope(e))
          self._index_events(delta)
          self._record_indexed_through(raw_events)
        return self._live_events

    self._indexed_invocation_id = ic.invocation_id
    self._build_event_index(get_active_events(raw_events))
    self._record_indexed_through(raw_events)
    return self._live_events

  def _in_scope(self, event: Event) -> bool:
    """Whether `event` belongs to the invocation the index describes."""
    return (
        not self._indexed_invocation_id
        or event.invocation_id == self._indexed_invocation_id
    )

  def _indexed_prefix_is_intact(self, events: list[Event]) -> bool:
    """Whether the already-indexed events are still a prefix of `events`.

    Comparing the count alone misses a compaction or a rewind that replaces
    events without changing how many there are, which would leave the index
    describing events that are gone. The last indexed event is held by
    reference and compared by identity, so the check neither reads an event's
    fields nor can be fooled by a freed object's address being reused.
    """
    if self._indexed_event_count > len(events):
      return False
    if self._indexed_event_count == 0:
      return True
    return events[self._indexed_event_count - 1] is self._indexed_last_event

  def _record_indexed_through(self, events: list[Event]) -> None:
    """Remembers how far `events` has been indexed."""
    self._indexed_event_count = len(events)
    self._indexed_last_event = events[-1] if events else None

  def _build_event_index(self, events: list[Event]) -> None:
    """Builds index of events grouped by parent path (both direct and transitive).

    Only the indexed invocation's events are grouped, so the queries that read
    these buckets need no filtering of their own.
    """
    self._events_by_parent = {}
    self._transitive_events_by_parent = {}
    self._interrupts = InterruptTracker()
    self._sealed_parents.clear()
    self._root_user_prompts = []
    self._events_by_node = {}
    self._shared_events_by_parent = {}
    self._call_ids_by_parent = {}
    self._event_order = {}
    self._live_events = [e for e in events if self._in_scope(e)]
    self._index_events(events)
    self._record_indexed_through(events)

  def _index_events(self, events: list[Event]) -> None:
    """Adds `events` to the index, continuing from what is already there.

    Keep ownership across batches and invocations, but only index events
    from this invocation. A later turn can answer an earlier turn's call.
    """
    # Only advertise a valid prefix after the whole batch succeeds. A rejected
    # ambiguous reply must not leave partial state for a corrected retry.
    self._record_indexed_through([])
    for event in events:
      in_scope = self._in_scope(event)
      self._event_order[id(event)] = len(self._event_order)
      if is_user_reply(event):
        replies = self._interrupts.replies(event, history_only=not in_scope)
        if not in_scope or not event.content or not event.content.parts:
          continue
        if replies is None:
          self._root_user_prompts.append(event)
          self._add_event_to_index("", event)
        else:
          for reply in replies:
            self._add_event_to_index(parent_node_path(reply.owner), event)
        continue

      path = (event.node_info.path if event.node_info else None) or ""
      if path and in_scope:
        self._add_event_to_index(parent_node_path(path), event)
        node_path = path
        while node_path:
          self._events_by_node.setdefault(node_path, []).append(event)
          node_path = parent_node_path(node_path)
      if event.error_code is not None:
        for _, owner in self._interrupts.seal(event, path):
          if in_scope:
            self._add_event_to_index(parent_node_path(owner), event)
            # Only barriers between the emitter and seal need nested waits.
            while owner and owner != path:
              owner = parent_node_path(owner)
              self._sealed_parents.add(owner)
      # A pathless call has no parent bucket. Track it so that a later
      # response isn't treated as a general user prompt.
      _, replaced = self._interrupts.record(event, path or None)
      # A batched response can reach the old bucket through another ID. That
      # scan must see the re-emission before it can process the response.
      for previous in replaced:
        if in_scope:
          self._add_event_to_index(parent_node_path(previous), event)

  def get_events_for_rehydration(
      self, ctx: Context, node_path: str
  ) -> list[Event]:
    """Retrieves pre-filtered session events relevant to rehydrating a node path.

    Instead of performing an O(N) linear scan over all session events, this
    queries pre-indexed transitive events under the node's parent path. Top-level
    user prompts are merged in to ensure multi-turn conversation context is visible
    while preserving strict session chronological ordering. The index holds only
    the current invocation's events, so the result is limited to them.
    """
    if not node_path:
      return []

    session_events = self._ensure_index(ctx)
    parent_path = parent_node_path(node_path)
    if not parent_path:
      return session_events

    node_events = self._transitive_events_by_parent.get(parent_path, [])
    if not node_events:
      return session_events

    events = {id(e): e for e in self._events_by_node.get(node_path, [])}
    for event in self._shared_events_by_parent.get(parent_path, []):
      events[id(event)] = event
    for event in self._root_user_prompts:
      events[id(event)] = event

    # Retain exact chronological ordering of session events.
    return sorted(events.values(), key=lambda e: self._event_order[id(e)])

  def get_call_ids_for_rehydration(self, node_path: str) -> set[str] | None:
    """Returns the function call ids recorded around `node_path`.

    `get_events_for_rehydration` leaves out events of sibling nodes, whose
    calls still tell which branches are tool branches. Returns None when it
    left nothing out, so the ids can be read from the events it returned.
    """
    parent_path = parent_node_path(node_path)
    if not parent_path or parent_path not in self._transitive_events_by_parent:
      return None
    return self._call_ids_by_parent.get(parent_path, set())

  def indexed_invocation_events(self, ctx: Context) -> list[Event] | None:
    """Returns ctx's invocation's live events, or None before any indexing."""
    if not self._indexed_event_count:
      return None
    return self._ensure_index(ctx)

  def _add_event_to_index(self, parent_path: str, event: Event) -> None:
    """Indexes an event under its direct parent and all ancestor paths up to root."""
    # Events that other nodes' scans read too.
    is_shared = bool(
        event.author == "user"
        or event.error_code is not None
        or extract_event_interrupt_ids(event)
    )
    call_ids = collect_function_call_ids([event])

    # An event routed to several parents (a reused interrupt ID) reaches their
    # shared ancestor buckets once per parent; keep one copy per bucket.
    def append_unique(bucket: list[Event]) -> None:
      if not bucket or bucket[-1] is not event:
        bucket.append(event)

    append_unique(self._events_by_parent.setdefault(parent_path, []))

    # Propagate event up through all ancestor paths so parent and grandparent nodes
    # can query all sub-tree events in O(1) via _transitive_events_by_parent.
    curr = parent_path
    while curr:
      append_unique(self._transitive_events_by_parent.setdefault(curr, []))
      if is_shared:
        append_unique(self._shared_events_by_parent.setdefault(curr, []))
      if call_ids:
        self._call_ids_by_parent.setdefault(curr, set()).update(call_ids)
      curr = parent_node_path(curr)

    append_unique(self._transitive_events_by_parent.setdefault("", []))

  def _scan_sequence(
      self,
      events: list[Event],
      ctx: Context,
      base_path: str,
      strict_direct_child: bool = False,
  ) -> tuple[list[str], set[str]]:
    """Extract chronological child completion sequence under base_path.

    Returns the sequence and the keys in it placed by a recorded result rather
    than an interrupt.
    """
    base_path_builder = NodePathBuilder.from_string(base_path)
    sequence: dict[str, None] = {}  # Ordered set with O(1) removal.
    completed: set[str] = set()
    interrupts = InterruptTracker()
    open_interrupts: dict[str, set[str]] = {}
    invocation_id = ctx._invocation_context.invocation_id

    for event in events:
      # An earlier invocation's terminal event would block the barrier on a
      # node that never runs during this resume.
      if invocation_id and event.invocation_id != invocation_id:
        continue

      if is_user_reply(event):
        for reply in interrupts.replies(event) or ():
          open_interrupts[reply.owner].discard(reply.interrupt_id)
        continue

      event_node_path = (
          event.node_info.path if event.node_info else None
      ) or ""
      event_path_builder = NodePathBuilder.from_string(event_node_path)
      below_base = event_path_builder.is_descendant_of(base_path_builder)
      if event.error_code is not None:
        for fid, owner in interrupts.seal(event, event_node_path):
          open_interrupts[owner].discard(fid)
          if not below_base:
            completed.discard(owner)
          if not open_interrupts[owner] and owner not in completed:
            sequence.pop(owner, None)

      if not below_base:
        interrupts.record(event, None)
        continue
      child_path = base_path_builder.get_direct_child(event_path_builder)
      segment = child_path.leaf_segment
      interrupt_ids, _ = interrupts.record(event, segment)
      if interrupt_ids:
        open_interrupts.setdefault(segment, set()).update(interrupt_ids)
      # Nested waits can invalidate a slot but cannot place a dynamic child.
      if strict_direct_child and event_path_builder != child_path:
        continue

      # Only direct child events, events with delegated output for the child,
      # or descendant interrupt events represent terminal outcomes for the child itself.
      is_interrupt = bool(interrupt_ids)
      is_child_event = (
          event_path_builder == child_path
          or bool(
              event.node_info
              and event.node_info.output_for
              and str(child_path) in event.node_info.output_for
          )
          or is_interrupt
      )
      if not is_child_event:
        continue

      if is_terminal_event(event):
        has_result = _event_has_result(event)
        if is_interrupt:
          completed.discard(segment)
        # An error with no result means the child did not complete: on resume
        # it runs again rather than being replayed, so it holds no place in
        # the replay order. A later attempt that succeeds places it there.
        if event.error_code is not None and not has_result and not is_interrupt:
          if event_path_builder == child_path:
            completed.discard(segment)
            sequence.pop(segment, None)
          continue
        # Ignore re-emitted echoes for already completed children.
        if segment in completed:
          continue
        sequence.pop(segment, None)
        sequence[segment] = None
        # Only non-interrupt terminal outcomes mark the child completed.
        if not is_interrupt and has_result:
          completed.add(segment)

    return list(sequence), completed

  def scan_workflow_events(
      self, ctx: Context
  ) -> tuple[dict[str, ChildScanState], list[str]]:
    """Scan session events for direct child workflow nodes and initialize sequence barrier."""
    ic = ctx._invocation_context

    self._ensure_index(ctx)

    # Use transitive parent events for static child nodes so deeper descendant events (e.g. delegated outputs/interrupts) are recovered
    transitive_events = self._transitive_events_by_parent.get(ctx.node_path, [])
    raw_results = _reconstruct_node_states(
        events=transitive_events,
        base_path=ctx.node_path,
        group_by_direct_child=True,
        invocation_id=ic.invocation_id,
    )

    # Use transitive events for sequence (strict_direct_child = False)
    sequence, completed = self._scan_sequence(
        transitive_events, ctx, ctx.node_path, strict_direct_child=False
    )

    self._sequence_barrier = ReplaySequenceBarrier(
        sequence, pending=frozenset(sequence) - completed
    )
    self._parent_sequence_barriers[ctx.node_path] = self._sequence_barrier
    return raw_results, sequence

  def prepare_parent_sequence_barrier(
      self, ctx: Context, parent_path: str
  ) -> ReplaySequenceBarrier:
    """Ensure a sequence barrier is set up for dynamic nodes under parent_path."""
    if parent_path not in self._parent_sequence_barriers:
      self._ensure_index(ctx)

      events = self._events_by_parent.get(parent_path, [])
      if parent_path in self._sealed_parents:
        events = self._transitive_events_by_parent[parent_path]
      seq, completed = self._scan_sequence(
          events, ctx, parent_path, strict_direct_child=True
      )
      self._parent_sequence_barriers[parent_path] = ReplaySequenceBarrier(
          seq, pending=frozenset(seq) - completed
      )
    return self._parent_sequence_barriers[parent_path]

  async def advance_sequence(self, parent_path: str, key: str) -> None:
    """Advance sequence barrier if initialized for parent_path."""
    if parent_path in self._parent_sequence_barriers:
      self._parent_sequence_barriers[parent_path].check_and_advance(key)

  async def release_pending_sequence(self, parent_path: str, key: str) -> None:
    """Advance past `key` if its place came from an interrupt, not a result.

    A rerun produces its result live, so a place its interrupt took must not
    hold back replayed siblings recorded after that interrupt.
    """
    barrier = self._parent_sequence_barriers.get(parent_path)
    if barrier is not None and key in barrier.pending:
      barrier.check_and_advance(key)

  async def wait_sequence(self, parent_path: str, key: str) -> None:
    """Wait for sequence barrier if initialized for parent_path."""
    if parent_path in self._parent_sequence_barriers:
      await self._parent_sequence_barriers[parent_path].wait(key)
