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

"""Tests for ReplayManager utility."""

import asyncio
from typing import Any
from unittest import mock
from unittest.mock import MagicMock

from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events._abort_events import build_abort_events
from google.adk.events._node_path_builder import NodePathBuilder
from google.adk.events.event import Event
from google.adk.events.event import NodeInfo
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.workflow._errors import WorkflowDataError
from google.adk.workflow.utils import _rehydration_utils
from google.adk.workflow.utils import _replay_manager
from google.adk.workflow.utils import _workflow_hitl_utils
from google.adk.workflow.utils._replay_manager import ReplayManager
from google.genai import types
import pytest


def test_new_replay_manager_has_empty_state() -> None:
  """A freshly created ReplayManager initializes with empty state maps."""
  mgr = ReplayManager()

  assert mgr.sequence_barrier is None


def _make_event(
    path="", output=None, interrupt_ids=None, invocation_id="inv-1"
):
  """Create a minimal Event for session event lists."""
  event = MagicMock(spec=Event)
  event.invocation_id = invocation_id
  event.author = "node"
  event.output = output
  event.error_code = None
  event.partial = False
  event.node_info = MagicMock(spec=NodeInfo)
  event.node_info.path = path
  event.node_info.output_for = None
  event.node_info.message_as_output = None
  event.branch = None
  event.isolation_scope = None
  event.long_running_tool_ids = set(interrupt_ids) if interrupt_ids else None
  event.content = None
  event.actions = None
  return event


@pytest.mark.asyncio
async def test_scan_workflow_events_populates_recovered_executions_and_sequence_barrier():
  """Scanning workflow events populates recovered child states and execution barrier."""
  mgr = ReplayManager()
  events = [
      _make_event(path="wf/child1@1", output="out1"),
      _make_event(path="wf/child2@1", output="out2"),
  ]
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = events
  ctx.node_path = "wf"

  recovered, sequence = mgr.scan_workflow_events(ctx)

  assert "child1@1" in recovered
  assert "child2@1" in recovered
  assert sequence == ["child1@1", "child2@1"]
  assert mgr.sequence_barrier is not None


@pytest.mark.asyncio
async def test_scan_workflow_events_preserves_direct_child_run_id():
  """Scanning workflow events derives run_id from direct child events rather than descendants."""
  mgr = ReplayManager()
  event1 = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/child@1", run_id="1"),
      invocation_id="test_inv",
  )
  event2 = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/child@1/grandchild@2", run_id="2"),
      invocation_id="test_inv",
  )
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "test_inv"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [event1, event2]
  ctx.node_path = "wf@1"

  children, _ = mgr.scan_workflow_events(ctx)

  assert children["child@1"].run_id == "1"


def test_build_event_index_groups_events_by_parent_and_transitive_ancestors():
  """Building event index categorizes events under direct parent and ancestor paths."""
  from google.genai import types

  mgr = ReplayManager()
  e_a = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/child_a@1"),
      invocation_id="inv-1",
  )
  e_b = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/child_a@1/grandchild_b@1"),
      invocation_id="inv-1",
  )
  e_c = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/child_c@1"),
      invocation_id="inv-1",
      long_running_tool_ids=["fc-1"],
  )
  e_user = Event(
      author="user",
      invocation_id="inv-1",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name="RequestInput", id="fc-1", response={"result": "ok"}
                  )
              )
          ]
      ),
  )
  events = [e_a, e_b, e_c, e_user]

  mgr._build_event_index(events)

  assert mgr._events_by_parent["wf@1"] == [e_a, e_c, e_user]
  assert mgr._events_by_parent["wf@1/child_a@1"] == [e_b]
  assert e_b in mgr._transitive_events_by_parent["wf@1/child_a@1"]
  assert e_b in mgr._transitive_events_by_parent["wf@1"]
  assert e_a in mgr._transitive_events_by_parent["wf@1"]
  assert e_a not in mgr._transitive_events_by_parent.get("wf@1/child_a@1", [])
  assert e_user in mgr._transitive_events_by_parent["wf@1"]


def test_build_event_index_parses_no_paths_for_plain_events() -> None:
  """Indexing events files them by path without building path objects."""
  events = [
      Event(
          author="node",
          node_info=NodeInfo(path=f"wf@1/a@{i}/b@1"),
          invocation_id="inv-1",
      )
      for i in range(5)
  ]
  mgr = ReplayManager()

  with mock.patch.object(
      NodePathBuilder, "from_string", wraps=NodePathBuilder.from_string
  ) as from_string:
    mgr._build_event_index(events)

  from_string.assert_not_called()
  assert mgr._transitive_events_by_parent["wf@1"] == events
  assert mgr._events_by_parent["wf@1/a@3"] == [events[3]]


def test_build_event_index_matches_branch_run_ids_not_substrings():
  """A branch places the event only under the parent owning its exact run id.

  `fc-1` is a substring of `fc-10`, so a raw `in` test on the branch string
  would file the event under both. The two calls sit on separate branches so
  that their parent paths — what the index is keyed by — differ.
  """
  from google.genai import types

  mgr = ReplayManager()
  e_short = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/branch_x@1/child_a@1"),
      invocation_id="inv-1",
      long_running_tool_ids=["fc-1"],
  )
  e_long = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/branch_y@1/child_b@1"),
      invocation_id="inv-1",
      long_running_tool_ids=["fc-10"],
  )
  # Its own response id matches no call, so only the branch can place it.
  e_user = Event(
      author="user",
      invocation_id="inv-1",
      branch="wf@1.child_b@fc-10",
      content=types.Content(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name="adk_request_input",
                      id="resp-99",
                      response={"result": "ok"},
                  )
              )
          ]
      ),
  )

  mgr._build_event_index([e_short, e_long, e_user])

  assert e_user in mgr._events_by_parent["wf@1/branch_y@1"]
  assert e_user not in mgr._events_by_parent.get("wf@1/branch_x@1", [])


def test_get_events_for_rehydration_lazily_builds_event_index():
  """Requesting rehydration events initializes event index when unbuilt."""
  mgr = ReplayManager()
  e_a = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/child_a@1"),
      invocation_id="inv-1",
  )
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [e_a]

  assert not mgr._events_by_parent

  events = mgr.get_events_for_rehydration(ctx, "wf@1/child_a@1")

  assert mgr._events_by_parent
  assert events == [e_a]


def _duplicate_user_response_event():
  """A user function-response event with fixed `id`/`timestamp`.

  Two of these are distinct objects that nonetheless compare equal, which is how
  a value-based membership test can confuse one for the other.
  """
  from google.genai import types

  return Event(
      author="user",
      invocation_id="inv-1",
      id="duplicate-event-id",
      timestamp=1000.0,
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name="RequestInput", id="fc-1", response={"result": "ok"}
                  )
              )
          ],
      ),
  )


def test_get_events_for_rehydration_merges_user_prompts_by_identity():
  """A user prompt is not dropped just because an equal-valued event is indexed.

  `e_user_root` is indexed under root because it arrives before the interrupt id
  that would route it, while `e_user_routed` arrives after and is indexed under
  the node path. The two compare equal, so testing membership with `in` treats
  the root prompt as already present and silently drops it from rehydration.
  """
  mgr = ReplayManager()
  e_user_root = _duplicate_user_response_event()
  e_node = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/child_a@1"),
      invocation_id="inv-1",
      long_running_tool_ids=["fc-1"],
  )
  e_user_routed = _duplicate_user_response_event()
  assert e_user_root == e_user_routed
  assert e_user_root is not e_user_routed

  session_events = [e_user_root, e_node, e_user_routed]
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = session_events

  events = mgr.get_events_for_rehydration(ctx, "wf@1/child_a@1")

  # Every event is preserved, in session order.
  assert [id(e) for e in events] == [id(e) for e in session_events]


def test_get_events_for_rehydration_does_not_deep_compare_events():
  """Merging user prompts must not invoke `Event.__eq__`.

  `Event.__eq__` is a recursive deep comparison, so using it for a membership
  test over a list makes this path quadratic in the number of session events.
  """
  eq_calls = 0

  class CountingEvent(Event):

    def __eq__(self, other):
      nonlocal eq_calls
      eq_calls += 1
      return super().__eq__(other)

    __hash__ = None

  mgr = ReplayManager()
  # A root-indexed user prompt is required for the merge path to run at all.
  e_user = CountingEvent(**_duplicate_user_response_event().model_dump())
  session_events = [
      e_user,
      *[
          CountingEvent(
              author="node",
              node_info=NodeInfo(path="wf@1/child_a@1"),
              invocation_id="inv-1",
          )
          for _ in range(20)
      ],
  ]
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = session_events

  events = mgr.get_events_for_rehydration(ctx, "wf@1/child_a@1")

  # Sanity-check that the merge path actually ran, so `eq_calls == 0` below
  # means "no deep comparison" rather than "nothing was compared".
  assert len(events) == len(session_events)
  assert eq_calls == 0


def test_scan_workflow_events_recovers_children_from_transitive_descendant_events():
  """Scanning workflow events recovers child nodes when events are emitted deep in child subtrees."""
  mgr = ReplayManager()
  e_descendant = _make_event(
      path="wf@1/child_a@1/grandchild_b@1", output="deep_out"
  )
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [e_descendant]
  ctx.node_path = "wf@1"

  recovered, _ = mgr.scan_workflow_events(ctx)

  assert "child_a@1" in recovered


def test_scan_workflow_events_sequence_excludes_prior_invocation_events():
  """Replay sequence covers only the current invocation.

  A session may hold a completed earlier invocation followed by a second
  invocation that pauses for human input. Terminal events from the earlier
  invocation must not enter the replay sequence, otherwise the sequence
  barrier blocks on a node that never runs during the resume.
  """
  mgr = ReplayManager()
  # Completed earlier invocation in the same session.
  prior = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/finish@1", run_id="1"),
      invocation_id="inv-1",
      output="prior_out",
  )
  # Current invocation, ending on an unresolved RequestInput interrupt.
  current_first = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/alpha@1", run_id="1"),
      invocation_id="inv-2",
      output="alpha_out",
  )
  current_pending = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/beta@1", run_id="1"),
      invocation_id="inv-2",
      long_running_tool_ids=["clarify:1"],
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-2"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [
      prior,
      current_first,
      current_pending,
  ]
  ctx.node_path = "wf@1"

  recovered, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == ["alpha@1", "beta@1"]
  # Sequence and recovered state must agree; disagreement was the defect.
  assert "finish@1" not in recovered


def test_prepare_parent_sequence_barrier_excludes_prior_invocation_events():
  """Dynamic-node sequence barriers are also scoped to the current invocation."""
  mgr = ReplayManager()
  prior = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/finish@1", run_id="1"),
      invocation_id="inv-1",
      output="prior_out",
  )
  current = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/alpha@1", run_id="1"),
      invocation_id="inv-2",
      output="alpha_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-2"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [prior, current]
  ctx.node_path = "wf@1"

  barrier = mgr.prepare_parent_sequence_barrier(ctx, "wf@1")

  assert barrier.sequence == ["alpha@1"]


@pytest.mark.asyncio
async def test_scan_workflow_events_sequence_empty_when_all_events_are_prior():
  """A session holding only prior-invocation events yields a non-blocking barrier."""
  mgr = ReplayManager()
  prior = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/finish@1", run_id="1"),
      invocation_id="inv-1",
      output="prior_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-2"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [prior]
  ctx.node_path = "wf@1"

  _, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == []
  # An empty sequence must fast-forward rather than deadlock.
  await asyncio.wait_for(mgr.sequence_barrier.wait("anything"), timeout=1)


def test_scan_workflow_events_sequence_ignores_reemitted_completion_echo() -> (
    None
):
  """A fast-forwarded node's resurfaced output does not reorder the sequence."""
  mgr = ReplayManager()
  hitl_1 = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/hitl@1", run_id="1"),
      invocation_id="inv-1",
      output="rejected_1",
      actions=EventActions(route="rejected"),
  )
  revise_1 = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/revise@1", run_id="1"),
      invocation_id="inv-1",
      actions=EventActions(route="review"),
  )
  hitl_1_echo = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/hitl@1", run_id="1"),
      invocation_id="inv-1",
      output="rejected_1",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [hitl_1, revise_1, hitl_1_echo]
  ctx.node_path = "wf@1"

  _, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == ["hitl@1", "revise@1"]


def _recorded_two_step_ctx():
  """A ctx whose session records alpha completing before beta."""
  alpha = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/alpha@1", run_id="1"),
      invocation_id="inv-1",
      output="alpha_out",
  )
  beta = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/beta@1", run_id="1"),
      invocation_id="inv-1",
      output="beta_out",
  )
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [alpha, beta]
  ctx.node_path = "wf@1"
  return ctx


@pytest.mark.asyncio
async def test_wait_sequence_holds_second_key_until_first_advances():
  """Replay follows the recorded order: beta cannot start before alpha ends."""
  mgr = ReplayManager()
  ctx = _recorded_two_step_ctx()
  barrier = mgr.prepare_parent_sequence_barrier(ctx, "wf@1")
  assert barrier.sequence == ["alpha@1", "beta@1"]

  # The first recorded key is already open.
  await asyncio.wait_for(mgr.wait_sequence("wf@1", "alpha@1"), timeout=1)

  beta_started = False

  async def _wait_beta():
    nonlocal beta_started
    await mgr.wait_sequence("wf@1", "beta@1")
    beta_started = True

  task = asyncio.create_task(_wait_beta())
  await asyncio.sleep(0.05)
  assert not beta_started

  await mgr.advance_sequence("wf@1", "alpha@1")

  await asyncio.wait_for(task, timeout=1)
  assert beta_started


@pytest.mark.asyncio
async def test_advance_sequence_with_diverging_key_keeps_barrier_closed():
  """An out-of-order completion must not open the barrier for the next key.

  Replay diverged from the recording (beta finished before alpha), so the
  barrier stays shut and the waiter fails loudly instead of proceeding in an
  order the recording never contained.
  """
  mgr = ReplayManager()
  ctx = _recorded_two_step_ctx()
  barrier = mgr.prepare_parent_sequence_barrier(ctx, "wf@1")
  barrier.timeout_sec = 0.05

  # beta reports completion first — not what was recorded.
  await mgr.advance_sequence("wf@1", "beta@1")

  assert barrier.current_index == 0
  with pytest.raises(RuntimeError, match="Replay divergence detected"):
    await mgr.wait_sequence("wf@1", "beta@1")


@pytest.mark.asyncio
async def test_wait_sequence_without_barrier_for_path_does_not_block():
  """A parent path with no recorded sequence fast-forwards instead of raising."""
  mgr = ReplayManager()
  ctx = _recorded_two_step_ctx()
  mgr.prepare_parent_sequence_barrier(ctx, "wf@1")

  # "other@1" was never prepared, so nothing constrains it.
  await asyncio.wait_for(mgr.wait_sequence("other@1", "beta@1"), timeout=1)


@pytest.mark.asyncio
async def test_advance_sequence_for_unprepared_path_leaves_other_barriers_alone():
  """Advancing an unprepared parent path is a no-op, not a cross-path advance."""
  mgr = ReplayManager()
  ctx = _recorded_two_step_ctx()
  barrier = mgr.prepare_parent_sequence_barrier(ctx, "wf@1")

  await mgr.advance_sequence("other@1", "alpha@1")

  assert barrier.current_index == 0
  assert not barrier.events["beta@1"].is_set()


@pytest.mark.asyncio
async def test_release_pending_sequence_releases_only_interrupt_placed_keys():
  """A rerun releases a place its interrupt took, never one a result took."""
  ctx = _ctx_over([
      _node_ev("wf@1/ask@1", "inv-1", interrupt_ids=["fc-1"]),
      _node_ev("wf@1/done@1", "inv-1", output="done"),
      _node_ev("wf@1/after@1", "inv-1", output="after"),
  ])
  mgr = ReplayManager()
  barrier = mgr.prepare_parent_sequence_barrier(ctx, "wf@1")
  assert barrier.sequence == ["ask@1", "done@1", "after@1"]

  await mgr.release_pending_sequence("wf@1", "ask@1")
  assert barrier.current_index == 1

  await mgr.release_pending_sequence("wf@1", "done@1")
  assert barrier.current_index == 1
  assert not barrier.events["after@1"].is_set()


def _ctx_over(events, invocation_id="inv-1"):
  """A Context whose session holds `events`."""
  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = invocation_id
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = events
  return ctx


def _index_snapshot(mgr):
  """The index contents, keyed by parent path, as identity lists."""
  return (
      {k: [id(e) for e in v] for k, v in mgr._events_by_parent.items()},
      {
          k: [id(e) for e in v]
          for k, v in mgr._transitive_events_by_parent.items()
      },
  )


def test_extending_the_index_matches_a_full_rebuild() -> None:
  """Indexing events in batches gives the same index as indexing them at once.

  The session grows while a run is in flight, so the index is extended rather
  than rebuilt on every append. That is only sound if the incremental result is
  indistinguishable from the one-shot result.
  """
  events = [
      _make_event(path="wf/a@1", output="a"),
      _make_event(path="wf/b@1", output="b"),
      _make_event(path="wf/b@1/deep@1", output="deep"),
      _make_event(path="wf/c@1", output="c"),
  ]

  one_shot = ReplayManager()
  one_shot._ensure_index(_ctx_over(list(events)))

  incremental = ReplayManager()
  growing: list = []
  for event in events:
    growing.append(event)
    incremental._ensure_index(_ctx_over(growing))

  assert _index_snapshot(incremental) == _index_snapshot(one_shot)


def test_index_is_rebuilt_when_history_is_replaced() -> None:
  """A rewind that keeps the event count must not leave a stale index.

  Detecting staleness by event count alone would keep buckets pointing at
  events the session no longer has.
  """
  original = [
      _make_event(path="wf/a@1", output="a"),
      _make_event(path="wf/b@1", output="b"),
  ]
  mgr = ReplayManager()
  mgr._ensure_index(_ctx_over(original))

  # Same length, different events -- as after a rewind or a compaction.
  replaced = [
      _make_event(path="wf/x@1", output="x"),
      _make_event(path="wf/y@1", output="y"),
  ]
  mgr._ensure_index(_ctx_over(replaced))

  indexed = {
      id(e) for v in mgr._transitive_events_by_parent.values() for e in v
  }
  assert indexed == {id(e) for e in replaced}


def test_interrupt_ownership_survives_an_incremental_update() -> None:
  """A user reply indexed later still routes to the call indexed earlier.

  Interrupt ownership used to be a local of the one-shot build; extending the
  index in batches only works if it is carried across calls.
  """
  call = _make_event(path="wf/asker@1", interrupt_ids=["fc_1"])
  mgr = ReplayManager()
  mgr._ensure_index(_ctx_over([call]))

  reply = _make_event(path="", invocation_id="inv-1")
  reply.author = "user"
  reply.content = MagicMock()
  part = MagicMock()
  part.function_response = MagicMock()
  part.function_response.id = "fc_1"
  reply.content.parts = [part]

  mgr._ensure_index(_ctx_over([call, reply]))

  # The reply is filed under the asker's parent path, not under root.
  assert id(reply) in [id(e) for e in mgr._events_by_parent.get("wf", [])]


def test_scan_workflow_events_sequence_ignores_reemitted_echo_for_message_as_output() -> (
    None
):
  """A re-emitted output echo for message_as_output must not reorder the sequence."""
  mgr = ReplayManager()
  agent_1 = Event(
      author="agent",
      node_info=NodeInfo(
          path="wf@1/agent@1", run_id="1", message_as_output=True
      ),
      invocation_id="inv-1",
      content=types.Content(parts=[types.Part(text="done_a")]),
  )
  step_1 = Event(
      author="node",
      node_info=NodeInfo(path="wf@1/step@1", run_id="1"),
      invocation_id="inv-1",
      output="done_step",
  )
  agent_1_echo = Event(
      author="agent",
      node_info=NodeInfo(path="wf@1/agent@1", run_id="1"),
      invocation_id="inv-1",
      output=types.Content(parts=[types.Part(text="done_a")]),
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [agent_1, step_1, agent_1_echo]
  ctx.node_path = "wf@1"

  _, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == ["agent@1", "step@1"]


def test_scan_workflow_events_sequence_composite_child_keys_on_own_completion() -> (
    None
):
  """An inner completion in a composite child does not freeze sequence ahead of siblings."""
  mgr = ReplayManager()
  # 1. Inner completion deep inside composite@1
  inner_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1/inner_1@1",
          run_id="1",
          output_for=["wf@1/composite@1/inner_1@1"],
      ),
      invocation_id="inv-1",
      output="out_1",
  )
  # 2. Sibling finishes while composite@1 is still running
  sibling_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/sibling@1",
          run_id="1",
          output_for=["wf@1/sibling@1"],
      ),
      invocation_id="inv-1",
      output="sibling_out",
  )
  # 3. Terminal completion of composite@1 (delegated output)
  composite_term = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1/inner_2@1",
          run_id="1",
          output_for=[
              "wf@1/composite@1/inner_2@1",
              "wf@1/composite@1",
          ],
      ),
      invocation_id="inv-1",
      output="composite_out",
  )
  # 4. Fast-forward echo of composite@1 on a subsequent resume
  composite_echo = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1",
          run_id="1",
      ),
      invocation_id="inv-1",
      output="composite_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [
      inner_1,
      sibling_1,
      composite_term,
      composite_echo,
  ]
  ctx.node_path = "wf@1"

  _, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == ["sibling@1", "composite@1"]


def test_scan_workflow_events_sequence_composite_child_keys_on_direct_completion() -> (
    None
):
  """A direct completion event on a composite child updates sequence and marks it completed."""
  mgr = ReplayManager()
  inner_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1/inner_1@1",
          run_id="1",
          output_for=["wf@1/composite@1/inner_1@1"],
      ),
      invocation_id="inv-1",
      output="out_1",
  )
  sibling_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/sibling@1",
          run_id="1",
          output_for=["wf@1/sibling@1"],
      ),
      invocation_id="inv-1",
      output="sibling_out",
  )
  composite_term = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1",
          run_id="1",
      ),
      invocation_id="inv-1",
      output="composite_out",
  )
  composite_echo = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1",
          run_id="1",
      ),
      invocation_id="inv-1",
      output="composite_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [
      inner_1,
      sibling_1,
      composite_term,
      composite_echo,
  ]
  ctx.node_path = "wf@1"

  _, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == ["sibling@1", "composite@1"]


def test_scan_workflow_events_sequence_inner_terminal_event_does_not_order_composite_child() -> (
    None
):
  """A terminal event inside a composite child must not add the child to the replay sequence."""
  mgr = ReplayManager()
  # 1. Inner completion deep inside composite@1 (composite@1 is not complete yet)
  inner_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1/inner_1@1",
          run_id="1",
          output_for=["wf@1/composite@1/inner_1@1"],
      ),
      invocation_id="inv-1",
      output="out_1",
  )
  # 2. Sibling genuinely finishes while composite@1 is still running
  sibling_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/sibling@1",
          run_id="1",
          output_for=["wf@1/sibling@1"],
      ),
      invocation_id="inv-1",
      output="sibling_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [
      inner_1,
      sibling_1,
  ]
  ctx.node_path = "wf@1"

  _, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == ["sibling@1"]


def test_scan_workflow_events_sequence_composite_child_keys_on_descendant_interrupt() -> (
    None
):
  """A descendant interrupt event inside a composite child updates the replay sequence."""
  mgr = ReplayManager()
  # 1. Descendant interrupt deep inside composite@1
  inner_interrupt = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1/inner_hitl@1",
          run_id="1",
      ),
      invocation_id="inv-1",
      long_running_tool_ids=["int-1"],
  )
  # 2. Sibling finishes after the composite child paused
  sibling_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/sibling@1",
          run_id="1",
          output_for=["wf@1/sibling@1"],
      ),
      invocation_id="inv-1",
      output="sibling_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [
      inner_interrupt,
      sibling_1,
  ]
  ctx.node_path = "wf@1"

  raw_results, sequence = mgr.scan_workflow_events(ctx)

  assert raw_results["composite@1"].interrupt_ids == {"int-1"}
  assert sequence == ["composite@1", "sibling@1"]


def test_scan_workflow_events_sequence_composite_child_keys_on_descendant_request_input() -> (
    None
):
  """A descendant request_input function call inside a composite child updates the replay sequence."""
  mgr = ReplayManager()
  inner_interrupt = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/composite@1/inner_hitl@1",
          run_id="1",
      ),
      invocation_id="inv-1",
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name="adk_request_input",
                      id="req-1",
                  )
              )
          ]
      ),
  )
  sibling_1 = Event(
      author="node",
      node_info=NodeInfo(
          path="wf@1/sibling@1",
          run_id="1",
          output_for=["wf@1/sibling@1"],
      ),
      invocation_id="inv-1",
      output="sibling_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [
      inner_interrupt,
      sibling_1,
  ]
  ctx.node_path = "wf@1"

  raw_results, sequence = mgr.scan_workflow_events(ctx)

  assert raw_results["composite@1"].interrupt_ids == {"req-1"}
  assert sequence == ["composite@1", "sibling@1"]


def test_scan_workflow_events_registers_parent_sequence_barrier():
  """scan_workflow_events registers a transitive sequence barrier under ctx.node_path for prepare_parent_sequence_barrier."""
  mgr = ReplayManager()
  nested_ev = Event(
      author="sub_agent",
      node_info=NodeInfo(
          path="wf@1/alpha@1/sub_agent@1",
          run_id="1",
          output_for=["wf@1/alpha@1"],
      ),
      invocation_id="inv-1",
      output="alpha_nested_out",
  )
  direct_ev = Event(
      author="beta",
      node_info=NodeInfo(path="wf@1/beta@1", run_id="1"),
      invocation_id="inv-1",
      output="beta_out",
  )

  ctx = MagicMock()
  ctx._invocation_context = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session = MagicMock()
  ctx._invocation_context.session.events = [nested_ev, direct_ev]
  ctx.node_path = "wf@1"

  _, sequence = mgr.scan_workflow_events(ctx)

  assert sequence == ["alpha@1", "beta@1"]
  assert mgr.sequence_barrier is not None
  barrier = mgr.prepare_parent_sequence_barrier(ctx, "wf@1")
  assert barrier is mgr.sequence_barrier
  assert barrier.sequence == ["alpha@1", "beta@1"]


def _workflow_ctx(events: list[Event], *, path: str = "wf@1") -> Context:
  """A workflow context whose session holds `events`."""
  ic = InvocationContext(
      invocation_id="inv-1",
      session=Session(id="s", app_name="app", user_id="u", events=events),
      session_service=InMemorySessionService(),
  )
  return Context(ic, node_path=path)


def _child_event(child: str, **fields: Any) -> Event:
  """An event emitted by direct child `child` of workflow `wf@1`."""
  return Event(
      author="node",
      node_info=NodeInfo(path=f"wf@1/{child}", run_id="1"),
      invocation_id="inv-1",
      **fields,
  )


def test_scan_workflow_events_sequence_skips_child_that_only_failed() -> None:
  """A child whose only outcome is an error has no place in the replay order.

  It did not complete, so it runs again on resume instead of being replayed.
  """
  events = [
      _child_event("flaky@1", error_code="ValueError"),
      _child_event("steady@1", output="steady_out"),
  ]

  _, sequence = ReplayManager().scan_workflow_events(_workflow_ctx(events))

  assert sequence == ["steady@1"]


def test_scan_workflow_events_sequence_orders_retried_child_by_its_success() -> (
    None
):
  """A child that failed and then succeeded is ordered where it succeeded."""
  events = [
      _child_event("flaky@1", error_code="ValueError"),
      _child_event("steady@1", output="steady_out"),
      _child_event("flaky@1", output="flaky_out"),
  ]

  _, sequence = ReplayManager().scan_workflow_events(_workflow_ctx(events))

  assert sequence == ["steady@1", "flaky@1"]


def test_scan_workflow_events_sequence_drops_failed_attempt_after_output() -> (
    None
):
  """An error after output drops the failed attempt from the replay order."""
  events = [
      _child_event("flaky@1", output="stale"),
      _child_event("flaky@1", error_code="ValueError"),
      _child_event("steady@1", output="steady_out"),
  ]

  rm = ReplayManager()
  _, sequence = rm.scan_workflow_events(_workflow_ctx(events))

  assert sequence == ["steady@1"]
  assert rm.sequence_barrier is not None
  assert rm.sequence_barrier.sequence == ["steady@1"]
  assert rm.sequence_barrier.pending == frozenset()


def test_scan_workflow_events_sequence_reorders_retried_child_after_failed_output() -> (
    None
):
  """A retry after failed output takes the order of its succeeding attempt."""
  events = [
      _child_event("flaky@1", output="stale"),
      _child_event("flaky@1", error_code="ValueError"),
      _child_event("steady@1", output="steady_out"),
      _child_event("flaky@1", output="fresh"),
  ]

  _, sequence = ReplayManager().scan_workflow_events(_workflow_ctx(events))

  assert sequence == ["steady@1", "flaky@1"]


def test_scan_workflow_events_sequence_keeps_error_event_with_transfer() -> (
    None
):
  """An error event that also carries a transfer counts as a completed result."""
  events = [
      _child_event(
          "router@1",
          error_code="MAX_TOKENS",
          actions=EventActions(transfer_to_agent="agent_b"),
      ),
      _child_event("steady@1", output="steady_out"),
  ]

  recovered, sequence = ReplayManager().scan_workflow_events(
      _workflow_ctx(events)
  )

  assert recovered["router@1"].error_code is None
  assert recovered["router@1"].transfer_to_agent == "agent_b"
  assert sequence == ["router@1", "steady@1"]


def _user_reply(
    fc_id: str,
    invocation_id: str = "inv-1",
    branch: str | None = None,
    *,
    result: Any = None,
    name: str = "adk_request_input",
) -> Event:
  response = {"r": 1} if result is None else {"result": result}
  return Event(
      author="user",
      invocation_id=invocation_id,
      branch=branch,
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name=name, id=fc_id, response=response
                  )
              )
          ],
      ),
  )


def _node_ev(path, invocation_id, output=None, interrupt_ids=None):
  return Event(
      author="node",
      invocation_id=invocation_id,
      output=output,
      node_info=NodeInfo(path=path),
      long_running_tool_ids=interrupt_ids,
  )


def _prompt(invocation_id):
  return Event(
      author="user",
      invocation_id=invocation_id,
      content=types.Content(role="user", parts=[types.Part(text="hi")]),
  )


def _multi_invocation_history():
  """Interleaved invocations with nested paths, replies, branches and a rewind."""
  return [
      _prompt("inv-a"),
      _node_ev("wf@1/a@1", "inv-a", output="a"),
      _node_ev("wf@1/a@1/x@1", "inv-a", output="x"),
      _node_ev("wf@1/ask@1", "inv-a", interrupt_ids=["fc-a"]),
      _prompt("inv-b"),
      _node_ev("wf@1/a@1", "inv-b", output="a2"),
      _node_ev("wf@1/br@1/child@1", "inv-b", interrupt_ids=["fc-10"]),
      _node_ev("wf@1/aborted@1", "inv-b", interrupt_ids=["fc-abort"]),
      _node_ev("other@1/c@1", "inv-b", output="c"),
      _node_ev("wf@1/a@1", "", output="orphan"),
      _user_reply("fc-a", "inv-a"),
      _node_ev("wf@1/ask@1", "inv-a", output="answered"),
      _user_reply("resp-1", "inv-b", branch="wf@1.child@fc-10"),
      Event(
          author="node",
          invocation_id="inv-b",
          error_code="INVOCATION_ABORTED",
          content=types.Content(
              role="user",
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name="adk_request_input",
                          id="fc-abort",
                          response={"error": "aborted"},
                      )
                  )
              ],
          ),
      ),
      _prompt("inv-c"),
      _user_reply("fc-a", "inv-c"),
      _node_ev("wf@1/a@1/x@1/y@1", "inv-c", output="y"),
      Event(
          author="user",
          invocation_id="inv-d",
          actions=EventActions(rewind_before_invocation_id="inv-c"),
      ),
      _prompt("inv-d"),
      _node_ev("wf@1/a@1", "inv-d", output="after rewind"),
  ]


def test_growing_a_session_matches_indexing_it_from_scratch():
  """Each query matches what a manager built on the same prefix returns.

  The session grows under a live run, so the index is extended in place. Every
  append must leave it saying what a rebuild would say, for every invocation.
  """
  history = _multi_invocation_history()
  invocations = ["inv-a", "inv-b", "inv-c", "inv-d", "inv-missing"]
  paths = [
      "",
      "wf@1",
      "wf@1/a@1",
      "wf@1/a@1/x@1",
      "wf@1/a@1/x@1/y@1",
      "wf@1/ask@1",
      "wf@1/aborted@1",
      "wf@1/br@1",
      "wf@1/br@1/child@1",
      "other@1",
      "other@1/c@1",
      "missing@1/z@1",
  ]

  def ids(events):
    return [id(e) for e in events or []]

  growing = []
  incremental = {
      inv: (ReplayManager(), _ctx_over(growing, inv)) for inv in invocations
  }
  for event in history:
    growing.append(event)
    for inv in invocations:
      mgr, ctx = incremental[inv]
      rebuilt = ReplayManager()
      rebuilt_ctx = _ctx_over(list(growing), inv)

      for path in paths:
        assert ids(mgr.get_events_for_rehydration(ctx, path)) == ids(
            rebuilt.get_events_for_rehydration(rebuilt_ctx, path)
        )
      assert ids(mgr.indexed_invocation_events(ctx)) == ids(
          rebuilt.indexed_invocation_events(rebuilt_ctx)
      )


def test_a_reply_routes_to_an_interrupt_from_an_earlier_invocation():
  """Indexing one invocation still files its replies under the asker's parent.

  Interrupt ownership is the one thing read across invocations: the call a
  reply answers was raised by an earlier turn, so it is never among the
  indexed invocation's own events.
  """
  asked = _node_ev("wf@1/ask@1", "inv-a", interrupt_ids=["fc-a"])
  elsewhere = _node_ev("other@1/c@1", "inv-b", output="c")
  reply = _user_reply("fc-a", "inv-b")
  mgr = ReplayManager()
  ctx = _ctx_over([asked, elsewhere, reply], "inv-b")

  # Unrouted, the reply would land under root and the query would fall back to
  # every event of the invocation.
  assert [id(e) for e in mgr.get_events_for_rehydration(ctx, "wf@1/ask@1")] == [
      id(reply)
  ]


def _earlier_turns(count):
  return [
      _node_ev(f"wf@1/step{i}@1", f"turn-{t}", output=i)
      for t in range(count)
      for i in range(3)
  ]


def test_workflow_scans_read_only_the_current_invocation():
  """Scans at workflow start skip earlier invocations' events entirely."""
  current = _node_ev("wf@1/step0@1", "inv-1", output="now")
  ctx = _ctx_over(_earlier_turns(20) + [current])
  ctx.node_path = "wf@1"
  mgr = ReplayManager()
  scanned = []

  def _record_reconstruct(*, events, **kwargs):
    scanned.extend(events)
    return _rehydration_utils._reconstruct_node_states(events=events, **kwargs)

  real_scan_sequence = ReplayManager._scan_sequence

  def _record_scan_sequence(self, events, *args, **kwargs):
    scanned.extend(events)
    return real_scan_sequence(self, events, *args, **kwargs)

  with (
      mock.patch.object(
          _replay_manager,
          "_reconstruct_node_states",
          side_effect=_record_reconstruct,
      ),
      mock.patch.object(ReplayManager, "_scan_sequence", _record_scan_sequence),
  ):
    recovered, sequence = mgr.scan_workflow_events(ctx)
    ReplayManager().prepare_parent_sequence_barrier(ctx, "wf@1")

  assert [id(e) for e in scanned] == [id(current)] * 3
  assert recovered["step0@1"].output == "now"
  assert sequence == ["step0@1"]


def test_abort_seal_rehydrates_static_and_dynamic_children() -> None:
  """Pathless abort seals reach child rehydration scans and drop sequence."""
  partial_out = Event(
      author="asker",
      invocation_id="inv-1",
      output="partial",
      node_info=NodeInfo(path="wf@1/asker@1", run_id="1"),
  )
  interrupt_ev = Event(
      author="asker",
      invocation_id="inv-1",
      node_info=NodeInfo(path="wf@1/asker@1", run_id="1"),
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name="adk_request_input",
                      id="int-1",
                  )
              )
          ]
      ),
      long_running_tool_ids={"int-1"},
  )
  sibling_ev = Event(
      author="sibling",
      invocation_id="inv-1",
      output="sibling_out",
      node_info=NodeInfo(path="wf@1/sibling@1", run_id="1"),
  )
  peer_ev = Event(
      author="peer",
      invocation_id="inv-1",
      output="peer_out",
      node_info=NodeInfo(path="wf@1/other_branch@1/peer@1", run_id="1"),
  )
  history = [partial_out, interrupt_ev, sibling_ev, peer_ev]
  seals = build_abort_events(
      history,
      invocation_id="inv-1",
      root_agent_name="wf",
      branch=None,
  )
  assert len(seals) == 1
  [abort_seal] = seals
  assert not abort_seal.node_info.path

  ctx = _workflow_ctx(history + seals)
  mgr = ReplayManager()
  recovered, sequence = mgr.scan_workflow_events(ctx)

  assert recovered["asker@1"].interrupt_ids == set()
  assert recovered["asker@1"].output is None
  assert recovered["asker@1"].error_code == "INVOCATION_ABORTED"
  assert recovered["sibling@1"].output == "sibling_out"
  assert sequence == ["sibling@1"]

  asker_events = mgr.get_events_for_rehydration(ctx, "wf@1/asker@1")
  assert any(e is abort_seal for e in asker_events)
  peer_events = mgr.get_events_for_rehydration(
      ctx, "wf@1/other_branch@1/peer@1"
  )
  assert all(e is not abort_seal for e in peer_events)


@pytest.mark.parametrize(
    ("events", "owner_key", "expected_interrupts", "expected_sequence"),
    [
        pytest.param(
            [
                Event(
                    author="node_a",
                    invocation_id="inv-1",
                    output="partial work",
                    node_info=NodeInfo(path="wf@1/node_a@1", run_id="1"),
                ),
                Event(
                    author="node_a",
                    invocation_id="inv-1",
                    node_info=NodeInfo(path="wf@1/node_a@1", run_id="1"),
                    content=types.Content(
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="adk_request_input",
                                    id="int-a",
                                )
                            )
                        ]
                    ),
                    long_running_tool_ids={"int-a"},
                ),
                Event(
                    author="node_a",
                    invocation_id="inv-1",
                    node_info=NodeInfo(path="wf@1/node_a@1", run_id="1"),
                    error_code="RuntimeError",
                    error_message="boom",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id="int-a",
                                    name="adk_request_input",
                                    response={"error": "boom"},
                                )
                            )
                        ],
                    ),
                ),
                Event(
                    author="sibling",
                    invocation_id="inv-1",
                    output="sibling_out",
                    node_info=NodeInfo(path="wf@1/sibling@1", run_id="1"),
                ),
            ],
            "node_a@1",
            set(),
            ["sibling@1"],
            id="direct_seal_after_partial_output",
        ),
        pytest.param(
            [
                Event(
                    author="ask_0",
                    invocation_id="inv-1",
                    node_info=NodeInfo(
                        path="wf@1/worker@1/sub_0@1", run_id="1"
                    ),
                    content=types.Content(
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="adk_request_input",
                                    id="sub-0",
                                )
                            )
                        ]
                    ),
                    long_running_tool_ids={"sub-0"},
                ),
                Event(
                    author="ask_1",
                    invocation_id="inv-1",
                    node_info=NodeInfo(
                        path="wf@1/worker@1/sub_1@1", run_id="1"
                    ),
                    content=types.Content(
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="adk_request_input",
                                    id="sub-1",
                                )
                            )
                        ]
                    ),
                    long_running_tool_ids={"sub-1"},
                ),
                Event(
                    author="ask_0",
                    invocation_id="inv-1",
                    node_info=NodeInfo(
                        path="wf@1/worker@1/sub_0@1", run_id="1"
                    ),
                    error_code="RuntimeError",
                    error_message="sub_0 crashed",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id="sub-0",
                                    name="adk_request_input",
                                    response={"error": "sub_0 crashed"},
                                )
                            )
                        ],
                    ),
                ),
            ],
            "worker@1",
            {"sub-1"},
            ["worker@1"],
            id="nested_sub_branch_partial_seal",
        ),
        pytest.param(
            [
                Event(
                    author="ask_0",
                    invocation_id="inv-1",
                    node_info=NodeInfo(
                        path="wf@1/worker@1/sub_0@1", run_id="1"
                    ),
                    content=types.Content(
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="adk_request_input",
                                    id="sub-0",
                                )
                            )
                        ]
                    ),
                    long_running_tool_ids={"sub-0"},
                ),
                Event(
                    author="ask_1",
                    invocation_id="inv-1",
                    node_info=NodeInfo(
                        path="wf@1/worker@1/sub_1@1", run_id="1"
                    ),
                    content=types.Content(
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="adk_request_input",
                                    id="sub-1",
                                )
                            )
                        ]
                    ),
                    long_running_tool_ids={"sub-1"},
                ),
                Event(
                    author="ask_0",
                    invocation_id="inv-1",
                    node_info=NodeInfo(
                        path="wf@1/worker@1/sub_0@1", run_id="1"
                    ),
                    error_code="RuntimeError",
                    error_message="sub_0 crashed",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id="sub-0",
                                    name="adk_request_input",
                                    response={"error": "sub_0 crashed"},
                                )
                            )
                        ],
                    ),
                ),
                Event(
                    author="ask_1",
                    invocation_id="inv-1",
                    node_info=NodeInfo(
                        path="wf@1/worker@1/sub_1@1", run_id="1"
                    ),
                    error_code="RuntimeError",
                    error_message="sub_1 crashed",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id="sub-1",
                                    name="adk_request_input",
                                    response={"error": "sub_1 crashed"},
                                )
                            )
                        ],
                    ),
                ),
            ],
            "worker@1",
            set(),
            [],
            id="nested_sub_branch_all_sealed",
        ),
    ],
)
def test_error_function_response_seal_updates_sequence(
    events: list[Event],
    owner_key: str,
    expected_interrupts: set[str],
    expected_sequence: list[str],
) -> None:
  """Path-scoped error seals drop segments once all pauses close."""
  ctx = _workflow_ctx(events)
  mgr = ReplayManager()
  recovered, sequence = mgr.scan_workflow_events(ctx)

  assert recovered[owner_key].interrupt_ids == expected_interrupts
  assert sequence == expected_sequence


def _scan_wf(
    events: list[Event],
) -> tuple[dict[str, _rehydration_utils.ChildScanState], list[str]]:
  return ReplayManager().scan_workflow_events(_workflow_ctx(events))


def _recover(evs: list[Event], path: str) -> _rehydration_utils.ChildScanState:
  return _rehydration_utils._reconstruct_node_states(evs, path, "inv-1")[path]


def _req_input_ev(
    path: str, fid: str, *, schema: Any = None, inv: str = "inv-1"
) -> Event:
  ev = _workflow_hitl_utils.create_request_input_event(
      RequestInput(interrupt_id=fid, response_schema=schema)
  )
  ev.node_info, ev.invocation_id = NodeInfo(path=path, run_id="1"), inv
  return ev


def _seal_ev(
    fid: str, code: str, *, by: str = "node", path: str = "", inv: str = "inv-1"
) -> Event:
  fr = _workflow_hitl_utils.create_request_input_response(fid, {"error": code})
  return Event(
      author=by,
      invocation_id=inv,
      error_code=code,
      node_info=NodeInfo(path=path),
      content=types.UserContent(fr),
  )


_REPLIES_TO_X = [_user_reply("x"), _user_reply("sub", branch="wf@1.ask@x")]


@pytest.mark.parametrize("seal_path", ["", "wf@1/a@1/task@1", "wf@1/a@1"])
def test_user_authored_error_seal_is_not_indexed_in_root_prompts(
    seal_path: str,
) -> None:
  """A user-authored seal reaches the emitter but not unrelated peers."""
  path = "wf@1/a@1/task@1"
  req = _req_input_ev(path, "x")
  seal = _seal_ev("x", "RuntimeError", by="user", path=seal_path)
  peer = _child_event("b@1/peer@1", output="done")
  root = _req_input_ev("wf@1", "root")
  abort = _seal_ev("root", "RuntimeError", by="user", path="wf@1")
  ctx = _workflow_ctx([root, abort, req, seal, peer, *_REPLIES_TO_X])
  rehydrate = ReplayManager().get_events_for_rehydration

  events = rehydrate(ctx, path)

  assert rehydrate(ctx, peer.node_info.path) == [peer]
  assert events == [req, seal]
  assert _recover(events, path).error_code == "RuntimeError"


@pytest.mark.parametrize("emitter", ["ask@1", "ask@1/nested@1"])
@pytest.mark.parametrize(
    "path, remaining, pending",
    [
        ("wf@1/ask@1", set(), []),
        ("wf@1", set(), []),
        ("", set(), []),
        ("wf@1", {"y"}, ["ask@1"]),
        ("", {"y"}, ["ask@1"]),
    ],
)
def test_user_seal_discards_interim_result(
    emitter: str, path: str, remaining: set[str], pending: list[str]
) -> None:
  """A sealed child loses its result but keeps its slot if still waiting."""
  actions = EventActions(route="next", transfer_to_agent="peer")
  ctx = _workflow_ctx([
      _child_event(emitter, long_running_tool_ids={"x"} | remaining),
      _child_event("ask@1", output="interim", actions=actions),
      _child_event("other@1/leaf@1", output="nested"),
      _child_event("sib@1", output="sib_out"),
      _seal_ev("x", "RuntimeError", by="user", path=path),
  ])
  mgr = ReplayManager()

  recovered, sequence = mgr.scan_workflow_events(ctx)
  dynamic = ReplayManager().prepare_parent_sequence_barrier(ctx, "wf@1")
  st = recovered["ask@1"]

  assert dynamic.sequence == sequence == [*pending, "sib@1"]
  assert mgr.sequence_barrier is not None
  assert dynamic.pending == mgr.sequence_barrier.pending == set(pending)
  assert st.interrupt_ids == remaining
  assert not st.resolved_ids and not st.finished_after_resume
  assert (st.resolved_responses, st.error_code) == ({}, "RuntimeError")
  assert st.output is st.route is st.transfer_to_agent is None


@pytest.mark.parametrize("reply", _REPLIES_TO_X)
def test_ambiguous_reply_is_not_routed(reply: Event) -> None:
  """Reject ambiguous replies without poisoning the index for a retry."""
  p = "wf@1/a@1/ask@1"
  a, b = _req_input_ev(p, "x"), _req_input_ev("wf@1/b@1/ask@1", "x")
  peer = _child_event("other@1/peer@1", output="done")
  rehyd = ReplayManager().get_events_for_rehydration
  rehyd(_workflow_ctx([a]), p)
  with pytest.raises(WorkflowDataError, match="Ambiguous interrupt id"):
    rehyd(_workflow_ctx([a, b, reply]), p)
  # A pathless emission isn't a second waiting workflow node.
  corrected = _workflow_ctx([a, _req_input_ev("", "x"), peer, reply])
  assert rehyd(corrected, p) == [a, reply]
  assert rehyd(corrected, peer.node_info.path) == [peer]


def test_shared_abort_reaches_both_parents_once() -> None:
  """An abort reaches each waiting parent once, but no unrelated peer."""
  seal = _seal_ev("shared", "INVOCATION_ABORTED")
  a = _child_event("a@1/ask@1", long_running_tool_ids={"shared"})
  b = _child_event("b@1/ask@1", long_running_tool_ids={"shared"})
  other = _child_event("other@1/peer@1", output="done")
  ctx, mgr = _workflow_ctx([a, b, other, seal]), ReplayManager()
  states, sequence = mgr.scan_workflow_events(ctx)
  left, right = states["a@1"], states["b@1"]
  assert not sequence and not left.interrupt_ids and not right.interrupt_ids
  assert left.error_code == right.error_code == "INVOCATION_ABORTED"
  rehyd = mgr.get_events_for_rehydration
  assert rehyd(ctx, a.node_info.path) == [a, seal]
  assert rehyd(ctx, b.node_info.path) == [b, seal]
  assert rehyd(ctx, other.node_info.path) == [other]
  assert rehyd(ctx, "wf@1/a@1") == [a, b, other, seal]


@pytest.mark.parametrize(
    "path", ["wf@1/worker@1/item_0@1", "wf@1/worker@1/item_0@1/ask@1"]
)
def test_sibling_seal_keeps_other_item_in_sequence(path: str) -> None:
  """A sibling seal preserves the other item's wait and response schema."""
  events = [
      _req_input_ev("wf@1/worker@1/item_1@1", "zip", schema=str),
      _req_input_ev(path, "zip", schema=int),
      _seal_ev("zip", "RuntimeError", path="wf@1/worker@1/item_0@1"),
      _user_reply("zip", result="94103"),
  ]
  worker = _workflow_ctx(events, path="wf@1/worker@1")

  grouped, sequence = _scan_wf(events)
  items, order = ReplayManager().scan_workflow_events(worker)
  group = grouped["worker@1"]
  live, sealed = items["item_1@1"], items["item_0@1"]

  assert sequence == ["worker@1"] and order == ["item_1@1"]
  assert group.interrupt_ids == group.resolved_ids == {"zip"}
  assert live.interrupt_ids == live.resolved_ids == {"zip"}
  assert group.resolved_responses == live.resolved_responses == {"zip": "94103"}
  assert (sealed.interrupt_ids, sealed.resolved_responses) == (set(), {})


@pytest.mark.parametrize("reply", _REPLIES_TO_X)
def test_turn_one_reply_lets_turn_two_seal_clear_sequence(reply: Event) -> None:
  """A new wait can be sealed even if the previous one was answered."""
  recovered, sequence = _scan_wf([
      _req_input_ev("wf@1/worker@1/item_0@1", "x"),
      reply,
      _req_input_ev("wf@1/worker@1/item_1@1", "x"),
      _seal_ev("x", "RuntimeError", path="wf@1/worker@1/item_1@1"),
  ])
  assert not recovered["worker@1"].interrupt_ids and not sequence


@pytest.mark.parametrize("reply", _REPLIES_TO_X)
def test_answered_call_descendant_seal_keeps_sequence(reply: Event) -> None:
  """A descendant seal leaves an answered call in replay order."""
  recovered, sequence = _scan_wf([
      _req_input_ev("wf@1/worker@1/item_0@1", "x"),
      _child_event("sibling@1", output="sibling_out"),
      reply,
      _seal_ev("x", "SCOPE_ABORTED", path="wf@1/worker@1/item_0@1"),
  ])
  st = recovered["worker@1"]
  assert st.interrupt_ids == st.resolved_ids == {"x"}
  assert st.resolved_responses == {"x": {"r": 1}}
  assert sequence == ["worker@1", "sibling@1"]


@pytest.mark.parametrize(
    ("close", "expected"),
    [
        (_user_reply("x", result="123"), {"x": 123}),
        (_user_reply("sub", branch="wf@1.task@x", result="ok"), {"x": "ok"}),
        (_seal_ev("x", "RuntimeError", path="wf@1/a@1/ask@1"), {}),
        (_seal_ev("x", "INVOCATION_ABORTED"), {}),
        (_user_reply("x", "inv-0"), {}),
    ],
    ids=["direct", "branch", "stamped", "pathless", "prior_inv"],
)
def test_reuse_releases_previous_parent_and_schema(
    close: Event, expected: dict[str, Any]
) -> None:
  """A reused ID routes to the new parent without the old schema."""
  a, b = "wf@1/a@1/ask@1", "wf@1/b@1/ask@1"
  first = _req_input_ev(a, "x", schema=int, inv=close.invocation_id)
  keep = _child_event("a@1/keep@1", output="done")
  reply = _user_reply("x", result="hello")
  ctx = _workflow_ctx([first, close, keep, _req_input_ev(b, "x"), reply])
  mgr = ReplayManager()
  states, _ = mgr.scan_workflow_events(ctx)
  assert states["a@1"].resolved_responses == expected
  assert states["b@1"].resolved_responses == {"x": "hello"}
  assert reply not in mgr.get_events_for_rehydration(ctx, a)
  assert reply in mgr.get_events_for_rehydration(ctx, b)


@pytest.mark.parametrize("parts, retries", [(2, 0), (1, 1)])
def test_repeated_sub_branch_reply_does_not_close_outer_interrupt(
    parts: int, retries: int
) -> None:
  """Repeating a nested reply leaves the outer call open for a seal."""
  reply = _user_reply("int-2", branch="wf@1.sub@int-1", result="inner")
  reply.content.parts *= parts
  repeats = [reply.model_copy(deep=True)] * retries
  recovered, sequence = _scan_wf([
      _req_input_ev("wf@1/node_a@1/x@1", "int-1"),
      _req_input_ev("wf@1/node_a@1/x@1/sub@1", "int-2"),
      reply,
      *repeats,
      _seal_ev("int-1", "RuntimeError", path="wf@1/node_a@1/x@1"),
  ])
  assert recovered["node_a@1"].resolved_responses == {"int-2": "inner"}
  assert not sequence


def _done_fr(delegated: bool = False, **kw: Any) -> Event:
  if delegated:
    info = NodeInfo(path="wf@1/a@1/b", output_for=["wf@1/a@1"])
    return Event(node_info=info, invocation_id="inv-1", **kw)
  return _child_event("a@1", content=_user_reply("f").content, **kw)


@pytest.mark.parametrize("first_id", ["x", "sub"])
@pytest.mark.parametrize(
    "done, finished, out",
    [
        (_child_event("a@1", output="done"), True, "done"),
        (_done_fr(output="done"), False, "done"),
        (_done_fr(actions=EventActions(route="next")), False, None),
        (_done_fr(actions=EventActions(transfer_to_agent="b")), False, None),
        (_done_fr(delegated=True, output="done"), False, "done"),
    ],
)
def test_late_replies_preserve_completed_request(
    first_id: str, done: Event, finished: bool, out: str | None
) -> None:
  """Results without a final flag still complete a node."""
  stale = _user_reply("other", branch="wf@1.sub@x", result="not-an-int")
  peer = _child_event("b@1/peer@1", output="sib")
  ctx = _workflow_ctx([
      _req_input_ev("wf@1/a@1", "x", schema=int),
      _user_reply(first_id, branch="wf@1.sub@x", result="42"),
      done,
      _user_reply("x", result="99"),
      stale,
      peer,
  ])
  mgr = ReplayManager()
  st = mgr.scan_workflow_events(ctx)[0]["a@1"]
  assert (st.resolved_responses, st.output) == ({"x": 42}, out)
  assert st.finished_after_resume == finished
  assert stale not in mgr.get_events_for_rehydration(ctx, "wf@1/a@1")
  assert mgr.get_events_for_rehydration(ctx, peer.node_info.path) == [peer]


@pytest.mark.parametrize("action_field", ["route", "transfer_to_agent"])
def test_pre_pause_action_allows_reply_update(action_field: str) -> None:
  """Actions before a pause do not make the first reply final."""
  pre = _child_event("a@1", actions=EventActions(**{action_field: "next"}))
  ev = [pre, _req_input_ev("wf@1/a@1", "x"), _user_reply("x", result="a")]
  st = _scan_wf([*ev, _user_reply("x", result="b")])[0]["a@1"]
  assert st.resolved_responses == {"x": "b"}
  assert getattr(st, action_field) == "next"


def test_abort_seal_routes_and_clears_branch_answered_interrupt() -> None:
  """An abort invalidates interim output but keeps the branch response."""
  history = [
      _req_input_ev("wf@1/sub@1/node_a@1", "outer"),
      _user_reply("inner", branch="wf@1.sub@outer", result="progress"),
      _child_event("sub@1", output="interim"),
      _child_event("sibling@1", output="sib_out"),
      _child_event("other@1/peer@1", output="peer_out"),
  ]
  [seal] = build_abort_events(
      history, invocation_id="inv-1", root_agent_name="wf", branch=None
  )
  ctx, mgr = _workflow_ctx([*history, seal]), ReplayManager()
  recovered, sequence = mgr.scan_workflow_events(ctx)
  sub = recovered["sub@1"]
  assert not seal.node_info.path and not sub.finished_after_resume
  assert (sub.interrupt_ids, sub.output) == (set(), None)
  assert sub.error_code == "INVOCATION_ABORTED"
  assert sub.resolved_responses == {"outer": "progress"}
  assert (recovered["sibling@1"].output, sequence) == ("sib_out", ["sibling@1"])
  assert seal in mgr.get_events_for_rehydration(ctx, "wf@1/sub@1/node_a@1")
  assert seal not in mgr.get_events_for_rehydration(ctx, "wf@1/other@1/peer@1")


def test_direct_reply_clears_branch_answered_abort_seal_routing() -> None:
  """After a direct answer an abort cannot undo the completed result."""
  seal = _seal_ev("outer", "INVOCATION_ABORTED", by="wf")
  ctx = _workflow_ctx([
      _node_ev("wf@1/sub@1/node_a@1", "inv-1", interrupt_ids=["outer"]),
      _user_reply("inner_1", branch="wf@1.sub_tool@outer"),
      _user_reply("outer", result="final"),
      _child_event("sub@1", output="done"),
      seal,
  ])
  mgr = ReplayManager()
  recovered, sequence = mgr.scan_workflow_events(ctx)
  sub = recovered["sub@1"]
  assert (sub.interrupt_ids, sub.output) == ({"outer"}, "done")
  assert (sub.finished_after_resume, sub.error_code) == (True, None)
  assert (sub.resolved_responses, sequence) == ({"outer": "final"}, ["sub@1"])
  assert seal not in mgr.get_events_for_rehydration(ctx, "wf@1/sub@1/node_a@1")


@pytest.mark.parametrize(
    "answer_id, path, later",
    [
        ("x", "", _user_reply("x")),
        ("x", "", _user_reply("sub", branch="other.a@x")),
        ("x", "wf@1", _user_reply("x")),
        ("sub", "", _seal_ev("x", "INVOCATION_ABORTED")),
    ],
    ids=["pathless_direct", "pathless_branch", "root", "abort"],
)
def test_reemit_keeps_result(answer_id: str, path: str, later: Event) -> None:
  """Reissuing an ID elsewhere leaves the completed result intact."""
  ask, prompt = "wf@1/ask@1", _prompt("inv-1")
  ctx = _workflow_ctx([
      _child_event("ask@1", long_running_tool_ids={"x"}),
      _user_reply(answer_id, branch="wf@1.a@x", result="ok"),
      _child_event("ask@1", output="done"),
      _node_ev(path, "inv-1", interrupt_ids=["x"]),
      later,
      prompt,
  ])
  mgr = ReplayManager()
  states, sequence = mgr.scan_workflow_events(ctx)
  events = mgr.get_events_for_rehydration(ctx, ask)
  dynamic = _recover(events, ask)
  state = states["ask@1"]
  assert later not in events and prompt in events
  assert state.output == dynamic.output == "done"
  assert state.finished_after_resume and dynamic.finished_after_resume
  assert state.resolved_responses == dynamic.resolved_responses == {"x": "ok"}
  assert state.error_code is None and sequence == ["ask@1"]


@pytest.mark.parametrize("path", ["", "other@1/ask@1"])
def test_batched_reply_ignores_reissued_id(path: str) -> None:
  """A batch can answer a live wait without changing an older result."""
  reply = _user_reply("x", result="other")
  reply.content.parts.extend(_user_reply("y", result="live").content.parts)
  states, _ = _scan_wf([
      _child_event("a@1", long_running_tool_ids={"x"}),
      _user_reply("x", result="first"),
      _child_event("a@1", output="done"),
      _req_input_ev(path, "x"),
      _req_input_ev("wf@1/b@1", "y"),
      reply,
  ])
  assert states["a@1"].output == "done"
  assert states["a@1"].resolved_responses == {"x": "first"}
  assert states["b@1"].resolved_responses == {"y": "live"}


def test_final_tool_reply_supersedes_progress() -> None:
  """A final tool update replaces progress even after an interim result."""
  call = types.FunctionCall(id="x", name="job", args={})
  content = types.ModelContent(types.Part(function_call=call))
  states, _ = _scan_wf([
      _child_event("job@1", long_running_tool_ids={"x"}, content=content),
      _user_reply("x", name="job", result="running"),
      _child_event("job@1", output="interim"),
      _user_reply("x", name="job", result="done"),
  ])
  st = states["job@1"]
  assert st.resolved_responses == {"x": "done"}
  assert st.output is None and not st.finished_after_resume


@pytest.mark.parametrize("prefix", ["wf_auth", "wf_tool_confirmation"])
def test_only_path_owner_receives_updates(prefix: str) -> None:
  """Updates reach the owning request until its node completes."""
  owner, peer = "wf@1/a@1/tool@1", "wf@1/b@1/peer@1"
  fid = f"{prefix}:{owner}"
  first, final = _user_reply(fid, result="a"), _user_reply(fid, result="b")
  claim, retry = _req_input_ev(peer, fid), _req_input_ev(peer, fid)
  emit = _node_ev(owner, "inv-1", interrupt_ids=[fid])
  late = _user_reply(fid, result="late")
  done = _child_event("a@1", output="done")
  part1 = [claim, emit, first, retry]
  ctx = _workflow_ctx([*part1, _req_input_ev("", fid), final, done, late])
  mgr = ReplayManager()
  states, sequence = mgr.scan_workflow_events(ctx)
  peer_ev = mgr.get_events_for_rehydration(ctx, peer)
  owner_ev = mgr.get_events_for_rehydration(ctx, owner)
  dynamic = _recover(peer_ev, peer)
  assert owner_ev == [emit, first, final, late] and peer_ev == [claim, retry]
  assert sequence == ["a@1"] and states["a@1"].output == "done"
  assert states["a@1"].resolved_responses == {fid: "b"}
  other = states["b@1"]
  assert not other.interrupt_ids and not other.resolved_ids
  assert not other.resolved_responses
  assert not (dynamic.interrupt_ids or dynamic.resolved_responses)


@pytest.mark.parametrize(
    "invocation, expected", [("inv-1", {"x": 42}), ("inv-0", {})]
)
def test_branch_match_skips_answered_parent(
    invocation: str, expected: dict[str, int]
) -> None:
  """A branch reply bypasses a parent that already has its answer."""
  ask_path, sib_path = "wf@1/a@1/ask@1", "wf@1/b@1/sub@1"
  reply = _user_reply("other", branch="wf@1.sib@x.sub@y", result="not-an-int")
  ctx = _workflow_ctx([
      _req_input_ev(ask_path, "x", schema=int, inv=invocation),
      _user_reply("x", invocation, result="42"),
      _child_event("a@1/ask@1", output="done"),
      _child_event("a@1", output="done"),
      _req_input_ev(sib_path, "y"),
      reply,
  ])
  mgr = ReplayManager()
  recovered, _ = mgr.scan_workflow_events(ctx)
  ask_ev = mgr.get_events_for_rehydration(ctx, ask_path)
  ask_dyn = _recover(ask_ev, ask_path)
  assert reply in mgr.get_events_for_rehydration(ctx, sib_path)
  assert reply not in ask_ev
  assert recovered["b@1"].resolved_responses == {"y": "not-an-int"}
  st = recovered["a@1"]
  assert st.output == ask_dyn.output == "done"
  assert st.finished_after_resume and ask_dyn.finished_after_resume
  assert st.resolved_responses == ask_dyn.resolved_responses == expected


_OTHER_REEMIT = _node_ev("wf@1/b", "inv-2", interrupt_ids=["x"])


@pytest.mark.parametrize(
    "other",
    [
        [_OTHER_REEMIT],
        [_OTHER_REEMIT, _user_reply("x", "inv-2")],
        [_OTHER_REEMIT, _seal_ev("x", "INVOCATION_ABORTED", inv="inv-2")],
        [_seal_ev("x", "INVOCATION_ABORTED", inv="inv-2")],
    ],
    ids=["reemit", "answered", "reemit_aborted", "aborted"],
)
@pytest.mark.parametrize("reply", _REPLIES_TO_X)
def test_other_invocation_does_not_overwrite_or_seal_open_wait(
    other: list[Event], reply: Event
) -> None:
  """Events in another invocation cannot steal or close the open wait."""
  ask = _req_input_ev("wf@1/a@1/ask@1", "x")
  peer = _child_event("other@1/peer@1", output="done")
  ctx, mgr = _workflow_ctx([ask, peer, *other, reply]), ReplayManager()
  assert mgr.get_events_for_rehydration(ctx, ask.node_info.path) == [ask, reply]
  assert mgr.get_events_for_rehydration(ctx, peer.node_info.path) == [peer]


@pytest.mark.parametrize(
    "node_path, expected",
    [
        ("wf@1", True),
        ("wf@1/child@1", True),
        ("wf@1/child@1/leaf@1", True),
        ("wf@1/child@2", False),
        ("wf@1/chi", False),
        ("wf@1/other@1", False),
    ],
)
def test_has_node_events_matches_the_path_and_its_ancestors(
    node_path, expected
):
  """A node has events when one is recorded at its path or below it."""
  session_events = [
      Event(
          author="node",
          node_info=NodeInfo(path="wf@1/child@1/leaf@1"),
          invocation_id="inv-1",
      ),
      Event(
          author="node",
          node_info=NodeInfo(path="wf@1/other@1"),
          invocation_id="inv-2",
      ),
  ]
  ctx = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session.events = session_events
  mgr = ReplayManager()

  assert mgr.has_node_events(ctx, node_path) is expected


def test_has_node_events_sees_events_appended_after_indexing():
  """The recorded paths are extended as the session grows."""
  session_events = [
      Event(
          author="node",
          node_info=NodeInfo(path="wf@1/child@1"),
          invocation_id="inv-1",
      )
  ]
  ctx = MagicMock()
  ctx._invocation_context.invocation_id = "inv-1"
  ctx._invocation_context.session.events = session_events
  mgr = ReplayManager()
  assert not mgr.has_node_events(ctx, "wf@1/child@2")

  session_events.append(
      Event(
          author="node",
          node_info=NodeInfo(path="wf@1/child@2"),
          invocation_id="inv-1",
      )
  )

  assert mgr.has_node_events(ctx, "wf@1/child@2")
