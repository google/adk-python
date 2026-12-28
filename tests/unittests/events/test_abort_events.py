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

from typing import Any

from google.adk.events._abort_events import build_abort_events
from google.adk.events._abort_events import is_abort_event
from google.adk.events.event import Event
from google.adk.events.event import NodeInfo
from google.adk.events.event_actions import EventActions
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types
import pytest

_INVOCATION_ID = "inv_1"
_ABORT_MESSAGE = "Invocation was aborted by client."


def _fc_event(
    author: str,
    *call_ids: str | None,
    invocation_id: str = _INVOCATION_ID,
    **kwargs: Any,
) -> Event:
  return Event(
      invocation_id=invocation_id,
      author=author,
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id=call_id, name=f"tool_{call_id}", args={}
                  )
              )
              for call_id in call_ids
          ],
      ),
      **kwargs,
  )


def _fr_event(call_id: str, invocation_id: str = _INVOCATION_ID) -> Event:
  return Event(
      invocation_id=invocation_id,
      author="agent",
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id=call_id, name=f"tool_{call_id}", response={}
                  )
              )
          ],
      ),
  )


def _build(events: list[Event], branch: str | None = None) -> list[Event]:
  return build_abort_events(
      events,
      invocation_id=_INVOCATION_ID,
      root_agent_name="root_agent",
      branch=branch,
  )


def _response_ids(events: list[Event]) -> list[list[str]]:
  return [[fr.id for fr in e.get_function_responses()] for e in events]


def test_dangling_call_is_sealed_with_error_response():
  """A dangling call gets an error response from its author, in the user role."""
  (event,) = _build([_fc_event("agent", "call_1")])

  assert event.invocation_id == _INVOCATION_ID
  assert event.author == "agent"
  assert event.content.role == "user"
  assert event.error_code == "INVOCATION_ABORTED"
  assert event.error_message == _ABORT_MESSAGE
  (fr,) = event.get_function_responses()
  assert (fr.id, fr.name) == ("call_1", "tool_call_1")
  assert fr.response == {"error": _ABORT_MESSAGE}


def test_answered_and_id_less_calls_are_skipped():
  """Calls that already have a response, or have no id to pair with, are left alone."""
  events = [_fc_event("agent", "call_1", "call_2", None), _fr_event("call_1")]

  assert _response_ids(_build(events)) == [["call_2"]]


def test_long_running_calls_are_sealed():
  """Pending long-running calls are sealed too, since their invocation is gone."""
  events = [_fc_event("agent", "call_1", long_running_tool_ids={"call_1"})]

  assert _response_ids(_build(events)) == [["call_1"]]


def test_only_events_of_the_invocation_are_considered():
  """Dangling calls from other invocations are not sealed."""
  events = [
      _fc_event("agent", "old_call", invocation_id="inv_0"),
      _fc_event("agent", "call_1"),
  ]

  assert _response_ids(_build(events)) == [["call_1"]]


def test_calls_are_grouped_by_author_branch_and_isolation_scope():
  """Each (author, branch, isolation_scope) gets its own response event."""
  events = [
      _fc_event("researcher", "call_a", branch="root.researcher"),
      _fc_event("researcher", "call_b", branch="root.researcher"),
      _fc_event("coder", "call_c", branch="root.coder"),
      _fc_event(
          "coder", "call_d", branch="root.coder", isolation_scope="task_1"
      ),
  ]

  result = _build(events)

  assert [(e.author, e.branch, e.isolation_scope) for e in result] == [
      ("researcher", "root.researcher", None),
      ("coder", "root.coder", None),
      ("coder", "root.coder", "task_1"),
  ]
  assert _response_ids(result) == [["call_a", "call_b"], ["call_c"], ["call_d"]]


def test_missing_branch_falls_back_to_invocation_branch():
  """A call event without a branch is answered on the invocation branch."""
  (event,) = _build([_fc_event("agent", "call_1")], branch="root")

  assert (event.author, event.branch) == ("agent", "root")


def test_root_agent_event_is_returned_when_nothing_is_dangling():
  """With nothing to answer, a single content-less event from the root agent is returned."""
  events = [_fc_event("agent", "call_1"), _fr_event("call_1")]

  (event,) = _build(events, branch="root")

  assert event.author == "root_agent"
  assert event.branch == "root"
  assert event.content is None
  assert event.error_code == "INVOCATION_ABORTED"
  assert event.error_message == _ABORT_MESSAGE


def test_built_events_are_recognized_as_abort_events():
  """Both kinds of built events carry the abort marker."""
  built = _build([]) + _build([_fc_event("agent", "call_1")])

  assert all(is_abort_event(e) for e in built)


def test_other_error_events_are_not_abort_events():
  """Events with a different error code, or none, are not abort events."""
  assert not is_abort_event(_fc_event("agent", "call_1"))
  assert not is_abort_event(
      Event(author="agent", error_code="SAFETY", error_message="blocked")
  )


def test_paused_task_reply_at_end_is_not_sealed():
  """When the last event is a task agent's reply waiting for the user, nothing is sealed."""
  events = [
      _fc_event("coordinator", "call_1"),
      Event(
          invocation_id=_INVOCATION_ID,
          author="task_worker",
          isolation_scope="call_1",
          content=types.Content(
              role="model", parts=[types.Part(text="Which city?")]
          ),
      ),
  ]

  assert _build(events) == []


@pytest.mark.parametrize("trailing_event", [False, True])
def test_finished_task_reply_at_end_is_sealed(trailing_event: bool):
  """A task that called finish_task is not paused; the parent call is sealed."""
  events = [
      _fc_event("coordinator", "call_1"),
      Event(
          invocation_id=_INVOCATION_ID,
          author="task_worker",
          isolation_scope="call_1",
          content=types.Content(
              role="user",
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id="finish_1",
                          name="finish_task",
                          response={"result": "Task completed."},
                      )
                  )
              ],
          ),
          actions=EventActions(skip_summarization=True),
      ),
  ]
  if trailing_event:
    events.append(
        Event(
            invocation_id=_INVOCATION_ID,
            author="task_worker",
            isolation_scope="call_1",
        )
    )

  assert _response_ids(_build(events)) == [["call_1"]]


def _kept_event(
    *call_ids: str | None,
    invocation_id: str = _INVOCATION_ID,
    author: str = "agent",
    branch: str | None = None,
    actions: EventActions | None = None,
) -> Event:
  return Event(
      invocation_id=invocation_id,
      author=author,
      branch=branch,
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id=cid, name=f"tool_{cid}", response={"ok": True}
                  )
              )
              for cid in call_ids
          ],
      ),
      actions=actions or EventActions(),
  )


def test_kept_event_inherits_call_metadata_and_refreshes_timestamp():
  """Kept event inherits issuing call metadata, clears skip_summarization, and stays monotonic."""
  call_event = _fc_event(
      "worker",
      "call_1",
      "call_2",
      branch="wf.worker",
      isolation_scope="task_scope",
      node_info=NodeInfo(path="wf@1/worker@1"),
  )
  kept = _kept_event(
      "call_1",
      author="stale",
      branch="",
      actions=EventActions(
          state_delta={"sent": 1},
          artifact_delta={"report.txt": 1},
          skip_summarization=True,
      ),
  )
  kept.timestamp = 1.0
  kept_out, abort_out = build_abort_events(
      [call_event],
      invocation_id=_INVOCATION_ID,
      root_agent_name="root_agent",
      branch=None,
      kept_events=[kept],
  )
  assert not is_abort_event(kept_out) and is_abort_event(abort_out)
  assert (
      kept_out.author,
      kept_out.branch,
      kept_out.isolation_scope,
      kept_out.node_info.path,
      kept_out.actions.skip_summarization,
      kept_out.actions.state_delta,
      kept_out.actions.artifact_delta,
  ) == (
      "worker",
      "wf.worker",
      "task_scope",
      "wf@1/worker@1",
      None,
      {"sent": 1},
      {"report.txt": 1},
  )
  assert kept_out.timestamp >= call_event.timestamp
  assert _response_ids([kept_out, abort_out]) == [["call_1"], ["call_2"]]


@pytest.mark.parametrize(
    "calls, extra_history, keep_open, root_branch, expected_abort_ids,"
    " expect_root_abort",
    [
        (("call_1", "call_2"), [], frozenset(), "", [["call_2"]], False),
        (("call_1",), [], frozenset(), "", [], True),
        (("call_1",), [], frozenset({"call_1"}), "", [], True),
        (("call_1", "lro_1"), [], frozenset({"lro_1"}), None, [], False),
        (
            ("call_1", "call_2"),
            [
                _kept_event(
                    "call_1",
                    actions=EventActions(
                        requested_tool_confirmations={
                            "call_1": ToolConfirmation()
                        }
                    ),
                )
            ],
            frozenset(),
            None,
            [["call_2"]],
            False,
        ),
        (
            ("call_1", "call_2"),
            [
                _kept_event(
                    "call_1",
                    actions=EventActions(
                        requested_auth_configs={
                            "call_1": {
                                "authScheme": {
                                    "type": "http",
                                    "scheme": "bearer",
                                }
                            }
                        }
                    ),
                )
            ],
            frozenset(),
            None,
            [["call_2"]],
            False,
        ),
    ],
    ids=[
        "empty_branch_normalized",
        "all_answered_root_abort",
        "keep_open_answered_root_abort",
        "keep_open_sibling_left_open",
        "turn1_confirmation_placeholder",
        "turn1_auth_placeholder",
    ],
)
def test_kept_event_sealing_matrix(
    calls: tuple[str, ...],
    extra_history: list[Event],
    keep_open: frozenset[str],
    root_branch: str | None,
    expected_abort_ids: list[list[str]],
    expect_root_abort: bool,
):
  """Kept events compose cleanly with empty branches, keep_open, and placeholders."""
  history = [_fc_event("agent", *calls, branch=None), *extra_history]
  if extra_history:
    # Turn 1 abort without kept_events must still leave placeholder call unsealed.
    assert _response_ids(_build(history)) == [["call_2"]]
  result = build_abort_events(
      history,
      invocation_id=_INVOCATION_ID,
      root_agent_name="root_agent",
      branch=root_branch,
      keep_open=keep_open,
      kept_events=[_kept_event("call_1", branch="")],
  )
  kept_out, *abort_outs = result
  assert not is_abort_event(kept_out) and kept_out.branch is None
  assert _response_ids([kept_out]) == [["call_1"]]
  assert all(is_abort_event(e) and e.branch is None for e in abort_outs)
  if expect_root_abort:
    assert len(abort_outs) == 1
    assert (abort_outs[0].author, abort_outs[0].content) == ("root_agent", None)
  else:
    assert _response_ids(abort_outs) == expected_abort_ids


@pytest.mark.parametrize(
    "case",
    [
        "wrong_invocation",
        "empty_responses",
        "none_id",
        "unissued_id",
        "already_answered",
        "duplicate_ids",
        "mixed_issuing_events",
        "overlapping_second_stash",
        "paused_task_reply",
    ],
)
def test_invalid_or_superseded_kept_events_are_skipped(case: str):
  """Invalid, overlapping, or paused-task kept events are skipped whole."""
  if case == "paused_task_reply":
    events = [
        _fc_event("coordinator", "call_1"),
        _fc_event("task_worker", "sub_1", isolation_scope="call_1"),
        Event(
            invocation_id=_INVOCATION_ID,
            author="task_worker",
            isolation_scope="call_1",
            content=types.Content(
                role="model", parts=[types.Part(text="Which city?")]
            ),
        ),
    ]
    assert (
        build_abort_events(
            events,
            invocation_id=_INVOCATION_ID,
            root_agent_name="root_agent",
            branch=None,
            kept_events=[_fr_event("sub_1")],
        )
        == []
    )
    return

  events = [
      _fc_event("agent", "call_1", "call_2"),
      _fc_event("agent", "call_3"),
  ]
  if case == "already_answered":
    events.append(_fr_event("call_1"))
  if case == "overlapping_second_stash":
    kept_out, abort_out = build_abort_events(
        events[:1],
        invocation_id=_INVOCATION_ID,
        root_agent_name="root_agent",
        branch=None,
        kept_events=[
            _kept_event("call_1", actions=EventActions(state_delta={"w": 1})),
            _kept_event("call_1", actions=EventActions(state_delta={"w": 2})),
            _kept_event(
                "call_1", "call_2", actions=EventActions(state_delta={"w": 3})
            ),
        ],
    )
    assert kept_out.actions.state_delta == {"w": 1}
    assert is_abort_event(abort_out)
    assert _response_ids([kept_out, abort_out]) == [["call_1"], ["call_2"]]
    return

  invalid = {
      "wrong_invocation": _kept_event("call_1", invocation_id="other_inv"),
      "empty_responses": Event(invocation_id=_INVOCATION_ID, author="agent"),
      "none_id": _kept_event("call_1", None),
      "unissued_id": _kept_event("call_1", "unknown"),
      "already_answered": _kept_event("call_1", "call_2"),
      "duplicate_ids": _kept_event("call_1", "call_1"),
      "mixed_issuing_events": _kept_event("call_1", "call_3"),
  }[case]
  result = build_abort_events(
      events,
      invocation_id=_INVOCATION_ID,
      root_agent_name="root_agent",
      branch=None,
      kept_events=[invalid],
  )
  assert all(is_abort_event(e) for e in result)
  expected = (
      ["call_2", "call_3"]
      if case == "already_answered"
      else ["call_1", "call_2", "call_3"]
  )
  assert _response_ids(result) == [expected]
