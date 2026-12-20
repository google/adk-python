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

"""Unit tests for _tool_call_rearranger helper module."""

from __future__ import annotations

from typing import Any

from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.event_actions import EventCompaction
from google.adk.flows.llm_flows.tools import _rearranger as _tool_call_rearranger
from google.adk.flows.llm_flows.tools._rearranger import drop_orphaned_function_calls
from google.adk.flows.llm_flows.tools._rearranger import drop_orphaned_function_responses
from google.adk.flows.llm_flows.tools._rearranger import merge_function_response_events
from google.adk.flows.llm_flows.tools._rearranger import rearrange_events_for_async_function_responses_in_history
from google.adk.flows.llm_flows.tools._rearranger import rearrange_events_for_latest_function_response
from google.adk.models.anthropic_llm import content_to_message_param
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types
import pytest


def _call_event(
    call_id: str, name: str = "tool", invocation_id: str = "inv1"
) -> Event:
  return Event(
      invocation_id=invocation_id,
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id=call_id, name=name, args={}
                  )
              )
          ],
      ),
  )


def _resp_event(
    call_id: str | None,
    name: str = "tool",
    result: Any = "ok",
    invocation_id: str = "inv1",
    author: str = "test_agent",
) -> Event:
  resp = result if isinstance(result, dict) else {"result": result}
  return Event(
      invocation_id=invocation_id,
      author=author,
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id=call_id, name=name, response=resp
                  )
              )
          ],
      ),
  )


def _model_text_event(text: str, invocation_id: str = "inv1") -> Event:
  return Event(
      invocation_id=invocation_id,
      author="test_agent",
      content=types.ModelContent(text),
  )


def test_drop_orphaned_responses_prunes_unpaired_and_preserves_valid():
  """Unpaired and ID-less function responses are pruned while matched responses survive."""
  call = _call_event("c1", "lookup")
  valid_resp = _resp_event("c1", "lookup", "found")
  no_id_resp = _resp_event(None, "legacy", "ok")
  orphan_resp = _resp_event("orphan_99", "ghost", "fail")
  events = [call, valid_resp, no_id_resp, orphan_resp]

  result = drop_orphaned_function_responses(events)

  assert result == [call, valid_resp]


def test_drop_orphaned_responses_removes_event_when_all_parts_orphaned():
  """An event whose parts are all orphaned function responses is omitted completely."""
  call = _call_event("c1")
  orphan_event = Event(
      author="user",
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id="o1", name="t1", response={}
                  )
              ),
              types.Part(
                  function_response=types.FunctionResponse(
                      id="o2", name="t2", response={}
                  )
              ),
          ],
      ),
  )
  events = [call, orphan_event]

  result = drop_orphaned_function_responses(events)

  assert result == [call]


def test_drop_orphaned_calls_prunes_unpaired_and_preserves_valid():
  """Unpaired function call IDs are pruned while matched and ID-less calls survive."""
  valid_call = _call_event("c1", "lookup")
  valid_resp = _resp_event("c1", "lookup", "found")
  no_id_call = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[types.Part(function_call=types.FunctionCall(name="legacy"))],
      ),
  )
  orphan_call = _call_event("orphan_99", "ghost")
  events = [valid_call, valid_resp, no_id_call, orphan_call]

  result = drop_orphaned_function_calls(events)

  assert result == [valid_call, valid_resp, no_id_call]


def test_drop_orphaned_calls_removes_event_when_all_parts_orphaned():
  """An event whose parts are all orphaned function calls is omitted completely."""
  user_turn = Event(
      author="user",
      content=types.Content(
          role="user",
          parts=[types.Part(text="hello")],
      ),
  )
  orphan_event = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(id="o1", name="t1", args={})
              ),
              types.Part(
                  function_call=types.FunctionCall(id="o2", name="t2", args={})
              ),
          ],
      ),
  )
  events = [user_turn, orphan_event]

  result = drop_orphaned_function_calls(events)

  assert result == [user_turn]


def test_drop_orphaned_calls_preserves_non_call_parts_in_mixed_event():
  """Non-call parts like text are preserved when an orphaned call is dropped."""
  model_event = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(text="Checking inventory..."),
              types.Part(
                  function_call=types.FunctionCall(
                      id="c1", name="check_stock", args={}
                  )
              ),
          ],
      ),
  )
  user_event = Event(
      author="user",
      content=types.Content(
          role="user",
          parts=[types.Part(text="cancel")],
      ),
  )
  events = [model_event, user_event]

  result = drop_orphaned_function_calls(events)

  assert len(result) == 2
  assert result[0].content.parts == [types.Part(text="Checking inventory...")]
  assert result[0].get_function_calls() == []
  assert result[1] == user_event


def test_drop_orphaned_calls_prunes_unanswered_in_parallel_tool_calls():
  """Unanswered call in a parallel batch is dropped while answered call survives."""
  model_event = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="c1", name="tool_1", args={}
                  )
              ),
              types.Part(
                  function_call=types.FunctionCall(
                      id="c2", name="tool_2", args={}
                  )
              ),
          ],
      ),
  )
  resp_1 = _resp_event("c1", "tool_1", "ok")
  events = [model_event, resp_1]

  result = drop_orphaned_function_calls(events)

  assert len(result) == 2
  calls = result[0].get_function_calls()
  assert len(calls) == 1
  assert calls[0].id == "c1"
  assert result[1] == resp_1


def test_drop_orphaned_calls_reused_id_drops_earlier_orphan():
  """A response for a later call with the same id does not keep an older orphan."""
  orphan_call = _call_event("call_1", "lookup", invocation_id="inv1")
  user_turn = Event(
      invocation_id="inv2",
      author="user",
      content=types.UserContent("try again"),
  )
  answered_call = _call_event("call_1", "lookup", invocation_id="inv2")
  answered_resp = _resp_event("call_1", "lookup", "found", invocation_id="inv2")
  events = [orphan_call, user_turn, answered_call, answered_resp]

  result = drop_orphaned_function_calls(events)

  assert result == [user_turn, answered_call, answered_resp]


def test_drop_orphaned_calls_reused_id_drops_later_orphan():
  """An earlier response with a reused id does not keep a later unanswered call."""
  answered_call = _call_event("call_1", "lookup", invocation_id="inv1")
  answered_resp = _resp_event("call_1", "lookup", "found", invocation_id="inv1")
  user_turn = Event(
      invocation_id="inv2",
      author="user",
      content=types.UserContent("stop"),
  )
  orphan_call = _call_event("call_1", "lookup", invocation_id="inv2")
  events = [answered_call, answered_resp, user_turn, orphan_call]

  result = drop_orphaned_function_calls(events)

  assert result == [answered_call, answered_resp, user_turn]


def test_drop_orphaned_calls_prevents_unclosed_tool_use_in_anthropic_conversion():
  """Pruned events converted for Anthropic contain no unclosed tool_use blocks."""
  orphan_call = _call_event("fc_interrupted", "slow_tool")
  user_turn = Event(
      author="user",
      content=types.Content(
          role="user",
          parts=[types.Part(text="interrupted, do something else")],
      ),
  )

  pruned_events = drop_orphaned_function_calls([orphan_call, user_turn])

  messages = [
      content_to_message_param(e.content) for e in pruned_events if e.content
  ]
  assert len(messages) == 1
  assert messages[0]["role"] == "user"


def test_drop_orphaned_calls_preserves_pending_long_running_tool():
  """Calls marked in long_running_tool_ids are preserved even without response."""
  lr_call = Event(
      author="test_agent",
      long_running_tool_ids={"lr_1"},
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="lr_1", name="long_tool", args={}
                  )
              )
          ],
      ),
  )
  orphan_call = _call_event("orphan_99", "ghost")
  events = [lr_call, orphan_call]

  result = drop_orphaned_function_calls(events)

  assert result == [lr_call]


def test_drop_orphaned_calls_long_running_exemption_is_event_local():
  """A long-running marker only exempts calls carried by the same event."""

  def _call(invocation_id: str, name: str, marked: bool) -> Event:
    return Event(
        invocation_id=invocation_id,
        author="test_agent",
        long_running_tool_ids={"same"} if marked else None,
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="same", name=name, args={}
                    )
                )
            ],
        ),
    )

  pending = _call("inv1", "watch", True)
  ordinary = _call("inv2", "lookup", False)

  assert drop_orphaned_function_calls([pending, ordinary]) == [pending]
  assert drop_orphaned_function_calls([ordinary, pending]) == [pending]

  pending_response = _resp_event("same", "watch", "done", invocation_id="inv1")
  user_turn = Event(
      author="user",
      content=types.Content(role="user", parts=[types.Part(text="next")]),
  )
  assert drop_orphaned_function_calls(
      [pending, pending_response, user_turn, ordinary]
  ) == [pending, pending_response, user_turn]


def test_drop_orphaned_calls_preserves_pending_auth_and_confirmation_calls():
  """Pending auth and confirmation calls with long_running_tool_ids are preserved."""
  auth_call = Event(
      author="test_agent",
      long_running_tool_ids={"auth_1"},
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="auth_1", name="request_euc", args={}
                  )
              )
          ],
      ),
  )
  confirm_call = Event(
      author="test_agent",
      long_running_tool_ids={"confirm_1"},
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="confirm_1", name="request_confirmation", args={}
                  )
              )
          ],
      ),
  )
  user_message = Event(
      author="user",
      content=types.Content(
          role="user",
          parts=[types.Part(text="interleaved message")],
      ),
  )
  events = [auth_call, confirm_call, user_message]

  result = drop_orphaned_function_calls(events)

  assert result == [auth_call, confirm_call, user_message]


def test_merge_function_response_events_updates_existing_and_appends_distinct():
  """Later responses for the same ID replace earlier parts; new IDs and text are appended."""
  event1 = _resp_event("c1", "t1", {"status": "pending"})
  event2 = Event(
      author="user",
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id="c1", name="t1", response={"status": "done"}
                  )
              ),
              types.Part(
                  function_response=types.FunctionResponse(
                      id="c2", name="t2", response={"result": "ok"}
                  )
              ),
              types.Part(text="done note"),
          ],
      ),
  )

  merged = merge_function_response_events([event1, event2])

  responses = merged.get_function_responses()
  assert len(responses) == 2
  assert responses[0].response == {"status": "done"}
  assert responses[1].id == "c2"
  assert merged.content.parts[-1].text == "done note"


def test_merge_function_response_events_empty_input_raises_value_error():
  """Merging an empty event list or an event without parts raises ValueError."""
  with pytest.raises(ValueError, match="At least one function_response"):
    merge_function_response_events([])

  empty_part_event = Event(author="user", content=types.Content(parts=[]))
  with pytest.raises(ValueError, match="at least one function_response part"):
    merge_function_response_events([empty_part_event])


def test_rearrange_latest_response_moves_to_call_and_prunes_intervening():
  """Intervening turns are removed and intermediate responses merged next to the call."""
  call = _call_event("c1", "job")
  step1 = _resp_event("c1", "job", {"step": 1})
  intervening_msg = Event(
      author="user", content=types.UserContent("any updates?")
  )
  step2 = _resp_event("c1", "job", {"step": 2, "status": "finished"})
  events = [call, step1, intervening_msg, step2]

  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 2
  assert result[0] == call
  assert result[1].get_function_responses()[0].response == {
      "step": 2,
      "status": "finished",
  }


@pytest.mark.parametrize(
    "resp_event",
    [
        _resp_event("missing_id"),
        _resp_event(None, "missing_tool"),
        _resp_event("", "missing_tool"),
    ],
    ids=["unmatched-id", "idless", "empty-id"],
)
def test_rearrange_latest_response_drops_orphans(
    *,
    resp_event: Event,
) -> None:
  """Trailing FR with unpairable, None, or empty id is dropped."""
  user_msg = Event(author="user", content=types.UserContent("hello"))
  result = rearrange_events_for_latest_function_response([user_msg, resp_event])
  assert result == [user_msg]


def test_rearrange_latest_response_drops_orphan_part_preserves_valid() -> None:
  """An unmatched FR part is dropped while a matched sibling part is kept."""
  call = _call_event("c1", "tool_a")
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c1", name="tool_a", response={"ok": True}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="extra", name="tool_b", response={"ok": True}
              )
          ),
      ]),
  )
  result = rearrange_events_for_latest_function_response([call, trailing])
  assert len(result) == 2
  assert [r.id for r in result[1].get_function_responses()] == ["c1"]


def test_rearrange_latest_response_preserves_non_fr_parts_when_orphan_dropped() -> (
    None
):
  """Non-FR parts in the trailing event are preserved when an orphan is dropped."""
  user_msg = Event(author="user", content=types.UserContent("hello"))
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(text="keep this text"),
          types.Part(
              function_response=types.FunctionResponse(
                  name="ghost", response={"err": 1}
              )
          ),
      ]),
  )
  result = rearrange_events_for_latest_function_response([user_msg, trailing])
  assert len(result) == 2
  assert result[0] == user_msg
  assert result[1].content is not None and result[1].content.parts is not None
  assert result[1].content.parts[0].text == "keep this text"


def test_rearrange_latest_response_splits_across_calls() -> None:
  """Trailing responses for multiple calls split and pair per owning call."""
  call_slow = _call_event("c_slow", "slow_tool")
  user_wait = Event(author="user", content=types.UserContent("waiting..."))
  call_fast = _call_event("c_fast", "fast_tool")
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_fast", name="fast_tool", response={"fast": True}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_slow", name="slow_tool", response={"slow": True}
              )
          ),
      ]),
  )
  events = [call_slow, user_wait, call_fast, trailing]
  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 5
  assert result[0] == call_slow
  assert [r.name for r in result[1].get_function_responses()] == ["slow_tool"]
  assert result[2] == user_wait
  assert result[3] == call_fast
  assert [r.name for r in result[4].get_function_responses()] == ["fast_tool"]


def test_rearrange_latest_response_merges_intermediate_for_earlier_call() -> (
    None
):
  """Trailing response for an earlier call merges with and updates its intermediate response."""
  call_slow = _call_event("c_slow", "slow_tool")
  progress_slow = _resp_event("c_slow", "slow_tool", {"progress": "50%"})
  call_fast = _call_event("c_fast", "fast_tool")
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_fast", name="fast_tool", response={"fast": True}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_slow",
                  name="slow_tool",
                  response={"progress": "100%", "result": "final"},
              )
          ),
      ]),
  )
  events = [call_slow, progress_slow, call_fast, trailing]
  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 4
  assert result[0] == call_slow
  assert result[1].get_function_responses()[0].response == {
      "progress": "100%",
      "result": "final",
  }
  assert result[2] == call_fast
  assert [r.name for r in result[3].get_function_responses()] == ["fast_tool"]


def test_rearrange_latest_response_splits_shared_intermediate_progress_per_call() -> (
    None
):
  """A progress event covering two calls only merges each call's own part into its split."""
  call_slow = _call_event("c_slow", "slow_tool")
  call_fast = _call_event("c_fast", "fast_tool")
  progress_both = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_slow", name="slow_tool", response={"progress": "50%"}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_fast", name="fast_tool", response={"progress": "50%"}
              )
          ),
      ]),
  )
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_fast",
                  name="fast_tool",
                  response={"progress": "100%", "fast": True},
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_slow",
                  name="slow_tool",
                  response={"progress": "100%", "result": "final"},
              )
          ),
      ]),
  )
  events = [call_slow, call_fast, progress_both, trailing]
  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 4
  assert [(r.id, r.response) for r in result[1].get_function_responses()] == [
      ("c_slow", {"progress": "100%", "result": "final"})
  ]
  assert [(r.id, r.response) for r in result[3].get_function_responses()] == [
      ("c_fast", {"progress": "100%", "fast": True})
  ]


def test_rearrange_history_reused_id_across_tools_pairs_correctly():
  """Reused call IDs across different tools pair each tool with its own response."""
  events = [
      _call_event("call_807", "site_posture"),
      _resp_event("call_807", "site_posture", "site"),
      _call_event("call_807", "fleet_summary"),
      _resp_event("call_807", "fleet_summary", "fleet"),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[0].get_function_calls()[0].name == "site_posture"
  assert result[1].get_function_responses()[0].name == "site_posture"
  assert result[2].get_function_calls()[0].name == "fleet_summary"
  assert result[3].get_function_responses()[0].name == "fleet_summary"


def test_rearrange_history_reused_id_same_tool_pairs_each_call():
  """Reused call IDs for the same tool pair each call with its respective response."""
  events = [
      _call_event("call_42", "lookup"),
      _resp_event("call_42", "lookup", "first"),
      _call_event("call_42", "lookup"),
      _resp_event("call_42", "lookup", "second"),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[1].get_function_responses()[0].response == {"result": "first"}
  assert result[3].get_function_responses()[0].response == {"result": "second"}


def test_rearrange_history_reused_id_keeps_last_progress_update():
  """A tool reporting progress multiple times retains its last update before a new call."""
  events = [
      _call_event("call_7", "watch"),
      _resp_event("call_7", "watch", "progress"),
      _resp_event("call_7", "watch", "done"),
      _call_event("call_7", "watch"),
      _resp_event("call_7", "watch", "second_call"),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[1].get_function_responses()[0].response == {"result": "done"}
  assert result[3].get_function_responses()[0].response == {
      "result": "second_call"
  }


def test_rearrange_history_async_parallel_responses_merged_next_to_call():
  """Parallel async responses arriving in separate events are merged next to their call."""
  parallel_call = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="c1", name="tool_a", args={}
                  )
              ),
              types.Part(
                  function_call=types.FunctionCall(
                      id="c2", name="tool_b", args={}
                  )
              ),
          ],
      ),
  )
  resp_c1 = _resp_event("c1", "tool_a", "res_a")
  intervening_user = Event(
      author="user", content=types.UserContent("any update?")
  )
  resp_c2 = _resp_event("c2", "tool_b", "res_b")
  events = [parallel_call, resp_c1, intervening_user, resp_c2]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 3
  assert result[0] == parallel_call
  merged_responses = result[1].get_function_responses()
  assert len(merged_responses) == 2
  assert {r.id for r in merged_responses} == {"c1", "c2"}
  assert result[2] == intervening_user


def test_rearrange_history_splits_shared_response_event_across_calls():
  """One event answering calls from two turns pairs each with its own call."""
  call_slow = _call_event("c_slow", "slow_tool")
  user_wait = Event(author="user", content=types.UserContent("waiting..."))
  call_fast = _call_event("c_fast", "fast_tool")
  shared_response = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_fast", name="fast_tool", response={"fast": True}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_slow", name="slow_tool", response={"slow": True}
              )
          ),
          types.Part(text="note"),
      ]),
  )
  reply = _model_text_event("both done", invocation_id="inv2")
  events = [call_slow, user_wait, call_fast, shared_response, reply]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 6
  assert result[0] == call_slow
  assert [r.id for r in result[1].get_function_responses()] == ["c_slow"]
  assert not [p.text for p in result[1].content.parts if p.text]
  assert result[2] == user_wait
  assert result[3] == call_fast
  assert [r.id for r in result[4].get_function_responses()] == ["c_fast"]
  assert [p.text for p in result[4].content.parts if p.text] == ["note"]
  assert result[5] == reply


def test_rearrange_history_shared_response_keeps_text_after_update():
  """Non-response parts of a shared event stay with a call still using it."""
  call_a = _call_event("c_a", "tool_a")
  user_wait = Event(author="user", content=types.UserContent("waiting..."))
  call_b = _call_event("c_b", "tool_b")
  shared_response = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_a", name="tool_a", response={"result": "a1"}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_b", name="tool_b", response={"result": "b1"}
              )
          ),
          types.Part(text="note"),
      ]),
  )
  later_b_update = _resp_event("c_b", "tool_b", "b2", author="user")
  reply = _model_text_event("ok", invocation_id="inv2")
  events = [
      call_a,
      user_wait,
      call_b,
      shared_response,
      later_b_update,
      reply,
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 6
  assert [r.id for r in result[1].get_function_responses()] == ["c_a"]
  assert [p.text for p in result[1].content.parts if p.text] == ["note"]
  assert result[4].get_function_responses()[0].response == {"result": "b2"}
  assert result[5] == reply


def test_backward_compatibility_aliases_exported():
  """Private leading-underscore aliases are exported for backward compatibility."""
  assert (
      _tool_call_rearranger._drop_orphaned_function_responses
      is drop_orphaned_function_responses
  )
  assert (
      _tool_call_rearranger._merge_function_response_events
      is merge_function_response_events
  )
  assert (
      _tool_call_rearranger._rearrange_events_for_async_function_responses_in_history
      is rearrange_events_for_async_function_responses_in_history
  )
  assert (
      _tool_call_rearranger._rearrange_events_for_latest_function_response
      is rearrange_events_for_latest_function_response
  )


def test_rearrange_latest_response_merges_intermediate_response_after_intervening_call() -> (
    None
):
  """Intermediate response for an earlier call merges when positioned after a later call."""
  call_parallel = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="c1", name="tool_1", args={}
                  )
              ),
              types.Part(
                  function_call=types.FunctionCall(
                      id="c2", name="tool_2", args={}
                  )
              ),
          ],
      ),
  )
  call_other = _call_event("c3", "tool_3")
  resp_c1 = _resp_event("c1", "tool_1", {"r1": True})
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c2", name="tool_2", response={"r2": True}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c3", name="tool_3", response={"r3": True}
              )
          ),
      ]),
  )
  events = [call_parallel, call_other, resp_c1, trailing]
  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 4
  assert result[0] == call_parallel
  resp_ids = [r.id for r in result[1].get_function_responses()]
  assert "c1" in resp_ids
  assert "c2" in resp_ids


def test_rearrange_latest_response_reused_id_preserves_earlier_settled_response() -> (
    None
):
  """A reused call ID with intervening turn preserves the earlier call's settled response."""
  call1 = _call_event("call_1", "tool_a")
  resp1 = _resp_event("call_1", "tool_a", "first")
  call2 = _call_event("call_1", "tool_b")
  intervening = Event(author="user", content=types.UserContent("intervening"))
  resp2 = _resp_event("call_1", "tool_b", "second")
  events = [call1, resp1, call2, intervening, resp2]

  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 4
  assert result[0] == call1
  assert result[1] == resp1
  assert result[2] == call2
  assert result[3].get_function_responses()[0].response == {"result": "second"}


def test_drop_orphaned_responses_preserves_idless_response_for_idless_call() -> (
    None
):
  """ID-less function responses are preserved when preceded by a matching call."""
  call = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[types.Part(function_call=types.FunctionCall(name="legacy"))],
      ),
  )
  resp = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  name="legacy", response={"found": True}
              )
          )
      ]),
  )
  events = [call, resp]

  result = drop_orphaned_function_responses(events)

  assert result == [call, resp]


def test_find_owning_call_event_index_does_not_match_different_idless_tools() -> (
    None
):
  """An ID-less response must not match an ID-less call for a different tool."""
  call = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[types.Part(function_call=types.FunctionCall(name="weather"))],
      ),
  )
  resp = types.FunctionResponse(name="calculator", response={"and": 42})
  assert _tool_call_rearranger._find_owning_call_event_index([call], resp) == -1


def test_rearrange_latest_response_merges_intermediate_for_earlier_idless_call() -> (
    None
):
  """Trailing response for an earlier ID-less call merges its intermediate response."""
  call_slow = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(function_call=types.FunctionCall(name="slow_tool"))
          ],
      ),
  )
  progress_slow = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  name="slow_tool", response={"progress": "50%"}
              )
          )
      ]),
  )
  call_fast = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(function_call=types.FunctionCall(name="fast_tool"))
          ],
      ),
  )
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  name="fast_tool", response={"fast": True}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  name="slow_tool",
                  response={"progress": "100%", "result": "final"},
              )
          ),
      ]),
  )
  events = [call_slow, progress_slow, call_fast, trailing]
  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 4
  assert result[0] == call_slow
  assert result[1].get_function_responses()[0].response == {
      "progress": "100%",
      "result": "final",
  }
  assert result[2] == call_fast
  assert [r.name for r in result[3].get_function_responses()] == ["fast_tool"]


def test_rearrange_latest_response_preserves_call_event_carrying_consumed_response() -> (
    None
):
  """Call event with a consumed response keeps its call and response."""
  call_slow = _call_event("c_slow", "slow_tool")
  call_fast_with_progress = Event(
      author="test_agent",
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id="c_slow",
                      name="slow_tool",
                      response={"progress": "50%"},
                  )
              ),
              types.Part(
                  function_call=types.FunctionCall(
                      id="c_fast", name="fast_tool", args={}
                  )
              ),
          ],
      ),
  )
  trailing = Event(
      author="user",
      content=types.UserContent([
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_fast", name="fast_tool", response={"fast": True}
              )
          ),
          types.Part(
              function_response=types.FunctionResponse(
                  id="c_slow",
                  name="slow_tool",
                  response={"progress": "100%", "result": "final"},
              )
          ),
      ]),
  )
  events = [call_slow, call_fast_with_progress, trailing]
  result = rearrange_events_for_latest_function_response(events)

  assert len(result) == 4
  assert result[0] == call_slow
  assert result[1].get_function_calls() == []
  assert [(r.id, r.response) for r in result[1].get_function_responses()] == [
      ("c_slow", {"progress": "100%", "result": "final"})
  ]
  assert [c.id for c in result[2].get_function_calls()] == ["c_fast"]
  assert result[2].get_function_responses() == []
  assert [(r.id, r.response) for r in result[3].get_function_responses()] == [
      ("c_fast", {"fast": True})
  ]


def test_rearrange_history_drops_stale_model_reply():
  """A model reply to a superseded tool update must not remain in history."""
  events = [
      _call_event("call_1", "watch", invocation_id="inv1"),
      _resp_event("call_1", "watch", "progress", invocation_id="inv1"),
      _model_text_event("Still working.", invocation_id="inv1"),
      _resp_event("call_1", "watch", "done", invocation_id="inv1"),
      _model_text_event("Finished.", invocation_id="inv1"),
      Event(
          invocation_id="inv2",
          author="user",
          content=types.UserContent("What happened?"),
      ),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[0].get_function_calls()[0].name == "watch"
  assert result[1].get_function_responses()[0].response == {"result": "done"}
  assert result[2].content.parts[0].text == "Finished."
  assert result[3].content.parts[0].text == "What happened?"


def test_rearrange_history_preserves_reply_across_different_invocations():
  """A model reply to a tool response must be preserved when the next response is in a new invocation."""
  events = [
      _call_event("call_1", "watch", invocation_id="inv1"),
      _resp_event("call_1", "watch", "progress", invocation_id="inv1"),
      _model_text_event("Still working.", invocation_id="inv1"),
      _resp_event("call_1", "watch", "done", invocation_id="inv2"),
      _model_text_event("Finished.", invocation_id="inv2"),
      Event(
          invocation_id="inv3",
          author="user",
          content=types.UserContent("What happened?"),
      ),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 5
  assert result[0].get_function_calls()[0].name == "watch"
  assert result[1].get_function_responses()[0].response == {"result": "done"}
  assert result[2].content.parts[0].text == "Still working."
  assert result[3].content.parts[0].text == "Finished."
  assert result[4].content.parts[0].text == "What happened?"


def test_rearrange_history_parallel_calls_positional_pruning():
  """A model reply positioned directly after a superseded response is dropped.

  The pruning heuristic is positional and cannot attribute text replies to
  specific parallel calls, so a reply about a non-superseded call that appears
  between another call's superseded and final responses is dropped.
  """
  events = [
      _call_event("call_1", "tool_a"),
      _call_event("call_2", "tool_b"),
      _resp_event("call_1", "tool_a", "progress_a"),
      _model_text_event("tool_b finished: here you go"),
      _resp_event("call_1", "tool_a", "done_a"),
      _model_text_event("All finished."),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[0].get_function_calls()[0].name == "tool_a"
  assert result[1].get_function_responses()[0].response == {"result": "done_a"}
  assert result[2].get_function_calls()[0].name == "tool_b"
  assert result[3].content.parts[0].text == "All finished."


def test_rearrange_history_preserves_reply_when_user_intervenes():
  """A model question answered by the user must survive rearrangement."""
  events = [
      _call_event("call_1", "watch", invocation_id="inv1"),
      _resp_event("call_1", "watch", "progress", invocation_id="inv1"),
      _model_text_event("halfway, continue?", invocation_id="inv1"),
      Event(
          invocation_id="inv1",
          author="user",
          content=types.UserContent("yes"),
      ),
      _resp_event("call_1", "watch", "done", invocation_id="inv1"),
      _model_text_event("all done", invocation_id="inv1"),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 5
  assert result[0].get_function_calls()[0].name == "watch"
  assert result[1].get_function_responses()[0].response == {"result": "done"}
  assert result[2].content.parts[0].text == "halfway, continue?"
  assert result[3].content.parts[0].text == "yes"
  assert result[4].content.parts[0].text == "all done"


def test_rearrange_history_preserves_compaction_summary():
  """A materialized compaction summary must not be dropped as a stale reply."""
  compaction_event = Event(
      invocation_id="inv1",
      author="test_agent",
      content=types.ModelContent("Summary of earlier conversation"),
      actions=EventActions(
          compaction=EventCompaction(
              start_timestamp=1.0,
              end_timestamp=2.0,
              compacted_content=types.ModelContent(
                  "Summary of earlier conversation"
              ),
          )
      ),
  )
  events = [
      _call_event("call_1", "watch", invocation_id="inv1"),
      _resp_event("call_1", "watch", "progress", invocation_id="inv1"),
      compaction_event,
      _resp_event("call_1", "watch", "done", invocation_id="inv1"),
      _model_text_event("Finished.", invocation_id="inv1"),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[0].get_function_calls()[0].name == "watch"
  assert result[1].get_function_responses()[0].response == {"result": "done"}
  assert result[2] is compaction_event
  assert result[3].content.parts[0].text == "Finished."


def test_rearrange_history_preserves_pending_approval_reply():
  """A pending approval model reply is preserved when resumed with same invocation id."""
  events = [
      _call_event("call_1", "transfer", invocation_id="inv1"),
      _resp_event(
          "call_1",
          "transfer",
          {"status": "pending_approval"},
          invocation_id="inv1",
          author="test_agent",
      ),
      _model_text_event(
          "Pending approval for transfer.",
          invocation_id="inv1",
      ),
      _resp_event(
          "call_1",
          "transfer",
          {"result": "transferred"},
          invocation_id="inv1",
          author="user",
      ),
      _model_text_event("Transfer completed.", invocation_id="inv1"),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[0].get_function_calls()[0].name == "transfer"
  assert result[1].get_function_responses()[0].response == {
      "result": "transferred"
  }
  assert result[2].content.parts[0].text == "Pending approval for transfer."
  assert result[3].content.parts[0].text == "Transfer completed."


def test_rearrange_history_preserves_tool_confirmation_reply():
  """A model confirmation request is preserved when tool requested confirmation."""
  confirmation_event = _resp_event(
      "call_1",
      "delete_file",
      {"result": "Confirmation required."},
      invocation_id="inv1",
      author="test_agent",
  )
  confirmation_event.actions = EventActions(
      requested_tool_confirmations={
          "call_1": ToolConfirmation(hint="Confirm delete?")
      }
  )

  events = [
      _call_event("call_1", "delete_file", invocation_id="inv1"),
      confirmation_event,
      _model_text_event(
          "Are you sure you want to delete the file?",
          invocation_id="inv1",
      ),
      _resp_event(
          "call_1",
          "delete_file",
          {"result": "deleted"},
          invocation_id="inv1",
          author="test_agent",
      ),
      _model_text_event("File deleted.", invocation_id="inv1"),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[0].get_function_calls()[0].name == "delete_file"
  assert result[1].get_function_responses()[0].response == {"result": "deleted"}
  assert (
      result[2].content.parts[0].text
      == "Are you sure you want to delete the file?"
  )
  assert result[3].content.parts[0].text == "File deleted."


def test_rearrange_history_prunes_stale_reply_between_user_authored_tool_updates():
  """Intermediate model replies between user-authored tool responses must be pruned."""
  events = [
      _call_event("call_1", "client_tool", invocation_id="inv1"),
      _resp_event(
          "call_1",
          "client_tool",
          "progress",
          invocation_id="inv1",
          author="user",
      ),
      _model_text_event("Still working.", invocation_id="inv1"),
      _resp_event(
          "call_1",
          "client_tool",
          "done",
          invocation_id="inv1",
          author="user",
      ),
      _model_text_event("Finished.", invocation_id="inv1"),
      Event(
          invocation_id="inv2",
          author="user",
          content=types.UserContent("What happened?"),
      ),
  ]

  result = rearrange_events_for_async_function_responses_in_history(events)

  assert len(result) == 4
  assert result[0].get_function_calls()[0].name == "client_tool"
  assert result[1].get_function_responses()[0].response == {"result": "done"}
  assert result[2].content.parts[0].text == "Finished."
  assert result[3].content.parts[0].text == "What happened?"
