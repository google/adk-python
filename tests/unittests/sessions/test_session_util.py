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

"""Tests for _session_util.

Verifies that session utilities correctly decode models and extract state deltas.
"""

import datetime
import logging

from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.sessions._session_util import decode_model
from google.adk.sessions._session_util import derive_scoped_session_id
from google.adk.sessions._session_util import event_fields_not_stored
from google.adk.sessions._session_util import extract_state_delta
from google.adk.sessions._session_util import make_json_safe_state
from google.adk.sessions._session_util import rebase_state_delta
from google.adk.sessions._session_util import warn_event_fields_not_stored
from google.genai import types
from pydantic import BaseModel
import pytest


class TestDecodeModel:
  """Tests for decode_model utility."""

  def test_returns_none_for_none_input(self):
    """decode_model returns None if the input data is None."""
    assert decode_model(None, types.Content) is None

  def test_decodes_dict_into_model_instance(self):
    """decode_model decodes a dictionary into the specified BaseModel subclass."""
    result = decode_model(
        {"role": "user", "parts": [{"text": "hello"}]}, types.Content
    )

    assert isinstance(result, types.Content)
    assert result.role == "user"
    assert result.parts[0].text == "hello"

  def test_returns_none_for_non_dict_value(self):
    """decode_model returns None for primitive values like 'null' string."""
    assert decode_model("null", types.Transcription) is None

  def test_raises_for_invalid_data(self):
    """decode_model raises an exception if the input data fails validation."""

    class _SampleModel(BaseModel):
      name: str
      value: int

    with pytest.raises(Exception):
      decode_model({"name": "foo"}, _SampleModel)


class TestExtractStateDelta:
  """Tests for extract_state_delta utility."""

  def test_returns_empty_deltas_for_empty_state(self):
    """extract_state_delta returns empty dicts for empty state input."""
    assert extract_state_delta({}) == {"app": {}, "user": {}, "session": {}}

  def test_returns_empty_deltas_for_none_state(self):
    """extract_state_delta returns empty dicts for None state input."""
    assert extract_state_delta(None) == {"app": {}, "user": {}, "session": {}}

  def test_routes_app_prefixed_keys_with_prefix_stripped(self):
    """extract_state_delta routes 'app:' prefixed keys to the 'app' bucket, stripping the prefix."""
    deltas = extract_state_delta({"app:theme": "dark"})

    assert deltas["app"] == {"theme": "dark"}
    assert deltas["user"] == {}
    assert deltas["session"] == {}

  def test_routes_user_prefixed_keys_with_prefix_stripped(self):
    """extract_state_delta routes 'user:' prefixed keys to the 'user' bucket, stripping the prefix."""
    deltas = extract_state_delta({"user:lang": "en"})

    assert deltas["user"] == {"lang": "en"}
    assert deltas["app"] == {}
    assert deltas["session"] == {}

  def test_routes_unprefixed_keys_to_session(self):
    """extract_state_delta routes unprefixed keys to the 'session' bucket."""
    deltas = extract_state_delta({"turn": 3})

    assert deltas["session"] == {"turn": 3}
    assert deltas["app"] == {}
    assert deltas["user"] == {}

  def test_skips_temp_prefixed_keys(self):
    """extract_state_delta ignores keys with 'temp:' prefix."""
    deltas = extract_state_delta({"temp:scratch": "ignore_me"})

    assert deltas == {"app": {}, "user": {}, "session": {}}

  def test_routes_mixed_keys_into_correct_buckets(self):
    """extract_state_delta correctly routes multiple keys of different prefixes to their respective buckets."""
    state = {
        "app:theme": "dark",
        "user:lang": "en",
        "temp:scratch": "ignore_me",
        "turn": 3,
    }

    deltas = extract_state_delta(state)

    assert deltas == {
        "app": {"theme": "dark"},
        "user": {"lang": "en"},
        "session": {"turn": 3},
    }


class TestMakeJsonSafeState:
  """Tests for make_json_safe_state utility."""

  def test_serializes_rich_values_faithfully_without_warning(self, caplog):
    """Values pydantic can serialize are kept, and nothing is logged."""

    class _BinaryPayload(BaseModel):
      raw: bytes = b"\x89PNG\r\n\x1a\n"

    with caplog.at_level(logging.WARNING):
      state = make_json_safe_state({
          "when": datetime.datetime(2026, 1, 1),
          "utf8_bytes": b"hello",
          "screenshot": b"\x89PNG\r\n\x1a\n",
          "high_bytes": b"\xfb\xff\xfe",
          "nested": _BinaryPayload(),
      })

    assert state == {
        "when": "2026-01-01T00:00:00",
        "utf8_bytes": "hello",
        "screenshot": "iVBORw0KGgo=",
        "high_bytes": "+//+",
        "nested": {"raw": "iVBORw0KGgo="},
    }
    assert not caplog.records

  def test_serializes_bytes_as_base64_without_warning(self, caplog):
    """Valid UTF-8 bytes stay decoded; non-UTF-8 bytes are base64-encoded."""
    with caplog.at_level(logging.WARNING):
      state = make_json_safe_state(
          {"text": b"hi", "blob": b"\x89PNG\r\n\x1a\n"}
      )

    assert state == {"text": "hi", "blob": "iVBORw0KGgo="}
    assert not caplog.records

  def test_degrades_unserializable_values_and_warns(self, caplog):
    """A value pydantic cannot serialize degrades to a repr and is logged."""
    with caplog.at_level(logging.WARNING):
      state = make_json_safe_state({
          "callback": lambda: 1,
          "screenshot": b"\x89PNG\r\n\x1a\n",
          "turn": 3,
      })

    assert state["turn"] == 3
    assert state["screenshot"] == "iVBORw0KGgo="
    assert isinstance(state["callback"], str)
    assert len(caplog.records) == 1
    assert caplog.records[0].exc_info is not None


class TestEventFieldsNotStored:
  """Tests for the report a backend makes on event fields it cannot hold."""

  def test_reports_what_the_backend_has_no_place_for(self):
    """The loss is Event minus what the caller keeps, so it needs no list."""
    dropped = event_fields_not_stored({"author", "content"})

    assert "author" not in dropped
    assert "content" not in dropped
    assert "isolation_scope" in dropped

  def test_reports_nothing_when_the_backend_stores_the_whole_event(self):
    assert not event_fields_not_stored(Event.model_fields)

  def test_warning_names_the_fields_the_cause_and_the_remedy(self, caplog):
    with caplog.at_level(logging.WARNING):
      warn_event_fields_not_stored(
          {"author"}, cause="A backend is old", remedy="Upgrade it."
      )

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "A backend is old" in message
    assert "isolation_scope" in message
    assert "Upgrade it." in message
    assert "author" not in message

  def test_warns_once_per_cause(self, caplog):
    """A per-append call site must not repeat this on every event."""
    with caplog.at_level(logging.WARNING):
      for _ in range(3):
        warn_event_fields_not_stored(
            {"author"}, cause="A repeated cause", remedy="Upgrade it."
        )

    assert len(caplog.records) == 1

  def test_stays_silent_when_nothing_is_dropped(self, caplog):
    with caplog.at_level(logging.WARNING):
      warn_event_fields_not_stored(
          Event.model_fields, cause="A lossless backend", remedy="Nothing."
      )

    assert not caplog.records


class TestDeriveScopedSessionId:
  """Tests for derive_scoped_session_id utility."""

  def test_is_deterministic_and_stable(self) -> None:
    """The same triple always yields the same SHA-256 hex digest."""
    expected = (
        "8c95b75b65efd3d1ddd363cfdcb7d1d4bdd9a747aa8f505a887b1dc217fca0e2"
    )
    assert derive_scoped_session_id("app", "alice", "session-id") == expected
    assert derive_scoped_session_id("app", "alice", "session-id") == expected

  def test_separates_users_and_apps(self) -> None:
    """Identical session IDs under different users or apps differ."""
    alice_id = derive_scoped_session_id("app_one", "alice", "shared-id")
    bob_id = derive_scoped_session_id("app_one", "bob", "shared-id")
    other_app_id = derive_scoped_session_id("app_two", "alice", "shared-id")

    assert len({alice_id, bob_id, other_app_id}) == 3

  @pytest.mark.parametrize(
      ("first_triple", "second_triple"),
      [
          (("app", "alice", "bob|s1"), ("app", "alice|bob", "s1")),
          (("app|alice", "bob", "s1"), ("app", "alice|bob", "s1")),
          (("app", "alice", "1:x"), ("app", "alice|1:x", "")),
      ],
  )
  def test_avoids_separator_collisions(
      self,
      first_triple: tuple[str, str, str],
      second_triple: tuple[str, str, str],
  ) -> None:
    """Length-prefixing prevents delimiter collisions across components."""
    assert derive_scoped_session_id(*first_triple) != derive_scoped_session_id(
        *second_triple
    )
def _delta_event(event_id, state_delta=None):
  """Builds an agent event with the given id and state delta."""
  return Event(
      id=event_id,
      author="agent",
      content=types.Content(parts=[types.Part(text="event")]),
      actions=EventActions(state_delta=state_delta or {}),
  )


def _rebase(
    delta, stale, fresh, fresh_state, before_state=None, retried_event_id=None
):
  """Rebases `delta` from event specs given as (id, state_delta) pairs.

  `stale` and `fresh` are lists of (event_id, state_delta) pairs; a None
  delta means the event carries no state write.
  """
  return rebase_state_delta(
      delta,
      [_delta_event(event_id, state_delta) for event_id, state_delta in stale],
      [_delta_event(event_id, state_delta) for event_id, state_delta in fresh],
      fresh_state=fresh_state,
      before_state=before_state,
      retried_event_id=retried_event_id,
  )


class TestRebaseStateDelta:
  """Tests for rebase_state_delta."""

  def test_keeps_write_to_key_written_before_the_stale_snapshot(self):
    """A truncated stale load must not suppress an older tool write.

    The stale snapshot was loaded with only the recent events, so the
    older event that wrote `shared_key` is missing from it. That key is
    not a concurrent write, so the tool's write to it survives; only the
    key a writer after the snapshot changed is dropped.
    """
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[("recent", None)],
        fresh=[
            ("old", {"shared_key": "old"}),
            ("recent", None),
            ("concurrent", {"other_key": 99}),
        ],
        fresh_state={"shared_key": "old", "other_key": 99},
    )

    assert rebased == {"shared_key": "tool", "fresh_key": 1}

  def test_drops_write_to_key_a_concurrent_writer_changed(self):
    """A key a writer after the snapshot changed keeps the writer's value."""
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[("first", {"shared_key": 0})],
        fresh=[
            ("first", {"shared_key": 0}),
            ("concurrent", {"shared_key": 99}),
        ],
        fresh_state={"shared_key": 99},
    )

    assert rebased == {"fresh_key": 1}

  def test_duplicate_ids_err_toward_dropping_the_tool_write(self):
    """A concurrent event sharing a stale id is still treated as concurrent.

    The boundary is the first occurrence of each stale event id, so a
    concurrent event that reuses an id cannot push the boundary past
    itself and let the tool overwrite its write.
    """
    rebased = _rebase(
        {"first_key": 9, "second_key": 9, "third_key": 9},
        stale=[
            ("shared-id", {"first_key": 1}),
            ("other-id", {"second_key": 2}),
        ],
        fresh=[
            ("shared-id", {"first_key": 1}),
            ("other-id", {"second_key": 2}),
            ("shared-id", {"third_key": 3}),
        ],
        fresh_state={"first_key": 1, "second_key": 2, "third_key": 3},
    )

    assert rebased == {"first_key": 9, "second_key": 9}

  def test_empty_stale_load_treats_all_fresh_events_as_concurrent(self):
    """With nothing in the stale snapshot, every fresh write is concurrent."""
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[],
        fresh=[("only", {"shared_key": 99})],
        fresh_state={"shared_key": 99},
    )

    assert rebased == {"fresh_key": 1}

  def test_drops_write_when_concurrent_event_sorts_before_the_boundary(self):
    """A concurrent write is dropped even when it sorts before the boundary.

    Stored history is ordered by timestamp, so under clock skew or a
    timestamp tie a concurrent event can land before the stale snapshot's
    newest event, where the position check cannot see it. The durable
    before-and-after state still shows the key moved, so the tool's write
    to it is dropped. The seed event the snapshot loaded holds the value
    the tool read.
    """
    # The concurrent event committed after the snapshot was loaded, but
    # its timestamp sorts it ahead of the snapshot's newest event.
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[("seed", {"shared_key": "old"}), ("recent", None)],
        fresh=[
            ("concurrent", {"shared_key": 99}),
            ("seed", {"shared_key": "old"}),
            ("recent", None),
        ],
        fresh_state={"shared_key": 99},
    )

    assert rebased == {"fresh_key": 1}

  def test_keeps_key_absent_from_read_state_when_writer_predates_boundary(
      self,
  ):
    """A key absent from the read state is kept when position cannot blame it.

    The key was absent when the tool read the state and storage has it
    now. That may be a concurrent writer adding it after the read, or an
    older event the stale snapshot never loaded: the two cannot be told
    apart from the durable state alone, so the position signal decides.
    Here the writer sorts before the boundary, so the tool's write is
    kept.
    """
    rebased = _rebase(
        {"new_key": 1, "fresh_key": 2},
        stale=[("recent", None)],
        fresh=[("concurrent", {"new_key": 5}), ("recent", None)],
        fresh_state={"new_key": 5},
    )

    assert rebased == {"new_key": 1, "fresh_key": 2}

  def test_keeps_write_when_retried_event_overlaid_the_read_state(self):
    """The read value comes from an earlier stale event when overlaid.

    A buffering service applies the failed event to the live session
    before the write fails at flush time, so the live session state
    holds the retried delta instead of the read values and cannot
    supply them. The latest earlier stale event that wrote the key
    still holds the value the tool read, so an unchanged key survives.
    """
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[
            ("earlier", {"shared_key": 1}),
            ("failed", {"shared_key": 9}),
        ],
        fresh=[
            ("earlier", {"shared_key": 1}),
            ("concurrent", {"other_key": 99}),
        ],
        fresh_state={"shared_key": 1, "other_key": 99},
        retried_event_id="failed",
    )

    assert rebased == {"shared_key": "tool", "fresh_key": 1}

  def test_unknown_before_value_falls_back_to_position(self):
    """With no earlier writer and an overlaid read state, position decides.

    The retried event is in the stale snapshot and no earlier event wrote
    the key, so the read value cannot be recovered and only the position
    signal decides: a concurrent write after the boundary drops the key.
    """
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[("failed", {"shared_key": 9})],
        fresh=[("concurrent", {"shared_key": 99})],
        fresh_state={"shared_key": 99},
        retried_event_id="failed",
    )

    assert rebased == {"fresh_key": 1}

  def test_keeps_temp_keys(self):
    """Temporary keys never reach storage, so they are always kept."""
    rebased = _rebase(
        {"temp:scratch": 1, "shared_key": "tool"},
        stale=[("first", {"shared_key": 0})],
        fresh=[
            ("first", {"shared_key": 0}),
            ("concurrent", {"shared_key": 99}),
        ],
        fresh_state={"shared_key": 99},
    )

    assert rebased == {"temp:scratch": 1}

  def test_json_form_equality_is_not_a_concurrent_change(self):
    """A value that only changed by JSON normalization is not concurrent."""
    rebased = _rebase(
        {"when": "tool"},
        stale=[("first", {"when": datetime.datetime(2026, 1, 2, 3, 4, 5)})],
        fresh=[("first", {"when": datetime.datetime(2026, 1, 2, 3, 4, 5)})],
        fresh_state={"when": "2026-01-02T03:04:05"},
    )

    assert rebased == {"when": "tool"}

  def test_snapshot_keeps_valid_write_after_preexisting_skew(self):
    """A snapshot baseline survives history that is already skewed.

    Balance=2 committed last but carries an older timestamp than the
    balance=0 event, so event order says the tool read 0 while the
    effective state it read held 2. The snapshot is that effective
    state, so the concurrent writer (who did not touch balance) does
    not make the tool's write look conflicting.
    """
    rebased = _rebase(
        {"balance": 9, "other": 1},
        stale=[("ev2", {"balance": 2}), ("ev0", {"balance": 0})],
        fresh=[("ev2", {"balance": 2}), ("ev0", {"balance": 0})],
        fresh_state={"balance": 2, "other": 0},
        before_state={"balance": 2, "other": 0},
    )

    assert rebased == {"balance": 9, "other": 1}

  def test_snapshot_drops_skewed_concurrent_add(self):
    """A concurrent add sorting before the boundary is dropped.

    The key was absent when the tool read the state, and storage has it
    now. The snapshot is the effective read state, so unlike the
    event-derived read value there is no truncated-load ambiguity: an
    older event the snapshot never loaded would have put the key in the
    effective state, so a fresh value can only be a concurrent add.
    """
    rebased = _rebase(
        {"new_key": 1, "fresh_key": 2},
        stale=[("recent", None)],
        fresh=[("concurrent", {"new_key": 5}), ("recent", None)],
        fresh_state={"new_key": 5},
        before_state={},
    )

    assert rebased == {"fresh_key": 2}

  def test_snapshot_keeps_write_from_omitted_event(self):
    """A write to a key from an event the load never saw is kept.

    The stale snapshot was truncated, so the older event that wrote
    `shared_key` is missing from it — but the effective state the tool
    read still holds that value, and the snapshot carries it. The key
    is unchanged in storage, so the tool's write survives.
    """
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[("recent", None)],
        fresh=[
            ("old", {"shared_key": "old"}),
            ("recent", None),
            ("concurrent", {"other_key": 99}),
        ],
        fresh_state={"shared_key": "old", "other_key": 99},
        before_state={"shared_key": "old"},
    )

    assert rebased == {"shared_key": "tool", "fresh_key": 1}

  def test_snapshot_drops_concurrent_delete(self):
    """A key the concurrent writer deleted keeps the deletion."""
    rebased = _rebase(
        {"shared_key": "tool", "fresh_key": 1},
        stale=[("first", {"shared_key": "old"})],
        fresh=[("first", {"shared_key": "old"})],
        fresh_state={},
        before_state={"shared_key": "old"},
    )

    assert rebased == {"fresh_key": 1}

  def test_snapshot_keeps_temp_keys(self):
    """Temporary keys are always kept, even with a snapshot baseline."""
    rebased = _rebase(
        {"temp:scratch": 1, "shared_key": "tool"},
        stale=[("first", {"shared_key": 0})],
        fresh=[
            ("first", {"shared_key": 0}),
            ("concurrent", {"shared_key": 99}),
        ],
        fresh_state={"shared_key": 99},
        before_state={"shared_key": 0},
    )

    assert rebased == {"temp:scratch": 1}

  def test_snapshot_ignores_position_when_value_is_unchanged(self):
    """A later event writing the same value is not a concurrent change.

    The position signal would drop the key because a fresh event after
    the boundary wrote it, but the durable value never moved from what
    the tool read, so with a snapshot baseline the write is kept.
    """
    rebased = _rebase(
        {"shared_key": "tool"},
        stale=[("first", {"shared_key": 0})],
        fresh=[
            ("first", {"shared_key": 0}),
            ("concurrent", {"shared_key": 0}),
        ],
        fresh_state={"shared_key": 0},
        before_state={"shared_key": 0},
    )

    assert rebased == {"shared_key": "tool"}

  def test_snapshot_drops_bool_to_number_change(self):
    """A concurrent change from False to 0 is a real change.

    Python equates False and 0, but JSON does not: a writer that changed
    a boolean flag to the number 0 changed the value, so the tool's
    write to the same key must not overwrite it.
    """
    rebased = _rebase(
        {"flag": True},
        stale=[],
        fresh=[],
        fresh_state={"flag": 0},
        before_state={"flag": False},
    )

    assert rebased == {}
