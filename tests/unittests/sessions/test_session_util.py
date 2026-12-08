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
from google.adk.sessions._session_util import decode_model
from google.adk.sessions._session_util import derive_scoped_session_id
from google.adk.sessions._session_util import event_fields_not_stored
from google.adk.sessions._session_util import extract_state_delta
from google.adk.sessions._session_util import make_json_safe_state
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
