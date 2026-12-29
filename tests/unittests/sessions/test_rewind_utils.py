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

"""Unit tests for _rewind_utils helper module."""

from __future__ import annotations

import copy
import json
import math
from collections import OrderedDict
from typing import Any
from unittest import mock

from google.adk.artifacts.base_artifact_service import BaseArtifactService
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.errors import InvocationNotFoundError
from google.adk.errors.input_validation_error import InputValidationError
from google.adk.errors.not_found_error import NotFoundError
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.sessions import _rewind_utils
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.genai import types
import pytest


async def test_compute_state_delta_reverts_state_to_rewind_point():
  """State delta restores modified keys and removes keys added after rewind point."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"count": 5, "new_key": "val", "app:stay": "app_val"},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"count": 1}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(state_delta={"count": 5, "new_key": "val"}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert delta["count"] == 1
  assert delta["new_key"] is None
  assert "app:stay" not in delta


async def test_compute_state_delta_leaves_state_without_events_untouched() -> (
    None
):
  """Keys that no undone event wrote are left out of the rewind delta."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"tenant_id": "t1", "k1": "v1", "k2": "v2"},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"k1": "v1"}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(state_delta={"k2": "v2"}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert delta == {"k2": None}


async def test_compute_state_delta_clears_overwritten_initial_key() -> None:
  """An initial key an undone event overwrote is cleared, not restored."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"mode": "b"},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"mode": "b"}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 0)

  assert delta == {"mode": None}


async def test_compute_state_delta_for_rewind_ignores_temp_keys():
  """compute_state_delta_for_rewind must exclude temp:-prefixed state keys."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"k1": "v2", "temp:scratch": "ephemeral", "app:global": 1},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"k1": "v1"}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(
                  state_delta={"k1": "v2", "temp:scratch": "ephemeral"}
              ),
          ),
      ],
  )
  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)
  assert delta == {"k1": "v1"}
  assert "temp:scratch" not in delta


def _assert_same_value_and_type(actual: Any, expected: Any) -> None:
  """Asserts two values are equal and share a type at every nesting level."""
  assert type(actual) is type(expected), (actual, expected)
  if isinstance(expected, dict):
    assert len(actual) == len(expected)
    expected_by_typed_key = {
        (type(key), key): value for key, value in expected.items()
    }
    actual_by_typed_key = {
        (type(key), key): value for key, value in actual.items()
    }
    assert actual_by_typed_key.keys() == expected_by_typed_key.keys(), (
        actual,
        expected,
    )
    for typed_key, expected_value in expected_by_typed_key.items():
      _assert_same_value_and_type(
          actual_by_typed_key[typed_key], expected_value
      )
  elif isinstance(expected, (list, tuple)):
    assert len(actual) == len(expected)
    for actual_item, expected_item in zip(actual, expected):
      _assert_same_value_and_type(actual_item, expected_item)
  else:
    assert actual == expected


@pytest.mark.parametrize(
    "value_at_rewind, current_value",
    [
        pytest.param(True, 1, id="bool_to_int"),
        pytest.param(False, 0, id="false_to_zero"),
        pytest.param(1, 1.0, id="int_to_float"),
        pytest.param(
            {"active": False, "retries": 2},
            {"active": 0, "retries": 2.0},
            id="nested_dict",
        ),
        pytest.param([True, 1], [1, 1.0], id="nested_list"),
        pytest.param(
            {"items": [{"enabled": True}, 1]},
            {"items": [{"enabled": 1}, 1.0]},
            id="dict_in_list",
        ),
        pytest.param(("a", True), ("a", 1), id="nested_tuple"),
        pytest.param(
            {True: "ok"}, {1: "ok"}, id="dict_bool_key_to_int_key"
        ),
        pytest.param(
            {1: "ok"}, {1.0: "ok"}, id="dict_int_key_to_float_key"
        ),
    ],
)
async def test_compute_state_delta_restores_value_whose_type_changed(
    value_at_rewind, current_value
):
  """A value whose type changed is restored though it compares equal."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"setting": current_value},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"setting": value_at_rewind}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(state_delta={"setting": current_value}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert list(delta) == ["setting"]
  _assert_same_value_and_type(delta["setting"], value_at_rewind)


@pytest.mark.parametrize(
    "value_at_rewind, current_value",
    [
        pytest.param(0.0, -0.0, id="positive_to_negative_zero"),
        pytest.param(-0.0, 0.0, id="negative_to_positive_zero"),
        pytest.param(
            {"offset": 0.0, "scale": 1.5},
            {"offset": -0.0, "scale": 1.5},
            id="zero_nested_in_dict",
        ),
        pytest.param([0.0, 2.5], [-0.0, 2.5], id="zero_nested_in_list"),
        pytest.param((0.0, 2.5), (-0.0, 2.5), id="zero_nested_in_tuple"),
    ],
)
async def test_compute_state_delta_restores_signed_zero(
    value_at_rewind, current_value
):
  """A zero whose sign flipped is restored though 0.0 == -0.0."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"setting": current_value},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"setting": value_at_rewind}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(state_delta={"setting": current_value}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert list(delta) == ["setting"]
  restored = delta["setting"]
  if isinstance(restored, (dict, list, tuple)):
    assert repr(restored) == repr(value_at_rewind)
  else:
    assert math.copysign(1.0, restored) == math.copysign(
        1.0, value_at_rewind
    )


async def test_compute_state_delta_restores_ordered_dict_key_order():
  """OrderedDicts with the same keys in a different order are not equal."""
  value_at_rewind = OrderedDict([("a", 1), ("b", 2)])
  current_value = OrderedDict([("b", 2), ("a", 1)])
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"setting": current_value},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"setting": value_at_rewind}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(state_delta={"setting": current_value}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert list(delta) == ["setting"]
  assert isinstance(delta["setting"], OrderedDict)
  assert list(delta["setting"]) == ["a", "b"]


async def test_compute_state_delta_leaves_same_order_ordered_dict_untouched():
  """OrderedDicts with the same keys in the same order stay out of the delta."""
  value = OrderedDict([("a", 1), ("b", 2)])
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"setting": copy.deepcopy(value)},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"setting": value}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(
                  state_delta={"setting": copy.deepcopy(value)}
              ),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert delta == {}


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(True, id="bool"),
        pytest.param(1, id="int"),
        pytest.param(1.0, id="float"),
        pytest.param({"active": False, "retries": 2}, id="dict"),
        pytest.param([True, 1, "x"], id="list"),
        pytest.param(("a", 2), id="tuple"),
    ],
)
async def test_compute_state_delta_leaves_same_typed_equal_value_untouched(
    value,
):
  """A value equal at the rewind point with the same type is not re-sent."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"setting": copy.deepcopy(value)},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"setting": value}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(
                  state_delta={"setting": copy.deepcopy(value)}
              ),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert delta == {}


async def test_compute_state_delta_leaves_reordered_dict_untouched() -> None:
  """The same keys in a different insertion order are still treated as equal."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={"setting": {"b": 2, "a": 1}},
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(
                  state_delta={"setting": {"a": 1, "b": 2}}
              ),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(
                  state_delta={"setting": {"b": 2, "a": 1}}
              ),
          ),
      ],
  )

  delta = await _rewind_utils.compute_state_delta_for_rewind(session, 1)

  assert delta == {}


async def test_compute_artifact_delta_returns_empty_when_no_artifact_service():
  """Without an artifact service, artifact delta computation returns empty dict."""
  session = Session(id="s1", app_name="app", user_id="u1", events=[])
  delta = await _rewind_utils.compute_artifact_delta_for_rewind(session, 0)
  assert delta == {}


async def test_compute_artifact_delta_records_version_returned_by_service():
  """The artifact delta holds the version save_artifact returned."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(artifact_delta={"report.txt": 0}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(artifact_delta={"report.txt": 1}),
          ),
      ],
  )
  artifact_service = mock.AsyncMock()
  artifact_service.load_artifact.return_value = types.Part.from_text(
      text="first"
  )
  artifact_service.get_artifact_version.return_value = None
  artifact_service.save_artifact.return_value = 7

  delta = await _rewind_utils.compute_artifact_delta_for_rewind(
      session, 1, artifact_service=artifact_service, app_name="app"
  )

  assert delta == {"report.txt": 7}


async def test_compute_artifact_delta_requires_app_name():
  """Rewinding an artifact with no app name anywhere raises InputValidationError."""
  session = Session(
      id="s1",
      app_name="",
      user_id="u1",
      events=[
          Event(invocation_id="inv1"),
          Event(
              invocation_id="inv2",
              actions=EventActions(artifact_delta={"f.txt": 0}),
          ),
      ],
  )

  artifact_service = mock.create_autospec(BaseArtifactService, instance=True)

  with pytest.raises(InputValidationError, match="app_name"):
    await _rewind_utils.compute_artifact_delta_for_rewind(
        session, 1, artifact_service=artifact_service
    )
  artifact_service.save_artifact.assert_not_called()


async def test_compute_artifact_delta_falls_back_to_the_session_app_name():
  """An omitted app_name is taken from the session the artifacts belong to."""
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      events=[
          Event(invocation_id="inv1"),
          Event(
              invocation_id="inv2",
              actions=EventActions(artifact_delta={"f.txt": 0}),
          ),
      ],
  )

  artifact_service = mock.create_autospec(BaseArtifactService, instance=True)
  artifact_service.save_artifact.return_value = 1

  delta = await _rewind_utils.compute_artifact_delta_for_rewind(
      session, 1, artifact_service=artifact_service
  )

  assert delta == {"f.txt": 1}
  assert artifact_service.save_artifact.await_args.kwargs["app_name"] == "app"


async def test_rewind_session_raises_when_invocation_not_found():
  """Rewinding to an invocation id not present in session raises InvocationNotFoundError."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="app", user_id="u1", session_id="s1"
  )

  with pytest.raises(
      InvocationNotFoundError, match="Invocation ID not found"
  ) as exc_info:
    await _rewind_utils.rewind_session(
        session_service=session_service,
        session=session,
        rewind_before_invocation_id="inv_missing",
    )
  assert isinstance(exc_info.value, NotFoundError)
  assert isinstance(exc_info.value, ValueError)


async def test_rewind_session_appends_rewind_event_with_deltas():
  """Successful rewind appends a user rewind event carrying state and artifact deltas."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  event1 = Event(
      invocation_id="inv1",
      author="user",
      actions=EventActions(state_delta={"k": "v1"}),
  )
  event2 = Event(
      invocation_id="inv2",
      author="user",
      actions=EventActions(state_delta={"k": "v2"}),
  )
  await session_service.append_event(session, event1)
  await session_service.append_event(session, event2)

  await _rewind_utils.rewind_session(
      session_service=session_service,
      session=session,
      rewind_before_invocation_id="inv2",
  )

  rewound_session = await session_service.get_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  assert len(rewound_session.events) == 3
  last_event = rewound_session.events[-1]
  assert last_event.actions.rewind_before_invocation_id == "inv2"
  assert last_event.actions.state_delta == {"k": "v1"}


async def test_rewind_session_restores_type_of_state_value():
  """Rewinding restores a state value that compares equal with a new type."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv1",
          author="user",
          actions=EventActions(state_delta={"enabled": True, "limit": 1}),
      ),
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv2",
          author="user",
          actions=EventActions(state_delta={"enabled": 1, "limit": 1.0}),
      ),
  )

  await _rewind_utils.rewind_session(
      session_service=session_service,
      session=session,
      rewind_before_invocation_id="inv2",
  )

  rewound_session = await session_service.get_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  assert rewound_session.state["enabled"] is True
  assert type(rewound_session.state["limit"]) is int
  assert rewound_session.state["limit"] == 1


async def test_rewind_session_restores_signed_zero_nested_float():
  """Rewinding restores a zero sign that changed inside a nested container."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv1",
          author="user",
          actions=EventActions(state_delta={"metrics": {"offset": 0.0}}),
      ),
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv2",
          author="user",
          actions=EventActions(state_delta={"metrics": {"offset": -0.0}}),
      ),
  )

  await _rewind_utils.rewind_session(
      session_service=session_service,
      session=session,
      rewind_before_invocation_id="inv2",
  )

  rewound_session = await session_service.get_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  restored = rewound_session.state["metrics"]["offset"]
  assert math.copysign(1.0, restored) == 1.0


async def test_rewind_session_restores_dict_with_type_changed_key():
  """Rewinding restores a dict whose key changed type, e.g. True to 1."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv1",
          author="user",
          actions=EventActions(state_delta={"labels": {True: "ok"}}),
      ),
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv2",
          author="user",
          actions=EventActions(state_delta={"labels": {1: "ok"}}),
      ),
  )

  await _rewind_utils.rewind_session(
      session_service=session_service,
      session=session,
      rewind_before_invocation_id="inv2",
  )

  rewound_session = await session_service.get_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  labels = rewound_session.state["labels"]
  assert list(labels) == [True]
  assert type(next(iter(labels))) is bool
  assert json.dumps(labels) == '{"true": "ok"}'


async def test_rewind_session_uses_custom_delta_callbacks():
  """Custom compute_state_delta and compute_artifact_delta are called during rewind."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  event = Event(
      invocation_id="inv1",
      author="user",
  )
  await session_service.append_event(session, event)

  custom_state_called = False
  custom_artifact_called = False

  async def mock_compute_state(s, idx):
    nonlocal custom_state_called
    custom_state_called = True
    return {"custom_key": "custom_val"}

  async def mock_compute_artifact(s, idx):
    nonlocal custom_artifact_called
    custom_artifact_called = True
    return {"art.txt": 2}

  await _rewind_utils.rewind_session(
      session_service=session_service,
      session=session,
      rewind_before_invocation_id="inv1",
      compute_state_delta=mock_compute_state,
      compute_artifact_delta=mock_compute_artifact,
  )

  assert custom_state_called
  assert custom_artifact_called
  last_event = session.events[-1]
  assert last_event.actions.state_delta == {"custom_key": "custom_val"}
  assert last_event.actions.artifact_delta == {"art.txt": 2}


def _session_for_state_rewind() -> Session:
  return Session(
      id="s1",
      app_name="app",
      user_id="u1",
      state={
          "app:first_in_dict": "global",
          "user:second_in_dict": "pref",
          "temp:third_in_dict": "scratch",
          "added_after_rewind": "should_be_cleared",
      },
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(
                  state_delta={
                      "app:first_in_dict": "global",
                      "restored_key": "original",
                      "cleared_before_rewind": "temp_val",
                  }
              ),
          ),
          Event(
              invocation_id="inv1",
              actions=EventActions(state_delta={"cleared_before_rewind": None}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(
                  state_delta={
                      "added_after_rewind": "should_be_cleared",
                      "cleared_before_rewind": "re_added",
                  }
              ),
          ),
      ],
  )


async def test_compute_state_delta_restores_keys_and_skips_prefixed():
  """Keys added after the rewind point are cleared, prefixed ones untouched."""
  delta = await _rewind_utils.compute_state_delta_for_rewind(
      _session_for_state_rewind(), 2
  )
  assert delta == {"restored_key": "original", "added_after_rewind": None}


async def test_rewind_session_rewinds_to_first_event_of_invocation():
  """Rewinding before a multi-event invocation undoes all of its events."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="app", user_id="u1", session_id="s1"
  )
  for invocation_id, step in [
      ("inv1", "from_inv1"),
      ("inv2", "from_inv2_first_event"),
      ("inv2", "from_inv2_second_event"),
  ]:
    await session_service.append_event(
        session,
        Event(
            invocation_id=invocation_id,
            author="user",
            actions=EventActions(state_delta={"step": step}),
        ),
    )

  await _rewind_utils.rewind_session(
      session_service=session_service,
      session=session,
      rewind_before_invocation_id="inv2",
  )

  assert session.state["step"] == "from_inv1"


_DOC_V0 = types.Part.from_text(text="doc v0")
_UNCHANGED = types.Part.from_text(text="unchanged")


async def _rewind_artifacts() -> tuple[dict[str, int], InMemoryArtifactService]:
  """Rewinds a session whose second invocation changed several artifacts."""
  artifact_service = InMemoryArtifactService()
  for filename, artifact in [
      ("doc.txt", _DOC_V0),
      ("unchanged.txt", _UNCHANGED),
      ("user:profile.txt", types.Part.from_text(text="user scoped")),
      ("doc.txt", types.Part.from_text(text="doc v1")),
      ("later.txt", types.Part.from_text(text="created in inv2")),
  ]:
    await artifact_service.save_artifact(
        app_name="app",
        user_id="u1",
        session_id="s1",
        filename=filename,
        artifact=artifact,
    )
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(
                  artifact_delta={
                      "doc.txt": 0,
                      "unchanged.txt": 0,
                      "missing_in_store.txt": 0,
                      "user:profile.txt": 0,
                  }
              ),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(
                  artifact_delta={
                      "doc.txt": 1,
                      "later.txt": 0,
                      "missing_in_store.txt": 1,
                      "user:profile.txt": 0,
                  }
              ),
          ),
      ],
  )
  delta = await _rewind_utils.compute_artifact_delta_for_rewind(
      session, 1, artifact_service=artifact_service, app_name="app"
  )
  return delta, artifact_service


async def _load(
    artifact_service: InMemoryArtifactService, filename: str
) -> types.Part | None:
  return await artifact_service.load_artifact(
      app_name="app", user_id="u1", session_id="s1", filename=filename
  )


async def test_compute_artifact_delta_rewinds_only_changed_session_artifacts():
  """Unchanged and user-scoped artifacts are skipped; a missing one tombstones."""
  delta, artifact_service = await _rewind_artifacts()

  assert delta == {"doc.txt": 2, "later.txt": 1, "missing_in_store.txt": 0}
  assert await _load(artifact_service, "missing_in_store.txt") is None
  assert await _load(artifact_service, "unchanged.txt") == _UNCHANGED


@pytest.mark.parametrize(
    "metadata_at_rewind_point, expected_restored_metadata",
    [
        pytest.param({"unit": "km"}, {"unit": "km"}, id="metadata_restored"),
        pytest.param(None, {}, id="no_metadata_stays_empty"),
    ],
)
async def test_compute_artifact_delta_restores_custom_metadata(
    metadata_at_rewind_point, expected_restored_metadata
):
  """The restored version keeps the rewind-point version's custom metadata."""
  artifact_service = InMemoryArtifactService()
  for text, custom_metadata in [
      ("Riverside,5", metadata_at_rewind_point),
      ("Lakeside,8", {"unit": "mi"}),
  ]:
    await artifact_service.save_artifact(
        app_name="app",
        user_id="u1",
        session_id="s1",
        filename="route.csv",
        artifact=types.Part.from_text(text=text),
        custom_metadata=custom_metadata,
    )
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(artifact_delta={"route.csv": 0}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(artifact_delta={"route.csv": 1}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_artifact_delta_for_rewind(
      session, 1, artifact_service=artifact_service, app_name="app"
  )

  assert delta == {"route.csv": 2}
  restored = await artifact_service.get_artifact_version(
      app_name="app", user_id="u1", session_id="s1", filename="route.csv"
  )
  assert restored is not None
  assert restored.version == 2
  assert restored.custom_metadata == expected_restored_metadata
  assert await _load(artifact_service, "route.csv") == types.Part.from_text(
      text="Riverside,5"
  )


async def test_compute_artifact_delta_tombstone_has_no_custom_metadata():
  """An artifact added after the rewind point is tombstoned without metadata."""
  artifact_service = InMemoryArtifactService()
  await artifact_service.save_artifact(
      app_name="app",
      user_id="u1",
      session_id="s1",
      filename="later.csv",
      artifact=types.Part.from_text(text="created in inv2"),
      custom_metadata={"unit": "mi"},
  )
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      events=[
          Event(invocation_id="inv1"),
          Event(
              invocation_id="inv2",
              actions=EventActions(artifact_delta={"later.csv": 0}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_artifact_delta_for_rewind(
      session, 1, artifact_service=artifact_service, app_name="app"
  )

  assert delta == {"later.csv": 1}
  tombstone = await artifact_service.get_artifact_version(
      app_name="app", user_id="u1", session_id="s1", filename="later.csv"
  )
  assert tombstone is not None
  assert tombstone.custom_metadata == {}


@pytest.mark.parametrize(
    "version_lookup",
    [
        pytest.param({"return_value": None}, id="version_not_found"),
        pytest.param(
            {"side_effect": NotImplementedError}, id="version_not_supported"
        ),
    ],
)
async def test_compute_artifact_delta_restores_data_without_version_metadata(
    version_lookup,
):
  """If the version metadata is unavailable, the data is still restored."""
  restored_part = types.Part.from_text(text="first")
  artifact_service = mock.create_autospec(BaseArtifactService, instance=True)
  artifact_service.load_artifact.return_value = restored_part
  artifact_service.get_artifact_version.configure_mock(**version_lookup)
  artifact_service.save_artifact.return_value = 2
  session = Session(
      id="s1",
      app_name="app",
      user_id="u1",
      events=[
          Event(
              invocation_id="inv1",
              actions=EventActions(artifact_delta={"route.csv": 0}),
          ),
          Event(
              invocation_id="inv2",
              actions=EventActions(artifact_delta={"route.csv": 1}),
          ),
      ],
  )

  delta = await _rewind_utils.compute_artifact_delta_for_rewind(
      session, 1, artifact_service=artifact_service, app_name="app"
  )

  assert delta == {"route.csv": 2}
  artifact_service.get_artifact_version.assert_awaited_once_with(
      app_name="app",
      user_id="u1",
      session_id="s1",
      filename="route.csv",
      version=0,
  )
  save_kwargs = artifact_service.save_artifact.await_args.kwargs
  assert save_kwargs["artifact"] == restored_part
  assert save_kwargs["custom_metadata"] is None
