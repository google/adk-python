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
"""Utility functions for session service."""

from __future__ import annotations

import hashlib
import logging
from typing import Any
from typing import cast
from typing import Iterable
from typing import TypeVar

from pydantic import BaseModel
from pydantic_core import PydanticSerializationError
from pydantic_core import to_jsonable_python

from ..errors._stale_session_error import StaleSessionError
from ..events.event import Event
from ..events.event_actions import _coerce_non_utf8_bytes
from ..events.event_actions import _make_json_serializable
from .session import Session
from .state import State

logger = logging.getLogger("google_adk." + __name__)

M = TypeVar("M", bound=BaseModel)

_reported_lossy_storage: set[str] = set()


def is_stale_conflict(error: BaseException) -> bool:
  """Returns whether the error is (or wraps) a stale-session conflict.

  Buffered services report a failed write as `SessionPersistenceError`
  whose cause is the underlying error.
  """
  return isinstance(error, StaleSessionError) or isinstance(
      error.__cause__, StaleSessionError
  )


_MISSING: Any = object()


def _state_values_equal(first: Any, second: Any) -> bool:
  """Returns whether two state values are equal as stored.

  Stored values are JSON-normalized, so a value read back from storage can
  differ in type from the object the writer held (for example, a datetime
  becomes an ISO string). Comparing the JSON forms keeps that from looking
  like a concurrent change. The comparison is type-strict within JSON: a
  boolean is not equal to a number, so a concurrent change from `False`
  to `0` is a real change.
  """
  if first is second:
    return True
  try:
    first_json = to_jsonable_python(first)
    second_json = to_jsonable_python(second)
  except Exception:  # pylint: disable=broad-exception-caught
    return False
  return _json_values_equal(first_json, second_json)


def _json_values_equal(first: Any, second: Any) -> bool:
  """Returns whether two JSON-normalized values are equal, type-strictly."""
  if isinstance(first, bool) or isinstance(second, bool):
    return (
        isinstance(first, bool) and isinstance(second, bool) and first == second
    )
  if isinstance(first, (int, float)) and isinstance(second, (int, float)):
    return first == second
  if isinstance(first, list) and isinstance(second, list):
    return len(first) == len(second) and all(
        _json_values_equal(a, b) for a, b in zip(first, second)
    )
  if isinstance(first, dict) and isinstance(second, dict):
    return first.keys() == second.keys() and all(
        _json_values_equal(first[key], second[key]) for key in first
    )
  return type(first) is type(second) and first == second


def rebase_state_delta(
    state_delta: dict[str, Any],
    stale_events: list[Event],
    fresh_events: list[Event],
    *,
    fresh_state: dict[str, Any] | None = None,
    retried_event_id: str | None = None,
    before_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Returns `state_delta` without keys a concurrent writer changed.

  The delta was computed from the stale snapshot, so appending it after a
  reload would overwrite the concurrent writer's update: the service
  merges deltas last-writer-wins. With a read baseline, a key whose stored
  value moved since the read was changed by someone else. Without one,
  two signals decide: a fresh event after the stale snapshot's newest
  event that wrote the key, or a fresh state value that differs from the
  value the tool read. Temporary keys never reach storage, so they are kept.
  """
  if before_state is not None and fresh_state is not None:
    kept: dict[str, Any] = {}
    for key, value in state_delta.items():
      if key.startswith(State.TEMP_PREFIX):
        kept[key] = value
        continue
      if key not in before_state:
        if key not in fresh_state:
          # The tool's own new key, untouched by anyone else.
          kept[key] = value
        # Otherwise a concurrent writer added it after the read.
        continue
      if key not in fresh_state:
        # A concurrent writer deleted it after the read.
        continue
      if _state_values_equal(fresh_state[key], before_state[key]):
        kept[key] = value
    return kept

  boundary = -1
  if stale_events:
    stale_ids = {event.id for event in stale_events}
    seen: set[str] = set()
    for index, event in enumerate(fresh_events):
      if event.id in stale_ids and event.id not in seen:
        seen.add(event.id)
        boundary = max(boundary, index)
        if len(seen) == len(stale_ids):
          break
  position_changed_keys: set[str] = set()
  for event in fresh_events[boundary + 1 :]:
    if event.actions:
      position_changed_keys.update(event.actions.state_delta or {})

  kept: dict[str, Any] = {}
  for key, value in state_delta.items():
    if key in position_changed_keys:
      continue
    if key.startswith(State.TEMP_PREFIX):
      kept[key] = value
      continue
    if fresh_state is None:
      kept[key] = value
      continue
    before_known, before = _read_before_value(
        key, stale_events, retried_event_id
    )
    if not before_known:
      kept[key] = value
      continue
    if key not in fresh_state:
      # The key is not in storage: nothing stored overwrote it. A key
      # the stale snapshot holds only in memory (for example, written
      # earlier in this run and not yet flushed) is not a concurrent
      # change.
      kept[key] = value
      continue
    if _state_values_equal(fresh_state[key], before):
      kept[key] = value
  return kept


def with_rebased_delta(event: Event, rebased_delta: dict[str, Any]) -> Event:
  """Returns a copy of `event` with its state delta replaced.

  Callers only use it when the rebased delta differs from the event's
  own, so `event.actions` is always present here.
  """
  actions = event.actions
  if actions is None:
    return event
  return event.model_copy(
      update={
          "actions": actions.model_copy(update={"state_delta": rebased_delta})
      }
  )


_ADK_CONFIRMATION_READ_BASELINE = "_adk_confirmation_read_baseline"


def capture_confirmation_read_baseline(session: Session) -> None:
  """Snapshots the effective session state before a confirmed batch runs.

  The snapshot is the read baseline for the batch's state deltas: a later
  rebase compares each delta key against it instead of deriving the read
  value from event order. It is stored on the session object, not in the
  state dict or any event, and carried across reloads by `rebind_session`.
  The copy is detached and JSON-normalized, so the batch's own writes
  into the live state cannot move it.
  """
  object.__setattr__(
      session,
      _ADK_CONFIRMATION_READ_BASELINE,
      make_json_safe_state(session.state),
  )


def get_confirmation_read_baseline(session: Session) -> dict[str, Any] | None:
  """Returns the read baseline captured for the current confirmed batch."""
  baseline = getattr(session, _ADK_CONFIRMATION_READ_BASELINE, None)
  return baseline if isinstance(baseline, dict) else None


def clear_confirmation_read_baseline(session: Session) -> None:
  """Drops the read baseline captured for the confirmed batch just run.

  The baseline belongs to one batch: a later event's rebase must compare
  against its own read, not this batch's. Without the clear, the stale
  baseline would drop a later write whose value happens to differ from
  the old read.
  """
  if hasattr(session, _ADK_CONFIRMATION_READ_BASELINE):
    object.__delattr__(session, _ADK_CONFIRMATION_READ_BASELINE)


def _read_before_value(
    key: str,
    stale_events: list[Event],
    retried_event_id: str | None,
) -> tuple[bool, Any]:
  """Returns the value the tool read for `key`, if it can be known.

  The latest earlier stale event that wrote the key determines the read
  value, excluding the retried event itself: its delta holds the tool's
  new values, not the read ones. A batch's results are merged into one
  event before they are appended, so the other delta-writing events in
  the snapshot predate the read. When no earlier event wrote the key,
  the read value is unknown. Returns a (known, value) pair.
  """
  for event in reversed(stale_events):
    if event.id == retried_event_id:
      continue
    if event.actions and key in (event.actions.state_delta or {}):
      return True, event.actions.state_delta[key]
  return False, _MISSING


def rebind_session(session: Session, fresh_session: Session) -> Session:
  """Returns the freshly loaded session with temp state carried over.

  Use the returned object for later appends. Services that reject a failed
  write by session-object identity (for example, a buffering service whose
  queued write went stale) refuse the stale object, so refreshing it in
  place is not enough. All reads of the current session go through the
  invocation context, so rebinding it there is sufficient. Invocation-local
  temporary state (``temp:`` keys, never persisted) is copied onto the
  fresh session; everything else comes from storage.

  The stale object's events and state are also refreshed in place to the
  freshly loaded values, so code that already holds a view of them (for
  example, a node Context whose State was built from the stale state
  dictionary) observes the reload instead of reading pre-conflict values
  and computing a later update from them. The fresh session is then
  bound to that same state dictionary object, so a later reload
  refreshes the dictionary every surviving view observes, instead of
  leaving those views detached on an earlier copy. The stale object
  itself stays unusable for appends: its storage marker is untouched,
  so a later append with it still fails the revision check.

  Args:
    session: The stale in-memory session to replace.
    fresh_session: The freshly loaded session to use instead.

  Returns:
    The fresh session, sharing the refreshed state dictionary.
  """
  temp_state = {
      key: value
      for key, value in session.state.items()
      if key.startswith(State.TEMP_PREFIX)
  }
  session.events[:] = fresh_session.events
  session.state.clear()
  session.state.update(fresh_session.state)
  session.state.update(temp_state)
  fresh_session.state = session.state
  baseline = get_confirmation_read_baseline(session)
  if baseline is not None:
    # The batch the snapshot was taken for is still running on the new
    # session, so the baseline moves with the rebind.
    object.__setattr__(fresh_session, _ADK_CONFIRMATION_READ_BASELINE, baseline)
  return fresh_session


def decode_model(data: object | None, model_cls: type[M]) -> M | None:
  """Decodes a pydantic model object from a JSON dictionary."""
  # Guard against primitive non-dict values (e.g. a legacy/corrupted "null" string
  # persisted in place of SQL NULL). Passing those to model_validate would
  # raise a ValidationError and break session replay in get_session().
  # We allow dicts and other objects (like PydanticNamespace in tests).
  if data is None or isinstance(
      data, (str, int, float, bool, list, set, tuple, bytes)
  ):
    return None
  return model_cls.model_validate(data)


def extract_state_delta(
    state: dict[str, Any],
) -> dict[str, dict[str, Any]]:
  """Extracts app, user, and session state deltas from a state dictionary."""
  deltas: dict[str, dict[str, Any]] = {
      "app": {},
      "user": {},
      "session": {},
  }
  if state:
    for key in state.keys():
      if key.startswith(State.APP_PREFIX):
        deltas["app"][key.removeprefix(State.APP_PREFIX)] = state[key]
      elif key.startswith(State.USER_PREFIX):
        deltas["user"][key.removeprefix(State.USER_PREFIX)] = state[key]
      elif not key.startswith(State.TEMP_PREFIX):
        deltas["session"][key] = state[key]
  return deltas


def make_json_safe_state(state: dict[str, Any]) -> dict[str, Any]:
  """Coerces a state dictionary into a JSON-serializable form.

  Rich types such as datetimes, bytes, and Pydantic models are serialized
  faithfully. Non-UTF-8 `bytes` values are encoded as base64 strings and are not
  restored to `bytes` on read. Only when serialization fails is the dictionary
  re-serialized with the offending values (e.g. callables) replaced by their
  string representation, and a warning logged, so that a lossy write is
  diagnosable rather than silent.
  """
  try:
    try:
      return cast(dict[str, Any], to_jsonable_python(state))
    except (PydanticSerializationError, UnicodeDecodeError):
      return cast(
          dict[str, Any],
          to_jsonable_python(_coerce_non_utf8_bytes(state)),
      )
  except Exception:  # pylint: disable=broad-except
    logger.warning(
        "Failed to serialize session state; some values are not"
        " JSON-serializable (e.g. callables) and will be replaced with a"
        " string representation in the persisted state.",
        exc_info=True,
    )
    return cast(dict[str, Any], _make_json_serializable(state))


def event_fields_not_stored(stored_fields: Iterable[str]) -> list[str]:
  """Returns the event fields lost by a backend that keeps only `stored_fields`.

  A backend that writes an event as a fixed set of named fields has nowhere to
  put a field added to `Event` afterwards. Callers pass what their layout
  keeps, which is frozen, and the loss is derived from `Event`, so it stays
  accurate as `Event` grows rather than going stale.

  Args:
    stored_fields: Names of the event fields the backend's layout can hold.
  """
  return sorted(set(Event.model_fields) - set(stored_fields))


def warn_event_fields_not_stored(
    stored_fields: Iterable[str], *, cause: str, remedy: str
) -> None:
  """Reports, once per cause, the event fields a backend cannot store.

  Nothing downstream can tell a field the backend dropped from one that was
  never set, so an agent reading one back misbehaves with no error anywhere.

  Args:
    stored_fields: Names of the event fields the backend's layout can hold.
    cause: Why the backend is storing an event this way, as a sentence opener.
    remedy: What the reader can do to stop losing the fields.
  """
  dropped = event_fields_not_stored(stored_fields)
  if not dropped or cause in _reported_lossy_storage:
    return
  _reported_lossy_storage.add(cause)
  logger.warning(
      "%s. %d event fields are dropped on write and read back as unset: %s. %s",
      cause,
      len(dropped),
      ", ".join(dropped),
      remedy,
  )


def extract_json_safe_state_delta(
    state: dict[str, Any],
) -> dict[str, dict[str, Any]]:
  """Extracts state deltas coerced into a JSON-serializable form.

  Services that persist state to a JSON column must use this rather than
  `extract_state_delta`: a value that cannot be serialized is replaced with its
  string representation instead of failing the whole write.
  """
  return cast(
      dict[str, dict[str, Any]],
      make_json_safe_state(extract_state_delta(state)),
  )


def derive_scoped_session_id(
    app_name: str, user_id: str, session_id: str
) -> str:
  """Derives a deterministic session identifier scoped to app and user.

  Session IDs are only unique within an (app_name, user_id) pair, so all three
  components are length-prefixed before hashing into a fixed-length hex digest.

  Args:
    app_name: The app the session belongs to.
    user_id: The user the session belongs to.
    session_id: The session ID within the app and user.

  Returns:
    A deterministic SHA-256 hex digest uniquely scoped to the session tuple.
  """
  key = "|".join(
      f"{len(component)}:{component}"
      for component in (app_name, user_id, session_id)
  )
  return hashlib.sha256(key.encode("utf-8")).hexdigest()
