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

from collections.abc import Collection
from collections.abc import Iterator
import copy
import functools
from itertools import count
import logging
from threading import Lock
from threading import RLock
import weakref
from typing import Any
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from pydantic import BaseModel
  from pydantic import TypeAdapter

logger = logging.getLogger("google_adk." + __name__)

# Last validated snapshot recorded for a key under a shared delta dict,
# keyed by (delta id, key, schema) -> (handed-out container, snapshot
# copy, recording State id). States over the same value/delta dicts hand
# out the same container, so a sibling's private snapshot goes stale when
# another State records a valid nested write; the shared baseline lets
# its later rollback restore the recorded value instead of erasing the
# sibling write. Only States with the recording schema consult an entry.
# Entries live until every State that touched the delta has been
# collected (_delta_baseline_owners tracks them by id), so a sibling
# that outlives the recorder keeps the baseline.
_shared_snapshot_baselines_lock = RLock()
_shared_snapshot_baselines: dict[tuple[int, str, Any], tuple[Any, Any, int]] = (
    {}
)
_delta_baseline_owners: dict[int, set[int]] = {}


def _release_delta_baseline_owner(delta_id: int, owner_id: int) -> None:
  with _shared_snapshot_baselines_lock:
    owners = _delta_baseline_owners.get(delta_id)
    if owners is None:
      return
    owners.discard(owner_id)
    if owners:
      return
    _delta_baseline_owners.pop(delta_id, None)
    for registry_key in [
        k for k in _shared_snapshot_baselines if k[0] == delta_id
    ]:
      _shared_snapshot_baselines.pop(registry_key, None)


class StateSchemaError(TypeError):
  """Raised when a state mutation violates the declared state_schema."""


@functools.lru_cache(maxsize=256)
def _get_type_adapter(schema: type[BaseModel], key: str) -> TypeAdapter[Any]:
  """Returns a cached adapter preserving a field's annotation and metadata."""
  from pydantic import TypeAdapter

  return TypeAdapter(schema.model_fields[key].rebuild_annotation())


def _validate_state_entry(
    schema: type[BaseModel],
    key: str,
    value: Any,
) -> None:
  """Validates a single state key-value pair against a Pydantic schema.

  Raises StateSchemaError if the key is not in the schema or the value
  does not match the field's type annotation or constraints. Prefixed keys
  (any key containing ``:``) bypass validation: besides the app:, user: and
  temp: scopes, ADK keeps its own state under ``<owner>:<key>`` names.
  """
  if ":" in key:
    return

  fields = schema.model_fields
  if key not in fields:
    raise StateSchemaError(
        f"Key '{key}' is not declared in state schema "
        f"'{schema.__name__}'. Declared fields: {sorted(fields.keys())}"
    )

  from pydantic import ValidationError as PydanticValidationError

  try:
    _get_type_adapter(schema, key).validate_python(value)
  except PydanticValidationError as e:
    raise StateSchemaError(
        f"Value for '{key}' does not satisfy field '{key}' "
        f"({fields[key].rebuild_annotation()}) in '{schema.__name__}': {e}"
    ) from e


def _equals_its_json_form(value: Any) -> bool:
  """Whether value converts to JSON data equal to it."""
  from pydantic_core import to_jsonable_python

  try:
    return bool(to_jsonable_python(value, inf_nan_mode="null") == value)
  except Exception:  # pylint: disable=broad-exception-caught
    return False


class _StateAccesses:
  """Per-call state access provenance with a write order shared by the batch."""

  def __init__(self, lock: Lock, sequence: count[int]) -> None:
    self.lock = lock
    self.sequence = sequence
    self.writes: dict[str, tuple[int, Any]] = {}


class State:
  """A state dict that maintains the current value and the pending-commit delta.

  A write into a dict or list read from the state is detected when the delta
  is next recorded and checked against the schema there, so
  `state['tags'].append(1)` is rejected and rolled back where `tags` is
  declared `list[str]`. A container with no
  JSON form equal to it, as when it holds a protobuf message or a datetime, is
  left out of the delta, along with writes into it this state recorded earlier.
  If the same held container becomes JSON data again, tracking resumes and its
  final value is recorded.
  """

  APP_PREFIX = "app:"
  USER_PREFIX = "user:"
  TEMP_PREFIX = "temp:"

  def __init__(
      self,
      value: dict[str, Any],
      delta: dict[str, Any],
      schema: type[BaseModel] | None = None,
  ) -> None:
    """
    Args:
      value: The current value of the state dict.
      delta: The delta change to the current value that hasn't been committed.
      schema: Optional Pydantic model declaring the expected state keys and
        types.  When set, mutations are validated against this schema.
    """
    self._value = value
    self._delta = delta
    self._schema = schema
    self._snapshots: dict[str, tuple[Any, Any]] = {}
    self._baseline_cleanup_registered = False
    self._accesses: _StateAccesses | None = None
    # TODO: recorded keys are per State, so a container another context over
    # the same event re-records or makes non-JSON is not withdrawn.
    self._recorded_nested_keys: set[str] = set()
    # Snapshot keys whose container currently has no JSON form equal to it.
    # The snapshot is kept so tracking resumes if the same held container
    # becomes JSON data again. Withdrawn keys were recorded before, so a
    # JSON-equal return to their snapshot still owes the delta their
    # withdrawal took; non-JSON keys were never recorded.
    self._withdrawn_nested_keys: set[str] = set()
    self._non_json_nested_keys: set[str] = set()
    # Tracks values this State wrote to _value/_delta so another context
    # updating the shared session dict supersedes our stale pending delta.
    self._written_values: dict[str, Any] = {}

  def _drop_superseded_deltas(self, keys: Collection[str]) -> None:
    """Drops superseded pending deltas and refreshes snapshots for keys."""
    if keys:
      for k in [k for k in self._written_values if k in keys]:
        written = self._written_values[k]
        if k not in self._delta or self._delta[k] is not written:
          self._written_values.pop(k, None)
          continue
        if k not in self._value or self._value[k] is not written:
          self._delta.pop(k, None)
          self._written_values.pop(k, None)
          self._snapshots.pop(k, None)
          self._recorded_nested_keys.discard(k)
          self._forget_snapshot_baseline(k, written)
          self._withdrawn_nested_keys.discard(k)
    # Evict snapshots whose live object changed so later reads re-snapshot it,
    # and refresh same-object snapshots for keys the child wrote so later
    # rollbacks (including via a held reference) are still detected.
    for k, (handed_out, _) in list(self._snapshots.items()):
      if k in self._delta:
        current = self._delta[k]
      elif k in self._value:
        current = self._value[k]
      else:
        del self._snapshots[k]
        self._recorded_nested_keys.discard(k)
        self._forget_snapshot_baseline(k, handed_out)
        self._withdrawn_nested_keys.discard(k)
        continue
      if current is not handed_out:
        del self._snapshots[k]
        self._recorded_nested_keys.discard(k)
        self._forget_snapshot_baseline(k, handed_out)
        self._withdrawn_nested_keys.discard(k)
      elif k in keys and self._value.get(k) is current:
        # Private refresh only: the current contents are not revalidated
        # here, so they must not become a shared rollback baseline.
        self._take_snapshot(k, current)

  def __getitem__(self, key: str) -> Any:
    """Returns the value of the state dict for the given key."""
    if key in self._delta:
      value = self._delta[key]
    else:
      value = self._value[key]
    if isinstance(value, (dict, list)) and key not in self._snapshots:
      self._take_snapshot(key, value)
    return value

  def __setitem__(self, key: str, value: Any) -> None:
    """Sets the value of the state dict for the given key."""
    if self._schema is not None and isinstance(self._schema, type):
      _validate_state_entry(self._schema, key, value)
    # TODO: make new change only store in delta, so that self._value is only
    #   updated at the storage commit time.
    self._assign({key: value})

  def _track_writes(self, lock: Lock, sequence: count[int]) -> None:
    """Records later assignments in a write order shared with other states."""
    self._accesses = _StateAccesses(lock, sequence)

  def _assign(self, updates: dict[str, Any]) -> None:
    accesses = self._accesses
    if accesses is None:
      self._value.update(updates)
      self._delta.update(updates)
    else:
      # Synchronous tools may run on different worker threads. Keep the
      # sequence and the shared state update in the same critical section.
      with accesses.lock:
        self._value.update(updates)
        self._delta.update(updates)
        for key, value in updates.items():
          accesses.writes[key] = (next(accesses.sequence), value)
    for key, value in updates.items():
      self._written_values[key] = value
      self._snapshots.pop(key, None)
      self._recorded_nested_keys.discard(key)
      self._withdrawn_nested_keys.discard(key)
      self._forget_snapshot_baseline(key)
      if isinstance(value, (dict, list)):
        publishable = True
        if self._schema is not None and isinstance(self._schema, type):
          try:
            _validate_state_entry(self._schema, key, value)
          except StateSchemaError:
            publishable = False
        if publishable:
          try:
            baseline = copy.deepcopy(value)
            publishable = bool(value == baseline)
          except Exception:  # pylint: disable=broad-exception-caught
            publishable = False
          if publishable:
            self._remember_snapshot_baseline(key, value, baseline)

  def _take_snapshot(self, key: str, value: Any) -> None:
    """Keeps the container a read handed out beside a copy to compare it with.

    A copy that does not compare equal to what it was copied from can never
    report the container unchanged, so such a key is left untracked rather
    than recorded by every read.
    """
    self._register_baseline_owner()
    self._snapshots.pop(key, None)
    self._withdrawn_nested_keys.discard(key)
    self._non_json_nested_keys.discard(key)
    try:
      snapshot = copy.deepcopy(value)
      if bool(value != snapshot):
        self._forget_snapshot_baseline(key, value)
        return
    except Exception:  # pylint: disable=broad-exception-caught
      self._forget_snapshot_baseline(key, value)
      return
    self._snapshots[key] = (value, snapshot)

  def _baseline_key(self, key: str) -> tuple[int, str, Any]:
    # The schema class itself is the bucket: entries retain it, so a
    # collected schema's id can never be recycled by a different one.
    schema_key = self._schema if isinstance(self._schema, type) else None
    return (id(self._delta), key, schema_key)

  def _register_baseline_owner(self) -> None:
    if self._baseline_cleanup_registered:
      return
    self._baseline_cleanup_registered = True
    with _shared_snapshot_baselines_lock:
      _delta_baseline_owners.setdefault(id(self._delta), set()).add(id(self))
    weakref.finalize(
        self, _release_delta_baseline_owner, id(self._delta), id(self)
    )

  def _forget_snapshot_baseline(self, key: str, handed_out: Any = None) -> None:
    with _shared_snapshot_baselines_lock:
      registry_key = self._baseline_key(key)
      entry = _shared_snapshot_baselines.get(registry_key)
      if entry is not None and (handed_out is None or entry[0] is handed_out):
        _shared_snapshot_baselines.pop(registry_key, None)

  def _remember_snapshot_baseline(
      self, key: str, handed_out: Any = None, snapshot: Any = None
  ) -> None:
    """Shares a validated snapshot with States over the same delta.

    Called only after a snapshot is refreshed from a validated state
    (a recorded nested write, its rollback, or a validated assignment),
    never on a plain read, so an unverified sibling mutation cannot
    poison the baseline. Entries are keyed by this State's schema, so
    a State recording without a schema (or with a different one) never
    supplies a rollback baseline to a schema-validated sibling. With
    an explicit ``handed_out``/``snapshot`` pair the baseline is
    published registry-only, without installing private tracking.
    """
    if handed_out is None or snapshot is None:
      snapshot_entry = self._snapshots.get(key)
      if snapshot_entry is None:
        return
      handed_out, snapshot = snapshot_entry
    self._register_baseline_owner()
    with _shared_snapshot_baselines_lock:
      _shared_snapshot_baselines[self._baseline_key(key)] = (
          handed_out,
          snapshot,
          id(self),
      )

  def _shared_snapshot_baseline(self, key: str, handed_out: Any) -> Any | None:
    with _shared_snapshot_baselines_lock:
      entry = _shared_snapshot_baselines.get(self._baseline_key(key))
    if entry is not None and entry[0] is handed_out:
      return entry[1]
    return None

  def _restore_snapshot(self, handed_out: Any, snapshot: Any) -> None:
    """Restores a handed-out container to its last valid snapshot, in place."""
    if isinstance(handed_out, list) and isinstance(snapshot, list):
      handed_out[:] = copy.deepcopy(snapshot)
    elif isinstance(handed_out, dict) and isinstance(snapshot, dict):
      handed_out.clear()
      handed_out.update(copy.deepcopy(snapshot))

  def _record_nested_writes(self) -> None:
    """Records each dict or list handed out by a read that has since changed.

    A write into a container read from the state changes the stored object in
    place without assigning its key, so it is found by comparing the container
    with the copy taken when it was read. Every container a read handed out is
    compared on every call, so a caller that reads the delta repeatedly pays
    that comparison each time. A changed container with no JSON form equal to
    it is not recorded, and one this state recorded earlier leaves the delta. A
    container left out for having no JSON form stays snapshot-tracked, so it is
    recorded again once it holds JSON data, unless it returns to its snapshot
    value. A changed container that fails schema validation is restored to its
    snapshot and StateSchemaError is raised once every key has been checked.
    """
    first_schema_error: StateSchemaError | None = None
    for key, (handed_out, snapshot) in list(self._snapshots.items()):
      if key in self._delta:
        current = self._delta[key]
      elif key in self._value:
        current = self._value[key]
      else:
        del self._snapshots[key]
        self._recorded_nested_keys.discard(key)
        self._forget_snapshot_baseline(key, handed_out)
        self._withdrawn_nested_keys.discard(key)
        continue
      # Another context may have assigned the key since the read, and its
      # value wins; only the container this state handed out is tracked.
      if current is not handed_out:
        del self._snapshots[key]
        self._recorded_nested_keys.discard(key)
        self._forget_snapshot_baseline(key, handed_out)
        self._withdrawn_nested_keys.discard(key)
        continue
      try:
        changed = bool(current != snapshot)
      except Exception:  # pylint: disable=broad-exception-caught
        changed = True
      # A withdrawn write is still owed when its container is back to the
      # snapshot value.
      if not changed and key not in self._withdrawn_nested_keys:
        self._non_json_nested_keys.discard(key)
        continue
      # Hold the baseline lock across validate/record/remember (and
      # the rollback fetch-restore-remember), so a concurrent sibling
      # cannot roll back to a pre-record baseline between this key's
      # validation and its baseline being remembered.
      with _shared_snapshot_baselines_lock:
        if changed:
          if self._schema is not None and isinstance(self._schema, type):
            try:
              _validate_state_entry(self._schema, key, current)
            except StateSchemaError as e:
              shared_baseline = self._shared_snapshot_baseline(key, handed_out)
              self._restore_snapshot(
                  handed_out,
                  shared_baseline if shared_baseline is not None else snapshot,
              )
              self._take_snapshot(key, current)
              self._remember_snapshot_baseline(key)
              if first_schema_error is None:
                first_schema_error = e
              continue
        if not _equals_its_json_form(current):
          # Keep the snapshot: if the same held container becomes JSON
          # data again, a later pass records its final value. Only the
          # transition is logged and withdrawn.
          if key in self._recorded_nested_keys:
            self._recorded_nested_keys.remove(key)
            if key in self._delta:
              self._withdrawn_nested_keys.add(key)
              self._forget_snapshot_baseline(key, handed_out)
              self._delta.pop(key, None)
              self._written_values.pop(key, None)
              logger.debug(
                  "Nested write to state key %r withdrawn from the delta: its"
                  " container has no JSON form equal to it.",
                  key,
              )
              continue
          # An assigned value is in the delta as is, so a later write into it
          # is compared with its current value, not the one assigned.
          if key in self._delta:
            self._take_snapshot(key, current)
            continue
          if (
              key not in self._non_json_nested_keys
              and key not in self._withdrawn_nested_keys
          ):
            self._non_json_nested_keys.add(key)
            logger.debug(
                "Nested write to state key %r not recorded: its container has"
                " no JSON form equal to it.",
                key,
            )
          continue
        self._withdrawn_nested_keys.discard(key)
        self._non_json_nested_keys.discard(key)
        if key not in self._delta:
          self._recorded_nested_keys.add(key)
        self._value[key] = current
        self._delta[key] = current
        self._written_values[key] = current
        self._take_snapshot(key, current)
        self._remember_snapshot_baseline(key)
    if first_schema_error is not None:
      raise first_schema_error

  def __contains__(self, key: object) -> bool:
    """Whether the state dict contains the given key."""
    return key in self._value or key in self._delta

  def __iter__(self) -> Iterator[str]:
    """Iterates over the keys in the state dict."""
    return iter(self.to_dict())

  def setdefault(self, key: str, default: Any = None) -> Any:
    """Gets the value of a key, or sets it to a default if the key doesn't exist."""
    if key in self:
      return self[key]
    else:
      self[key] = default
      return default

  def has_delta(self) -> bool:
    """Whether the state has pending delta.

    Not a pure query: a write made into a dict or list read from the state is
    recorded into the delta here, and a container this state recorded leaves
    the delta once it has no JSON form equal to it, so a True answer can turn
    False with no assignment in between. When a schema is set, a nested
    write that violates it is rolled back and raises StateSchemaError.
    """
    self._record_nested_writes()
    return bool(self._delta)

  def get(self, key: str, default: Any = None) -> Any:
    """Returns the value of the state dict for the given key."""
    if key not in self:
      return default
    return self[key]

  def update(self, delta: dict[str, Any]) -> None:
    """Updates the state dict with the given delta."""
    if self._schema is not None and isinstance(self._schema, type):
      for key, value in delta.items():
        _validate_state_entry(self._schema, key, value)
    self._assign(delta)

  def to_dict(self) -> dict[str, Any]:
    """Returns the state dict."""
    result: dict[str, Any] = {}
    result.update(self._value)
    result.update(self._delta)
    return result
