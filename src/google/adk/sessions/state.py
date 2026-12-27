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
import decimal
import fractions
import functools
from itertools import count
import logging
from threading import Lock
from typing import Any
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from pydantic import BaseModel
  from pydantic import TypeAdapter

logger = logging.getLogger("google_adk." + __name__)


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
  """Whether value converts to JSON data equal to it.

  The comparison here is deliberately plain equality against the
  converted form: types JSON normalization rewrites (an ``IntEnum``
  to ``int``, a ``Decimal`` to a number) count as having a JSON form,
  even though ``_same_json_value`` keeps the underlying scalars'
  JSON types apart when comparing against a snapshot.
  """
  from pydantic_core import to_jsonable_python

  try:
    return bool(to_jsonable_python(value, inf_nan_mode="null") == value)
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _same_json_value(left: Any, right: Any) -> bool:
  """Whether two values are equal as JSON data, scalar types included.

  Python equality conflates JSON-distinct scalars (``0 == False``,
  ``1 == True``, ``1 == 1.0``), so a held container restored to ``0``
  after holding ``False`` would look unchanged against its snapshot
  and the persisted type change would never reach the delta. This
  compares dicts, lists and tuples structurally and keeps ``bool``,
  ``int`` and ``float`` apart, matching their serialized JSON forms.
  Subclasses that JSON normalizes to the same tag (an ``IntEnum``
  compared with an ``int``, a list subclass compared with a list)
  still count as the same value.
  """
  if left is right:
    return True
  if isinstance(left, bool) or isinstance(right, bool):
    return isinstance(left, bool) and isinstance(right, bool) and left == right
  if isinstance(left, dict) or isinstance(right, dict):
    if not isinstance(left, dict) or not isinstance(right, dict):
      return False
    if len(left) != len(right):
      return False
    if all(isinstance(key, str) for key in left) and all(
        isinstance(key, str) for key in right
    ):
      return left.keys() == right.keys() and all(
          _same_json_value(left[key], right[key]) for key in left
      )
    unmatched = list(right)
    for left_key, left_value in left.items():
      for index, right_key in enumerate(unmatched):
        if _same_json_value(left_key, right_key) and _same_json_value(
            left_value, right[right_key]
        ):
          unmatched.pop(index)
          break
      else:
        return False
    return True
  if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
    return (
        isinstance(left, list) == isinstance(right, list)
        and isinstance(left, tuple) == isinstance(right, tuple)
        and len(left) == len(right)
        and all(
            _same_json_value(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    )
  if isinstance(left, (set, frozenset)) or isinstance(right, (set, frozenset)):
    if not isinstance(left, (set, frozenset)) or not isinstance(
        right, (set, frozenset)
    ):
      return False
    if len(left) != len(right):
      return False
    unmatched = list(right)
    for left_item in left:
      for index, right_item in enumerate(unmatched):
        if _same_json_value(left_item, right_item):
          unmatched.pop(index)
          break
      else:
        return False
    return True
  if isinstance(left, (int, float)) and isinstance(right, (int, float)):
    left_is_float = isinstance(left, float)
    right_is_float = isinstance(right, float)
    if left_is_float or right_is_float:
      if not (left_is_float and right_is_float):
        return False
      # Two NaNs count as the same value here, matching their
      # serialized forms: a fresh NaN assigned over a snapshot NaN
      # is not a change.
      return bool(left == right) or (left != left and right != right)
    return bool(left == right)
  if isinstance(left, decimal.Decimal) or isinstance(right, decimal.Decimal):
    return (
        isinstance(left, decimal.Decimal)
        and isinstance(right, decimal.Decimal)
        and bool(left == right)
    )
  if isinstance(left, fractions.Fraction) or isinstance(
      right, fractions.Fraction
  ):
    return (
        isinstance(left, fractions.Fraction)
        and isinstance(right, fractions.Fraction)
        and bool(left == right)
    )
  if isinstance(left, complex) or isinstance(right, complex):
    return (
        isinstance(left, complex)
        and isinstance(right, complex)
        and bool(left == right)
    )
  return bool(left == right)


class _StateAccesses:
  """Per-call state access provenance with a write order shared by the batch."""

  def __init__(self, lock: Lock, sequence: count[int]) -> None:
    self.lock = lock
    self.sequence = sequence
    self.writes: dict[str, tuple[int, Any]] = {}


class State:
  """A state dict that maintains the current value and the pending-commit delta.

  A write into a dict or list read from the state reaches the delta unvalidated:
  only an assignment is checked against the schema, so `state['tags'].append(1)`
  is recorded even where `tags` is declared `list[str]`. A container with no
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
        self._withdrawn_nested_keys.discard(k)
        continue
      if current is not handed_out:
        del self._snapshots[k]
        self._recorded_nested_keys.discard(k)
        self._withdrawn_nested_keys.discard(k)
      elif k in keys and self._value.get(k) is current:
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

  def _take_snapshot(self, key: str, value: Any) -> None:
    """Keeps the container a read handed out beside a copy to compare it with.

    A copy that does not compare equal to what it was copied from can never
    report the container unchanged, so such a key is left untracked rather
    than recorded by every read.
    """
    self._snapshots.pop(key, None)
    self._withdrawn_nested_keys.discard(key)
    self._non_json_nested_keys.discard(key)
    try:
      snapshot = copy.deepcopy(value)
      if not _same_json_value(value, snapshot):
        return
    except Exception:  # pylint: disable=broad-exception-caught
      return
    self._snapshots[key] = (value, snapshot)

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
    value.
    """
    for key, (handed_out, snapshot) in list(self._snapshots.items()):
      if key in self._delta:
        current = self._delta[key]
      elif key in self._value:
        current = self._value[key]
      else:
        del self._snapshots[key]
        self._recorded_nested_keys.discard(key)
        self._withdrawn_nested_keys.discard(key)
        continue
      # Another context may have assigned the key since the read, and its
      # value wins; only the container this state handed out is tracked.
      if current is not handed_out:
        del self._snapshots[key]
        self._recorded_nested_keys.discard(key)
        self._withdrawn_nested_keys.discard(key)
        continue
      try:
        changed = not _same_json_value(current, snapshot)
      except Exception:  # pylint: disable=broad-exception-caught
        changed = True
      if changed:
        if not _equals_its_json_form(current):
          # Keep the snapshot: if the same held container becomes JSON
          # data again, a later pass records its final value. Only the
          # transition is logged and withdrawn.
          if key in self._recorded_nested_keys:
            self._recorded_nested_keys.remove(key)
            self._withdrawn_nested_keys.add(key)
            self._delta.pop(key, None)
            self._written_values.pop(key, None)
            logger.debug(
                "Nested write to state key %r withdrawn from the delta: its"
                " container has no JSON form equal to it.",
                key,
            )
          elif key not in self._non_json_nested_keys:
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
      else:
        self._non_json_nested_keys.discard(key)
        if key in self._withdrawn_nested_keys and _equals_its_json_form(current):
          # Back to the snapshot value after a recorded write was
          # withdrawn: the delta still owes that write.
          self._withdrawn_nested_keys.discard(key)
          if key not in self._delta:
            self._recorded_nested_keys.add(key)
          self._value[key] = current
          self._delta[key] = current
          self._written_values[key] = current
          self._take_snapshot(key, current)
        else:
          # Back to the snapshot value: nothing is pending for this key.
          self._withdrawn_nested_keys.discard(key)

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
    False with no assignment in between.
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
