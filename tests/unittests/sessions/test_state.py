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

"""Tests for the pending-commit delta a session State records."""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import fractions
import threading
from typing import Any

from google.adk.sessions.state import State
from google.adk.sessions.state import StateSchemaError
from google.adk.sessions.state import _same_json_value
from google.protobuf import duration_pb2
from pydantic import BaseModel
import pytest


def _state_with(**entries: Any) -> tuple[State, dict[str, Any], dict[str, Any]]:
  """Returns a State over a session already holding entries, plus its dicts."""
  value: dict[str, Any] = dict(entries)
  delta: dict[str, Any] = {}
  return State(value=value, delta=delta), value, delta


def test_assigning_a_key_records_it():
  state, _, delta = _state_with()

  state['answer'] = 42

  assert delta == {'answer': 42}


def test_writing_into_a_nested_dict_records_the_key():
  state, _, delta = _state_with(responses={'first': 1})

  state['responses']['second'] = 2

  assert state.has_delta()
  assert delta == {'responses': {'first': 1, 'second': 2}}


def test_writing_far_down_a_nested_dict_records_the_key():
  state, _, delta = _state_with(responses={'first': {'inner': {}}})

  state['responses']['first']['inner']['leaf'] = 'v'

  assert state.has_delta()
  assert delta == {'responses': {'first': {'inner': {'leaf': 'v'}}}}


def test_deleting_from_a_nested_dict_records_the_key():
  state, _, delta = _state_with(responses={'first': 1, 'second': 2})

  del state['responses']['first']

  assert state.has_delta()
  assert delta == {'responses': {'second': 2}}


@pytest.mark.parametrize(
    'mutate, expected',
    [
        (lambda items: items.append(3), [1, 2, 3]),
        (lambda items: items.extend([3, 4]), [1, 2, 3, 4]),
        (lambda items: items.insert(0, 0), [0, 1, 2]),
        (lambda items: items.remove(1), [2]),
        (lambda items: items.__setitem__(0, 9), [9, 2]),
        (lambda items: items.reverse(), [2, 1]),
    ],
)
def test_writing_into_a_nested_list_records_the_key(mutate, expected):
  """Every in-place list mutator changes the list the key holds."""
  state, _, delta = _state_with(items=[1, 2])

  mutate(state['items'])

  assert state.has_delta()
  assert delta == {'items': expected}


def test_reading_a_container_records_nothing():
  state, _, delta = _state_with(responses={'first': 1}, items=[1])

  assert state['responses']['first'] == 1
  assert state.get('items') == [1]
  assert 'missing' not in state

  assert not state.has_delta()
  assert not delta


def test_a_read_hands_back_the_stored_container():
  """Code holding the stored container keeps writing into the session."""
  held = {'a': 1}
  state, value, delta = _state_with(cfg=held)

  assert state['cfg'] is held
  held['b'] = 2

  assert value['cfg'] is held
  assert state['cfg'] == {'a': 1, 'b': 2}
  assert state.has_delta()
  assert delta == {'cfg': {'a': 1, 'b': 2}}


def test_a_write_after_the_delta_is_cleared_is_still_recorded():
  """A caller that moves the delta into an event clears it and keeps going."""
  state, _, delta = _state_with(responses={})
  responses = state['responses']

  responses['a'] = 1
  assert state.has_delta()
  delta.clear()
  responses['b'] = 2

  assert state.has_delta()
  assert delta == {'responses': {'a': 1, 'b': 2}}


def test_a_nested_write_is_recorded_only_by_the_state_that_read_it():
  """Two contexts over one session each record only what they handed out."""
  session_state: dict[str, Any] = {'responses': {}}
  first_delta: dict[str, Any] = {}
  first = State(value=session_state, delta=first_delta)
  second_delta: dict[str, Any] = {}
  second = State(value=session_state, delta=second_delta)

  second['responses']['b'] = 2

  assert not first.has_delta()
  assert second.has_delta()
  assert second_delta == {'responses': {'b': 2}}
  assert first['responses'] is session_state['responses']


def test_a_container_that_cannot_be_copied_is_left_alone():
  lock = threading.Lock()
  state, _, delta = _state_with(handles={'lock': lock})

  state['handles']['other'] = 1

  assert not state.has_delta()
  assert not delta
  assert state['handles'] == {'lock': lock, 'other': 1}


class _ComparesByIdentity:
  """A value whose copy never equals it, as a plain object does not."""


def test_a_container_whose_copy_never_matches_is_left_alone():
  """Such a container would otherwise look changed on every read."""
  state, _, delta = _state_with(handles={'h': _ComparesByIdentity()})

  state['handles']

  assert not state.has_delta()
  assert not delta


@pytest.mark.parametrize(
    'held',
    [
        duration_pb2.Duration(seconds=3),
        datetime.datetime(2026, 1, 1),
        (1, 2),
        float('inf'),
    ],
    ids=['proto', 'datetime', 'tuple', 'infinity'],
)
def test_a_container_with_no_equal_json_form_is_left_alone(held):
  """A persisted event would hand such a container back changed."""
  state, _, delta = _state_with(configs={'held': held})

  state['configs']['added'] = 1

  assert not state.has_delta()
  assert not delta
  assert state['configs'] == {'held': held, 'added': 1}


def test_a_recorded_container_that_loses_its_json_form_is_withdrawn():
  """The delta holds the container itself, so a later write would reach it."""
  state, _, delta = _state_with(configs={'a': 1})

  state['configs']['b'] = 2
  assert state.has_delta()
  state['configs']['proto'] = duration_pb2.Duration(seconds=3)

  assert not state.has_delta()
  assert not delta


def test_a_container_restored_to_json_data_is_tracked_again():
  """A held container that becomes JSON data again records its final value."""
  state, _, delta = _state_with(config={})

  config = state['config']
  config['temporary'] = datetime.datetime(2026, 1, 1)
  assert not state.has_delta()

  config.clear()
  config['enabled'] = True

  assert state.has_delta()
  assert delta == {'config': {'enabled': True}}


def test_a_container_restored_to_its_original_value_records_nothing():
  state, _, delta = _state_with(config={})

  config = state['config']
  config['temporary'] = datetime.datetime(2026, 1, 1)
  assert not state.has_delta()

  del config['temporary']

  assert not state.has_delta()
  assert not delta


def test_a_withdrawn_container_restored_to_json_data_is_recorded_again():
  state, _, delta = _state_with(configs={'a': 1})

  state['configs']['b'] = 2
  assert state.has_delta()
  state['configs']['proto'] = duration_pb2.Duration(seconds=3)
  assert not state.has_delta()
  assert not delta

  del state['configs']['proto']

  assert state.has_delta()
  assert delta == {'configs': {'a': 1, 'b': 2}}


def test_a_list_restored_to_json_data_is_tracked_again():
  state, _, delta = _state_with(tags=['a'])

  tags = state['tags']
  tags.append(datetime.datetime(2026, 1, 1))
  assert not state.has_delta()

  tags.pop()
  tags.append('b')

  assert state.has_delta()
  assert delta == {'tags': ['a', 'b']}


def test_a_container_restored_to_zero_after_holding_false_is_recorded():
  """``0 == False`` in Python, but they persist differently as JSON."""
  state, _, delta = _state_with(settings={'mode': False})

  held = state['settings']
  held['mode'] = datetime.datetime(2026, 12, 1)
  assert not state.has_delta()

  held['mode'] = 0
  assert state.has_delta()
  assert delta == {'settings': {'mode': 0}}
  assert type(delta['settings']['mode']) is int


def test_a_container_restored_to_its_original_bool_records_nothing():
  state, _, delta = _state_with(settings={'mode': False})

  held = state['settings']
  held['mode'] = datetime.datetime(2026, 12, 1)
  assert not state.has_delta()

  held['mode'] = False
  assert not state.has_delta()
  assert not delta


def test_a_bool_replaced_by_an_int_in_a_held_container_is_recorded():
  """The same conflation without a non-JSON interim value."""
  state, _, delta = _state_with(settings={'mode': True})

  state['settings']['mode'] = 1

  assert state.has_delta()
  assert delta == {'settings': {'mode': 1}}
  assert type(delta['settings']['mode']) is int


def test_a_list_restored_to_zero_after_holding_false_is_recorded():
  state, _, delta = _state_with(tags=[False])

  tags = state['tags']
  tags.append(datetime.datetime(2026, 12, 1))
  assert not state.has_delta()

  tags.pop()
  tags[0] = 0
  assert state.has_delta()
  assert delta == {'tags': [0]}
  assert type(delta['tags'][0]) is int


def test_a_withdrawn_container_restored_to_zero_after_false_is_recorded():
  state, _, delta = _state_with(settings={'mode': False})

  held = state['settings']
  held['mode'] = True
  assert state.has_delta()
  held['mode'] = datetime.datetime(2026, 12, 1)
  assert not state.has_delta()
  assert not delta

  held['mode'] = 0
  assert state.has_delta()
  assert delta == {'settings': {'mode': 0}}
  assert type(delta['settings']['mode']) is int


def test_a_container_restored_to_a_float_after_holding_an_int_is_recorded():
  """``1.0 == 1`` in Python, but they serialize differently as JSON."""
  state, _, delta = _state_with(settings={'count': 1})

  held = state['settings']
  held['count'] = datetime.datetime(2026, 12, 1)
  assert not state.has_delta()

  held['count'] = 1.0
  assert state.has_delta()
  assert delta == {'settings': {'count': 1.0}}
  assert type(delta['settings']['count']) is float


def test_a_deeply_nested_zero_after_false_is_recorded():
  state, _, delta = _state_with(settings={'outer': {'inner': [False]}})

  inner = state['settings']['outer']['inner']
  inner.append(datetime.datetime(2026, 12, 1))
  assert not state.has_delta()

  inner.pop()
  inner[0] = 0
  assert state.has_delta()
  assert delta == {'settings': {'outer': {'inner': [0]}}}
  assert type(delta['settings']['outer']['inner'][0]) is int


def test_an_int_subclass_equal_to_the_snapshot_records_nothing():
  """JSON-normalized subclasses keep the snapshot's JSON type."""
  from enum import IntEnum

  class Level(IntEnum):
    HIGH = 1

  state, _, delta = _state_with(settings={'level': 1})

  state['settings']['level'] = Level.HIGH

  assert not state.has_delta()
  assert not delta


def test_same_json_value_distinguishes_json_types():
  assert _same_json_value({'a': (1,)}, {'a': (1,)})
  assert not _same_json_value({'a': (False,)}, {'a': (0,)})
  assert not _same_json_value({1: 'x'}, {True: 'x'})
  assert not _same_json_value({False}, {0})
  assert not _same_json_value({'x': decimal.Decimal(1)}, {'x': 1})
  assert not _same_json_value({'x': fractions.Fraction(1, 1)}, {'x': 1})
  assert not _same_json_value({'x': complex(1, 0)}, {'x': 1})
  assert _same_json_value(frozenset({1}), {1})

  class _List(list):
    pass

  assert _same_json_value({'x': _List([1])}, {'x': [1]})
  nan = float('nan')
  assert _same_json_value({'x': nan}, {'x': nan})
  assert _same_json_value({'x': float('nan')}, {'x': float('nan')})


def test_a_container_holding_nan_restored_to_json_data_is_recorded():
  """A NaN snapshot is kept, so a later all-JSON value is tracked."""
  state, _, delta = _state_with(
      settings={'reading': float('nan'), 'mode': False}
  )

  held = state['settings']
  held['mode'] = datetime.datetime(2026, 12, 1)
  assert not state.has_delta()

  held['reading'] = 1.5
  held['mode'] = 0
  assert state.has_delta()
  assert delta == {'settings': {'reading': 1.5, 'mode': 0}}
  assert type(delta['settings']['mode']) is int
  assert type(delta['settings']['reading']) is float


def test_a_container_holding_nan_restored_to_its_snapshot_records_nothing():
  state, _, delta = _state_with(
      settings={'reading': float('nan'), 'mode': False}
  )

  held = state['settings']
  held['mode'] = datetime.datetime(2026, 12, 1)
  assert not state.has_delta()

  held['mode'] = False
  assert not state.has_delta()
  assert not delta


def test_an_assigned_container_is_not_withdrawn():
  """Only a container the state recorded on its own is taken back."""
  state, _, delta = _state_with()
  state['configs'] = {'a': 1}

  state['configs']['b'] = 2
  assert state.has_delta()
  state['configs']['proto'] = duration_pb2.Duration(seconds=3)

  assert state.has_delta()
  assert list(delta) == ['configs']


@pytest.mark.parametrize(
    'take_over',
    [
        lambda state: state.__setitem__('configs', {'a': 1}),
        lambda state: state.update({'configs': {'a': 1}}),
    ],
    ids=['assigned', 'updated'],
)
def test_a_recorded_key_assigned_again_is_not_withdrawn(take_over):
  """An assignment takes the key over from what the state recorded."""
  state, _, delta = _state_with(configs={'a': 1})
  state['configs']['b'] = 2
  assert state.has_delta()

  take_over(state)
  state['configs']['proto'] = duration_pb2.Duration(seconds=3)

  assert state.has_delta()
  assert list(delta) == ['configs']


def test_a_value_another_writer_put_in_the_delta_is_not_withdrawn():
  """A state stops counting a key as its own once another value replaces it."""
  state, _, delta = _state_with(configs={'a': 1})
  state['configs']['b'] = 2
  assert state.has_delta()

  delta['configs'] = {'proto': duration_pb2.Duration(seconds=3)}
  assert state.has_delta()
  state['configs']['added'] = 1

  assert state.has_delta()
  assert list(delta) == ['configs']


@dataclasses.dataclass(eq=False)
class _AssumesSameType:
  """A value whose == reads a field the other side may not have."""

  x: int

  def __eq__(self, other: object) -> bool:
    return self.x == other.x  # type: ignore[attr-defined]


def test_a_container_whose_json_comparison_raises_is_left_alone():
  state, _, delta = _state_with(configs={'held': _AssumesSameType(1)})

  state['configs']['added'] = 1

  assert not state.has_delta()
  assert not delta


def test_a_recorded_container_that_cannot_be_compared_is_withdrawn():
  state, _, delta = _state_with(configs={'a': 1, 'b': 2})
  state['configs']['c'] = 3
  assert state.has_delta()

  state['configs']['b'] = _AssumesSameType(1)

  assert not state.has_delta()
  assert not delta


def test_a_key_another_state_reassigned_is_not_recorded_by_the_reader():
  """The assignment wins; the reader must not put its own view in the delta."""
  session_state: dict[str, Any] = {'items': [0]}
  reader_delta: dict[str, Any] = {}
  reader = State(value=session_state, delta=reader_delta)
  writer = State(value=session_state, delta={})

  reader['items']
  writer['items'] = [1]

  assert not reader.has_delta()
  assert not reader_delta


class _UserProfileSchema(BaseModel):
  user_id: str
  profile: dict[str, Any]
  tags: list[str]


def _state_under_schema() -> tuple[State, dict[str, Any]]:
  """Returns a schema-bound State seeded with one of each field, plus its delta."""
  value: dict[str, Any] = {
      'user_id': 'u123',
      'profile': {'tier': 'free'},
      'tags': ['alpha'],
  }
  delta: dict[str, Any] = {}
  return State(value=value, delta=delta, schema=_UserProfileSchema), delta


def test_writing_into_a_nested_dict_records_the_key_under_a_schema():
  state, delta = _state_under_schema()

  state['profile']['tier'] = 'premium'

  assert state.has_delta()
  assert delta['profile'] == {'tier': 'premium'}


def test_assigning_a_key_is_still_validated_against_the_schema():
  state, _ = _state_under_schema()

  with pytest.raises(StateSchemaError):
    state['user_id'] = 12345
  with pytest.raises(StateSchemaError):
    state['unknown_field'] = 'bad'


def test_superseded_write_by_another_state_is_visible_and_dropped_from_delta():
  """A newer write to the shared session dict supersedes an older delta."""
  session_state: dict[str, Any] = {}
  parent_delta: dict[str, Any] = {}
  parent = State(value=session_state, delta=parent_delta)
  child = State(value=session_state, delta={})

  parent['appointment_time'] = '10:00'
  parent['other'] = 'keep'
  child['appointment_time'] = '14:00'
  parent._drop_superseded_deltas({'appointment_time', 'other'})

  assert parent.to_dict() == {'appointment_time': '14:00', 'other': 'keep'}
  assert parent['appointment_time'] == '14:00'
  assert parent.get('appointment_time') == '14:00'
  assert parent.has_delta()
  assert parent_delta == {'other': 'keep'}


def test_parent_reassigning_after_child_update_takes_precedence():
  """Writing a key again after a child update records the newer value."""
  session_state: dict[str, Any] = {}
  parent_delta: dict[str, Any] = {}
  parent = State(value=session_state, delta=parent_delta)
  child = State(value=session_state, delta={})

  parent['appointment_time'] = '10:00'
  child['appointment_time'] = '14:00'
  parent['appointment_time'] = '16:00'
  parent._drop_superseded_deltas({'appointment_time'})

  assert parent['appointment_time'] == '16:00'
  assert parent_delta == {'appointment_time': '16:00'}
  assert session_state == {'appointment_time': '16:00'}


@pytest.mark.parametrize('in_place', [False, True], ids=['replace', 'in_place'])
@pytest.mark.parametrize(
    'before_child',
    [
        'recorded_nested',
        'read_only',
        'unrecorded_nested',
        'assigned_then_cleared',
    ],
)
def test_superseded_nested_write_is_dropped_from_delta(
    before_child: str, in_place: bool
):
  """Replacing or mutating a container updates stale deltas and snapshots."""
  parent, session_state, parent_delta = _state_with(items=['a'], other=['x'])
  child = State(value=session_state, delta={})

  if before_child == 'recorded_nested':
    held = parent['items']
    held.append('b')
    assert parent.has_delta()
  elif before_child == 'read_only':
    held = parent['items']
  elif before_child == 'unrecorded_nested':
    held = parent['items']
    held.append('b')
  else:
    parent['items'] = ['a']
    parent_delta.clear()
    held = parent['items']

  parent['other'].append('keep')
  if in_place:
    child['items'].append('c')
    assert child.has_delta()
    parent._drop_superseded_deltas({'items'})
    if before_child == 'recorded_nested':
      parent_delta.clear()
    expected_items = ['a', 'b'] if before_child == 'recorded_nested' else ['a']
    # Roll back via the held ref before has_delta() so _record_nested_writes()
    # cannot refresh the snapshot first.
    held[:] = expected_items
  else:
    child['items'] = ['c']
    parent._drop_superseded_deltas({'items'})
    assert not parent_delta
    assert parent['items'] == ['c']
    # Mutate before calling has_delta() so a stale snapshot cannot be cleared
    # accidentally by _record_nested_writes() first.
    parent['items'].append('d')
    expected_items = ['c', 'd']

  assert parent.has_delta()
  assert parent_delta == {'items': expected_items, 'other': ['x', 'keep']}


def test_initial_pending_delta_not_written_by_state_is_preserved():
  """A pre-populated delta and its snapshot still override value."""
  pending_items = ['a']
  session_state: dict[str, Any] = {'k': 'old', 'items': pending_items}
  state = State(
      value=session_state,
      delta={'k': 'pending', 'items': pending_items},
  )
  _ = state['items']
  state['items'].append('b')
  session_state['items'] = ['replaced']
  state._drop_superseded_deltas({'k', 'items'})

  assert state['k'] == 'pending'
  assert state['items'] == ['a', 'b']
  assert state.has_delta()
  assert session_state['items'] == ['a', 'b']
