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

"""Unit tests for EventActions serialization and its fallback helper."""

import datetime
import logging

from google.adk.auth.auth_schemes import CustomAuthScheme
from google.adk.auth.auth_tool import AuthConfig
from google.adk.events.event_actions import _make_json_serializable
from google.adk.events.event_actions import EventActions
from pydantic import BaseModel
from pydantic import ConfigDict
import pytest


class _Sample(BaseModel):
  x: int = 5
  label: str = 'hi'


class _BinarySample(BaseModel):
  raw: bytes = b'\x89PNG\r\n\x1a\n'


class TestMakeJsonSerializable:
  """Tests for the `_make_json_serializable` fallback helper."""

  def test_plain_values_are_unchanged(self):
    value = {'a': 1, 'b': [1, 2], 'c': {'d': 'e'}, 'f': None, 'g': True}
    assert _make_json_serializable(value) == value

  def test_datetime_is_preserved_not_discarded(self):
    dt = datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    assert _make_json_serializable(dt) == '2024-01-02T03:04:05Z'

  def test_pydantic_model_is_serialized_to_dict(self):
    assert _make_json_serializable(_Sample()) == {'x': 5, 'label': 'hi'}

  def test_nested_rich_types_are_serialized(self):
    dt = datetime.datetime(2024, 5, 6, tzinfo=datetime.timezone.utc)
    result = _make_json_serializable({
        'when': dt,
        'model': _Sample(),
        'binary_model': _BinarySample(),
        'png': b'\x89PNG\r\n\x1a\n',
        'n': [1],
    })
    assert result == {
        'when': '2024-05-06T00:00:00Z',
        'model': {'x': 5, 'label': 'hi'},
        'binary_model': {'raw': 'iVBORw0KGgo='},
        'png': 'iVBORw0KGgo=',
        'n': [1],
    }

  def test_unserializable_value_is_replaced_with_repr(self):
    result = _make_json_serializable(lambda: 1)
    assert isinstance(result, str)
    assert 'function' in result

  def test_unserializable_value_nested(self):
    result = _make_json_serializable({'cb': lambda: 1, 'ok': 2})
    assert result['ok'] == 2
    assert isinstance(result['cb'], str)

  def test_bytes_are_base64_encoded(self):
    result = _make_json_serializable(
        {'png': b'\x89PNG\r\n\x1a\n', 'cb': lambda: 1}
    )
    assert result['png'] == 'iVBORw0KGgo='
    assert isinstance(result['cb'], str)


class TestStateDeltaSerialization:
  """Tests for the `state_delta` wrap serializer."""

  def test_serializable_state_delta_round_trips(self, caplog):
    actions = EventActions(
        state_delta={
            'a': 1,
            'b': [1, 2],
            'c': {'d': 'e'},
            'utf8_bytes': b'hello',
            'png': b'\x89PNG\r\n\x1a\n',
            'high_bytes': b'\xfb\xff\xfe',
        }
    )
    with caplog.at_level(logging.WARNING):
      dumped = actions.model_dump(mode='json')
    assert dumped['state_delta'] == {
        'a': 1,
        'b': [1, 2],
        'c': {'d': 'e'},
        'utf8_bytes': 'hello',
        'png': 'iVBORw0KGgo=',
        'high_bytes': '+//+',
    }
    assert not caplog.records

  def test_deferred_pydantic_state_delta_round_trips(self) -> None:
    """Nested deferred Pydantic models remain serializable in state."""

    class _DeferredModel(BaseModel):
      model_config = ConfigDict(defer_build=True)

      value: str

    class _Container(BaseModel):
      model: _DeferredModel

    deferred = _Container.model_validate({'model': {'value': 'ready'}}).model
    actions = EventActions(state_delta={'deferred': deferred})

    dumped = actions.model_dump(mode='json')

    assert dumped['state_delta']['deferred'] == {'value': 'ready'}

  def test_non_serializable_state_delta_does_not_raise(self):
    actions = EventActions(state_delta={'cb': lambda: 1, 'ok': 2})
    dumped = actions.model_dump(mode='json')
    assert dumped['state_delta']['ok'] == 2
    assert isinstance(dumped['state_delta']['cb'], str)

  def test_non_serializable_state_delta_logs_warning(self, caplog):
    actions = EventActions(state_delta={'cb': lambda: 1})
    with caplog.at_level(logging.WARNING):
      actions.model_dump(mode='json')
    assert any(
        'Failed to serialize `state_delta`' in record.message
        for record in caplog.records
    )

  def test_datetime_preserved_when_fallback_triggered(self):
    # A callable forces the fallback path; the datetime, nested binary models,
    # and binary bytes must still serialize faithfully rather than being
    # discarded or raising.
    dt = datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    actions = EventActions(
        state_delta={
            'when': dt,
            'png': b'\x89PNG\r\n\x1a\n',
            'binary_model': _BinarySample(),
            'cb': lambda: 1,
        }
    )
    dumped = actions.model_dump(mode='json')
    assert dumped['state_delta']['when'] == '2024-01-02T03:04:05Z'
    assert dumped['state_delta']['png'] == 'iVBORw0KGgo='
    assert dumped['state_delta']['binary_model'] == {'raw': 'iVBORw0KGgo='}

  def test_exclude_is_respected_for_serializable_state(self):
    actions = EventActions(
        state_delta={'_adk_replay_config': {'dir': '/x'}, 'foo': 1}
    )
    dumped = actions.model_dump(
        mode='json', exclude={'state_delta': {'_adk_replay_config': True}}
    )
    assert dumped['state_delta'] == {'foo': 1}

  def test_binary_bytes_are_base64_encoded_without_warning(self, caplog):
    """Non-UTF-8 bytes in state_delta dump as base64 and log nothing."""
    actions = EventActions(state_delta={'png': b'\x89PNG\r\n\x1a\n'})

    with caplog.at_level(logging.WARNING):
      dumped = actions.model_dump(mode='json')

    assert dumped['state_delta'] == {'png': 'iVBORw0KGgo='}
    assert not caplog.records

  def test_utf8_bytes_vs_non_utf8_bytes_serialization(self, caplog):
    """Valid UTF-8 bytes stay decoded while non-UTF-8 bytes use base64."""
    utf8_actions = EventActions(state_delta={'text': b'hi'})
    mixed_actions = EventActions(
        state_delta={'text': b'hi', 'png': b'\x89PNG\r\n\x1a\n'}
    )

    with caplog.at_level(logging.WARNING):
      assert utf8_actions.model_dump(mode='json')['state_delta'] == {
          'text': 'hi'
      }
      assert mixed_actions.model_dump(mode='json')['state_delta'] == {
          'text': 'hi',
          'png': 'iVBORw0KGgo=',
      }

    assert not caplog.records

  def test_frozenset_non_utf8_bytes_are_base64_encoded(self, caplog):
    """frozenset values containing non-UTF-8 bytes serialize without error."""
    actions = EventActions(
        state_delta={
            'fs': frozenset({b'\xff'}),
            'nested': [frozenset({b'\x89PNG\r\n\x1a\n'})],
        },
        agent_state={'fs': frozenset({b'\xff'})},
    )

    with caplog.at_level(logging.WARNING):
      dumped = actions.model_dump(mode='json')

    assert dumped['state_delta'] == {
        'fs': ['/w=='],
        'nested': [['iVBORw0KGgo=']],
    }
    assert dumped['agent_state'] == {'fs': ['/w==']}
    assert not caplog.records

  def test_exclude_is_respected_in_fallback_path(self):
    # Even when sanitization is required (callable present), caller `exclude`
    # directives must still be applied to the fallback output.
    actions = EventActions(
        state_delta={
            '_adk_replay_config': {'dir': '/x'},
            'cb': lambda: 1,
            'ok': 2,
        }
    )
    dumped = actions.model_dump(
        mode='json', exclude={'state_delta': {'_adk_replay_config': True}}
    )
    assert '_adk_replay_config' not in dumped['state_delta']
    assert dumped['state_delta']['ok'] == 2
    assert isinstance(dumped['state_delta']['cb'], str)

  def test_nested_deferred_pydantic_inside_model_in_state_delta(self) -> None:
    """Deferred Pydantic model nested in a BaseModel attribute is serialized."""

    class _DeferredChild(BaseModel):
      model_config = ConfigDict(defer_build=True)

      value: str

    class _ParentModel(BaseModel):
      child: object

    class _Container(BaseModel):
      child: _DeferredChild

    deferred_child = _Container.model_validate(
        {'child': {'value': 'nested'}}
    ).child
    parent = _ParentModel(child=deferred_child)
    actions = EventActions(state_delta={'parent': parent})

    dumped = actions.model_dump(mode='json')

    assert dumped['state_delta']['parent']['child'] == {'value': 'nested'}


class TestAgentStateSerialization:
  """Tests for the `agent_state` wrap serializer."""

  def test_none_agent_state_serializes_to_none(self):
    assert EventActions().model_dump(mode='json')['agent_state'] is None

  def test_serializable_agent_state_round_trips(self):
    actions = EventActions(agent_state={'a': 1, 'b': 'two'})
    assert actions.model_dump(mode='json')['agent_state'] == {
        'a': 1,
        'b': 'two',
    }

  def test_deferred_pydantic_agent_state_round_trips(self) -> None:
    """Nested deferred Pydantic models remain serializable in agent_state."""

    class _DeferredModel(BaseModel):
      model_config = ConfigDict(defer_build=True)

      value: str

    class _Container(BaseModel):
      model: _DeferredModel

    deferred = _Container.model_validate({'model': {'value': 'ready'}}).model
    actions = EventActions(agent_state={'deferred': deferred})

    dumped = actions.model_dump(mode='json')

    assert dumped['agent_state'] == {'deferred': {'value': 'ready'}}

  def test_non_serializable_agent_state_does_not_raise(self):
    actions = EventActions(agent_state={'cb': lambda: 1, 'n': 3})
    dumped = actions.model_dump(mode='json')
    assert dumped['agent_state']['n'] == 3
    assert isinstance(dumped['agent_state']['cb'], str)

  def test_binary_bytes_are_base64_encoded_without_warning(self, caplog):
    """Non-UTF-8 bytes in agent_state dump as base64 and log nothing."""
    actions = EventActions(agent_state={'png': b'\x89PNG\r\n\x1a\n'})

    with caplog.at_level(logging.WARNING):
      dumped = actions.model_dump(mode='json')

    assert dumped['agent_state'] == {'png': 'iVBORw0KGgo='}
    assert not caplog.records

  def test_non_serializable_agent_state_logs_warning(self, caplog):
    actions = EventActions(agent_state={'cb': lambda: 1})
    with caplog.at_level(logging.WARNING):
      actions.model_dump(mode='json')
    assert any(
        'Failed to serialize `agent_state`' in record.message
        for record in caplog.records
    )


def _auth_config() -> AuthConfig:
  return AuthConfig(auth_scheme=CustomAuthScheme(type='custom'))


class TestRequestedAuthConfigsParsing:
  """Tests for `requested_auth_configs` field validation on EventActions."""

  @pytest.mark.parametrize('raw', [None, {}])
  def test_defaults_to_empty_dict(self, raw):
    actions = (
        EventActions()
        if raw is None
        else EventActions.model_validate({'requested_auth_configs': raw})
    )
    assert actions.requested_auth_configs == {}

  @pytest.mark.parametrize('as_dict', [True, False])
  def test_model_validate_parses_auth_config(self, as_dict):
    config = _auth_config()
    value = config.model_dump(mode='json', by_alias=True) if as_dict else config
    actions = EventActions.model_validate(
        {'requested_auth_configs': {'call': value}}
    )
    parsed = actions.requested_auth_configs['call']
    assert isinstance(parsed, AuthConfig)
    assert as_dict or parsed is config
