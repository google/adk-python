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

"""Unit tests for generate_agent_config_schema.py."""

from __future__ import annotations

import enum

from google.adk.agents.agent_config import AgentConfig
from pydantic import BaseModel
import pytest

from scripts import generate_agent_config_schema


def test_generated_schema_includes_xhigh_thinking_level() -> None:
  """Verifies AgentConfig schema generation includes ThinkingLevel.XHIGH."""
  schema = AgentConfig.model_json_schema(
      schema_generator=generate_agent_config_schema.CustomGenerateJsonSchema
  )
  enum_values = schema['$defs']['ThinkingLevel']['enum']
  assert 'XHIGH' in enum_values
  assert enum_values.count('XHIGH') == 1


@pytest.mark.parametrize(
    'members',
    [
        ['THINKING_LEVEL_UNSPECIFIED', 'MINIMAL', 'LOW', 'MEDIUM', 'HIGH'],
        [
            'THINKING_LEVEL_UNSPECIFIED',
            'MINIMAL',
            'LOW',
            'MEDIUM',
            'HIGH',
            'XHIGH',
        ],
    ],
)
def test_custom_generator_preserves_xhigh_without_duplicating(
    members: list[str],
) -> None:
  """Ensures XHIGH is appended once regardless of the installed SDK enum."""
  thinking_level_enum = enum.Enum(
      'ThinkingLevel',
      {name: name for name in members},
      type=str,
  )

  class _Holder(BaseModel):
    level: thinking_level_enum  # type: ignore[valid-type]

  schema = _Holder.model_json_schema(
      schema_generator=generate_agent_config_schema.CustomGenerateJsonSchema
  )
  assert schema['$defs']['ThinkingLevel']['enum'] == [
      'THINKING_LEVEL_UNSPECIFIED',
      'MINIMAL',
      'LOW',
      'MEDIUM',
      'HIGH',
      'XHIGH',
  ]
