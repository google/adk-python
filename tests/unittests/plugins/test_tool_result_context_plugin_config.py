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

"""Tests for ToolResultContextConfig and OffloadPolicy validation."""

from __future__ import annotations

from google.adk.plugins import OffloadPolicy
from google.adk.plugins import ToolResultContextConfig
from pydantic import ValidationError
import pytest


def test_default_config_enables_offload():
  """A default config offloads results above 4,000 tokens."""
  config = ToolResultContextConfig()

  assert config.offload == OffloadPolicy(max_result_tokens=4_000)


def test_limit_for_prefers_per_tool_limit():
  """A tool's own limit wins over the default limit."""
  policy = OffloadPolicy(
      max_result_tokens=1_000, per_tool_max_result_tokens={'run_sql': 8_000}
  )

  assert policy.limit_for('run_sql') == 8_000
  assert policy.limit_for('search') == 1_000


def test_exclude_tools_accepts_a_list():
  """exclude_tools can be given as a plain list of names."""
  policy = OffloadPolicy(exclude_tools=['a', 'b'])

  assert policy.exclude_tools == frozenset({'a', 'b'})


@pytest.mark.parametrize('limit', [0, -1])
def test_non_positive_max_result_tokens_is_rejected(limit):
  """max_result_tokens must be greater than 0."""
  with pytest.raises(ValidationError):
    OffloadPolicy(max_result_tokens=limit)


def test_negative_preview_tokens_is_rejected():
  """preview_tokens cannot be negative."""
  with pytest.raises(ValidationError):
    OffloadPolicy(preview_tokens=-1)


def test_non_positive_per_tool_limit_is_rejected():
  """Every per-tool limit must be greater than 0."""
  with pytest.raises(ValidationError, match='run_sql'):
    OffloadPolicy(per_tool_max_result_tokens={'run_sql': 0})


def test_preview_must_be_smaller_than_default_limit():
  """A preview as large as the limit would defeat offloading."""
  with pytest.raises(ValidationError, match='preview_tokens'):
    OffloadPolicy(max_result_tokens=100, preview_tokens=100)


def test_preview_must_be_smaller_than_every_per_tool_limit():
  """The preview has to fit under the smallest per-tool limit too."""
  with pytest.raises(ValidationError, match='preview_tokens'):
    OffloadPolicy(
        max_result_tokens=1_000,
        preview_tokens=200,
        per_tool_max_result_tokens={'tiny_tool': 150},
    )


@pytest.mark.parametrize('model', [OffloadPolicy, ToolResultContextConfig])
def test_unknown_field_is_rejected(model):
  """A misspelled option raises instead of being silently ignored."""
  with pytest.raises(ValidationError):
    model(max_results_tokens=10)
