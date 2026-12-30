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

"""Unit tests for Gemini Developer API default version helpers."""

from __future__ import annotations

import types as py_types
from unittest import mock

from google.adk.utils._genai_api_version import default_gemini_api_version
from google.adk.utils._genai_api_version import GEMINI_API_VERSION
from google.adk.utils._genai_api_version import with_default_api_version
from google.adk.utils._genai_api_version import with_default_config_api_version
from google.genai import Client
from google.genai import types
import pytest


@pytest.mark.parametrize(
    ('client', 'expected'),
    [
        (
            py_types.SimpleNamespace(
                vertexai=False, is_default_api_version=True
            ),
            GEMINI_API_VERSION,
        ),
        (
            py_types.SimpleNamespace(
                vertexai=False, is_default_api_version=False
            ),
            None,
        ),
        (
            py_types.SimpleNamespace(
                vertexai=True, is_default_api_version=True
            ),
            None,
        ),
        (py_types.SimpleNamespace(vertexai=False), None),
        (mock.MagicMock(spec=Client, vertexai=False), None),
    ],
)
def test_default_gemini_api_version(client: object, expected: str | None):
  """Returns v1beta only for default Gemini Developer API clients."""
  assert default_gemini_api_version(client) == expected


@pytest.mark.parametrize(
    ('http_options', 'api_version', 'expected_version'),
    [
        (None, 'v1beta', 'v1beta'),
        (None, '', ''),
        (types.HttpOptions(timeout=5000), 'v1beta', 'v1beta'),
        (types.HttpOptions(api_version='v1'), 'v1beta', 'v1'),
        (types.HttpOptions(api_version=''), 'v1beta', ''),
        (None, None, None),
    ],
)
def test_with_default_api_version(
    http_options: types.HttpOptions | None,
    api_version: str | None,
    expected_version: str | None,
):
  """Fills in api_version on a copy without overwriting explicit values."""
  original_version = http_options.api_version if http_options else None

  result = with_default_api_version(http_options, api_version)

  assert (result.api_version if result else None) == expected_version
  if http_options is not None:
    assert http_options.api_version == original_version


@pytest.mark.parametrize(
    ('config', 'api_version', 'expected_version', 'expect_same_object'),
    [
        (types.GenerateContentConfig(), 'v1beta', 'v1beta', False),
        (
            types.GenerateContentConfig(
                http_options=types.HttpOptions(timeout=5000)
            ),
            'v1beta',
            'v1beta',
            False,
        ),
        (
            types.GenerateContentConfig(
                http_options=types.HttpOptions(api_version='v1')
            ),
            'v1beta',
            'v1',
            True,
        ),
        (types.LiveConnectConfig(), None, None, True),
    ],
)
def test_with_default_config_api_version(
    config: types.GenerateContentConfig | types.LiveConnectConfig,
    api_version: str | None,
    expected_version: str | None,
    expect_same_object: bool,
):
  """Copies config only when filling in an unset http_options.api_version."""
  original_version = (
      config.http_options.api_version if config.http_options else None
  )

  result = with_default_config_api_version(config, api_version)

  actual_version = (
      result.http_options.api_version if result.http_options else None
  )
  assert actual_version == expected_version
  assert (result is config) is expect_same_object
  assert (
      config.http_options.api_version if config.http_options else None
  ) == original_version
