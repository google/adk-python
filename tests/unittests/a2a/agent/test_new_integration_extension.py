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

"""Tests for the new-integration extension request interceptor."""

from __future__ import annotations

from a2a.extensions.common import HTTP_EXTENSION_HEADER
from google.adk.a2a import _compat
from google.adk.a2a.agent.config import ParametersConfig
from google.adk.a2a.agent.interceptors.new_integration_extension import _before_request
from google.adk.a2a.agent.interceptors.new_integration_extension import _NEW_A2A_ADK_INTEGRATION_EXTENSION
import pytest

_OTHER_EXTENSION = 'https://example.com/ext/other/v1'


async def _apply(params: ParametersConfig) -> ParametersConfig:
  _, params = await _before_request(None, None, params)
  return params


def _sent_extensions(params: ParametersConfig) -> list[str]:
  """Returns the extension URIs the A2A SDK would send for this context."""
  context = params.client_call_context
  if _compat.IS_A2A_V1:
    from a2a.client.transports.http_helpers import get_http_args

    headers = get_http_args(context).get('headers', {})
  else:
    headers = context.state.get('http_kwargs', {}).get('headers', {})
  value = headers.get(HTTP_EXTENSION_HEADER, '')
  return [uri for uri in value.split(',') if uri]


@pytest.mark.asyncio
async def test_extension_is_sent_without_a_call_context():
  params = await _apply(ParametersConfig())

  assert _sent_extensions(params) == [_NEW_A2A_ADK_INTEGRATION_EXTENSION]


@pytest.mark.asyncio
async def test_extension_is_added_once_when_applied_twice():
  params = await _apply(await _apply(ParametersConfig()))

  assert _sent_extensions(params) == [_NEW_A2A_ADK_INTEGRATION_EXTENSION]


@pytest.mark.asyncio
async def test_extension_is_merged_with_a_caller_extension():
  context = _compat.ClientCallContext()
  if _compat.IS_A2A_V1:
    context.service_parameters = {
        HTTP_EXTENSION_HEADER: _OTHER_EXTENSION,
        'X-Trace-Id': 'trace-1',
    }
  else:
    context.state['http_kwargs'] = {
        'headers': {HTTP_EXTENSION_HEADER: _OTHER_EXTENSION}
    }

  params = await _apply(ParametersConfig(client_call_context=context))

  assert sorted(_sent_extensions(params)) == sorted(
      [_OTHER_EXTENSION, _NEW_A2A_ADK_INTEGRATION_EXTENSION]
  )
  if _compat.IS_A2A_V1:
    assert params.client_call_context.service_parameters['X-Trace-Id'] == (
        'trace-1'
    )
