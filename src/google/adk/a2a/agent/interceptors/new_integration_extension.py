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
"""Interceptor that injects the new agent version extension."""

from __future__ import annotations

from collections.abc import Mapping

from a2a.extensions.common import HTTP_EXTENSION_HEADER
from a2a.types import Message as A2AMessage
from google.adk.a2a.agent.config import ParametersConfig
from google.adk.a2a.agent.config import RequestInterceptor
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events.event import Event

from ... import _compat

_NEW_A2A_ADK_INTEGRATION_EXTENSION = (
    'https://google.github.io/adk-docs/a2a/a2a-extension/'
)
_LEGACY_HTTP_EXTENSION_HEADER = 'X-A2A-Extensions'


async def _before_request(
    _: InvocationContext,
    a2a_request: A2AMessage,
    params: ParametersConfig,
) -> tuple[A2AMessage | Event, ParametersConfig]:
  """Adds the new ADK A2A integration extension header to the call context.

  The URI is written to `state['http_kwargs']['headers']` on both SDKs, so
  interceptors that run later see it there. The 1.x transports do not read that
  state; `merge_extension_into_service_parameters` copies the URI to where they
  do, once every interceptor has run.
  """
  if params.client_call_context is None:
    params.client_call_context = _compat.ClientCallContext()
  client_call_context = params.client_call_context

  if _compat.IS_A2A_V1:
    # `http_kwargs` is shared with the session on purpose: on 1.x, interceptors
    # added by subclasses read the headers from `ctx.session.state`.
    state = client_call_context.state
    http_kwargs = state.get('http_kwargs')
    if http_kwargs is None:
      http_kwargs = {}
  else:
    state = dict(client_call_context.state or {})
    http_kwargs = dict(state.get('http_kwargs') or {})
  http_kwargs['headers'] = _compat.merge_extension_headers(
      http_kwargs.get('headers'),
      (_NEW_A2A_ADK_INTEGRATION_EXTENSION,),
      header_name=HTTP_EXTENSION_HEADER,
  )
  state['http_kwargs'] = http_kwargs
  client_call_context.state = state
  return a2a_request, params


_new_integration_extension_interceptor = RequestInterceptor(
    before_request=_before_request
)


def merge_extension_into_service_parameters(
    client_call_context: _compat.ClientCallContext,
    default_headers: object = None,
) -> None:
  """Merges the extension headers into the a2a-sdk 1.x `service_parameters`.

  Call this after every request interceptor has run. Writing the header from an
  interceptor instead would make it override the extension URIs that a later
  interceptor merges from the session headers.

  Args:
    client_call_context: The call context, whose `service_parameters` is
      replaced by a merged copy.
    default_headers: The httpx client's default headers. httpx drops a default
      when the request sets the same header, so its URIs are merged in.
  """
  state = client_call_context.state
  service_parameters = _compat.merge_extension_headers(
      client_call_context.service_parameters,
      (
          *_legacy_state_extension_values(state),
          _NEW_A2A_ADK_INTEGRATION_EXTENSION,
      ),
      header_name=HTTP_EXTENSION_HEADER,
      prepend_uris=_compat.extract_extension_header_values(
          default_headers, HTTP_EXTENSION_HEADER
      ),
  )
  legacy_x_uris = _legacy_state_extension_values(
      state, _LEGACY_HTTP_EXTENSION_HEADER
  )
  has_legacy_x = _has_header(service_parameters, _LEGACY_HTTP_EXTENSION_HEADER)
  if not legacy_x_uris and not has_legacy_x:
    legacy_x_uris = _compat.extract_extension_header_values(
        default_headers, _LEGACY_HTTP_EXTENSION_HEADER
    )
  if legacy_x_uris or has_legacy_x:
    service_parameters = _compat.merge_extension_headers(
        service_parameters,
        (_NEW_A2A_ADK_INTEGRATION_EXTENSION,),
        header_name=_LEGACY_HTTP_EXTENSION_HEADER,
        prepend_uris=legacy_x_uris,
    )
  client_call_context.service_parameters = service_parameters


def _legacy_state_extension_values(
    state: Mapping[str, object] | None,
    header_name: str = HTTP_EXTENSION_HEADER,
) -> list[str]:
  """Reads extension values seeded in 0.3-style state['http_kwargs']."""
  if not isinstance(state, Mapping):
    return []
  http_kwargs = state.get('http_kwargs')
  if not isinstance(http_kwargs, Mapping):
    return []
  return _compat.extract_extension_header_values(
      http_kwargs.get('headers'), header_name
  )


def _has_header(headers: Mapping[str, str], header_name: str) -> bool:
  """Returns whether headers contains header_name (case-insensitively)."""
  target_lower = header_name.lower()
  return any(key.lower() == target_lower for key in headers)
