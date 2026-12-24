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

import asyncio
from collections.abc import Awaitable
import inspect
import os
import threading
from typing import Any
from typing import Callable
import warnings

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.base_toolset import ToolPredicate
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.utils import _mtls_utils
from google.adk.utils._google_client_headers import merge_tracking_headers
import google.auth
from google.auth.transport import mtls
from google.auth.transport import requests as requests_auth
import requests

API_REGISTRY_URL = "https://cloudapiregistry.googleapis.com"
API_REGISTRY_MTLS_URL = "https://cloudapiregistry.mtls.googleapis.com"

# WIF (external_account), impersonated, and service-account credentials have
# requires_scopes=True and no default scopes, so google.auth.default() must be
# given a scope explicitly or token refresh fails with 400 INVALID_ARGUMENT /
# invalid_scope.
_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def _get_api_registry_url(client_cert_source: Any | None = None) -> str:
  """Returns the base URL based on mTLS configuration and cert availability."""
  use_mtls_endpoint_str = os.getenv(
      "GOOGLE_API_USE_MTLS_ENDPOINT", _mtls_utils.MtlsEndpoint.AUTO.value
  ).lower()
  try:
    use_mtls_endpoint = _mtls_utils.MtlsEndpoint(use_mtls_endpoint_str)
  except ValueError:
    use_mtls_endpoint = _mtls_utils.MtlsEndpoint.AUTO
  if (use_mtls_endpoint is _mtls_utils.MtlsEndpoint.ALWAYS) or (
      use_mtls_endpoint is _mtls_utils.MtlsEndpoint.AUTO
      and client_cert_source is not None
  ):
    return API_REGISTRY_MTLS_URL
  return API_REGISTRY_URL


class ApiRegistry:
  """[DEPRECATED] Registry for MCP servers registered in API Registry.

  Deprecated: Use AgentRegistry from `google.adk.integrations.agent_registry`
  instead.
  """

  def __init__(
      self,
      api_registry_project_id: str,
      location: str = "global",
      header_provider: (
          Callable[
              [ReadonlyContext],
              dict[str, str] | Awaitable[dict[str, str]],
          ]
          | None
      ) = None,
  ):
    """Initialize the API Registry.

    Args:
      api_registry_project_id: The project ID for the Google Cloud API Registry.
      location: The location of the API Registry resources.
      header_provider: Optional sync or async callable to provide additional
        headers for MCP server calls. Only invoked when a `ReadonlyContext` is
        available; on `googleapis.com` endpoints, returned headers override ADC
        `Authorization` and `x-goog-user-project` headers case-insensitively.
    """
    warnings.warn(
        "ApiRegistry is deprecated. Use AgentRegistry from"
        " google.adk.integrations.agent_registry instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    self.api_registry_project_id = api_registry_project_id
    self.location = location
    self._credentials, _ = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])
    self._mcp_servers: dict[str, dict[str, Any]] = {}
    self._header_provider = header_provider
    self._auth_refresh_lock = threading.Lock()

    use_client_cert = _mtls_utils.use_client_cert_effective()
    client_cert_source = None
    if use_client_cert:
      client_cert_source = (
          mtls.default_client_cert_source()
          if mtls.has_default_client_cert_source()
          else None
      )
    base_url = _get_api_registry_url(client_cert_source)

    url = f"{base_url}/v1beta/projects/{self.api_registry_project_id}/locations/{self.location}/mcpServers"

    try:
      quota_project_id = getattr(self._credentials, "quota_project_id", None)
      headers = {
          "Content-Type": "application/json",
      }
      if quota_project_id:
        headers["x-goog-user-project"] = quota_project_id
      headers = merge_tracking_headers(headers)

      page_token = None
      with requests_auth.AuthorizedSession(
          credentials=self._credentials
      ) as session:
        if use_client_cert:
          session.configure_mtls_channel(client_cert_source)
        while True:
          params = {
              # Include all the apis including disabled ones. API registry no longer supports enabling APIs.
              "filter": "enabled=false"
          }
          if page_token:
            params["pageToken"] = page_token

          response = session.get(url, headers=headers, params=params)
          response.raise_for_status()
          data = response.json()
          mcp_servers_list = data.get("mcpServers", [])
          for server in mcp_servers_list:
            server_name = server.get("name", "")
            if server_name:
              self._mcp_servers[server_name] = server

          page_token = data.get("nextPageToken")
          if not page_token:
            break
    except (requests.exceptions.RequestException, ValueError) as e:
      # Handle error in fetching or parsing tool definitions
      raise RuntimeError(
          f"Error fetching MCP servers from API Registry: {e}"
      ) from e

  def get_toolset(
      self,
      mcp_server_name: str,
      tool_filter: ToolPredicate | list[str] | None = None,
      tool_name_prefix: str | None = None,
  ) -> McpToolset:
    """Return the MCP Toolset based on the params.

    Args:
      mcp_server_name: Filter to select the MCP server name to get tools from.
      tool_filter: Optional filter to select specific tools. Can be a list of
        tool names or a ToolPredicate function.
      tool_name_prefix: Optional prefix to prepend to the names of the tools
        returned by the toolset.

    Returns:
      McpToolset: A toolset for the MCP server specified.
    """
    server = self._mcp_servers.get(mcp_server_name)
    if not server:
      raise ValueError(
          f"MCP server {mcp_server_name} not found in API Registry."
      )
    if not server.get("urls"):
      raise ValueError(f"MCP server {mcp_server_name} has no URLs.")

    mcp_server_url = server["urls"][0]

    # Only prepend "https://" if the URL doesn't already have a scheme
    if not mcp_server_url.startswith(("http://", "https://")):
      mcp_server_url = "https://" + mcp_server_url

    # A registry entry can name any host, so the caller's own credentials are
    # only attached to Google API endpoints. Other servers get their headers
    # from the header_provider.
    header_provider: (
        Callable[
            [ReadonlyContext],
            dict[str, str] | Awaitable[dict[str, str]],
        ]
        | None
    ) = (
        self._get_combined_headers
        if _mtls_utils.is_googleapis_url(mcp_server_url)
        else self._header_provider
    )

    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=mcp_server_url,
        ),
        tool_filter=tool_filter,
        tool_name_prefix=tool_name_prefix,
        header_provider=header_provider,
    )

  async def _get_combined_headers(
      self, context: ReadonlyContext
  ) -> dict[str, str]:
    """Returns ADC auth headers merged with any caller-supplied headers."""
    headers = await asyncio.to_thread(self._get_auth_headers)
    if self._header_provider:
      provided_headers = self._header_provider(context)
      custom_headers = (
          await provided_headers
          if inspect.isawaitable(provided_headers)
          else provided_headers
      )
      if custom_headers:
        custom_names = {k.lower() for k in custom_headers}
        headers = {
            k: v for k, v in headers.items() if k.lower() not in custom_names
        }
        headers.update(custom_headers)
    return headers

  def __getstate__(self) -> dict[str, Any]:
    state = self.__dict__.copy()
    # Toolsets built here are pickled when an agent is deployed. Carrying the
    # credentials along would ship the deployer's default credentials, refresh
    # token included, into the deployed agent, which would then call Google
    # APIs as the deployer. The copy loads its own on first use instead.
    state["_credentials"] = None
    state.pop("_auth_refresh_lock", None)
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    self.__dict__.update(state)
    self._auth_refresh_lock = threading.Lock()

  def _get_auth_headers(self) -> dict[str, str]:
    """Refreshes credentials if needed and returns authorization headers."""
    with self._auth_refresh_lock:
      if self._credentials is None:
        self._credentials, _ = google.auth.default(
            scopes=[_CLOUD_PLATFORM_SCOPE]
        )
      if not self._credentials.valid:
        request = google.auth.transport.requests.Request()
        self._credentials.refresh(request)
      token = self._credentials.token
      quota_project_id = getattr(self._credentials, "quota_project_id", None)
    headers = {
        "Authorization": f"Bearer {token}",
    }
    # Add quota project header if available in ADC
    if quota_project_id:
      headers["x-goog-user-project"] = quota_project_id
    return headers
