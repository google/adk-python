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


import asyncio
import datetime
import os
import pickle
import threading
import time
from unittest import mock
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from fastapi.openapi.models import OAuth2
from google.adk.a2a import _compat
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.integrations.agent_identity.gcp_auth_provider_scheme import GcpAuthProviderScheme
from google.adk.integrations.agent_registry import AgentRegistry
from google.adk.integrations.agent_registry.agent_registry import _ProtocolType
from google.adk.integrations.agent_registry.agent_registry import _should_use_mtls_endpoint
from google.adk.integrations.agent_registry.agent_registry import AgentRegistrySingleMcpToolset
from google.adk.telemetry.tracing import GCP_MCP_SERVER_DESTINATION_ID
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.utils._google_client_headers import merge_tracking_headers
import google.auth.credentials
import google.auth.transport.requests
import google.oauth2.credentials
import httpx
from mcp import ClientSession
from mcp.types import ListToolsResult
from mcp.types import Tool
import pytest
import requests


def _naive_utc_now() -> datetime.datetime:
  return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class _FakeCredentials(google.auth.credentials.Credentials):
  """In-memory Google credentials double with controllable expiry and refresh."""

  def __init__(
      self,
      *,
      token: str | None = None,
      expiry: datetime.datetime | None = None,
      refresh_delay: float = 0.0,
      refresh_entered: threading.Event | None = None,
      allow_refresh_finish: threading.Event | None = None,
  ) -> None:
    super().__init__()
    self.token = token
    self.expiry = expiry
    self.refresh_calls = 0
    self._refresh_delay = refresh_delay
    self._refresh_entered = refresh_entered
    self._allow_refresh_finish = allow_refresh_finish

  def refresh(self, request: object) -> None:
    if self._refresh_entered is not None:
      self._refresh_entered.set()
    if self._allow_refresh_finish is not None:
      assert self._allow_refresh_finish.wait(timeout=5.0)
    if self._refresh_delay:
      time.sleep(self._refresh_delay)
    self.refresh_calls += 1
    self.token = f"refreshed-token-{self.refresh_calls}"
    self.expiry = _naive_utc_now() + datetime.timedelta(hours=1)


def _build_mcp_toolset_with_credentials(
    creds: _FakeCredentials,
    mock_create_session: AsyncMock | None = None,
) -> McpToolset:
  """Builds an MCP toolset backed by a Google API endpoint and `creds`."""
  mock_http_session = mock.create_autospec(
      google.auth.transport.requests.AuthorizedSession, instance=True
  )
  mock_response = mock.create_autospec(requests.Response, instance=True)
  mock_response.json.return_value = {
      "displayName": "TestPrefix",
      "interfaces": [{
          "url": "https://mcp.googleapis.com/v1",
          "protocolBinding": "JSONRPC",
      }],
  }
  mock_http_session.get.return_value = mock_response
  if mock_create_session is not None:
    mock_mcp_session = AsyncMock(spec=ClientSession)
    mock_mcp_session.list_tools.return_value = ListToolsResult(tools=[])
    mock_create_session.return_value = mock_mcp_session

  with (
      patch(
          "google.auth.default", return_value=(creds, "test-project")
      ) as mock_default,
      patch(
          "google.auth.transport.requests.AuthorizedSession",
          return_value=mock_http_session,
      ),
  ):
    registry = AgentRegistry(project_id="test-project", location="global")
    toolset = registry.get_mcp_toolset("test-mcp")
  mock_default.assert_called_once_with(
      scopes=["https://www.googleapis.com/auth/cloud-platform"]
  )
  return toolset


def _assert_preferred_transport(agent_card, expected):
  """Assert an agent card's preferred transport, version-agnostically."""
  # 0.3.x exposes a top-level `preferred_transport` field; 1.x dropped it in
  # favor of `supported_interfaces[*].protocol_binding`. `expected` is a
  # `_compat.TP_*` constant; its binding value is the wire string on both SDKs.
  if not _compat.IS_A2A_V1:
    assert agent_card.preferred_transport == expected
    return
  bindings = [
      iface.protocol_binding for iface in agent_card.supported_interfaces or []
  ]
  assert getattr(expected, "value", expected) in bindings


def _assert_protocol_version(agent_card, expected):
  """Assert an agent card's protocol version, version-agnostically."""
  # 0.3.x exposes a top-level `protocol_version` field; 1.x moved it onto each
  # `supported_interfaces[*].protocol_version`.
  if not _compat.IS_A2A_V1:
    assert agent_card.protocol_version == expected
    return
  versions = [
      iface.protocol_version for iface in agent_card.supported_interfaces or []
  ]
  assert expected in versions


def _agent_with_binding_side_effect(path, *_args, **_kwargs):
  """Serves an A2A agent bound to an auth provider."""
  if path == "test-agent":
    return {
        "displayName": "TestAgent",
        "description": "Test Desc",
        "version": "1.0",
        "agentId": "urn:agent:pub:ns:agent-456",
        "protocols": [{
            "type": _ProtocolType.A2A_AGENT,
            "interfaces": [{
                "url": "https://my-agent.com",
                "protocolBinding": "HTTP_JSON",
            }],
        }],
    }
  if path == "bindings":
    return {
        "bindings": [{
            "target": {"identifier": "urn:agent:pub:ns:agent-456"},
            "authProviderBinding": {
                "authProvider": "projects/123/locations/l/authProviders/ap-789"
            },
        }]
    }
  return {}


_MCP_SERVER_ID = (
    "urn:mcp:projects-123:projects:123:locations:l:mcpServers:server-456"
)
_AGENT_SOURCE_ID = "urn:agent:reasoningEngines:789"


def _auth_provider(name):
  return f"projects/123/locations/l/authProviders/{name}"


def _mcp_binding(
    auth_provider, update_time, source=None, continue_uri=None, scopes=None
):
  binding = {
      "target": {"identifier": _MCP_SERVER_ID},
      "authProviderBinding": {"authProvider": _auth_provider(auth_provider)},
      "updateTime": update_time,
  }
  if source:
    binding["source"] = {"identifier": source}
  if continue_uri:
    binding["authProviderBinding"]["continueUri"] = continue_uri
  if scopes:
    binding["authProviderBinding"]["scopes"] = scopes
  return binding


def _deployed_agent(engine_id="789"):
  return {
      "agentId": f"urn:agent:reasoningEngines:{engine_id}",
      "attributes": {
          "agentregistry.googleapis.com/system/RuntimeReference": {
              "uri": (
                  "//aiplatform.googleapis.com/projects/123/locations/l"
                  f"/reasoningEngines/{engine_id}"
              )
          }
      },
  }


def _mcp_server_side_effect(
    list_bindings, available_bindings=(), agents=(_deployed_agent(),)
):
  """Serves an MCP server and its bindings from a mocked `_make_request`.

  Args:
    list_bindings: What ListBindings returns.
    available_bindings: What FetchAvailableBindings returns, or an exception
      for it to raise.
    agents: What ListAgents returns, or an exception for it to raise.

  Returns:
    A side effect for `AgentRegistry._make_request`.
  """

  def side_effect(path, *_args, **_kwargs):
    if path == "test-mcp":
      return {
          "displayName": "TestPrefix",
          "mcpServerId": _MCP_SERVER_ID,
          "interfaces": [{
              "url": "https://mcp.com",
              "protocolBinding": "JSONRPC",
          }],
      }
    if path == "agents":
      if isinstance(agents, Exception):
        raise agents
      return {"agents": list(agents)}
    if path == "bindings":
      return {"bindings": list(list_bindings)}
    if path == "bindings:fetchAvailable":
      if isinstance(available_bindings, Exception):
        raise available_bindings
      return {"bindings": list(available_bindings)}
    return {}

  return side_effect


def _request_paths(mock_make_request):
  return [c.args[0] for c in mock_make_request.call_args_list]


@pytest.fixture(autouse=True)
def _outside_agent_engine(monkeypatch):
  for name in (
      "GOOGLE_CLOUD_AGENT_ENGINE_ID",
      "GOOGLE_CLOUD_AGENT_ENGINE_LOCATION",
  ):
    monkeypatch.delenv(name, raising=False)


def _enter_agent_engine(monkeypatch):
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "789")
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION", "l")


class TestAgentRegistry:

  @pytest.fixture
  def registry(self):
    mock_creds = MagicMock()
    mock_creds.quota_project_id = None
    with (
        patch("google.auth.default", return_value=(mock_creds, "project-id")),
        patch(
            "google.auth.transport.requests.AuthorizedSession",
            autospec=True,
        ) as mock_session_class,
    ):
      registry = AgentRegistry(project_id="test-project", location="global")
      return registry

  def test_connect_requests_cloud_platform_scope(self):
    """Test that _connect passes cloud-platform scope to google.auth.default."""
    mock_creds = MagicMock()
    with (
        patch(
            "google.auth.default", return_value=(mock_creds, "project-id")
        ) as mock_default,
        patch(
            "google.auth.transport.requests.AuthorizedSession",
            autospec=True,
        ),
    ):
      AgentRegistry(project_id="test-project", location="global")

    mock_default.assert_called_once_with(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )

  @pytest.mark.asyncio
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager.MCPSessionManager.create_session",
      new_callable=AsyncMock,
  )
  async def test_get_mcp_toolset_adds_destination_id(
      self, mock_create_session, registry
  ):
    """Test that tools from get_mcp_toolset have the destination ID."""
    # Arrange
    mcp_server_name = "test-mcp-server"
    mock_api_response = MagicMock()
    mock_api_response.json.return_value = {
        "displayName": "TestPrefix",
        "mcpServerId": (
            "urn:mcp:googleapis.com:projects:1234:locations:global:bigquery"
        ),
        "interfaces": [{
            "url": "https://mcp.com",
            "protocolBinding": "JSONRPC",
        }],
    }
    registry._session.get.return_value = mock_api_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    mock_session = AsyncMock(spec=ClientSession)
    mock_create_session.return_value = mock_session

    # Mock the tools returned by list_tools
    mock_session.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(
                name="tool1",
                description="d1",
                inputs={},
                outputs={},
                inputSchema={},
            ),
            Tool(
                name="tool2",
                description="d2",
                inputs={},
                outputs={},
                inputSchema={},
            ),
        ]
    )

    # Act
    toolset = registry.get_mcp_toolset(mcp_server_name)
    tools = await toolset.get_tools()

    # Assert
    assert isinstance(toolset, McpToolset)
    mock_session.list_tools.assert_called_once_with()
    assert len(tools) == 2
    for tool in tools:
      assert tool.custom_metadata is not None
      assert (
          tool.custom_metadata.get(GCP_MCP_SERVER_DESTINATION_ID)
          == "urn:mcp:googleapis.com:projects:1234:locations:global:bigquery"
      )

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "uri, expected_destination_id",
      [
          (
              (
                  "//agentregistry.googleapis.com/projects/1234/locations/"
                  "global/services/bigquery"
              ),
              (
                  "//agentregistry.googleapis.com/projects/1234/locations/"
                  "global/services/bigquery"
              ),
          ),
          (
              "",
              "urn:mcp:googleapis.com:projects:1234:locations:global:bigquery",
          ),
          (
              "   ",
              "urn:mcp:googleapis.com:projects:1234:locations:global:bigquery",
          ),
          (
              12345,
              "urn:mcp:googleapis.com:projects:1234:locations:global:bigquery",
          ),
      ],
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager."
      "MCPSessionManager.create_session",
      new_callable=AsyncMock,
  )
  async def test_get_mcp_toolset_prefers_runtime_reference_uri(
      self, mock_create_session, uri, expected_destination_id, registry
  ):
    """Destination ID prefers non-blank RuntimeReference.uri over mcpServerId.

    The destination ID prefers a non-blank string RuntimeReference.uri (which
    App Hub / Agent Platform Topology matches on) and otherwise falls back to
    mcpServerId.
    """
    # Arrange
    mcp_server_name = "test-mcp-server"
    mock_api_response = MagicMock()
    mock_api_response.json.return_value = {
        "displayName": "TestPrefix",
        "mcpServerId": (
            "urn:mcp:googleapis.com:projects:1234:locations:global:bigquery"
        ),
        "attributes": {
            "agentregistry.googleapis.com/system/RuntimeReference": {
                "uri": uri,
            },
        },
        "interfaces": [{
            "url": "https://mcp.com",
            "protocolBinding": "JSONRPC",
        }],
    }
    registry._session.get.return_value = mock_api_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    mock_session = AsyncMock(spec=ClientSession)
    mock_create_session.return_value = mock_session

    mock_session.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(
                name="tool1",
                description="d1",
                inputs={},
                outputs={},
                inputSchema={},
            ),
        ]
    )

    # Act
    toolset = registry.get_mcp_toolset(mcp_server_name)
    tools = await toolset.get_tools()

    # Assert
    assert len(tools) == 1
    assert (
        tools[0].custom_metadata.get(GCP_MCP_SERVER_DESTINATION_ID)
        == expected_destination_id
    )

  @pytest.mark.asyncio
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager.MCPSessionManager.create_session",
      new_callable=AsyncMock,
  )
  async def test_get_mcp_toolset_handles_missing_destination_id(
      self, mock_create_session, registry
  ):
    """Test get_mcp_toolset when the destination ID is missing."""
    # Arrange
    mcp_server_name = "test-mcp-server"
    mock_api_response = MagicMock()
    mock_api_response.json.return_value = {
        "displayName": "TestPrefix",
        # "mcpServerId" is intentionally omitted
        "interfaces": [{
            "url": "https://mcp.com",
            "protocolBinding": "JSONRPC",
        }],
    }
    registry._session.get.return_value = mock_api_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    mock_session = AsyncMock(spec=ClientSession)
    mock_create_session.return_value = mock_session

    # Mock the tools returned by list_tools
    mock_session.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(
                name="tool1",
                description="d1",
                inputs={},
                outputs={},
                inputSchema={},
            ),
        ]
    )

    # Act
    toolset = registry.get_mcp_toolset(mcp_server_name)
    tools = await toolset.get_tools()

    # Assert
    assert isinstance(toolset, McpToolset)
    mock_session.list_tools.assert_called_once_with()
    assert len(tools) == 1
    for tool in tools:
      # The custom_metadata shouldn't have been added
      assert tool.custom_metadata is None

  def test_init_raises_value_error_if_params_missing(self):
    with pytest.raises(
        ValueError, match="project_id and location must be provided"
    ):
      AgentRegistry(project_id=None, location=None)

  def test_get_connection_uri_mcp_interfaces_top_level(self, registry):
    resource_details = {
        "interfaces": [
            {"url": "https://mcp-v1main.com", "protocolBinding": "JSONRPC"}
        ]
    }
    uri, version, binding = registry._get_connection_uri(
        resource_details, protocol_binding=_compat.TP_JSONRPC
    )
    assert uri == "https://mcp-v1main.com"
    assert version is None
    assert binding == "JSONRPC"

  def test_get_connection_uri_agent_nested_protocols(self, registry):
    resource_details = {
        "protocols": [{
            "type": _ProtocolType.A2A_AGENT,
            "interfaces": [{
                "url": "https://my-agent.com",
                "protocolBinding": "JSONRPC",
            }],
        }]
    }
    uri, version, binding = registry._get_connection_uri(
        resource_details, protocol_type=_ProtocolType.A2A_AGENT
    )
    assert uri == "https://my-agent.com"
    assert version is None
    assert binding == _compat.TP_JSONRPC

  def test_get_connection_uri_filtering(self, registry):
    resource_details = {
        "protocols": [
            {
                "type": "CUSTOM",
                "interfaces": [{"url": "https://custom.com"}],
            },
            {
                "type": _ProtocolType.A2A_AGENT,
                "interfaces": [{
                    "url": "https://my-agent.com",
                    "protocolBinding": "HTTP_JSON",
                }],
            },
        ]
    }
    # Filter by type
    uri, version, binding = registry._get_connection_uri(
        resource_details, protocol_type=_ProtocolType.A2A_AGENT
    )
    assert uri == "https://my-agent.com"
    assert version is None
    assert binding == _compat.TP_HTTP_JSON

    # Filter by binding
    uri, version, binding = registry._get_connection_uri(
        resource_details, protocol_binding=_compat.TP_HTTP_JSON
    )
    assert uri == "https://my-agent.com"
    assert version is None
    assert binding == _compat.TP_HTTP_JSON

    # No match
    uri, version, binding = registry._get_connection_uri(
        resource_details,
        protocol_type=_ProtocolType.A2A_AGENT,
        protocol_binding=_compat.TP_JSONRPC,
    )
    assert uri is None
    assert version is None
    assert binding is None

  def test_get_connection_uri_returns_none_if_no_interfaces(self, registry):
    resource_details = {}
    uri, version, binding = registry._get_connection_uri(resource_details)
    assert uri is None
    assert version is None
    assert binding is None

  def test_get_connection_uri_returns_none_if_no_url_in_interfaces(
      self, registry
  ):
    resource_details = {"interfaces": [{"protocolBinding": "HTTP"}]}
    uri, version, binding = registry._get_connection_uri(resource_details)
    assert uri is None
    assert version is None
    assert binding is None

  def test_list_agents(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {"agents": []}
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    agents = registry.list_agents()
    assert agents == {"agents": []}

  def test_search_agents(self, registry):
    """Tests search_agents API call."""
    # pylint: disable=protected-access
    mock_response = MagicMock()
    mock_response.json.return_value = {"agents": [{"name": "agent-1"}]}
    mock_response.raise_for_status = MagicMock()
    registry._session.post.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    agents = registry.search_agents(
        search_string="test-agent",
        search_type="KEYWORD",
        filter_str="display_name:test",
        order_by="name",
        page_size=10,
        page_token="next-token",
    )
    assert agents == {"agents": [{"name": "agent-1"}]}
    registry._session.post.assert_called_once_with(
        f"{registry._base_url}/projects/test-project/locations/global/agents:search",
        headers=merge_tracking_headers({"x-goog-user-project": "test-project"}),
        json={
            "searchString": "test-agent",
            "searchType": "KEYWORD",
            "filter": "display_name:test",
            "orderBy": "name",
            "pageSize": 10,
            "pageToken": "next-token",
        },
    )
    # pylint: enable=protected-access

  def test_search_mcp_servers(self, registry):
    """Tests search_mcp_servers API call."""
    # pylint: disable=protected-access
    mock_response = MagicMock()
    mock_response.json.return_value = {"mcpServers": [{"name": "mcp-1"}]}
    mock_response.raise_for_status = MagicMock()
    registry._session.post.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    mcp_servers = registry.search_mcp_servers(
        search_string="test-mcp",
        search_type="KEYWORD",
        filter_str="display_name:test",
        order_by="name",
        page_size=10,
        page_token="next-token",
    )
    assert mcp_servers == {"mcpServers": [{"name": "mcp-1"}]}
    registry._session.post.assert_called_once_with(
        f"{registry._base_url}/projects/test-project/locations/global/mcpServers:search",
        headers=merge_tracking_headers({"x-goog-user-project": "test-project"}),
        json={
            "searchString": "test-mcp",
            "searchType": "KEYWORD",
            "filter": "display_name:test",
            "orderBy": "name",
            "pageSize": 10,
            "pageToken": "next-token",
        },
    )
    # pylint: enable=protected-access

  def test_get_mcp_server(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {"name": "test-mcp"}
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    server = registry.get_mcp_server("test-mcp")
    assert server == {"name": "test-mcp"}

  def test_list_endpoints(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {"endpoints": []}
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    endpoints = registry.list_endpoints()
    assert endpoints == {"endpoints": []}

  def test_get_endpoint(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {"name": "test-endpoint"}
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    server = registry.get_endpoint("test-endpoint")
    assert server == {"name": "test-endpoint"}

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "url, expected_auth, use_custom_provider",
      [
          ("https://mcp.com", False, False),
          ("https://mcp.googleapis.com/v1", True, False),
          ("https://example.com/googleapis/v1", False, False),
          ("http://mcp.googleapis.com/v1", False, False),
          ("https://mcp.googleapis.com/v1", True, True),
      ],
  )
  async def test_get_mcp_toolset_auth_headers(
      self, registry, url, expected_auth, use_custom_provider
  ):
    """Attaches ADC bearer headers only to Google API HTTPS MCP endpoints."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "displayName": "TestPrefix",
        "interfaces": [{
            "url": url,
            "protocolBinding": "JSONRPC",
        }],
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    if use_custom_provider:
      custom_header_provider = lambda context: {
          "Authorization": "Bearer custom_token"
      }
      with (
          patch(
              "google.auth.default", return_value=(MagicMock(), "project-id")
          ),
          patch("google.auth.transport.requests.AuthorizedSession"),
      ):
        registry = AgentRegistry(
            project_id="test-project",
            location="global",
            header_provider=custom_header_provider,
        )
        registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    toolset = registry.get_mcp_toolset("test-mcp")
    assert isinstance(toolset, McpToolset)
    assert toolset.tool_name_prefix == "TestPrefix"
    assert toolset.connection_params.headers is None
    assert toolset.header_provider is not None
    headers = await toolset.header_provider(
        mock.create_autospec(ReadonlyContext, instance=True)
    )

    if use_custom_provider:
      assert headers.get("Authorization") == "Bearer custom_token"
    elif expected_auth:
      assert headers.get("Authorization") == "Bearer token"
    else:
      assert "Authorization" not in headers

  def test_get_mcp_toolset_with_auth(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "displayName": "TestPrefix",
        "interfaces": [{
            "url": "https://mcp.com",
            "protocolBinding": "JSONRPC",
        }],
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    auth_scheme = OAuth2(flows={})
    auth_credential = AuthCredential(
        auth_type="oauth2",
        oauth2=OAuth2Auth(client_id="test_id", client_secret="test_secret"),
    )

    toolset = registry.get_mcp_toolset(
        "test-mcp", auth_scheme=auth_scheme, auth_credential=auth_credential
    )
    assert isinstance(toolset, McpToolset)
    auth_config = toolset.get_auth_config()
    assert auth_config is not None
    assert auth_config.auth_scheme == auth_scheme
    assert auth_config.raw_auth_credential == auth_credential

  @pytest.mark.asyncio
  async def test_get_mcp_toolset_with_auth_blocks_gcp_headers(self, registry):
    """Omits ADC bearer headers when explicit auth is configured."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "displayName": "TestPrefix",
        "interfaces": [{
            "url": "https://mcp.googleapis.com/v1",
            "protocolBinding": "JSONRPC",
        }],
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    auth_scheme = OAuth2(flows={})
    auth_credential = AuthCredential(
        auth_type="oauth2",
        oauth2=OAuth2Auth(client_id="test_id", client_secret="test_secret"),
    )

    toolset = registry.get_mcp_toolset(
        "test-mcp", auth_scheme=auth_scheme, auth_credential=auth_credential
    )
    assert isinstance(toolset, McpToolset)
    assert toolset.header_provider is not None

    headers = await toolset.header_provider(
        mock.create_autospec(ReadonlyContext, instance=True)
    )
    assert "Authorization" not in headers

  def test_get_remote_a2a_agent(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "displayName": "TestAgent",
        "description": "Test Desc",
        "version": "1.0",
        "protocols": [{
            "type": _ProtocolType.A2A_AGENT,
            "protocolVersion": "0.4.0",
            "interfaces": [{
                "url": "https://my-agent.com",
                "protocolBinding": "HTTP_JSON",
            }],
        }],
        "skills": [{"id": "s1", "name": "Skill 1", "description": "Desc 1"}],
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    agent = registry.get_remote_a2a_agent("test-agent")
    assert isinstance(agent, RemoteA2aAgent)
    assert agent.name == "TestAgent"
    assert agent.description == "Test Desc"
    assert _compat.agent_card_url(agent._agent_card) == "https://my-agent.com"
    assert agent._agent_card.version == "1.0"
    assert len(agent._agent_card.skills) == 1
    assert agent._agent_card.skills[0].name == "Skill 1"
    _assert_preferred_transport(agent._agent_card, _compat.TP_HTTP_JSON)
    _assert_protocol_version(agent._agent_card, "0.4.0")

  def test_get_remote_a2a_agent_defaults(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "displayName": "TestAgent",
        "description": "Test Desc",
        "version": "1.0",
        "protocols": [{
            "type": _ProtocolType.A2A_AGENT,
            "interfaces": [{
                "url": "https://my-agent.com",
            }],
        }],
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    agent = registry.get_remote_a2a_agent("test-agent")
    assert isinstance(agent, RemoteA2aAgent)
    _assert_preferred_transport(agent._agent_card, _compat.TP_HTTP_JSON)
    # When the interface omits an explicit protocol version, each SDK applies
    # its own default ("0.3.0" on 0.3.x, "1.0" on 1.x).
    _assert_protocol_version(
        agent._agent_card, "1.0" if _compat.IS_A2A_V1 else "0.3.0"
    )

  def test_get_remote_a2a_agent_with_card(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "name": "projects/p/locations/l/agents/a",
        "card": {
            "type": "A2A_AGENT_CARD",
            "content": {
                "name": "CardName",
                "description": "CardDesc",
                "version": "2.0",
                "url": "https://card-url.com",
                "skills": [{
                    "id": "s1",
                    "name": "S1",
                    "description": "D1",
                    "tags": ["t1"],
                }],
                "capabilities": {"streaming": True, "polling": False},
                "defaultInputModes": ["text"],
                "defaultOutputModes": ["text"],
            },
        },
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    agent = registry.get_remote_a2a_agent("test-agent")
    assert isinstance(agent, RemoteA2aAgent)
    assert agent.name == "CardName"
    assert agent.description == "CardDesc"
    assert agent._agent_card.version == "2.0"
    assert _compat.agent_card_url(agent._agent_card) == "https://card-url.com"
    assert agent._agent_card.capabilities.streaming is True
    assert len(agent._agent_card.skills) == 1
    assert agent._agent_card.skills[0].name == "S1"

  def test_get_remote_a2a_agent_with_httpx_client(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "displayName": "TestAgent",
        "description": "Test Desc",
        "version": "1.0",
        "protocols": [{
            "type": _ProtocolType.A2A_AGENT,
            "interfaces": [{
                "url": "https://my-agent.com",
            }],
        }],
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    custom_client = httpx.AsyncClient()
    agent = registry.get_remote_a2a_agent(
        "test-agent", httpx_client=custom_client
    )
    assert agent._httpx_client is custom_client

  def test_get_remote_a2a_agent_configures_transports(self, registry):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "displayName": "TestAgent",
        "protocols": [{
            "type": _ProtocolType.A2A_AGENT,
            "interfaces": [{
                "url": "https://my-agent.com",
                "protocolBinding": _compat.TP_JSONRPC,
            }],
        }],
    }
    mock_response.raise_for_status = MagicMock()
    registry._session.get.return_value = mock_response

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    agent = registry.get_remote_a2a_agent("test-agent")
    _assert_preferred_transport(agent._agent_card, _compat.TP_JSONRPC)

  @pytest.mark.parametrize("from_card", [False, True])
  @pytest.mark.parametrize(
      "name, expected",
      [
          ("user", "agent_user"),
          ("用户 user", "agent_user"),
          ("User", "User"),
          ("user 2", "user_2"),
      ],
  )
  def test_get_remote_a2a_agent_avoids_reserved_name(
      self, registry, name, expected, from_card
  ):
    if from_card:
      agent_info = {
          "card": {
              "type": "A2A_AGENT_CARD",
              "content": {
                  "name": name,
                  "description": "CardDesc",
                  "version": "1.0",
                  "url": "https://my-agent.com",
                  "skills": [],
                  "capabilities": {},
                  "defaultInputModes": ["text"],
                  "defaultOutputModes": ["text"],
              },
          },
      }
    else:
      agent_info = {
          "displayName": name,
          "protocols": [{
              "type": _ProtocolType.A2A_AGENT,
              "interfaces": [{"url": "https://my-agent.com"}],
          }],
      }
    mock_response = MagicMock()
    mock_response.json.return_value = agent_info
    registry._session.get.return_value = mock_response

    agent = registry.get_remote_a2a_agent("test-agent")
    assert agent.name == expected

  def test_get_auth_headers(self, registry):
    registry._credentials.token = "fake-token"
    registry._credentials.refresh = MagicMock()

    headers = registry._get_auth_headers()
    assert headers["Authorization"] == "Bearer fake-token"
    assert "x-goog-user-project" not in headers

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "expiry_offset",
      [None, datetime.timedelta(hours=1)],
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager."
      "MCPSessionManager.create_session",
      new_callable=AsyncMock,
  )
  async def test_valid_credentials_not_rerefreshed_across_mcp_calls(
      self,
      mock_create_session,
      expiry_offset: datetime.timedelta | None,
  ):
    """Valid cached and static credentials are reused without refreshing."""
    creds = _FakeCredentials(
        token="cached-token",
        expiry=(
            _naive_utc_now() + expiry_offset
            if expiry_offset is not None
            else None
        ),
    )
    toolset = _build_mcp_toolset_with_credentials(creds, mock_create_session)
    context = mock.create_autospec(ReadonlyContext, instance=True)

    await toolset.get_tools(context)
    await toolset.get_tools(context)
    await toolset.get_tools(context)

    assert creds.refresh_calls == 0
    sent_headers = [
        call.kwargs["headers"] for call in mock_create_session.call_args_list
    ]
    assert len(sent_headers) == 3
    assert sent_headers[0]["Authorization"] == "Bearer cached-token"
    assert sent_headers[0] == sent_headers[1] == sent_headers[2]

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "initial_token, expiry_offset",
      [
          (None, None),
          ("expired-token", datetime.timedelta(minutes=-5)),
          ("near-expiry-token", datetime.timedelta(seconds=30)),
      ],
  )
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager."
      "MCPSessionManager.create_session",
      new_callable=AsyncMock,
  )
  async def test_invalid_credentials_refreshed_once_under_concurrency(
      self,
      mock_create_session,
      initial_token: str | None,
      expiry_offset: datetime.timedelta | None,
  ):
    """Concurrent calls with invalid or near-expiry credentials refresh once."""
    initial_expiry = (
        _naive_utc_now() + expiry_offset if expiry_offset is not None else None
    )
    creds = _FakeCredentials(
        token=initial_token,
        expiry=initial_expiry,
        refresh_delay=0.05,
    )
    toolset = _build_mcp_toolset_with_credentials(creds, mock_create_session)
    context = mock.create_autospec(ReadonlyContext, instance=True)
    await asyncio.gather(*(toolset.get_tools(context) for _ in range(10)))

    assert creds.refresh_calls == 1
    assert {
        call.kwargs["headers"]["Authorization"]
        for call in mock_create_session.call_args_list
    } == {"Bearer refreshed-token-1"}

  @pytest.mark.asyncio
  @patch(
      "google.adk.tools.mcp_tool.mcp_session_manager."
      "MCPSessionManager.create_session",
      new_callable=AsyncMock,
  )
  async def test_async_header_provider_does_not_block_event_loop(
      self, mock_create_session
  ):
    """Credential refresh runs on a worker thread without stalling the loop."""
    refresh_entered = threading.Event()
    allow_refresh_finish = threading.Event()
    creds = _FakeCredentials(
        token=None,
        expiry=None,
        refresh_entered=refresh_entered,
        allow_refresh_finish=allow_refresh_finish,
    )
    toolset = _build_mcp_toolset_with_credentials(creds, mock_create_session)
    context = mock.create_autospec(ReadonlyContext, instance=True)
    get_tools_task = asyncio.create_task(toolset.get_tools(context))
    deadline = time.monotonic() + 5.0
    while not refresh_entered.is_set():
      assert time.monotonic() < deadline
      await asyncio.sleep(0.005)
    allow_refresh_finish.set()
    await get_tools_task

    assert creds.refresh_calls == 1
    assert (
        mock_create_session.call_args.kwargs["headers"]["Authorization"]
        == "Bearer refreshed-token-1"
    )

  def test_pickle_drops_credentials_and_reloads_on_use(self):
    """A pickled registry leaves its credentials behind and loads new ones."""
    deployer_credentials = google.oauth2.credentials.Credentials(
        token="deployer-token",
        refresh_token="deployer-refresh-token",
        client_id="client-id",
        client_secret="client-secret",
        token_uri="https://oauth2.googleapis.com/token",
    )
    with patch(
        "google.auth.default",
        return_value=(deployer_credentials, "project-id"),
    ):
      registry = AgentRegistry(project_id="test-project", location="l")

    pickled = pickle.dumps(registry)

    assert b"deployer-refresh-token" not in pickled
    assert b"client-secret" not in pickled

    runtime_credentials = _FakeCredentials(token="runtime-token")
    with (
        patch(
            "google.auth.default",
            return_value=(runtime_credentials, "project-id"),
        ) as mock_default,
        patch(
            "google.auth.transport.requests.AuthorizedSession"
        ) as mock_session_class,
    ):
      restored = pickle.loads(pickled)  # pylint: disable=g-unsafe-pickle-load
      mock_default.assert_not_called()
      mock_session_class.return_value.get.return_value.json.return_value = {
          "name": "test-mcp"
      }

      assert restored.get_mcp_server("test-mcp") == {"name": "test-mcp"}
      # pylint: disable=protected-access
      assert (
          restored._get_auth_headers()["Authorization"]
          == "Bearer runtime-token"
      )
      assert restored._credentials is runtime_credentials
      # pylint: enable=protected-access
    assert runtime_credentials.refresh_calls == 0
    mock_session_class.assert_called_once_with(credentials=runtime_credentials)

  def test_registry_requests_identify_adk(self, registry):
    """Registry calls carry the ADK client label.

    Without it, server-side usage data cannot separate ADK traffic from any
    other caller of the Agent Registry API.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = {"mcpServers": []}
    mock_response.raise_for_status = MagicMock()
    registry._session.post.return_value = mock_response
    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    registry.search_mcp_servers(search_string="test")

    headers = registry._session.post.call_args.kwargs["headers"]
    assert "google-adk/" in headers["x-goog-api-client"]
    assert "google-adk/" in headers["user-agent"]

  def test_make_request_raises_http_status_error(self, registry):
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"
    error = requests.exceptions.HTTPError(
        "Error", request=MagicMock(), response=mock_response
    )
    registry._session.get.side_effect = error

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    with pytest.raises(
        RuntimeError, match="API request failed with status 500"
    ):
      registry._make_request("test-path")

  def test_make_request_raises_request_error(self, registry):
    error = requests.exceptions.RequestException(
        "Connection failed", request=MagicMock()
    )
    registry._session.get.side_effect = error

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    with pytest.raises(
        RuntimeError, match=r"API request failed \(network error\)"
    ):
      registry._make_request("test-path")

  def test_make_request_raises_generic_exception(self, registry):
    registry._session.get.side_effect = Exception("Generic error")

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    with pytest.raises(RuntimeError, match="API request failed: Generic error"):
      registry._make_request("test-path")

  @patch.object(AgentRegistry, "get_endpoint")
  def test_get_model_name_starts_with_projects(
      self, mock_get_endpoint, registry
  ):
    mock_get_endpoint.return_value = {
        "interfaces": [{"url": "projects/p1/locations/l1/models/m1"}]
    }
    model_name = registry.get_model_name("test-endpoint")
    assert model_name == "projects/p1/locations/l1/models/m1"

  @patch.object(AgentRegistry, "get_endpoint")
  def test_get_model_name_contains_projects(self, mock_get_endpoint, registry):
    mock_get_endpoint.return_value = {
        "interfaces": [{
            "url": (
                "https://vertexai.googleapis.com/v1/projects/p1/locations/l1/models/m1"
            )
        }]
    }
    model_name = registry.get_model_name("test-endpoint")
    assert model_name == "projects/p1/locations/l1/models/m1"

  @patch.object(AgentRegistry, "get_endpoint")
  def test_get_model_name_strips_suffix(self, mock_get_endpoint, registry):
    mock_get_endpoint.return_value = {
        "interfaces": [{"url": "projects/p1/locations/l1/models/m1:predict"}]
    }
    model_name = registry.get_model_name("test-endpoint")
    assert model_name == "projects/p1/locations/l1/models/m1"

  @patch.object(AgentRegistry, "get_endpoint")
  def test_get_model_name_raises_value_error_if_no_uri(
      self, mock_get_endpoint, registry
  ):
    mock_get_endpoint.return_value = {}
    with pytest.raises(ValueError, match="Connection URI not found"):
      registry.get_model_name("test-endpoint")

  @patch.object(AgentRegistry, "_make_request")
  def test_get_mcp_toolset_with_binding(self, mock_make_request, registry):
    def side_effect(*args, **kwargs):
      if args[0] == "test-mcp":
        return {
            "displayName": "TestPrefix",
            "mcpServerId": "server-456",
            "interfaces": [{
                "url": "https://mcp.com",
                "protocolBinding": "JSONRPC",
            }],
        }
      if args[0] == "bindings":
        return {
            "bindings": [{
                "target": {
                    "identifier": (
                        "urn:mcp:projects-123:projects:123:locations:l:mcpServers:server-456"
                    )
                },
                "authProviderBinding": {
                    "authProvider": (
                        "projects/123/locations/l/authProviders/ap-789"
                    )
                },
            }]
        }
      return {}

    mock_make_request.side_effect = side_effect

    registry._credentials.token = "token"
    registry._credentials.refresh = MagicMock()

    toolset = registry.get_mcp_toolset(
        "test-mcp", continue_uri="https://override.com/continue"
    )
    assert isinstance(toolset, McpToolset)
    assert toolset._auth_scheme is not None
    assert (
        toolset._auth_scheme.name
        == "projects/123/locations/l/authProviders/ap-789"
    )
    assert toolset._auth_scheme.continue_uri == "https://override.com/continue"

  @patch.object(AgentRegistry, "_make_request")
  def test_get_mcp_toolset_uses_binding_continue_uri_and_scopes(
      self, mock_make_request, registry
  ):
    """Without a caller continue URI, the binding's continue URI is used."""
    mock_make_request.side_effect = _mcp_server_side_effect([
        _mcp_binding(
            "ap",
            "2026-09-01T00:00:00Z",
            continue_uri="https://binding.com/continue",
            scopes=["openid", "email"],
        )
    ])

    toolset = registry.get_mcp_toolset("test-mcp")

    assert toolset._auth_scheme.continue_uri == "https://binding.com/continue"
    assert toolset._auth_scheme.scopes == ["openid", "email"]

  @patch.object(AgentRegistry, "_make_request")
  def test_caller_continue_uri_overrides_binding(
      self, mock_make_request, registry
  ):
    """A continue URI the caller passes beats the binding's."""
    mock_make_request.side_effect = _mcp_server_side_effect([
        _mcp_binding(
            "ap",
            "2026-09-01T00:00:00Z",
            continue_uri="https://binding.com/continue",
        )
    ])

    toolset = registry.get_mcp_toolset(
        "test-mcp", continue_uri="https://override.com/continue"
    )

    assert toolset._auth_scheme.continue_uri == "https://override.com/continue"

  @patch.object(AgentRegistry, "_make_request")
  def test_get_mcp_toolset_reads_every_page_of_bindings(
      self, mock_make_request, registry
  ):
    """A binding past the first page of ListBindings is still found."""
    server = _mcp_server_side_effect([])

    def side_effect(path, *args, params=None, **kwargs):
      if path != "bindings":
        return server(path, *args, **kwargs)
      if not params:
        return {
            "bindings": [{
                "target": {"identifier": "urn:mcp:other"},
                "authProviderBinding": {"authProvider": _auth_provider("x")},
            }],
            "nextPageToken": "page-2",
        }
      assert params == {"pageToken": "page-2"}
      return {"bindings": [_mcp_binding("ap", "2026-01-01T00:00:00Z")]}

    mock_make_request.side_effect = side_effect

    toolset = registry.get_mcp_toolset("test-mcp")

    assert toolset._auth_scheme.name == _auth_provider("ap")

  @patch.object(AgentRegistry, "_make_request")
  def test_binding_update_times_compare_as_times(
      self, mock_make_request, registry
  ):
    """Timestamps with different fractional precision are ordered by time."""
    undated = _mcp_binding("undated", "")
    del undated["updateTime"]
    mock_make_request.side_effect = _mcp_server_side_effect([
        _mcp_binding("newer", "2026-09-01T00:00:00.1Z"),
        _mcp_binding("older", "2026-09-01T00:00:00.099999999Z"),
        _mcp_binding("oldest", "2026-09-01T00:00:00Z"),
        undated,
    ])

    toolset = registry.get_mcp_toolset("test-mcp")

    assert toolset._auth_scheme.name == _auth_provider("newer")

  @patch.object(AgentRegistry, "_make_request")
  def test_binding_pages_each_get_the_timeout(
      self, mock_make_request, registry
  ):
    """Every page request is sent with the timeout."""
    mock_make_request.side_effect = [
        {"bindings": [], "nextPageToken": "page-2"},
        {"bindings": []},
    ]

    registry._list_auth_provider_bindings(
        "bindings:fetchAvailable", _MCP_SERVER_ID, timeout=10.0
    )

    assert [c.kwargs["timeout"] for c in mock_make_request.call_args_list] == [
        10.0,
        10.0,
    ]

  def test_get_request_uses_timeout_only_when_given(self, registry):
    """Without a timeout, AuthorizedSession keeps its own default."""
    registry._session.get.return_value.json.return_value = {}

    registry._make_request("path", timeout=5.0)
    registry._make_request("path")

    first, second = registry._session.get.call_args_list
    assert first.kwargs["timeout"] == 5.0
    assert "timeout" not in second.kwargs

  @patch.object(AgentRegistry, "_make_request")
  def test_toolsets_rebind_under_their_own_locks(
      self, mock_make_request, registry
  ):
    """A slow rebind of one toolset does not hold up another's."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        [_mcp_binding("listed", "2026-09-01T00:00:00Z")]
    )
    first = registry.get_mcp_toolset("test-mcp")
    second = registry.get_mcp_toolset("test-mcp")

    assert first._rebind_lock is not second._rebind_lock

    state = first.__getstate__()
    assert "_rebind_lock" not in state
    restored = AgentRegistrySingleMcpToolset.__new__(
        AgentRegistrySingleMcpToolset
    )
    restored.__setstate__(state)
    assert restored._rebind_lock.acquire(blocking=False)

  @patch.object(AgentRegistry, "_make_request")
  def test_get_mcp_toolset_uses_most_recent_of_several_bindings(
      self, mock_make_request, registry, caplog
  ):
    """With several bound auth providers, the newest binding wins, loudly."""
    mock_make_request.side_effect = _mcp_server_side_effect([
        _mcp_binding("oldest", "2026-08-01T00:00:00Z"),
        _mcp_binding("newest", "2026-09-01T00:00:00Z"),
        _mcp_binding("older", "2026-08-15T00:00:00Z"),
    ])

    toolset = registry.get_mcp_toolset("test-mcp")

    assert toolset._auth_scheme.name == _auth_provider("newest")
    assert "bound to 3 auth providers" in caplog.text

  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_toolset_rebinds_once(
      self, mock_make_request, registry, monkeypatch
  ):
    """A toolset built before deployment re-resolves its binding when served."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("stale", "2026-09-02T00:00:00Z")],
        available_bindings=[_mcp_binding("current", "2026-09-01T00:00:00Z")],
    )
    toolset = registry.get_mcp_toolset(
        "test-mcp", continue_uri="https://override.com/continue"
    )
    assert toolset.get_auth_config().auth_scheme.name == _auth_provider("stale")

    _enter_agent_engine(monkeypatch)
    auth_config = toolset.get_auth_config()
    toolset.get_auth_config()

    assert auth_config.auth_scheme.name == _auth_provider("current")
    assert (
        auth_config.auth_scheme.continue_uri == "https://override.com/continue"
    )
    assert toolset._auth_scheme is auth_config.auth_scheme
    mock_make_request.assert_called_with(
        "bindings:fetchAvailable",
        params={
            "sourceIdentifier": _AGENT_SOURCE_ID,
            "targetIdentifier": _MCP_SERVER_ID,
        },
        timeout=10.0,
    )
    assert (
        _request_paths(mock_make_request).count("bindings:fetchAvailable") == 1
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_mcp_credential_header_override_survives_deployment_rebind(
      self, mock_make_request, registry, monkeypatch
  ):
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("stale", "2026-09-02T00:00:00Z")],
        available_bindings=[_mcp_binding("current", "2026-09-01T00:00:00Z")],
    )
    default = registry.get_mcp_toolset("test-mcp")
    toolset = registry.get_mcp_toolset(
        "test-mcp", header_name="Authorization", token_prefix="Bearer"
    )
    assert (
        toolset.get_auth_config().credential_key
        != default.get_auth_config().credential_key
    )
    _enter_agent_engine(monkeypatch)

    scheme = toolset.get_auth_config().auth_scheme

    assert scheme.name == _auth_provider("current")
    assert scheme.header_name == "Authorization"
    assert scheme.token_prefix == "Bearer"

  @patch.object(AgentRegistry, "_make_request")
  def test_mcp_credential_header_override_requires_a_binding(
      self, mock_make_request, registry
  ):
    mock_make_request.side_effect = _mcp_server_side_effect(list_bindings=[])

    with pytest.raises(ValueError, match="resolved auth provider binding"):
      registry.get_mcp_toolset("test-mcp", header_name="X-Service-Token")

  def test_mcp_credential_header_override_rejects_explicit_auth_scheme(
      self, registry
  ):
    scheme = GcpAuthProviderScheme(name=_auth_provider("explicit"))

    with pytest.raises(ValueError, match="explicit auth_scheme"):
      registry.get_mcp_toolset(
          "test-mcp", auth_scheme=scheme, header_name="X-Service-Token"
      )

  @patch.object(AgentRegistry, "_make_request")
  def test_rebind_uses_new_binding_continue_uri(
      self, mock_make_request, registry, monkeypatch
  ):
    """A rebind takes the new binding's continue URI, not the old one's."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[
            _mcp_binding(
                "stale",
                "2026-09-02T00:00:00Z",
                continue_uri="https://stale.com/continue",
            )
        ],
        available_bindings=[
            _mcp_binding(
                "current",
                "2026-09-01T00:00:00Z",
                continue_uri="https://current.com/continue",
            )
        ],
    )
    toolset = registry.get_mcp_toolset("test-mcp")
    assert (
        toolset.get_auth_config().auth_scheme.continue_uri
        == "https://stale.com/continue"
    )

    _enter_agent_engine(monkeypatch)

    assert (
        toolset.get_auth_config().auth_scheme.continue_uri
        == "https://current.com/continue"
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_toolset_pickled_without_continue_uri_keeps_caller_override(
      self, mock_make_request, registry, monkeypatch
  ):
    """For older pickles, the scheme's continue URI is the caller's override."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("stale", "2026-09-02T00:00:00Z")],
        available_bindings=[
            _mcp_binding(
                "current",
                "2026-09-01T00:00:00Z",
                continue_uri="https://current.com/continue",
            )
        ],
    )
    toolset = registry.get_mcp_toolset(
        "test-mcp", continue_uri="https://override.com/continue"
    )
    state = toolset.__getstate__()
    del state["_continue_uri"]
    restored = AgentRegistrySingleMcpToolset.__new__(
        AgentRegistrySingleMcpToolset
    )
    restored.__setstate__(state)

    _enter_agent_engine(monkeypatch)

    assert (
        restored.get_auth_config().auth_scheme.continue_uri
        == "https://override.com/continue"
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_toolset_with_runtime_reference_rebinds_with_mcp_server_id(
      self, mock_make_request, registry, monkeypatch
  ):
    """Rebinding a deployed toolset uses mcpServerId, not RuntimeReference."""

    def side_effect(path, *_args, **_kwargs):
      if path == "test-mcp":
        return {
            "displayName": "TestPrefix",
            "mcpServerId": _MCP_SERVER_ID,
            "attributes": {
                "agentregistry.googleapis.com/system/RuntimeReference": {
                    "uri": (
                        "//agentregistry.googleapis.com/projects/1234/"
                        "locations/global/services/bigquery"
                    ),
                },
            },
            "interfaces": [{
                "url": "https://mcp.com",
                "protocolBinding": "JSONRPC",
            }],
        }
      if path == "agents":
        return {"agents": [_deployed_agent()]}
      if path == "bindings":
        return {"bindings": [_mcp_binding("stale", "2026-09-02T00:00:00Z")]}
      if path == "bindings:fetchAvailable":
        return {"bindings": [_mcp_binding("current", "2026-09-01T00:00:00Z")]}
      return {}

    mock_make_request.side_effect = side_effect
    toolset = registry.get_mcp_toolset(
        "test-mcp", continue_uri="https://override.com/continue"
    )
    assert toolset.get_auth_config().auth_scheme.name == _auth_provider("stale")

    _enter_agent_engine(monkeypatch)
    auth_config = toolset.get_auth_config()

    assert auth_config is not None
    assert auth_config.auth_scheme.name == _auth_provider("current")
    mock_make_request.assert_called_with(
        "bindings:fetchAvailable",
        params={
            "sourceIdentifier": _AGENT_SOURCE_ID,
            "targetIdentifier": _MCP_SERVER_ID,
        },
        timeout=10.0,
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_available_binding_for_this_agent_wins(
      self, mock_make_request, registry, monkeypatch
  ):
    """A binding made for this agent beats a newer one made for any agent."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("listed", "2026-09-01T00:00:00Z")],
        available_bindings=[
            _mcp_binding("any-agent", "2026-09-02T00:00:00Z"),
            _mcp_binding(
                "this-agent", "2026-09-01T00:00:00Z", _AGENT_SOURCE_ID
            ),
        ],
    )
    toolset = registry.get_mcp_toolset("test-mcp")

    _enter_agent_engine(monkeypatch)

    assert toolset.get_auth_config().auth_scheme.name == _auth_provider(
        "this-agent"
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_toolset_keeps_binding_when_lookup_fails(
      self, mock_make_request, registry, monkeypatch
  ):
    """A runtime lookup that fails leaves the deploy-time binding in place."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("listed", "2026-09-01T00:00:00Z")],
        available_bindings=RuntimeError("API request failed with status 403"),
    )
    toolset = registry.get_mcp_toolset("test-mcp")

    _enter_agent_engine(monkeypatch)

    assert toolset.get_auth_config().auth_scheme.name == _auth_provider(
        "listed"
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_toolset_drops_binding_none_available(
      self, mock_make_request, registry, monkeypatch
  ):
    """With no binding available to the agent, the deploy-time one is dropped."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("revoked", "2026-09-01T00:00:00Z")],
    )
    toolset = registry.get_mcp_toolset("test-mcp")

    _enter_agent_engine(monkeypatch)

    assert toolset.get_auth_config() is None
    assert toolset.auth_scheme is None

  @patch.object(AgentRegistry, "_make_request")
  def test_toolset_pickled_by_older_version_is_left_alone(
      self, mock_make_request, registry, monkeypatch
  ):
    """A toolset unpickled without the new attribute still authenticates."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("listed", "2026-09-01T00:00:00Z")],
        available_bindings=[_mcp_binding("current", "2026-09-01T00:00:00Z")],
    )
    toolset = registry.get_mcp_toolset("test-mcp")
    del toolset.__dict__["_binding_registry"]

    _enter_agent_engine(monkeypatch)

    assert toolset.get_auth_config().auth_scheme.name == _auth_provider(
        "listed"
    )
    assert "bindings:fetchAvailable" not in _request_paths(mock_make_request)

  @patch.object(AgentRegistry, "_make_request")
  def test_toolset_pickled_without_mcp_server_id_rebinds_with_destination_id(
      self, mock_make_request, registry, monkeypatch
  ):
    """Toolset pickled without _mcp_server_id falls back to destination ID."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("stale", "2026-09-02T00:00:00Z")],
        available_bindings=[_mcp_binding("current", "2026-09-01T00:00:00Z")],
    )
    toolset = registry.get_mcp_toolset("test-mcp")
    del toolset.__dict__["_mcp_server_id"]

    _enter_agent_engine(monkeypatch)
    auth_config = toolset.get_auth_config()

    assert auth_config.auth_scheme.name == _auth_provider("current")
    mock_make_request.assert_called_with(
        "bindings:fetchAvailable",
        params={
            "sourceIdentifier": _AGENT_SOURCE_ID,
            "targetIdentifier": _MCP_SERVER_ID,
        },
        timeout=10.0,
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_toolset_with_explicit_auth_scheme_is_not_rebound(
      self, mock_make_request, registry, monkeypatch
  ):
    """An auth scheme the caller passed is never replaced by a binding."""
    _enter_agent_engine(monkeypatch)
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[],
        available_bindings=[_mcp_binding("bound", "2026-09-01T00:00:00Z")],
    )
    auth_scheme = GcpAuthProviderScheme(name=_auth_provider("explicit"))

    toolset = registry.get_mcp_toolset("test-mcp", auth_scheme=auth_scheme)

    assert toolset.get_auth_config().auth_scheme is auth_scheme
    assert "bindings:fetchAvailable" not in _request_paths(mock_make_request)

  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_agent_id_is_looked_up_once(
      self, mock_make_request, registry, monkeypatch
  ):
    """The deployment's agent ID comes from ListAgents and is cached."""
    mock_make_request.side_effect = _mcp_server_side_effect([])
    _enter_agent_engine(monkeypatch)

    assert registry._get_deployed_agent_id() == _AGENT_SOURCE_ID
    assert registry._get_deployed_agent_id() == _AGENT_SOURCE_ID

    mock_make_request.assert_called_once_with(
        "agents",
        params={
            "filter": (
                'attributes."agentregistry.googleapis.com/system/'
                'RuntimeReference".uri:"/locations/l/reasoningEngines/789"'
            )
        },
        timeout=10.0,
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_agent_id_ignores_other_engines(
      self, mock_make_request, registry, monkeypatch
  ):
    """An engine whose ID merely contains this one's is not a match."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        [], agents=[_deployed_agent("7890")]
    )
    _enter_agent_engine(monkeypatch)

    assert registry._get_deployed_agent_id() is None

  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_agent_id_outside_agent_engine(
      self, mock_make_request, registry
  ):
    """Outside Agent Engine there is no deployment to look up."""
    assert registry._get_deployed_agent_id() is None
    mock_make_request.assert_not_called()

  @pytest.mark.parametrize(
      "agents", [[], RuntimeError("API request failed with status 403")]
  )
  @patch.object(AgentRegistry, "_make_request")
  def test_deployed_toolset_keeps_binding_when_agent_not_found(
      self, mock_make_request, agents, registry, monkeypatch
  ):
    """Without the deployment's agent ID, the deploy-time binding stays."""
    mock_make_request.side_effect = _mcp_server_side_effect(
        list_bindings=[_mcp_binding("listed", "2026-09-01T00:00:00Z")],
        available_bindings=[_mcp_binding("current", "2026-09-01T00:00:00Z")],
        agents=agents,
    )
    toolset = registry.get_mcp_toolset("test-mcp")

    _enter_agent_engine(monkeypatch)

    assert toolset.get_auth_config().auth_scheme.name == _auth_provider(
        "listed"
    )
    assert "bindings:fetchAvailable" not in _request_paths(mock_make_request)

  @patch.object(AgentRegistry, "_make_request")
  def test_get_remote_a2a_agent_with_binding(self, mock_make_request, registry):
    """The agent's auth provider binding becomes its auth scheme."""
    mock_make_request.side_effect = _agent_with_binding_side_effect

    agent = registry.get_remote_a2a_agent(
        "test-agent", continue_uri="https://override.com/continue"
    )

    assert isinstance(agent, RemoteA2aAgent)
    auth_scheme = agent._auth_config.auth_scheme
    assert isinstance(auth_scheme, GcpAuthProviderScheme)
    assert auth_scheme.name == "projects/123/locations/l/authProviders/ap-789"
    assert auth_scheme.continue_uri == "https://override.com/continue"

  @patch.object(AgentRegistry, "_make_request")
  def test_get_remote_a2a_agent_uses_binding_continue_uri(
      self, mock_make_request, registry
  ):
    """The binding's continue URI is used when the caller passes none."""

    def side_effect(path, *args, **kwargs):
      data = _agent_with_binding_side_effect(path, *args, **kwargs)
      if path == "bindings":
        data["bindings"][0]["authProviderBinding"][
            "continueUri"
        ] = "https://binding.com/continue"
      return data

    mock_make_request.side_effect = side_effect

    agent = registry.get_remote_a2a_agent("test-agent")

    auth_scheme = agent._auth_config.auth_scheme
    assert auth_scheme.continue_uri == "https://binding.com/continue"

  @patch.object(AgentRegistry, "_make_request")
  def test_get_remote_a2a_agent_with_card_and_binding(
      self, mock_make_request, registry
  ):
    """The binding is resolved for agents that publish a full card too."""

    def side_effect(path, *args, **kwargs):
      if path == "test-agent":
        return {
            "agentId": "urn:agent:pub:ns:agent-456",
            "card": {
                "type": "A2A_AGENT_CARD",
                "content": {
                    "name": "CardName",
                    "description": "CardDesc",
                    "version": "2.0",
                    "url": "https://card-agent.com",
                    "capabilities": {},
                    "defaultInputModes": ["text"],
                    "defaultOutputModes": ["text"],
                    "skills": [],
                },
            },
        }
      return _agent_with_binding_side_effect(path, *args, **kwargs)

    mock_make_request.side_effect = side_effect

    agent = registry.get_remote_a2a_agent("test-agent")

    assert (
        agent._auth_config.auth_scheme.name
        == "projects/123/locations/l/authProviders/ap-789"
    )

  @patch.object(AgentRegistry, "_make_request")
  def test_get_remote_a2a_agent_with_explicit_auth(
      self, mock_make_request, registry
  ):
    """An explicit scheme is used as is and skips the binding lookup."""
    mock_make_request.side_effect = _agent_with_binding_side_effect
    auth_scheme = GcpAuthProviderScheme(name="explicit-provider")
    auth_credential = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY, api_key="key"
    )

    agent = registry.get_remote_a2a_agent(
        "test-agent",
        auth_scheme=auth_scheme,
        auth_credential=auth_credential,
    )

    assert agent._auth_config.auth_scheme is auth_scheme
    assert agent._auth_config.raw_auth_credential == auth_credential
    assert "bindings" not in [
        c.args[0] for c in mock_make_request.call_args_list
    ]

  @patch.object(AgentRegistry, "_make_request")
  def test_get_remote_a2a_agent_without_binding(
      self, mock_make_request, registry
  ):
    """An agent bound to no auth provider is left unauthenticated."""

    def side_effect(path, *args, **kwargs):
      if path == "bindings":
        return {"bindings": []}
      return _agent_with_binding_side_effect(path, *args, **kwargs)

    mock_make_request.side_effect = side_effect

    agent = registry.get_remote_a2a_agent("test-agent")

    assert agent._auth_config is None

  @patch.object(AgentRegistry, "_make_request")
  def test_get_remote_a2a_agent_tolerates_bindings_failure(
      self, mock_make_request, registry
  ):
    """A failed binding lookup does not fail agent construction."""

    def side_effect(path, *args, **kwargs):
      if path == "bindings":
        raise RuntimeError("bindings unavailable")
      return _agent_with_binding_side_effect(path, *args, **kwargs)

    mock_make_request.side_effect = side_effect

    agent = registry.get_remote_a2a_agent("test-agent")

    assert agent._auth_config is None


class TestAgentRegistryMtls:

  @pytest.fixture
  def registry(self):
    with (
        patch(
            "google.auth.default", return_value=(MagicMock(), "test-project")
        ),
        patch("google.auth.transport.requests.AuthorizedSession"),
        patch(
            "google.adk.integrations.agent_registry.agent_registry._use_client_cert_effective",
            return_value=False,
        ),
    ):
      return AgentRegistry(project_id="test-project", location="global")

  @patch(
      "google.auth.transport.mtls.has_default_client_cert_source",
      return_value=False,
  )
  def test_make_request_uses_authorized_session_no_mtls(
      self, mock_has_cert, registry
  ):
    mock_session = registry._session
    mock_response = MagicMock()
    mock_response.json.return_value = {"key": "value"}
    mock_session.get.return_value = mock_response

    result = registry._make_request("test-path")

    mock_session.get.assert_called_once()
    assert mock_session.configure_mtls_channel.call_count == 0
    assert result == {"key": "value"}

  @patch(
      "google.auth.transport.mtls.has_default_client_cert_source",
      return_value=True,
  )
  @patch("google.auth.transport.mtls.default_client_cert_source")
  @patch.dict(os.environ, {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "true"})
  def test_make_request_configures_mtls(self, mock_cert_source, registry):
    mock_cert_source.return_value = lambda: (b"cert", b"key")
    with (
        patch(
            "google.auth.default", return_value=(MagicMock(), "test-project")
        ),
        patch(
            "google.adk.integrations.agent_registry.agent_registry._use_client_cert_effective",
            return_value=True,
        ),
        patch(
            "google.auth.transport.requests.AuthorizedSession"
        ) as mock_session_class,
    ):
      # Instantiate inside the test after enabling mTLS patches
      registry = AgentRegistry(project_id="test-project", location="global")
      mock_session = registry._session

      # Mock successful response
      mock_response = MagicMock()
      mock_response.json.return_value = {"key": "value"}
      mock_session.get.return_value = mock_response

      registry._make_request("test-path")

      # Verify mTLS configuration and endpoint
      mock_session.configure_mtls_channel.assert_called_once()
      args, kwargs = mock_session.get.call_args
      assert "agentregistry.mtls.googleapis.com" in args[0]

  @pytest.mark.parametrize(
      "env_val, has_cert, expected",
      [
          ("true", True, True),
          ("true", False, True),
          ("false", True, False),
          ("false", False, False),
      ],
  )
  def test_use_client_cert_effective(
      self, env_val, has_cert, expected, registry
  ):
    with patch.dict(os.environ, {"GOOGLE_API_USE_CLIENT_CERTIFICATE": env_val}):
      with patch(
          "google.auth.transport.mtls.has_default_client_cert_source",
          return_value=has_cert,
      ):
        from google.adk.integrations.agent_registry.agent_registry import _use_client_cert_effective

        assert _use_client_cert_effective() == expected

  @pytest.mark.parametrize(
      "use_mtls_env, client_cert_source, expected",
      [
          # Auto mode (default)
          (None, None, False),
          (None, lambda: True, True),
          # Always mode
          ("always", None, True),
          ("always", lambda: True, True),
          # Never mode
          ("never", None, False),
          ("never", lambda: True, False),
      ],
  )
  def test_should_use_mtls_endpoint(
      self, use_mtls_env, client_cert_source, expected, registry
  ):
    env_patch = {}
    if use_mtls_env is not None:
      env_patch["GOOGLE_API_USE_MTLS_ENDPOINT"] = use_mtls_env
    else:
      # Ensure any ambient env var doesn't leak into the test
      env_patch = {"GOOGLE_API_USE_MTLS_ENDPOINT": "auto"}

    # Scenario 1: Library function does not exist (fallback path)
    with patch.dict(os.environ, env_patch):
      with patch(
          "google.auth.transport.mtls.should_use_mtls_endpoint", create=True
      ) as mock_func:
        mock_func.side_effect = AttributeError("Mocked missing attribute")
        assert expected == _should_use_mtls_endpoint(client_cert_source)

    # Scenario 2: Library function exists (standard path)
    def mock_impl(client_cert_available=None):
      use_mtls = os.getenv("GOOGLE_API_USE_MTLS_ENDPOINT", "auto").lower()
      if use_mtls == "always":
        return True
      if use_mtls == "never":
        return False
      return bool(client_cert_available)

    with patch.dict(os.environ, env_patch):
      with patch(
          "google.auth.transport.mtls.should_use_mtls_endpoint", create=True
      ) as mock_func:
        mock_func.side_effect = mock_impl
        assert expected == _should_use_mtls_endpoint(client_cert_source)

  def test_make_request_error_handling(self, registry):
    mock_session = registry._session
    mock_session.get.side_effect = Exception("Connection error")

    with pytest.raises(
        RuntimeError, match="API request failed: Connection error"
    ):
      registry._make_request("test-path")
