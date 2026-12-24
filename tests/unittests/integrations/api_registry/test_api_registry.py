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
import unittest
from unittest import mock
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.integrations import api_registry
from google.adk.integrations.api_registry import ApiRegistry
from google.adk.tools.mcp_tool.mcp_session_manager import MCPSessionManager
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.utils._google_client_headers import merge_tracking_headers
from google.adk.utils.agent_info import get_tools_info
import google.auth.credentials
import google.oauth2.credentials
from mcp import ClientSession
from mcp.types import ListToolsResult
from mcp.types import Tool
import pytest
import requests

MOCK_MCP_SERVERS_LIST = {
    "mcpServers": [
        {
            "name": "test-mcp-server-1",
            "urls": ["mcp.server1.com"],
        },
        {
            "name": "test-mcp-server-2",
            "urls": ["mcp.server2.com"],
        },
        {
            "name": "test-mcp-server-no-url",
        },
        {
            "name": "test-mcp-server-http",
            "urls": ["http://mcp.server_http.com"],
        },
        {
            "name": "test-mcp-server-https",
            "urls": ["https://mcp.server_https.com"],
        },
        {
            "name": "test-mcp-server-google",
            "urls": ["mcp.us-central1.googleapis.com"],
        },
        {
            "name": "test-mcp-server-google-http",
            "urls": ["http://mcp.us-central1.googleapis.com"],
        },
    ]
}


class TestApiRegistry(unittest.IsolatedAsyncioTestCase):
  """Unit tests for ApiRegistry."""

  def setUp(self):
    self.project_id = "test-project"
    self.location = "global"
    self.mock_credentials = MagicMock()
    self.mock_credentials.token = "mock_token"
    self.mock_credentials.refresh = MagicMock()
    self.mock_credentials.quota_project_id = None
    mock_auth_patcher = patch(
        "google.auth.default",
        return_value=(self.mock_credentials, None),
        autospec=True,
    )
    mock_auth_patcher.start()
    self.addCleanup(mock_auth_patcher.stop)

    mock_session_patcher = patch(
        "google.auth.transport.requests.AuthorizedSession",
        autospec=True,
    )
    self.mock_session_class = mock_session_patcher.start()
    self.mock_session = self.mock_session_class.return_value
    self.mock_session.__enter__.return_value = self.mock_session
    self.addCleanup(mock_session_patcher.stop)

    mock_use_cert_patcher = patch(
        "google.adk.integrations.api_registry.api_registry._mtls_utils.use_client_cert_effective",
        return_value=False,
    )
    mock_use_cert_patcher.start()
    self.addCleanup(mock_use_cert_patcher.stop)

  def test_deprecation_warning(self):
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=MOCK_MCP_SERVERS_LIST)
    self.mock_session.get.return_value = mock_response

    with self.assertWarns(DeprecationWarning) as cm:
      ApiRegistry(
          api_registry_project_id=self.project_id, location=self.location
      )
    self.assertIn("ApiRegistry is deprecated", str(cm.warning))

  def test_init_success(self):
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=MOCK_MCP_SERVERS_LIST)
    self.mock_session.get.return_value = mock_response

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )

    self.assertEqual(len(api_registry_instance._mcp_servers), 7)
    self.assertIn("test-mcp-server-1", api_registry_instance._mcp_servers)
    self.assertIn("test-mcp-server-2", api_registry_instance._mcp_servers)
    self.assertIn("test-mcp-server-no-url", api_registry_instance._mcp_servers)
    self.assertIn("test-mcp-server-http", api_registry_instance._mcp_servers)
    self.assertIn("test-mcp-server-https", api_registry_instance._mcp_servers)
    self.mock_session.get.assert_called_once_with(
        f"https://cloudapiregistry.googleapis.com/v1beta/projects/{self.project_id}/locations/{self.location}/mcpServers",
        headers=merge_tracking_headers({
            "Content-Type": "application/json",
        }),
        params={"filter": "enabled=false"},
    )

  def test_init_with_quota_project_id_success(self):
    self.mock_credentials.quota_project_id = "quota-project"
    mock_response = MagicMock()
    mock_response.json.return_value = MOCK_MCP_SERVERS_LIST
    self.mock_session.get.return_value = mock_response

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )

    self.assertEqual(len(api_registry_instance._mcp_servers), 7)
    self.mock_session.get.assert_called_once_with(
        f"https://cloudapiregistry.googleapis.com/v1beta/projects/{self.project_id}/locations/{self.location}/mcpServers",
        headers=merge_tracking_headers({
            "Content-Type": "application/json",
            "x-goog-user-project": "quota-project",
        }),
        params={"filter": "enabled=false"},
    )

  def test_registry_request_identifies_adk(self):
    """Registry calls carry the ADK client label.

    Without it, server-side usage data cannot separate ADK traffic from any
    other caller of the Cloud API Registry API.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = MOCK_MCP_SERVERS_LIST
    self.mock_session.get.return_value = mock_response

    ApiRegistry(api_registry_project_id=self.project_id, location=self.location)

    headers = self.mock_session.get.call_args.kwargs["headers"]
    self.assertIn("google-adk/", headers["x-goog-api-client"])
    self.assertIn("google-adk/", headers["user-agent"])

  def test_init_with_pagination_success(self):
    mock_response1 = MagicMock()
    mock_response1.json.return_value = {
        "mcpServers": [
            {
                "name": "test-mcp-server-1",
                "urls": ["mcp.server1.com"],
            },
            {
                "name": "test-mcp-server-2",
                "urls": ["mcp.server2.com"],
            },
        ],
        "nextPageToken": "next_page_token",
    }
    mock_response2 = MagicMock()
    mock_response2.json.return_value = {
        "mcpServers": [
            {
                "name": "test-mcp-server-no-url",
            },
            {
                "name": "test-mcp-server-http",
                "urls": ["http://mcp.server_http.com"],
            },
            {
                "name": "test-mcp-server-https",
                "urls": ["https://mcp.server_https.com"],
            },
        ]
    }
    self.mock_session.get.side_effect = [mock_response1, mock_response2]

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )

    self.assertEqual(len(api_registry_instance._mcp_servers), 5)
    self.assertEqual(self.mock_session.get.call_count, 2)
    self.mock_session.get.assert_any_call(
        f"https://cloudapiregistry.googleapis.com/v1beta/projects/{self.project_id}/locations/{self.location}/mcpServers",
        headers=merge_tracking_headers({
            "Content-Type": "application/json",
        }),
        params={"filter": "enabled=false"},
    )
    self.mock_session.get.assert_called_with(
        f"https://cloudapiregistry.googleapis.com/v1beta/projects/{self.project_id}/locations/{self.location}/mcpServers",
        headers=merge_tracking_headers({
            "Content-Type": "application/json",
        }),
        params={"filter": "enabled=false", "pageToken": "next_page_token"},
    )

  def test_init_http_error(self):
    self.mock_session.get.side_effect = requests.exceptions.RequestException(
        "Connection failed"
    )

    with self.assertRaisesRegex(RuntimeError, "Error fetching MCP servers"):
      ApiRegistry(
          api_registry_project_id=self.project_id, location=self.location
      )

  def test_init_bad_response(self):
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock(
        side_effect=requests.exceptions.HTTPError(
            "Not Found", request=MagicMock(), response=MagicMock()
        )
    )
    self.mock_session.get.return_value = mock_response

    with self.assertRaisesRegex(RuntimeError, "Error fetching MCP servers"):
      ApiRegistry(
          api_registry_project_id=self.project_id, location=self.location
      )
    mock_response.raise_for_status.assert_called_once()

  @patch(
      "google.adk.integrations.api_registry.api_registry.McpToolset",
      autospec=True,
  )
  def test_get_toolset_success(self, MockMcpToolset):
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=MOCK_MCP_SERVERS_LIST)
    self.mock_session.get.return_value = mock_response

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )

    toolset = api_registry_instance.get_toolset("test-mcp-server-1")

    MockMcpToolset.assert_called_once_with(
        connection_params=StreamableHTTPConnectionParams(
            url="https://mcp.server1.com",
            headers=None,
        ),
        tool_filter=None,
        tool_name_prefix=None,
        header_provider=None,
    )
    self.assertEqual(toolset, MockMcpToolset.return_value)

  @patch(
      "google.adk.integrations.api_registry.api_registry.McpToolset",
      autospec=True,
  )
  async def test_get_toolset_with_quota_project_id_success(
      self, mock_mcp_toolset
  ):
    """Attaches bearer and quota-project headers via dynamic header_provider."""
    self.mock_credentials.quota_project_id = "quota-project"
    mock_response = MagicMock()
    mock_response.json.return_value = MOCK_MCP_SERVERS_LIST
    self.mock_session.get.return_value = mock_response

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )

    toolset = api_registry_instance.get_toolset("test-mcp-server-google")

    mock_mcp_toolset.assert_called_once()
    kwargs = mock_mcp_toolset.call_args.kwargs
    self.assertEqual(
        kwargs["connection_params"],
        StreamableHTTPConnectionParams(
            url="https://mcp.us-central1.googleapis.com",
            headers=None,
        ),
    )
    self.assertIsNone(kwargs["tool_filter"])
    self.assertIsNone(kwargs["tool_name_prefix"])
    self.assertIsNotNone(kwargs["header_provider"])
    headers = await kwargs["header_provider"](
        mock.create_autospec(ReadonlyContext, instance=True)
    )
    self.assertEqual(
        headers,
        {
            "Authorization": "Bearer mock_token",
            "x-goog-user-project": "quota-project",
        },
    )
    self.assertEqual(toolset, mock_mcp_toolset.return_value)

  @patch(
      "google.adk.integrations.api_registry.api_registry.McpToolset",
      autospec=True,
  )
  def test_get_toolset_with_filter_and_prefix(self, MockMcpToolset):
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=MOCK_MCP_SERVERS_LIST)
    self.mock_session.get.return_value = mock_response

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )
    tool_filter = ["tool1"]
    tool_name_prefix = "prefix_"
    toolset = api_registry_instance.get_toolset(
        "test-mcp-server-1",
        tool_filter=tool_filter,
        tool_name_prefix=tool_name_prefix,
    )

    MockMcpToolset.assert_called_once_with(
        connection_params=StreamableHTTPConnectionParams(
            url="https://mcp.server1.com",
            headers=None,
        ),
        tool_filter=tool_filter,
        tool_name_prefix=tool_name_prefix,
        header_provider=None,
    )
    self.assertEqual(toolset, MockMcpToolset.return_value)

  def test_get_toolset_url_scheme(self):
    params = [
        ("test-mcp-server-http", "http://mcp.server_http.com"),
        ("test-mcp-server-https", "https://mcp.server_https.com"),
    ]
    for mock_server_name, mock_url in params:
      with self.subTest(server_name=mock_server_name):
        with (
            patch.object(
                api_registry.api_registry, "McpToolset", autospec=True
            ) as MockMcpToolset,
        ):
          mock_response = MagicMock()
          mock_response.json.return_value = MOCK_MCP_SERVERS_LIST
          self.mock_session.get.return_value = mock_response

          api_registry_instance = ApiRegistry(
              api_registry_project_id=self.project_id, location=self.location
          )

          api_registry_instance.get_toolset(mock_server_name)

          MockMcpToolset.assert_called_once_with(
              connection_params=StreamableHTTPConnectionParams(
                  url=mock_url,
                  headers=None,
              ),
              tool_filter=None,
              tool_name_prefix=None,
              header_provider=None,
          )

  async def test_get_toolset_credentials_only_for_google_api_url(self):
    """Attaches ADC bearer headers only to HTTPS Google API endpoints."""
    params = [
        ("test-mcp-server-1", None),
        ("test-mcp-server-http", None),
        ("test-mcp-server-https", None),
        ("test-mcp-server-google-http", None),
        ("test-mcp-server-google", {"Authorization": "Bearer mock_token"}),
    ]
    for mock_server_name, expected_headers in params:
      with self.subTest(server_name=mock_server_name):
        with patch.object(
            api_registry.api_registry, "McpToolset", autospec=True
        ) as MockMcpToolset:
          mock_response = MagicMock()
          mock_response.json.return_value = MOCK_MCP_SERVERS_LIST
          self.mock_session.get.return_value = mock_response

          api_registry_instance = ApiRegistry(
              api_registry_project_id=self.project_id, location=self.location
          )

          api_registry_instance.get_toolset(mock_server_name)

          connection_params = MockMcpToolset.call_args.kwargs[
              "connection_params"
          ]
          self.assertIsNone(connection_params.headers)
          header_provider = MockMcpToolset.call_args.kwargs["header_provider"]
          if expected_headers is None:
            self.assertIsNone(header_provider)
          else:
            self.assertIsNotNone(header_provider)
            headers = await header_provider(
                mock.create_autospec(ReadonlyContext, instance=True)
            )
            self.assertEqual(headers, expected_headers)

  def test_get_toolset_server_not_found(self):
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=MOCK_MCP_SERVERS_LIST)
    self.mock_session.get.return_value = mock_response

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )

    with self.assertRaisesRegex(ValueError, "not found in API Registry"):
      api_registry_instance.get_toolset("non-existent-server")

  def test_get_toolset_server_no_url(self):
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=MOCK_MCP_SERVERS_LIST)
    self.mock_session.get.return_value = mock_response

    api_registry_instance = ApiRegistry(
        api_registry_project_id=self.project_id, location=self.location
    )

    with self.assertRaisesRegex(ValueError, "has no URLs"):
      api_registry_instance.get_toolset("test-mcp-server-no-url")


class TestApiRegistryMtls(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    self.project_id = "test-project"
    self.location = "global"
    self.mock_credentials = MagicMock()
    self.mock_credentials.token = "mock_token"
    self.mock_credentials.refresh = MagicMock()
    self.mock_credentials.quota_project_id = None
    mock_auth_patcher = patch(
        "google.auth.default",
        return_value=(self.mock_credentials, None),
        autospec=True,
    )
    mock_auth_patcher.start()
    self.addCleanup(mock_auth_patcher.stop)

  @patch(
      "google.auth.transport.mtls.has_default_client_cert_source",
      return_value=True,
  )
  @patch("google.auth.transport.mtls.default_client_cert_source")
  @patch.dict(os.environ, {"GOOGLE_API_USE_CLIENT_CERTIFICATE": "true"})
  def test_init_configures_mtls(self, mock_cert_source, _mock_has_cert):
    mock_cert_source.return_value = lambda: (b"cert", b"key")
    with (
        patch(
            "google.adk.integrations.api_registry.api_registry._mtls_utils.use_client_cert_effective",
            return_value=True,
        ),
        patch(
            "google.auth.transport.requests.AuthorizedSession",
            autospec=True,
        ) as mock_session_class,
    ):
      mock_response = MagicMock()
      mock_response.raise_for_status = MagicMock()
      mock_response.json.return_value = MOCK_MCP_SERVERS_LIST
      mock_session = mock_session_class.return_value
      mock_session.__enter__.return_value = mock_session
      mock_session.get.return_value = mock_response

      _ = ApiRegistry(
          api_registry_project_id=self.project_id, location=self.location
      )

      mock_session.configure_mtls_channel.assert_called_once()
      args, _ = mock_session.get.call_args
      self.assertIn("cloudapiregistry.mtls.googleapis.com", args[0])


def _naive_utc_now() -> datetime.datetime:
  return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class _FakeCredentials(google.auth.credentials.Credentials):
  """In-memory Google credentials double for expiry and refresh tests."""

  def __init__(
      self,
      *,
      token: str | None = None,
      expiry: datetime.datetime | None = None,
      quota_project_id: str | None = None,
      refresh_delay: float = 0.0,
      refresh_entered: threading.Event | None = None,
      allow_refresh_finish: threading.Event | None = None,
  ) -> None:
    super().__init__()
    self.token = token
    self.expiry = expiry
    self._quota_project_id = quota_project_id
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


_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def _build_api_registry_and_toolset(
    creds: google.auth.credentials.Credentials,
    *,
    server_name: str = "test-mcp-server-google",
    header_provider=None,
) -> tuple[ApiRegistry, McpToolset]:
  """Builds an ApiRegistry and McpToolset for `server_name` backed by `creds`."""
  mock_http_session = MagicMock()
  mock_http_session.__enter__.return_value = mock_http_session
  mock_http_session.get.return_value.json.return_value = MOCK_MCP_SERVERS_LIST
  with (
      patch(
          "google.auth.default", autospec=True, return_value=(creds, None)
      ) as mock_default,
      patch(
          "google.auth.transport.requests.AuthorizedSession",
          return_value=mock_http_session,
      ),
      patch(
          "google.adk.integrations.api_registry.api_registry._mtls_utils.use_client_cert_effective",
          return_value=False,
      ),
  ):
    registry = ApiRegistry(
        api_registry_project_id="test-project",
        location="global",
        header_provider=header_provider,
    )
    toolset = registry.get_toolset(server_name)
  mock_default.assert_called_once_with(scopes=[_CLOUD_PLATFORM_SCOPE])
  return registry, toolset


class TestApiRegistryAuthRefresh:
  """Tests for lazy, thread-safe, non-blocking credential refresh."""

  @pytest.fixture
  def context(self) -> ReadonlyContext:
    return mock.create_autospec(ReadonlyContext, instance=True)

  @pytest.fixture
  def mock_create_session(self, monkeypatch) -> AsyncMock:
    mock_mcp_session = AsyncMock(spec=ClientSession)
    mock_mcp_session.list_tools.return_value = ListToolsResult(tools=[])
    mock_fn = AsyncMock(return_value=mock_mcp_session)
    monkeypatch.setattr(MCPSessionManager, "create_session", mock_fn)
    return mock_fn

  @pytest.mark.parametrize("expiry_offset", [None, datetime.timedelta(hours=1)])
  async def test_valid_credentials_not_rerefreshed_across_mcp_calls(
      self,
      context: ReadonlyContext,
      mock_create_session: AsyncMock,
      expiry_offset: datetime.timedelta | None,
  ):
    """Valid cached and static credentials are reused without refreshing."""
    expiry = _naive_utc_now() + expiry_offset if expiry_offset else None
    creds = _FakeCredentials(token="cached-token", expiry=expiry)
    _, toolset = _build_api_registry_and_toolset(creds)

    assert toolset.connection_params.headers is None
    for _ in range(3):
      await toolset.get_tools(context)

    assert creds.refresh_calls == 0
    sent = [c.kwargs["headers"] for c in mock_create_session.call_args_list]
    assert sent == [{"Authorization": "Bearer cached-token"}] * 3

  async def test_metadata_tool_listing_attaches_adc_headers(
      self, mock_create_session: AsyncMock
  ):
    """Contextless metadata listing still authenticates Google MCP servers."""
    creds = _FakeCredentials(
        token="cached-token",
        expiry=_naive_utc_now() + datetime.timedelta(hours=1),
    )
    _, toolset = _build_api_registry_and_toolset(creds)
    mock_create_session.return_value.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(
                name="list_widgets",
                description="List widgets",
                inputSchema={"type": "object", "properties": {}},
            )
        ]
    )

    tools = await get_tools_info([toolset])

    assert [tool.function_declarations[0].name for tool in tools] == [
        "list_widgets"
    ]
    mock_create_session.assert_awaited_once_with(
        headers={"Authorization": "Bearer cached-token"}
    )

  async def test_expired_credentials_renewed_across_mcp_calls(
      self, context: ReadonlyContext, mock_create_session: AsyncMock
  ):
    """Expired credentials refresh on the next MCP call."""
    creds = _FakeCredentials(
        token="initial-token",
        expiry=_naive_utc_now() + datetime.timedelta(hours=1),
    )
    _, toolset = _build_api_registry_and_toolset(creds)

    await toolset.get_tools(context)
    creds.expiry = _naive_utc_now() - datetime.timedelta(minutes=5)
    await toolset.get_tools(context)

    assert creds.refresh_calls == 1
    assert [
        c.kwargs["headers"]["Authorization"]
        for c in mock_create_session.call_args_list
    ] == ["Bearer initial-token", "Bearer refreshed-token-1"]

  @pytest.mark.parametrize(
      "initial_token, expiry_offset",
      [
          (None, None),
          ("expired-token", datetime.timedelta(minutes=-5)),
          ("near-expiry-token", datetime.timedelta(seconds=30)),
      ],
  )
  async def test_invalid_credentials_refreshed_once_under_concurrency(
      self,
      context: ReadonlyContext,
      mock_create_session: AsyncMock,
      initial_token: str | None,
      expiry_offset: datetime.timedelta | None,
  ):
    """Concurrent calls with invalid or near-expiry credentials refresh once."""
    expiry = _naive_utc_now() + expiry_offset if expiry_offset else None
    creds = _FakeCredentials(
        token=initial_token, expiry=expiry, refresh_delay=0.05
    )
    _, toolset = _build_api_registry_and_toolset(creds)

    await asyncio.gather(*(toolset.get_tools(context) for _ in range(10)))

    assert creds.refresh_calls == 1
    assert {
        c.kwargs["headers"]["Authorization"]
        for c in mock_create_session.call_args_list
    } == {"Bearer refreshed-token-1"}

  async def test_async_header_provider_does_not_block_event_loop(
      self, context: ReadonlyContext, mock_create_session: AsyncMock
  ):
    """Credential refresh runs on a worker thread without stalling the loop."""
    refresh_entered, allow_finish = threading.Event(), threading.Event()
    creds = _FakeCredentials(
        refresh_entered=refresh_entered, allow_refresh_finish=allow_finish
    )
    _, toolset = _build_api_registry_and_toolset(creds)

    task = asyncio.create_task(toolset.get_tools(context))
    deadline = time.monotonic() + 5.0
    while not refresh_entered.is_set():
      assert time.monotonic() < deadline
      await asyncio.sleep(0.005)
    allow_finish.set()
    await task

    assert creds.refresh_calls == 1
    assert (
        mock_create_session.call_args.kwargs["headers"]["Authorization"]
        == "Bearer refreshed-token-1"
    )

  @pytest.mark.parametrize(
      "is_async, custom, expected",
      [
          (
              False,
              {"X-Custom": "v", "Authorization": "Bearer custom"},
              {
                  "Authorization": "Bearer custom",
                  "x-goog-user-project": "quota-proj",
                  "X-Custom": "v",
              },
          ),
          (
              True,
              {
                  "X-Custom": "v",
                  "authorization": "Bearer custom",
                  "X-Goog-User-Project": "custom-quota",
              },
              {
                  "authorization": "Bearer custom",
                  "X-Goog-User-Project": "custom-quota",
                  "X-Custom": "v",
              },
          ),
          (
              False,
              {},
              {
                  "Authorization": "Bearer adc-token",
                  "x-goog-user-project": "quota-proj",
              },
          ),
      ],
  )
  async def test_custom_header_provider_merged_with_google_api_headers(
      self,
      context: ReadonlyContext,
      is_async: bool,
      custom: dict[str, str],
      expected: dict[str, str],
  ):
    """Custom header_provider overrides ADC headers case-insensitively."""
    creds = _FakeCredentials(
        token="adc-token",
        expiry=_naive_utc_now() + datetime.timedelta(hours=1),
        quota_project_id="quota-proj",
    )

    async def async_provider(ctx: ReadonlyContext) -> dict[str, str]:
      del ctx
      return custom

    def sync_provider(ctx: ReadonlyContext) -> dict[str, str]:
      del ctx
      return custom

    _, toolset = _build_api_registry_and_toolset(
        creds, header_provider=async_provider if is_async else sync_provider
    )
    assert toolset.header_provider is not None
    assert await toolset.header_provider(context) == expected

  async def test_pickle_drops_credentials_and_reloads_on_use(
      self, context: ReadonlyContext
  ):
    """Pickling ApiRegistry or its toolset drops deployer credentials."""
    deployer_creds = google.oauth2.credentials.Credentials(
        token="deployer-token",
        refresh_token="deployer-refresh-token",
        client_id="client-id",
        client_secret="client-secret",
    )
    registry, toolset = _build_api_registry_and_toolset(deployer_creds)

    for obj in (registry, toolset):
      pickled = pickle.dumps(obj)
      assert b"deployer-token" not in pickled
      assert b"deployer-refresh-token" not in pickled
      assert b"client-secret" not in pickled

    runtime_creds = _FakeCredentials(token="runtime-token")
    with patch(
        "google.auth.default", autospec=True, return_value=(runtime_creds, None)
    ) as mock_default:
      restored_toolset = pickle.loads(pickle.dumps(toolset))
      mock_default.assert_not_called()
      assert restored_toolset.header_provider is not None
      headers = await restored_toolset.header_provider(context)
    mock_default.assert_called_once_with(scopes=[_CLOUD_PLATFORM_SCOPE])
    assert headers == {"Authorization": "Bearer runtime-token"}
    assert runtime_creds.refresh_calls == 0

  @pytest.mark.parametrize(
      "server_name", ["test-mcp-server-1", "test-mcp-server-google-http"]
  )
  def test_non_google_server_passes_through_custom_header_provider(
      self, server_name: str
  ):
    """Non-Google and HTTP servers pass custom header_provider directly."""
    creds = _FakeCredentials(token="adc-token")

    def custom_provider(ctx: ReadonlyContext) -> dict[str, str]:
      del ctx
      return {"X-Custom": "value"}

    _, toolset = _build_api_registry_and_toolset(
        creds, server_name=server_name, header_provider=custom_provider
    )
    assert toolset.connection_params.headers is None
    assert toolset.header_provider is custom_provider
