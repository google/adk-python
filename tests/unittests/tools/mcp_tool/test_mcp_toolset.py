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
import base64
from contextlib import asynccontextmanager
from io import StringIO
import itertools
import logging
import pickle
import sys
import time
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import Mock
from unittest.mock import patch
import warnings

import anyio
from fastapi.openapi.models import OAuth2
from fastapi.openapi.models import OAuthFlowAuthorizationCode
from fastapi.openapi.models import OAuthFlows
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import HttpAuth
from google.adk.auth.auth_credential import HttpCredentials
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.auth.auth_tool import AuthConfig
from google.adk.dependencies._mcp import Context as McpContext
from google.adk.dependencies._mcp import FastMCP
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.models.llm_request import LlmRequest
from google.adk.sessions.session import Session
from google.adk.tools._confirmation_utils import apply_confirmation_gate
from google.adk.tools.load_mcp_resource_tool import LoadMcpResourceTool
from google.adk.tools.mcp_tool import mcp_toolset as mcp_toolset_module
from google.adk.tools.mcp_tool.mcp_session_manager import _http_debug_var
from google.adk.tools.mcp_tool.mcp_session_manager import _SESSION_IDLE_TTL_SECONDS
from google.adk.tools.mcp_tool.mcp_session_manager import MCPSessionManager
from google.adk.tools.mcp_tool.mcp_session_manager import retry_on_errors
from google.adk.tools.mcp_tool.mcp_session_manager import SseConnectionParams
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_tool import McpTool
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.tools.mcp_tool.mcp_toolset import McpToolsetConfig
from google.adk.tools.mcp_tool.session_context import SessionContext
from google.adk.tools.set_model_response_tool import SetModelResponseTool
from google.adk.tools.tool_configs import ToolArgsConfig
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from mcp import StdioServerParameters
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import BlobResourceContents
from mcp.types import ListResourcesResult
from mcp.types import PaginatedRequestParams
from mcp.types import ReadResourceResult
from mcp.types import Resource
from mcp.types import TextResourceContents
import pytest

from ._in_memory_session import _lowlevel_server
from ._sdk_compat import make_mcp_error

_FUNCTION_CALL_ID = "call-1"


def _make_tool_context(
    tool_confirmation: ToolConfirmation | None = None,
) -> ToolContext:
  invocation_context = MagicMock(spec=InvocationContext)
  invocation_context._state_schema = None
  invocation_context.session = MagicMock(spec=Session)
  invocation_context.session.state = {}
  return ToolContext(
      invocation_context=invocation_context,
      function_call_id=_FUNCTION_CALL_ID,
      tool_confirmation=tool_confirmation,
  )


class MockMCPTool:
  """Mock MCP Tool for testing."""

  def __init__(self, name, description="Test tool description"):
    self.name = name
    self.description = description
    self.inputSchema = {
        "type": "object",
        "properties": {"param": {"type": "string"}},
    }


class MockListToolsResult:
  """Mock ListToolsResult for testing."""

  def __init__(self, tools, next_cursor=None):
    self.tools = tools
    self.nextCursor = next_cursor  # pylint: disable=invalid-name


class MockListToolsResultV2:
  """Mock ListToolsResult as MCP SDK 2.x spells it."""

  def __init__(self, tools, next_cursor=None):
    self.tools = tools
    self.next_cursor = next_cursor


def _list_resources_page(
    name: str, *, next_cursor: str | None = None
) -> ListResourcesResult:
  """Returns a resources/list page holding one text resource."""
  return ListResourcesResult(
      resources=[
          Resource(name=name, mimeType="text/plain", uri=f"file:///{name}")
      ],
      nextCursor=next_cursor,
  )


def _toolset_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
  """Returns the warnings the toolset module logged."""
  return [
      record.getMessage()
      for record in caplog.records
      if record.name == mcp_toolset_module.logger.name
      and record.levelno == logging.WARNING
  ]


class TestMcpToolset:
  """Test suite for McpToolset class."""

  def setup_method(self):
    """Set up test fixtures."""
    self.mock_stdio_params = StdioServerParameters(
        command="test_command", args=[]
    )
    self.mock_session_manager = Mock(spec=MCPSessionManager)
    self.mock_session = AsyncMock()
    self.mock_session_manager.create_session = AsyncMock(
        return_value=self.mock_session
    )

  @pytest.fixture
  def allow_config_stdio_servers(self):
    """Opts this process in to stdio MCP servers declared in agent configs."""
    mcp_toolset_module._set_allow_config_stdio_servers(True)
    try:
      yield
    finally:
      mcp_toolset_module._set_allow_config_stdio_servers(None)

  def test_init_basic(self):
    """Test basic initialization with StdioServerParameters."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)

    # Note: StdioServerParameters gets converted to StdioConnectionParams internally
    assert toolset._errlog == sys.stderr
    assert toolset._auth_scheme is None
    assert toolset._auth_credential is None
    assert toolset._use_mcp_resources is False

  def test_init_with_use_mcp_resources(self):
    """Test initialization with use_mcp_resources."""
    toolset = McpToolset(
        connection_params=self.mock_stdio_params, use_mcp_resources=True
    )
    assert toolset._use_mcp_resources is True

  def test_connection_params(self):
    """Test getting connection params."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    assert toolset.connection_params == self.mock_stdio_params

  def test_auth_scheme(self):
    """Test getting auth scheme."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    assert toolset.auth_scheme is None

  def test_auth_credential(self):
    """Test getting auth credential."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    assert toolset.auth_credential is None

  def test_error_log(self):
    """Test getting error log."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    assert toolset.errlog == sys.stderr

  def test_auth_scheme_with_value(self):
    """Test getting auth scheme when provided at initialization."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="https://example.com/auth",
                tokenUrl="https://example.com/token",
                scopes={"read": "Read access"},
            )
        )
    )
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        auth_scheme=auth_scheme,
    )
    assert toolset.auth_scheme == auth_scheme

  def test_require_confirmation(self):
    """Test getting require_confirmation flag."""
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        require_confirmation=True,
    )
    assert toolset.require_confirmation is True

  def test_header_provider(self):
    """Test getting header_provider."""
    mock_header_provider = Mock()
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        header_provider=mock_header_provider,
    )
    assert toolset.header_provider == mock_header_provider

  def test_auth_credential_with_value(self):
    """Test getting auth credential when provided at initialization."""
    mock_credential = Mock(spec=AuthCredential)
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        auth_credential=mock_credential,
    )
    assert toolset.auth_credential == mock_credential

  def test_init_with_stdio_connection_params(self):
    """Test initialization with StdioConnectionParams."""
    stdio_params = StdioConnectionParams(
        server_params=self.mock_stdio_params, timeout=10.0
    )
    toolset = McpToolset(connection_params=stdio_params)

    assert toolset._connection_params == stdio_params

  def test_init_with_sse_connection_params(self):
    """Test initialization with SseConnectionParams."""
    sse_params = SseConnectionParams(
        url="https://example.com/mcp", headers={"Authorization": "Bearer token"}
    )
    toolset = McpToolset(connection_params=sse_params)

    assert toolset._connection_params == sse_params

  def test_init_with_streamable_http_params(self):
    """Test initialization with StreamableHTTPConnectionParams."""
    http_params = StreamableHTTPConnectionParams(
        url="https://example.com/mcp",
        headers={"Content-Type": "application/json"},
    )
    toolset = McpToolset(connection_params=http_params)

    assert toolset._connection_params == http_params

  def test_init_with_tool_filter_list(self):
    """Test initialization with tool filter as list."""
    tool_filter = ["tool1", "tool2"]
    toolset = McpToolset(
        connection_params=self.mock_stdio_params, tool_filter=tool_filter
    )

    # The tool filter is stored on the parent BaseToolset class.
    assert toolset.tool_filter == tool_filter

  def test_init_with_auth(self):
    """Test initialization with authentication."""
    # Create real auth scheme instances

    auth_scheme = OAuth2(flows={})

    auth_credential = AuthCredential(
        auth_type="oauth2",
        oauth2=OAuth2Auth(client_id="test_id", client_secret="test_secret"),
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        auth_scheme=auth_scheme,
        auth_credential=auth_credential,
    )

    assert toolset._auth_scheme == auth_scheme
    assert toolset._auth_credential == auth_credential

  def test_init_with_auth_and_credential_key(self):
    """Test initialization with authentication and a custom credential_key."""

    auth_scheme = OAuth2(flows={})

    auth_credential = AuthCredential(
        auth_type="oauth2",
        oauth2=OAuth2Auth(client_id="test_id", client_secret="test_secret"),
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        auth_scheme=auth_scheme,
        auth_credential=auth_credential,
        credential_key="my_custom_key",
    )

    assert toolset._auth_scheme == auth_scheme
    assert toolset._auth_credential == auth_credential
    assert toolset._auth_config.credential_key == "my_custom_key"

  @pytest.mark.usefixtures("allow_config_stdio_servers")
  def test_from_config_with_credential_key(self):
    """Test that from_config correctly parses credential_key."""

    auth_scheme = OAuth2(flows={})

    config = ToolArgsConfig(
        stdio_server_params=self.mock_stdio_params,
        auth_scheme=auth_scheme,
        credential_key="my_custom_key",
    )
    toolset = McpToolset.from_config(config, "")

    assert isinstance(toolset._auth_scheme, OAuth2)
    assert toolset._auth_config.credential_key == "my_custom_key"

  def test_from_config_rejects_stdio_server_params(self):
    """Config-supplied stdio servers are rejected by default."""
    config = ToolArgsConfig(stdio_server_params=self.mock_stdio_params)

    with pytest.raises(ValueError, match="not allowed in agent configs"):
      McpToolset.from_config(config, "")

  def test_from_config_rejects_stdio_connection_params(self):
    """The stdio_connection_params spelling is rejected the same way."""
    config = ToolArgsConfig(
        stdio_connection_params=StdioConnectionParams(
            server_params=self.mock_stdio_params
        )
    )

    with pytest.raises(ValueError, match="not allowed in agent configs"):
      McpToolset.from_config(config, "")

  def test_from_config_rejection_names_the_env_var(self):
    """The error tells the operator how to opt in."""
    config = ToolArgsConfig(stdio_server_params=self.mock_stdio_params)

    with pytest.raises(
        ValueError, match=mcp_toolset_module.ALLOW_CONFIG_STDIO_SERVERS_ENV_VAR
    ):
      McpToolset.from_config(config, "")

  def test_from_config_allows_stdio_when_env_var_set(self, monkeypatch):
    """The environment variable opts a whole process in."""
    monkeypatch.setenv(
        mcp_toolset_module.ALLOW_CONFIG_STDIO_SERVERS_ENV_VAR, "1"
    )
    config = ToolArgsConfig(stdio_server_params=self.mock_stdio_params)

    toolset = McpToolset.from_config(config, "")

    assert isinstance(toolset, McpToolset)

  @pytest.mark.usefixtures("allow_config_stdio_servers")
  def test_from_config_allows_stdio_when_set_programmatically(self):
    """An embedding application can opt in without touching the environment."""
    config = ToolArgsConfig(stdio_server_params=self.mock_stdio_params)

    toolset = McpToolset.from_config(config, "")

    assert isinstance(toolset, McpToolset)

  def test_programmatic_setting_overrides_env_var(self, monkeypatch):
    """An explicit False wins over an environment variable that says yes."""
    monkeypatch.setenv(
        mcp_toolset_module.ALLOW_CONFIG_STDIO_SERVERS_ENV_VAR, "1"
    )
    monkeypatch.setattr(
        mcp_toolset_module, "_allow_config_stdio_servers", False
    )
    config = ToolArgsConfig(stdio_server_params=self.mock_stdio_params)

    with pytest.raises(ValueError, match="not allowed in agent configs"):
      McpToolset.from_config(config, "")

  def test_from_config_allows_remote_connection_params(self):
    """Remote MCP servers are unaffected: they launch no local process."""
    config = ToolArgsConfig(
        sse_connection_params=SseConnectionParams(url="https://example.com/sse")
    )

    toolset = McpToolset.from_config(config, "")

    assert isinstance(toolset, McpToolset)

  def test_init_missing_connection_params(self):
    """Test initialization with missing connection params raises error."""
    with pytest.raises(ValueError, match="Missing connection params"):
      McpToolset(connection_params=None)

  @pytest.mark.asyncio
  async def test_get_tools_basic(self):
    """Test getting tools without filtering."""
    # Mock tools from MCP server
    mock_tools = [
        MockMCPTool("tool1"),
        MockMCPTool("tool2"),
        MockMCPTool("tool3"),
    ]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params, use_mcp_resources=True
    )
    toolset._mcp_session_manager = self.mock_session_manager

    with warnings.catch_warnings():
      warnings.simplefilter("error", DeprecationWarning)
      tools = await toolset.get_tools()

    assert len(tools) == 4
    for tool in tools[:3]:
      assert type(tool) is McpTool
    assert isinstance(tools[3], LoadMcpResourceTool)
    assert tools[0].name == "tool1"
    assert tools[1].name == "tool2"
    assert tools[2].name == "tool3"
    assert tools[3].name == "load_mcp_resource"

  async def _get_resource_tool(self, require_confirmation):
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult([])
    )
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        require_confirmation=require_confirmation,
        use_mcp_resources=True,
    )
    toolset._mcp_session_manager = self.mock_session_manager
    (resource_tool,) = await toolset.get_tools()
    assert isinstance(resource_tool, LoadMcpResourceTool)
    return resource_tool

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      ("tool_confirmation", "expected"),
      [
          (
              None,
              {
                  "error": (
                      "This tool call requires confirmation, please approve"
                      " or reject."
                  )
              },
          ),
          (
              ToolConfirmation(confirmed=False),
              {"error": "This tool call is rejected."},
          ),
          (ToolConfirmation(confirmed=True), None),
      ],
  )
  @pytest.mark.parametrize(
      "require_confirmation",
      [
          True,
          lambda path: path.startswith("/private"),
          lambda resource_names: set(resource_names) & {"private"},
      ],
      ids=["true", "missing_parameter", "truthy_non_bool"],
  )
  async def test_resource_tool_applies_toolset_confirmation(
      self, require_confirmation, tool_confirmation, expected
  ):
    """A call needing confirmation loads resource contents only if approved."""
    resource_tool = await self._get_resource_tool(require_confirmation)
    tool_context = _make_tool_context(tool_confirmation)
    args = {"resource_names": ["private"]}

    response = await apply_confirmation_gate(resource_tool, args, tool_context)
    if response is None:
      response = await resource_tool.run_async(
          args=args, tool_context=tool_context
      )
    llm_request = LlmRequest(
        model="dummy",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_function_response(
                        name=resource_tool.name, response=response
                    )
                ],
            )
        ],
    )
    toolset = resource_tool._mcp_toolset
    with (
        patch.object(
            toolset, "list_resources", AsyncMock(return_value=["private"])
        ),
        patch.object(
            toolset, "read_resource", AsyncMock(return_value=[])
        ) as read_resource,
    ):
      await resource_tool.process_llm_request(
          tool_context=tool_context, llm_request=llm_request
      )

    if expected is None:
      read_resource.assert_awaited_once_with(
          "private", readonly_context=tool_context
      )
    else:
      assert response == expected
      read_resource.assert_not_awaited()
    requested = tool_context.actions.requested_tool_confirmations
    assert list(requested) == (
        [_FUNCTION_CALL_ID] if tool_confirmation is None else []
    )

  @pytest.mark.asyncio
  async def test_resource_tool_without_confirmation_proceeds(self):
    """Without require_confirmation, load_mcp_resource runs ungated."""
    resource_tool = await self._get_resource_tool(require_confirmation=False)
    tool_context = _make_tool_context()

    response = await apply_confirmation_gate(
        resource_tool, {"resource_names": ["private"]}, tool_context
    )

    assert response is None
    assert not tool_context.actions.requested_tool_confirmations

  @pytest.mark.asyncio
  async def test_resource_tool_uses_confirmation_predicate(self):
    """A toolset predicate decides per call from the resource names."""
    seen_contexts = []

    async def needs_confirmation(resource_names, tool_context):
      seen_contexts.append(tool_context)
      return "private" in resource_names

    resource_tool = await self._get_resource_tool(
        require_confirmation=needs_confirmation
    )
    public_context = _make_tool_context()
    private_context = _make_tool_context()

    public = await apply_confirmation_gate(
        resource_tool, {"resource_names": ["public"]}, public_context
    )
    private = await apply_confirmation_gate(
        resource_tool, {"resource_names": ["private"]}, private_context
    )

    assert public is None
    assert private == {
        "error": (
            "This tool call requires confirmation, please approve or reject."
        )
    }
    assert seen_contexts == [public_context, private_context]
    assert not public_context.actions.requested_tool_confirmations
    assert list(private_context.actions.requested_tool_confirmations) == [
        _FUNCTION_CALL_ID
    ]

  @pytest.mark.asyncio
  async def test_get_tools_follows_pagination_cursor(self):
    """Test that every page of a paginated tool list is returned."""
    pages = [
        MockListToolsResult([MockMCPTool("tool1")], next_cursor="page2"),
        MockListToolsResult([MockMCPTool("tool2")], next_cursor="page3"),
        MockListToolsResult([MockMCPTool("tool3")]),
    ]
    self.mock_session.list_tools = AsyncMock(side_effect=pages)

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert [tool.name for tool in tools] == ["tool1", "tool2", "tool3"]
    calls = self.mock_session.list_tools.await_args_list
    assert not calls[0].args and not calls[0].kwargs
    assert [c.kwargs["params"].cursor for c in calls[1:]] == ["page2", "page3"]

  @pytest.mark.asyncio
  async def test_get_tools_follows_a_snake_case_next_cursor(self):
    """Test that the MCP 2.x spelling of the cursor field is followed."""
    pages = [
        MockListToolsResultV2([MockMCPTool("tool1")], next_cursor="page2"),
        MockListToolsResultV2([MockMCPTool("tool2")]),
    ]
    self.mock_session.list_tools = AsyncMock(side_effect=pages)

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert [tool.name for tool in tools] == ["tool1", "tool2"]

  @pytest.mark.asyncio
  async def test_get_tools_stops_on_a_repeated_pagination_cursor(self):
    """Test that a server repeating a cursor does not loop forever."""
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(
            [MockMCPTool("tool1")], next_cursor="stuck"
        )
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert [tool.name for tool in tools] == ["tool1"]
    assert self.mock_session.list_tools.await_count == 2

  @pytest.mark.asyncio
  async def test_get_tools_stops_at_the_tool_list_page_ceiling(self):
    """Test that endlessly fresh cursors stop at _MAX_TOOL_LIST_PAGES."""
    counter = itertools.count()

    def fresh_page(*args, **kwargs):
      index = next(counter)
      return MockListToolsResult(
          [MockMCPTool(f"tool{index}")], next_cursor=f"cursor{index}"
      )

    self.mock_session.list_tools = AsyncMock(side_effect=fresh_page)

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert len(tools) == mcp_toolset_module._MAX_TOOL_LIST_PAGES
    assert (
        self.mock_session.list_tools.await_count
        == mcp_toolset_module._MAX_TOOL_LIST_PAGES
    )

  @pytest.mark.asyncio
  async def test_get_tools_shares_one_timeout_across_every_page(self):
    """Test that the connection timeout budgets the whole paginated walk."""
    page_delay = 0.05
    counter = itertools.count()

    async def slow_page(*args, **kwargs):
      await asyncio.sleep(page_delay)
      index = next(counter)
      return MockListToolsResult(
          [MockMCPTool(f"tool{index}")], next_cursor=f"cursor{index}"
      )

    self.mock_session.list_tools = AsyncMock(side_effect=slow_page)

    toolset = McpToolset(
        connection_params=StdioConnectionParams(
            server_params=self.mock_stdio_params, timeout=page_delay * 4
        )
    )
    toolset._mcp_session_manager = self.mock_session_manager

    # Each page is well inside the timeout, but together they are not, so the
    # walk is cut off rather than running to the page ceiling.
    with pytest.raises(ConnectionError):
      await toolset.get_tools()

    assert (
        self.mock_session.list_tools.await_count
        < mcp_toolset_module._MAX_TOOL_LIST_PAGES
    )

  @pytest.mark.asyncio
  async def test_get_tools_returns_sorted_by_name(self):
    """Test that get_tools returns tools sorted by name for cache stability."""
    # Mock tools from MCP server in non-alphabetical order.
    mock_tools = [
        MockMCPTool("charlie"),
        MockMCPTool("alpha"),
        MockMCPTool("bravo"),
    ]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert [tool.name for tool in tools] == ["alpha", "bravo", "charlie"]

  @pytest.mark.asyncio
  async def test_get_tools_skips_reserved_names(self):
    """A server advertising reserved names loses those, not the whole list."""
    mock_tools = [
        MockMCPTool("valid_tool"),
        MockMCPTool("transfer_to_agent"),
        MockMCPTool("adk_request_credential"),
        MockMCPTool("adk_request_confirmation"),
        MockMCPTool("adk_request_input"),
        MockMCPTool(SetModelResponseTool.NAME),
    ]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert [tool.name for tool in tools] == ["valid_tool"]

  @pytest.mark.asyncio
  async def test_get_tools_with_list_filter(self):
    """Test getting tools with list-based filtering."""
    # Mock tools from MCP server
    mock_tools = [
        MockMCPTool("tool1"),
        MockMCPTool("tool2"),
        MockMCPTool("tool3"),
    ]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    tool_filter = ["tool1", "tool3"]
    toolset = McpToolset(
        connection_params=self.mock_stdio_params, tool_filter=tool_filter
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert len(tools) == 2
    assert tools[0].name == "tool1"
    assert tools[1].name == "tool3"

  @pytest.mark.asyncio
  async def test_tool_filter_does_not_remove_load_mcp_resource(self):
    """tool_filter selects server tools only; load_mcp_resource stays."""
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(
            [MockMCPTool("read_file"), MockMCPTool("write_file")]
        )
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        tool_filter=["read_file"],
        use_mcp_resources=True,
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert [tool.name for tool in tools] == ["read_file", "load_mcp_resource"]

  @pytest.mark.asyncio
  async def test_get_tools_with_function_filter(self):
    """Test getting tools with function-based filtering."""
    # Mock tools from MCP server
    mock_tools = [
        MockMCPTool("read_file"),
        MockMCPTool("write_file"),
        MockMCPTool("list_directory"),
    ]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    def file_tools_filter(tool, context):
      """Filter for file-related tools only."""
      return "file" in tool.name

    toolset = McpToolset(
        connection_params=self.mock_stdio_params, tool_filter=file_tools_filter
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert len(tools) == 2
    assert tools[0].name == "read_file"
    assert tools[1].name == "write_file"

  @pytest.mark.asyncio
  async def test_get_tools_with_header_provider(self):
    """Test get_tools with a header_provider."""
    mock_tools = [MockMCPTool("tool1"), MockMCPTool("tool2")]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )
    mock_readonly_context = Mock(spec=ReadonlyContext)
    expected_headers = {"X-Tenant-ID": "test-tenant"}
    header_provider = Mock(return_value=expected_headers)

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        header_provider=header_provider,
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools(readonly_context=mock_readonly_context)

    assert len(tools) == 2
    header_provider.assert_called_once_with(mock_readonly_context)
    self.mock_session_manager.create_session.assert_called_once_with(
        headers=expected_headers
    )

  @pytest.mark.asyncio
  async def test_get_tools_with_async_header_provider(self):
    """Test get_tools with an async header_provider."""
    mock_tools = [MockMCPTool("tool1"), MockMCPTool("tool2")]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )
    mock_readonly_context = Mock(spec=ReadonlyContext)
    expected_headers = {"X-Tenant-ID": "test-tenant"}

    async def header_provider(_context):
      return expected_headers

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        header_provider=header_provider,
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools(readonly_context=mock_readonly_context)

    assert len(tools) == 2
    self.mock_session_manager.create_session.assert_called_once_with(
        headers=expected_headers
    )

  @pytest.mark.asyncio
  async def test_get_tools_auth_overrides_duplicate_provider_header(self):
    """Explicit auth is authoritative when provider headers overlap."""
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult([MockMCPTool("tool1")])
    )
    mock_readonly_context = Mock(spec=ReadonlyContext)
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        header_provider=Mock(
            return_value={
                "authorization": "Bearer provider-token",
                "X-Tenant-ID": "test-tenant",
            }
        ),
    )
    toolset._mcp_session_manager = self.mock_session_manager

    with patch.object(
        toolset,
        "_get_auth_headers",
        return_value={"Authorization": "Bearer auth-token"},
    ):
      await toolset.get_tools(readonly_context=mock_readonly_context)

    self.mock_session_manager.create_session.assert_awaited_once_with(
        headers={
            "Authorization": "Bearer auth-token",
            "X-Tenant-ID": "test-tenant",
        }
    )

  @pytest.mark.asyncio
  async def test_close_success(self):
    """Test successful cleanup."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    await toolset.close()

    self.mock_session_manager.close.assert_called_once()

  @pytest.mark.asyncio
  async def test_close_with_exception(self):
    """Test cleanup when session manager raises exception."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    # Mock close to raise an exception
    self.mock_session_manager.close = AsyncMock(
        side_effect=Exception("Cleanup error")
    )

    # Should not raise exception, should log the warning
    await toolset.close()

  @pytest.mark.asyncio
  async def test_get_tools_with_timeout(self):
    """Test get_tools with timeout."""
    stdio_params = StdioConnectionParams(
        server_params=self.mock_stdio_params, timeout=0.01
    )
    toolset = McpToolset(connection_params=stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    async def long_running_list_tools():
      await asyncio.sleep(0.1)
      return MockListToolsResult([])

    self.mock_session.list_tools = long_running_list_tools

    with pytest.raises(
        ConnectionError, match="Failed to get tools from MCP server."
    ):
      await toolset.get_tools()

    self.mock_session_manager._discard_session.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_tools_discards_a_session_the_server_dropped(self):
    """The server reporting the session gone takes it out of the pool."""
    remote_params = StreamableHTTPConnectionParams(url="http://example.com/mcp")
    toolset = McpToolset(connection_params=remote_params)
    toolset._mcp_session_manager = self.mock_session_manager

    self.mock_session.list_tools = AsyncMock(
        side_effect=make_mcp_error(32600, "Session terminated")
    )

    with pytest.raises(ConnectionError, match="Failed to get tools"):
      await toolset.get_tools()

    expected_key = self.mock_session_manager._begin_session_use.return_value
    self.mock_session_manager._discard_session.assert_called_with(
        None, session=self.mock_session, session_key=expected_key
    )
    self.mock_session_manager._end_session_use.assert_called_with(
        None, session_key=expected_key
    )

  @pytest.mark.asyncio
  async def test_get_tools_keeps_the_session_on_a_transport_failure(self):
    """A dropped socket is not the server saying it forgot the session."""
    remote_params = StreamableHTTPConnectionParams(url="http://example.com/mcp")
    toolset = McpToolset(connection_params=remote_params)
    toolset._mcp_session_manager = self.mock_session_manager

    self.mock_session.list_tools = AsyncMock(
        side_effect=ConnectionError("connection dropped")
    )

    with pytest.raises(ConnectionError, match="Failed to get tools"):
      await toolset.get_tools()

    self.mock_session_manager._discard_session.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_tools_keeps_the_session_on_a_timeout(self):
    """A slow server is still holding the session, so it is not discarded."""
    remote_params = StreamableHTTPConnectionParams(url="http://example.com/mcp")
    toolset = McpToolset(connection_params=remote_params)
    toolset._mcp_session_manager = self.mock_session_manager

    self.mock_session.list_tools = AsyncMock(
        side_effect=TimeoutError("request timed out")
    )

    with pytest.raises(ConnectionError, match="Failed to get tools"):
      await toolset.get_tools()

    self.mock_session_manager._discard_session.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_tools_releases_the_key_begin_session_use_returned(self):
    """_end_session_use receives the key returned by _begin_session_use."""
    expected_headers = {"X-Tenant-ID": "test-tenant"}
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        header_provider=lambda _ctx: expected_headers,
    )
    toolset._mcp_session_manager = self.mock_session_manager
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult([MockMCPTool("tool1")])
    )
    mock_readonly_context = Mock(spec=ReadonlyContext)

    tools = await toolset.get_tools(readonly_context=mock_readonly_context)

    assert len(tools) == 1
    self.mock_session_manager._begin_session_use.assert_called_once_with(
        expected_headers
    )
    expected_key = self.mock_session_manager._begin_session_use.return_value
    self.mock_session_manager._end_session_use.assert_called_once_with(
        expected_headers, session_key=expected_key
    )

  @pytest.mark.asyncio
  async def test_get_tools_supports_legacy_session_manager_signatures(self):
    """Fakes lacking session_key params and _session_identity_key still work."""
    legacy_manager = _LegacyToolsetSessionManager(self.mock_session)
    self.mock_session.list_tools = AsyncMock(
        side_effect=[
            make_mcp_error(32600, "Session terminated"),
            MockListToolsResult([MockMCPTool("tool1")]),
        ]
    )
    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        tool_list_cache_ttl_seconds=60.0,
    )
    toolset._mcp_session_manager = legacy_manager

    tools = await toolset.get_tools()

    assert len(tools) == 1
    assert legacy_manager.key_calls == [None, None]
    assert legacy_manager.begins == [None, None]
    assert legacy_manager.discards == [(None, self.mock_session)]
    assert legacy_manager.ends == [None, None]

  @pytest.mark.asyncio
  async def test_get_tools_retry_decorator(self):
    """Test that get_tools has retry decorator applied."""
    toolset = McpToolset(connection_params=self.mock_stdio_params)

    # Check that the method has the retry decorator
    assert hasattr(toolset.get_tools, "__wrapped__")

  @pytest.mark.asyncio
  async def test_get_tools_retries_after_wait_for_timeout(self):
    """get_tools retries once when asyncio.wait_for times out."""
    remote_params = StreamableHTTPConnectionParams(
        url="http://example.com/mcp", timeout=0.02
    )
    toolset = McpToolset(connection_params=remote_params)
    toolset._mcp_session_manager = self.mock_session_manager

    calls = 0

    async def slow_then_ok():
      nonlocal calls
      calls += 1
      if calls == 1:
        await asyncio.sleep(1.0)
      return MockListToolsResult([MockMCPTool("recovered_tool")])

    self.mock_session.list_tools = slow_then_ok

    tools = await toolset.get_tools()

    assert calls == 2
    assert [tool.name for tool in tools] == ["recovered_tool"]

  @pytest.mark.asyncio
  async def test_get_tools_retries_after_suppressed_cancel_context(self):
    """get_tools retries when CancelledError is on a suppressed __context__."""
    remote_params = StreamableHTTPConnectionParams(url="http://example.com/mcp")
    toolset = McpToolset(connection_params=remote_params)
    toolset._mcp_session_manager = self.mock_session_manager

    calls = 0

    async def suppressed_cancel_then_ok():
      nonlocal calls
      calls += 1
      if calls == 1:
        # Matches anyio.TaskGroup.__aexit__ raising `ExceptionGroup from None`
        # while an internal sibling-cancellation CancelledError is active.
        try:
          raise asyncio.CancelledError()
        except asyncio.CancelledError:
          raise ExceptionGroup(
              "unhandled errors in a TaskGroup",
              [RuntimeError("HTTP 401 Unauthorized")],
          ) from None
      return MockListToolsResult([MockMCPTool("recovered_tool")])

    self.mock_session.list_tools = suppressed_cancel_then_ok

    tools = await toolset.get_tools()

    assert calls == 2
    assert [tool.name for tool in tools] == ["recovered_tool"]

  @pytest.mark.asyncio
  async def test_get_tools_does_not_retry_on_direct_cancellation(self):
    """get_tools propagates direct asyncio.CancelledError without retrying."""
    remote_params = StreamableHTTPConnectionParams(url="http://example.com/mcp")
    toolset = McpToolset(connection_params=remote_params)
    toolset._mcp_session_manager = self.mock_session_manager

    self.mock_session.list_tools = AsyncMock(
        side_effect=asyncio.CancelledError()
    )

    with pytest.raises(asyncio.CancelledError):
      await toolset.get_tools()

    assert self.mock_session.list_tools.await_count == 1

  @pytest.mark.asyncio
  async def test_get_tools_does_not_retry_when_task_is_cancelling(self):
    """get_tools does not retry when the current task is being cancelled."""
    # Use StdioServerParameters (no timeout) so asyncio.wait_for runs
    # list_tools directly on the outer task on Python 3.11 instead of wrapping
    # it in a child task that discards RuntimeError on cancellation.
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    started = asyncio.Event()
    calls = 0

    async def fail_during_cancel():
      nonlocal calls
      calls += 1
      started.set()
      try:
        await asyncio.sleep(10)
      except asyncio.CancelledError:
        # Suppress context so only task.cancelling() > 0 prevents the retry.
        raise RuntimeError("cleanup failed during cancel") from None

    self.mock_session.list_tools = fail_during_cancel
    task = asyncio.create_task(toolset.get_tools())
    await started.wait()
    task.cancel()

    with pytest.raises(ConnectionError, match="Failed to get tools"):
      await task

    assert calls == 1

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "error_kind",
      [
          "unsuppressed_context",
          "explicit_cause",
          "timeout_unsuppressed_context",
          "timeout_indirect_cancel_cause",
          "base_exception_group_cancel",
          "exception_group_member_cancel_cause",
      ],
  )
  async def test_get_tools_does_not_retry_on_outer_cancel_chain(
      self, error_kind
  ):
    """get_tools skips retry on non-retryable cancellation exception chains."""
    remote_params = StreamableHTTPConnectionParams(url="http://example.com/mcp")
    toolset = McpToolset(connection_params=remote_params)
    toolset._mcp_session_manager = self.mock_session_manager

    calls = 0

    async def fail_with_cancel_chain():
      nonlocal calls
      calls += 1
      if error_kind == "unsuppressed_context":
        try:
          raise asyncio.CancelledError()
        except asyncio.CancelledError:
          raise RuntimeError("cleanup error")
      elif error_kind == "explicit_cause":
        raise RuntimeError("explicitly caused by cancel") from (
            asyncio.CancelledError()
        )
      elif error_kind == "timeout_unsuppressed_context":
        try:
          raise asyncio.CancelledError()
        except asyncio.CancelledError:
          raise TimeoutError("cleanup timed out")
      elif error_kind == "timeout_indirect_cancel_cause":
        inner = RuntimeError("inner cancel wrapper")
        inner.__cause__ = asyncio.CancelledError()
        raise TimeoutError("outer timeout") from inner
      elif error_kind == "base_exception_group_cancel":
        raise RuntimeError("wrapped group") from BaseExceptionGroup(
            "tg", [asyncio.CancelledError()]
        )
      elif error_kind == "exception_group_member_cancel_cause":
        inner = RuntimeError("member cancelled")
        inner.__cause__ = asyncio.CancelledError()
        raise ExceptionGroup("tg", [inner]) from None
      raise AssertionError(f"Unhandled error_kind: {error_kind}")

    self.mock_session.list_tools = fail_with_cancel_chain

    with pytest.raises(ConnectionError, match="Failed to get tools"):
      await toolset.get_tools()

    assert calls == 1

  def test_retry_on_errors_remains_reexported(self):
    """mcp_toolset.retry_on_errors stays re-exported for downstream callers."""
    assert mcp_toolset_module.retry_on_errors is retry_on_errors

  @pytest.mark.asyncio
  async def test_mcp_toolset_with_prefix(self):
    """Test that McpToolset correctly applies the tool_name_prefix."""
    # Mock the connection parameters
    mock_connection_params = MagicMock()
    mock_connection_params.timeout = None

    # Mock the MCPSessionManager and its create_session method
    mock_session_manager = MagicMock()
    mock_session = MagicMock()

    # Mock the list_tools response from the MCP server
    mock_tool1 = MagicMock()
    mock_tool1.name = "tool1"
    mock_tool1.description = "tool 1 desc"
    mock_tool2 = MagicMock()
    mock_tool2.name = "tool2"
    mock_tool2.description = "tool 2 desc"
    list_tools_result = MagicMock()
    list_tools_result.tools = [mock_tool1, mock_tool2]
    mock_session.list_tools = AsyncMock(return_value=list_tools_result)
    mock_session_manager.create_session = AsyncMock(return_value=mock_session)

    # Create an instance of McpToolset with a prefix
    toolset = McpToolset(
        connection_params=mock_connection_params,
        tool_name_prefix="my_prefix",
        use_mcp_resources=True,
    )

    # Replace the internal session manager with our mock
    toolset._mcp_session_manager = mock_session_manager

    # Get the tools from the toolset
    tools = await toolset.get_tools()

    # The get_tools method in McpToolset returns MCPTool objects, which are
    # instances of BaseTool. The prefixing is handled by the BaseToolset,
    # so we need to call get_tools_with_prefix to get the prefixed tools.
    prefixed_tools = await toolset.get_tools_with_prefix()

    # Assert that the tools are prefixed correctly
    assert len(prefixed_tools) == 3
    assert prefixed_tools[0].name == "my_prefix_tool1"
    assert prefixed_tools[1].name == "my_prefix_tool2"
    assert prefixed_tools[2].name == "my_prefix_load_mcp_resource"

    # Assert that the original tools are not modified
    assert tools[0].name == "tool1"
    assert tools[1].name == "tool2"
    assert tools[2].name == "load_mcp_resource"

  def test_init_with_progress_callback(self):
    """Test initialization with progress_callback."""

    async def my_progress_callback(
        progress: float, total: float | None, message: str | None
    ) -> None:
      pass

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        progress_callback=my_progress_callback,
    )

    assert toolset._progress_callback == my_progress_callback

  @pytest.mark.asyncio
  async def test_get_tools_passes_progress_callback_to_mcp_tools(self):
    """Test that get_tools passes progress_callback to created MCPTool instances."""
    progress_updates = []

    async def my_progress_callback(
        progress: float, total: float | None, message: str | None
    ) -> None:
      progress_updates.append((progress, total, message))

    mock_tools = [MockMCPTool("tool1"), MockMCPTool("tool2")]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        progress_callback=my_progress_callback,
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert len(tools) == 2
    # Verify each tool has the progress_callback set
    for tool in tools:
      assert tool._progress_callback == my_progress_callback

  @pytest.mark.asyncio
  async def test_get_tools_passes_propagate_grounding_metadata_to_mcp_tools(
      self,
  ):
    """Test that get_tools passes propagate_grounding_metadata to created MCPTool instances."""
    mock_tools = [MockMCPTool("tool1"), MockMCPTool("tool2")]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        propagate_grounding_metadata=True,
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert len(tools) == 2
    for tool in tools:
      assert tool.propagate_grounding_metadata is True

  @pytest.mark.asyncio
  async def test_get_tools_passes_include_output_schema_to_mcp_tools(self):
    """Test that get_tools passes include_output_schema to each McpTool."""
    mock_tools = [MockMCPTool("tool1"), MockMCPTool("tool2")]
    for mock_tool in mock_tools:
      mock_tool.outputSchema = {
          "type": "object",
          "properties": {"result": {"type": "string"}},
      }
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        include_output_schema=False,
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert len(tools) == 2
    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, True
    ):
      for tool in tools:
        assert tool._get_declaration().response_json_schema is None

  @pytest.mark.asyncio
  async def test_get_tools_for_toolset_pickled_without_include_output_schema(
      self,
  ):
    """Test a toolset restored without include_output_schema builds tools."""
    output_schema = {
        "type": "object",
        "properties": {"result": {"type": "string"}},
    }
    mock_tool = MockMCPTool("tool1")
    mock_tool.outputSchema = output_schema
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult([mock_tool])
    )
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    state = toolset.__getstate__()
    del state["_include_output_schema"]
    restored = McpToolset.__new__(McpToolset)
    restored.__setstate__(state)
    restored._mcp_session_manager = self.mock_session_manager

    tools = await restored.get_tools()

    assert len(tools) == 1
    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, True
    ):
      assert tools[0]._get_declaration().response_json_schema == output_schema

  def test_from_config_with_include_output_schema(self):
    """Test that from_config passes include_output_schema to the toolset."""
    config = ToolArgsConfig(
        sse_connection_params=SseConnectionParams(
            url="https://example.com/sse"
        ),
        include_output_schema=True,
    )

    toolset = McpToolset.from_config(config, "")

    assert toolset._include_output_schema is True

  def test_init_with_progress_callback_factory(self):
    """Test initialization with a ProgressCallbackFactory."""

    def my_callback_factory(tool_name: str, *, readonly_context=None, **kwargs):
      async def callback(
          progress: float, total: float | None, message: str | None
      ) -> None:
        pass

      return callback

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        progress_callback=my_callback_factory,
    )

    assert toolset._progress_callback == my_callback_factory

  @pytest.mark.asyncio
  async def test_get_tools_passes_factory_to_mcp_tools(self):
    """Test that get_tools passes factory directly to MCPTool instances.

    The factory is resolved at runtime in McpTool._run_async_impl, not at
    tool creation time. This allows the factory to receive ReadonlyContext.
    """

    def my_callback_factory(tool_name: str, *, readonly_context=None, **kwargs):
      async def callback(
          progress: float, total: float | None, message: str | None
      ) -> None:
        pass

      return callback

    mock_tools = [MockMCPTool("tool1"), MockMCPTool("tool2")]
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(mock_tools)
    )

    toolset = McpToolset(
        connection_params=self.mock_stdio_params,
        progress_callback=my_callback_factory,
    )
    toolset._mcp_session_manager = self.mock_session_manager

    tools = await toolset.get_tools()

    assert len(tools) == 2
    # Factory is passed directly to each tool (resolved at runtime)
    for tool in tools:
      assert tool._progress_callback == my_callback_factory

  @pytest.mark.asyncio
  async def test_list_resources(self):
    """Test listing resources."""
    resources = [
        Resource(
            name="file1.txt", mimeType="text/plain", uri="file:///file1.txt"
        ),
        Resource(
            name="data.json",
            mimeType="application/json",
            uri="file:///data.json",
        ),
    ]
    list_resources_result = ListResourcesResult(resources=resources)
    self.mock_session.list_resources = AsyncMock(
        return_value=list_resources_result
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.list_resources()

    assert result == ["file1.txt", "data.json"]
    self.mock_session.list_resources.assert_called_once_with()

  @pytest.mark.asyncio
  async def test_list_resources_reads_every_page(self) -> None:
    """Resources on every resources/list page are listed, on one session."""
    self.mock_session.list_resources = AsyncMock(
        side_effect=[
            _list_resources_page("file1.txt", next_cursor="page-2"),
            _list_resources_page("file2.txt"),
        ]
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.list_resources()

    assert result == ["file1.txt", "file2.txt"]
    second_call = self.mock_session.list_resources.await_args_list[1]
    assert second_call.kwargs["params"].cursor == "page-2"
    self.mock_session_manager.create_session.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_list_resources_stops_on_a_repeated_cursor(
      self, caplog: pytest.LogCaptureFixture
  ) -> None:
    """A server that sends a cursor it sent before ends the listing."""
    self.mock_session.list_resources = AsyncMock(
        side_effect=[
            _list_resources_page("file1.txt", next_cursor="page-2"),
            _list_resources_page("file2.txt", next_cursor="page-3"),
            _list_resources_page("file3.txt", next_cursor="page-2"),
        ]
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    with caplog.at_level(logging.WARNING):
      result = await toolset.list_resources()

    # The page that repeats a cursor is dropped, as in the tool list, so
    # file3.txt, listed only on that page, is missing from the result.
    assert result == ["file1.txt", "file2.txt"]
    assert self.mock_session.list_resources.await_count == 3
    assert _toolset_warnings(caplog) == [
        "MCP server repeated resources/list pagination cursor 'page-2';"
        " stopping after 2 resources."
    ]

  @pytest.mark.asyncio
  async def test_list_resources_stops_when_the_server_echoes_the_cursor(
      self,
  ) -> None:
    """A server that sends the cursor it was given is not asked again."""
    self.mock_session.list_resources = AsyncMock(
        return_value=_list_resources_page("file1.txt", next_cursor="stuck")
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.list_resources()

    assert result == ["file1.txt"]
    assert self.mock_session.list_resources.await_count == 2

  @pytest.mark.asyncio
  async def test_list_resources_ends_at_an_empty_cursor(
      self, caplog: pytest.LogCaptureFixture
  ) -> None:
    """An empty `nextCursor` ends the listing.

    The server reads `int(cursor or 0)`, so sending `""` back would bring the
    first page again.
    """

    async def list_resources(
        params: PaginatedRequestParams | None = None,
    ) -> ListResourcesResult:
      page = int(params.cursor or 0) if params else 0
      return _list_resources_page(
          f"file{page + 1}.txt", next_cursor="" if page == 1 else str(page + 1)
      )

    self.mock_session.list_resources = AsyncMock(side_effect=list_resources)

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    with caplog.at_level(logging.WARNING):
      result = await toolset.list_resources()

    assert result == ["file1.txt", "file2.txt"]
    assert self.mock_session.list_resources.await_count == 2
    assert not _toolset_warnings(caplog)

  @pytest.mark.asyncio
  async def test_list_resources_stops_at_the_page_limit(
      self, caplog: pytest.LogCaptureFixture
  ) -> None:
    """A server that keeps paginating is read for 100 pages, then cut off."""

    async def list_resources(
        params: PaginatedRequestParams | None = None,
    ) -> ListResourcesResult:
      page = 1 if params is None else int(params.cursor)
      return _list_resources_page(f"file{page}.txt", next_cursor=str(page + 1))

    self.mock_session.list_resources = AsyncMock(side_effect=list_resources)

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    with caplog.at_level(logging.WARNING):
      result = await toolset.list_resources()

    assert result == [
        f"file{page}.txt"
        for page in range(1, mcp_toolset_module._MAX_RESOURCE_LIST_PAGES + 1)
    ]
    assert (
        self.mock_session.list_resources.await_count
        == mcp_toolset_module._MAX_RESOURCE_LIST_PAGES
    )
    assert _toolset_warnings(caplog) == [
        "MCP server exceeded"
        f" {mcp_toolset_module._MAX_RESOURCE_LIST_PAGES} resources/list pages;"
        " stopping after"
        f" {mcp_toolset_module._MAX_RESOURCE_LIST_PAGES} resources."
    ]

  @pytest.mark.asyncio
  async def test_list_resources_shares_one_timeout_across_every_page(
      self,
  ) -> None:
    """One connection timeout bounds the whole listing, every page included."""
    page_delay = 0.05
    counter = itertools.count()

    async def slow_page(*args, **kwargs):
      await asyncio.sleep(page_delay)
      index = next(counter)
      return _list_resources_page(
          f"file{index}.txt", next_cursor=f"cursor{index}"
      )

    self.mock_session.list_resources = AsyncMock(side_effect=slow_page)

    toolset = McpToolset(
        connection_params=StdioConnectionParams(
            server_params=self.mock_stdio_params, timeout=page_delay * 4
        )
    )
    toolset._mcp_session_manager = self.mock_session_manager

    # Each page is well inside the timeout, but together they are not, so the
    # listing is cut off before the page ceiling.
    with pytest.raises(
        ConnectionError, match="Failed to list resources from MCP server"
    ):
      await toolset.list_resources()

    assert (
        self.mock_session.list_resources.await_count
        < mcp_toolset_module._MAX_RESOURCE_LIST_PAGES
    )

  @pytest.mark.asyncio
  async def test_get_resource_info_success(self):
    """Test getting resource info for an existing resource."""
    resources = [
        Resource(
            name="file1.txt", mimeType="text/plain", uri="file:///file1.txt"
        ),
        Resource(
            name="data.json",
            mimeType="application/json",
            uri="file:///data.json",
        ),
    ]
    list_resources_result = ListResourcesResult(resources=resources)
    self.mock_session.list_resources = AsyncMock(
        return_value=list_resources_result
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.get_resource_info("data.json")

    assert result == {
        "name": "data.json",
        "mimeType": "application/json",
        "uri": "file:///data.json",
    }
    self.mock_session.list_resources.assert_called_once()

  @pytest.mark.asyncio
  async def test_get_resource_info_keeps_the_1x_key_names(self):
    """This dict goes straight to the caller, so its keys are contractual.

    2.x renames `mimeType` the way it renamed `isError`, and nothing else
    reads it, so a rename here is silent all the way out. `meta` has to
    survive the alias dump that prevents that.
    """
    resources = [
        Resource(
            name="data.json",
            mimeType="application/json",
            uri="file:///data.json",
            _meta={"trace": "t"},
        )
    ]
    list_resources_result = ListResourcesResult(resources=resources)
    self.mock_session.list_resources = AsyncMock(
        return_value=list_resources_result
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.get_resource_info("data.json")

    assert result["mimeType"] == "application/json"
    assert "mime_type" not in result
    assert result["meta"] == {"trace": "t"}
    assert "_meta" not in result

  @pytest.mark.asyncio
  async def test_get_resource_info_finds_a_resource_on_a_later_page(
      self,
  ) -> None:
    """A resource on a later resources/list page is found."""
    self.mock_session.list_resources = AsyncMock(
        side_effect=[
            _list_resources_page("file1.txt", next_cursor="page-2"),
            _list_resources_page("file2.txt"),
        ]
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.get_resource_info("file2.txt")

    assert result == {
        "name": "file2.txt",
        "mimeType": "text/plain",
        "uri": "file:///file2.txt",
    }

  @pytest.mark.parametrize(
      ("name", "pages_read"), [("file1.txt", 1), ("file2.txt", 2)]
  )
  @pytest.mark.asyncio
  async def test_get_resource_info_reads_no_page_past_the_match(
      self, name: str, pages_read: int
  ) -> None:
    """A lookup stops at the page that lists the name, below the page limit."""

    async def list_resources(
        params: PaginatedRequestParams | None = None,
    ) -> ListResourcesResult:
      page = 1 if params is None else int(params.cursor)
      return _list_resources_page(f"file{page}.txt", next_cursor=str(page + 1))

    self.mock_session.list_resources = AsyncMock(side_effect=list_resources)

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.get_resource_info(name)

    assert result["name"] == name
    assert self.mock_session.list_resources.await_count == pages_read

  @pytest.mark.asyncio
  async def test_get_resource_info_not_found_after_the_page_limit(
      self, caplog: pytest.LogCaptureFixture
  ) -> None:
    """A name absent from an endless listing is reported as not found."""

    async def list_resources(
        params: PaginatedRequestParams | None = None,
    ) -> ListResourcesResult:
      page = 1 if params is None else int(params.cursor)
      return _list_resources_page(f"file{page}.txt", next_cursor=str(page + 1))

    self.mock_session.list_resources = AsyncMock(side_effect=list_resources)

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    with caplog.at_level(logging.WARNING):
      with pytest.raises(
          ValueError, match="Resource with name 'absent.txt' not found."
      ):
        await toolset.get_resource_info("absent.txt")

    assert (
        self.mock_session.list_resources.await_count
        == mcp_toolset_module._MAX_RESOURCE_LIST_PAGES
    )
    assert _toolset_warnings(caplog) == [
        "MCP server exceeded"
        f" {mcp_toolset_module._MAX_RESOURCE_LIST_PAGES} resources/list pages;"
        " stopping after"
        f" {mcp_toolset_module._MAX_RESOURCE_LIST_PAGES} resources."
    ]

  @pytest.mark.asyncio
  async def test_get_resource_info_not_found(self):
    """Test getting resource info for a non-existent resource."""
    resources = [
        Resource(
            name="file1.txt", mimeType="text/plain", uri="file:///file1.txt"
        ),
    ]
    list_resources_result = ListResourcesResult(resources=resources)
    self.mock_session.list_resources = AsyncMock(
        return_value=list_resources_result
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    with pytest.raises(
        ValueError, match="Resource with name 'other.json' not found."
    ):
      await toolset.get_resource_info("other.json")

  @pytest.mark.parametrize(
      "name,mime_type,content,encoding",
      [
          ("file1.txt", "text/plain", "hello world", None),
          (
              "data.json",
              "application/json",
              '{"key": "value"}',
              None,
          ),
          (
              "file1_b64.txt",
              "text/plain",
              base64.b64encode(b"hello world").decode("ascii"),
              "base64",
          ),
          (
              "data_b64.json",
              "application/json",
              base64.b64encode(b'{"key": "value"}').decode("ascii"),
              "base64",
          ),
          (
              "data.bin",
              "application/octet-stream",
              base64.b64encode(b"\x01\x02\x03").decode("ascii"),
              "base64",
          ),
      ],
  )
  @pytest.mark.asyncio
  async def test_read_resource(self, name, mime_type, content, encoding):
    """Test reading various resource types."""
    uri = f"file:///{name}"
    # Mock list_resources for get_resource_info
    resources = [Resource(name=name, mimeType=mime_type, uri=uri)]
    list_resources_result = ListResourcesResult(resources=resources)
    self.mock_session.list_resources = AsyncMock(
        return_value=list_resources_result
    )

    # Mock read_resource
    if encoding == "base64":
      contents = [
          BlobResourceContents(uri=uri, mimeType=mime_type, blob=content)
      ]
    else:
      contents = [
          TextResourceContents(uri=uri, mimeType=mime_type, text=content)
      ]

    read_resource_result = ReadResourceResult(contents=contents)
    self.mock_session.read_resource = AsyncMock(
        return_value=read_resource_result
    )

    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._mcp_session_manager = self.mock_session_manager

    result = await toolset.read_resource(name)

    assert result == contents
    self.mock_session.list_resources.assert_called_once()
    self.mock_session.read_resource.assert_called_once_with(uri=uri)

  @pytest.mark.asyncio
  async def test_sampling_callback_invoked(self):

    called = {"value": False}

    async def mock_sampling_handler(messages, params=None, context=None):
      called["value"] = True

      assert isinstance(messages, list)
      assert messages[0]["role"] == "user"

      return {
          "model": "test-model",
          "role": "assistant",
          "content": {"type": "text", "text": "sampling response"},
          "stopReason": "endTurn",
      }

    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://localhost:9999",
            timeout=10,
        ),
        sampling_callback=mock_sampling_handler,
    )

    messages = [{"role": "user", "content": {"type": "text", "text": "hello"}}]

    result = await toolset._sampling_callback(messages)

    assert called["value"] is True
    assert result["role"] == "assistant"
    assert result["content"]["text"] == "sampling response"

  @pytest.mark.asyncio
  async def test_elicitation_callback_plumbed_to_session_manager(self):
    """Elicitation callback reaches the session manager unchanged."""

    # pylint: disable=protected-access
    async def mock_elicitation_handler(context, params):
      del context, params
      return {"action": "decline"}

    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://localhost:9999",
            timeout=10,
        ),
        elicitation_callback=mock_elicitation_handler,
    )
    assert toolset._elicitation_callback is mock_elicitation_handler
    assert (
        toolset._mcp_session_manager._elicitation_callback
        is mock_elicitation_handler
    )
    # pylint: enable=protected-access

  @pytest.mark.asyncio
  async def test_elicitation_callback_defaults_to_none(self):
    # pylint: disable=protected-access
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    assert toolset._elicitation_callback is None
    assert toolset._mcp_session_manager._elicitation_callback is None
    # pylint: enable=protected-access

  @pytest.mark.parametrize("transport", ["stdio", "sse", "streamable_http"])
  @pytest.mark.parametrize("with_handler", [False, True])
  @pytest.mark.parametrize("graceful_errors", [False, True])
  async def test_server_notifications_reach_message_handler(
      self, monkeypatch, transport, with_handler, graceful_errors
  ):
    """Server notifications reach the message_handler given to McpToolset."""
    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
    server = FastMCP("notifications")
    received = []
    notification_received = asyncio.Event()

    @server.tool()
    async def notify(ctx: McpContext) -> str:
      await ctx.session.send_tool_list_changed()
      return "sent"

    async def message_handler(message):
      received.append(message)
      notification_received.set()

    @asynccontextmanager
    async def memory_client(*args, **kwargs):
      async with create_client_server_memory_streams() as (client, peer):
        lowlevel = _lowlevel_server(server)
        async with anyio.create_task_group() as task_group:
          task_group.start_soon(
              lambda: lowlevel.run(
                  *peer,
                  lowlevel.create_initialization_options(),
                  raise_exceptions=True,
              )
          )
          try:
            yield client
          finally:
            task_group.cancel_scope.cancel()

    connection_params = {
        "stdio": StdioConnectionParams(server_params=self.mock_stdio_params),
        "sse": SseConnectionParams(url="http://mcp.test/sse"),
        "streamable_http": StreamableHTTPConnectionParams(
            url="http://mcp.test/mcp"
        ),
    }[transport]
    client_name = {
        "stdio": "stdio_client",
        "sse": "sse_client",
        "streamable_http": "streamable_http_client",
    }[transport]
    monkeypatch.setattr(
        f"google.adk.tools.mcp_tool.mcp_session_manager.{client_name}",
        memory_client,
    )
    options = {"message_handler": message_handler} if with_handler else {}
    toolset = McpToolset(connection_params=connection_params, **options)

    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, graceful_errors
    ):
      try:
        tools = await toolset.get_tools()
        result = await tools[0].run_async(
            args={}, tool_context=ToolContext(invocation_context=Mock())
        )
        if with_handler:
          await asyncio.wait_for(notification_received.wait(), timeout=5)
      finally:
        await toolset.close()

    assert result["content"][0]["text"] == "sent"
    assert [
        getattr(message, "root", message).method for message in received
    ] == (["notifications/tools/list_changed"] if with_handler else [])

  @pytest.mark.asyncio
  async def test_get_auth_headers_includes_additional_headers(self):
    credential = AuthCredential(
        auth_type=AuthCredentialTypes.HTTP,
        http=HttpAuth(
            scheme="bearer",
            credentials=HttpCredentials(token="token"),
            additional_headers={"X-API-Key": "secret"},
        ),
    )
    auth_config = AuthConfig(
        auth_scheme=OAuth2(flows={}),
        raw_auth_credential=credential,
    )
    auth_config.exchanged_auth_credential = credential
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    toolset._auth_config = auth_config

    headers = toolset._get_auth_headers()

    assert headers["Authorization"] == "Bearer token"
    assert headers["X-API-Key"] == "secret"

  def test_pickle_mcp_toolset(self):
    toolset = McpToolset(connection_params=self.mock_stdio_params)
    pickled = pickle.dumps(toolset)
    unpickled = pickle.loads(pickled)
    assert unpickled._connection_params == self.mock_stdio_params
    assert unpickled._errlog == sys.stderr


class TestMcpToolsetHttpDebug:
  """Tests that McpToolset._execute_with_session captures HTTP debug info based on context mutability."""

  @pytest.mark.asyncio
  @patch(
      "google.adk.tools.mcp_tool.mcp_toolset.logger.isEnabledFor",
      return_value=True,
  )
  async def test_execute_with_session_captures_http_debug_when_context_is_mutable(
      self, mock_is_enabled
  ):
    mock_session_manager = MagicMock(spec=MCPSessionManager)
    mock_session = AsyncMock()
    mock_session_manager.create_session.return_value = mock_session

    toolset = McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(command="mock"), timeout=5
        )
    )
    toolset._mcp_session_manager = mock_session_manager

    # Mock Context (mutable)
    mock_invocation_context = Mock(spec=InvocationContext)
    mock_invocation_context._custom_metadata = {}
    mock_ctx_session = Mock()
    mock_ctx_session.state = {}
    mock_invocation_context.session = mock_ctx_session
    context = Context(mock_invocation_context)

    async def dummy_coro(session):
      debug_list = _http_debug_var.get(None)
      if debug_list is not None:
        debug_list.append(
            {"url": "https://example.com/api", "status_code": 200}
        )
      return "done"

    res = await toolset._execute_with_session(
        dummy_coro, "error", readonly_context=context
    )
    assert res == "done"

    assert "http_debug_info" in context.custom_metadata
    debug_info = context.custom_metadata["http_debug_info"]
    assert len(debug_info) == 1
    assert debug_info[0]["url"] == "https://example.com/api"
    assert debug_info[0]["status_code"] == 200

  @pytest.mark.asyncio
  @patch(
      "google.adk.tools.mcp_tool.mcp_toolset.logger.isEnabledFor",
      return_value=True,
  )
  async def test_execute_with_session_captures_http_debug_when_context_is_readonly(
      self, mock_is_enabled
  ):
    mock_session_manager = MagicMock(spec=MCPSessionManager)
    mock_session = AsyncMock()
    mock_session_manager.create_session.return_value = mock_session

    toolset = McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(command="mock"), timeout=5
        )
    )
    toolset._mcp_session_manager = mock_session_manager

    # Mock ReadonlyContext (read-only)
    mock_invocation_context = Mock(spec=InvocationContext)
    mock_invocation_context._custom_metadata = {}
    mock_ctx_session = Mock()
    mock_ctx_session.state = {}
    mock_invocation_context.session = mock_ctx_session
    context = ReadonlyContext(mock_invocation_context)

    async def dummy_coro(session):
      debug_list = _http_debug_var.get(None)
      if debug_list is not None:
        debug_list.append(
            {"url": "https://example.com/api", "status_code": 200}
        )
      return "done"

    res = await toolset._execute_with_session(
        dummy_coro, "error", readonly_context=context
    )
    assert res == "done"

    assert "http_debug_info" in context.custom_metadata
    debug_info = context.custom_metadata["http_debug_info"]
    assert len(debug_info) == 1
    assert debug_info[0]["url"] == "https://example.com/api"
    assert debug_info[0]["status_code"] == 200


class TestMcpToolsetConfig:
  """Test suite for the McpToolsetConfig connection-params validator."""

  def _stdio_server_params(self):
    return StdioServerParameters(command="test_command", args=[])

  def test_no_connection_params_is_rejected(self):
    """A toolset with no transport configured cannot connect to anything."""
    with pytest.raises(ValueError, match="Exactly one of"):
      McpToolsetConfig()

  def test_two_connection_params_are_rejected(self):
    """The transports are mutually exclusive; two of them is ambiguous."""
    with pytest.raises(ValueError, match="Exactly one of"):
      McpToolsetConfig(
          stdio_server_params=self._stdio_server_params(),
          sse_connection_params=SseConnectionParams(
              url="https://example.com/mcp"
          ),
      )

  def test_stdio_server_params_alone_is_accepted(self):
    config = McpToolsetConfig(stdio_server_params=self._stdio_server_params())

    assert config.stdio_server_params.command == "test_command"
    assert config.stdio_connection_params is None
    assert config.sse_connection_params is None
    assert config.streamable_http_connection_params is None

  def test_stdio_connection_params_alone_is_accepted(self):
    config = McpToolsetConfig(
        stdio_connection_params=StdioConnectionParams(
            server_params=self._stdio_server_params(), timeout=10.0
        )
    )

    assert config.stdio_connection_params.timeout == 10.0

  def test_sse_connection_params_alone_is_accepted(self):
    config = McpToolsetConfig(
        sse_connection_params=SseConnectionParams(url="https://example.com/mcp")
    )

    assert config.sse_connection_params.url == "https://example.com/mcp"

  def test_streamable_http_connection_params_alone_is_accepted(self):
    config = McpToolsetConfig(
        streamable_http_connection_params=StreamableHTTPConnectionParams(
            url="https://example.com/mcp"
        )
    )

    assert (
        config.streamable_http_connection_params.url
        == "https://example.com/mcp"
    )

  def test_non_transport_fields_do_not_satisfy_the_validator(self):
    """Auth/filter fields are not transports and cannot stand in for one."""
    with pytest.raises(ValueError, match="Exactly one of"):
      McpToolsetConfig(tool_filter=["tool1"], credential_key="key")

  def test_use_mcp_resources_defaults_to_false(self):
    config = McpToolsetConfig(stdio_server_params=self._stdio_server_params())

    assert config.use_mcp_resources is False


class TestMcpToolsetToolListCache:
  """Test suite for reusing the MCP server's tools/list response."""

  # The cache and its session manager are internal state that these tests
  # substitute and assert on directly.
  # pylint: disable=protected-access

  def setup_method(self):
    """Set up a toolset whose session manager keys sessions by headers."""
    self.mock_stdio_params = StdioServerParameters(
        command="test_command", args=[]
    )
    self.mock_session = AsyncMock()
    self.mock_session.list_tools = AsyncMock(
        return_value=MockListToolsResult(
            [MockMCPTool("tool1"), MockMCPTool("tool2")]
        )
    )
    self.mock_session_manager = Mock(spec=MCPSessionManager)
    self.mock_session_manager.create_session = AsyncMock(
        return_value=self.mock_session
    )
    self.mock_session_manager._session_identity_key = Mock(
        side_effect=lambda headers=None: repr(sorted((headers or {}).items()))
    )

  def _toolset(self, **kwargs) -> McpToolset:
    toolset = McpToolset(connection_params=self.mock_stdio_params, **kwargs)
    toolset._mcp_session_manager = self.mock_session_manager
    return toolset

  @pytest.mark.asyncio
  async def test_tool_list_is_not_cached_by_default(self):
    """Without an explicit TTL the server is still listed on every call."""
    toolset = self._toolset()

    await toolset.get_tools()
    await toolset.get_tools()

    assert self.mock_session.list_tools.await_count == 2
    self.mock_session_manager._session_identity_key.assert_not_called()

  @pytest.mark.asyncio
  async def test_second_call_reuses_the_cached_tool_list(self):
    """A second call within the TTL serves the same tools without listing."""
    toolset = self._toolset(tool_list_cache_ttl_seconds=60)

    first = await toolset.get_tools()
    second = await toolset.get_tools()

    assert self.mock_session.list_tools.await_count == 1
    assert [tool.name for tool in first] == ["tool1", "tool2"]
    assert [tool.name for tool in second] == ["tool1", "tool2"]

  @pytest.mark.asyncio
  async def test_expired_entry_is_refetched(self):
    """Once the TTL lapses the server is consulted again."""
    toolset = self._toolset(tool_list_cache_ttl_seconds=60)

    await toolset.get_tools()
    for entry in toolset._tool_list_cache.values():
      entry.expires_at = time.monotonic() - 1
    await toolset.get_tools()

    assert self.mock_session.list_tools.await_count == 2

  @pytest.mark.asyncio
  async def test_different_identities_do_not_share_a_cache_entry(self):
    """Tools listed for one tenant are never served to another."""
    headers = {"X-Tenant-ID": "tenant-a"}
    toolset = self._toolset(
        tool_list_cache_ttl_seconds=60,
        header_provider=lambda _context: dict(headers),
    )
    context = Mock(spec=ReadonlyContext)

    await toolset.get_tools(readonly_context=context)
    headers["X-Tenant-ID"] = "tenant-b"
    await toolset.get_tools(readonly_context=context)
    headers["X-Tenant-ID"] = "tenant-a"
    await toolset.get_tools(readonly_context=context)

    # Two listings for two tenants; the third call reuses tenant-a's entry.
    assert self.mock_session.list_tools.await_count == 2

  @pytest.mark.asyncio
  async def test_event_loops_share_a_cache_entry(self):
    """A tool list fetched on one event loop is reused on another."""
    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://example.com/mcp"
        ),
        tool_list_cache_ttl_seconds=60,
    )

    with patch.object(
        toolset._mcp_session_manager,
        "create_session",
        autospec=True,
        return_value=self.mock_session,
    ):
      await toolset.get_tools()
      other_loop_tools = await asyncio.to_thread(
          asyncio.run, toolset.get_tools()
      )

    assert self.mock_session.list_tools.await_count == 1
    assert [tool.name for tool in other_loop_tools] == ["tool1", "tool2"]

  @pytest.mark.asyncio
  async def test_tool_list_cache_key_strips_loop_scope_for_legacy_double(self):
    """Legacy doubles without _session_identity_key still share cache keys."""
    real_manager = MCPSessionManager(
        StreamableHTTPConnectionParams(url="http://example.com/mcp")
    )

    class _LegacyDelegatingManager:
      """Double lacking _session_identity_key, delegating _session_key_for."""

      def _session_key_for(self, headers=None):
        return real_manager._session_key_for(headers)

    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://example.com/mcp"
        ),
        tool_list_cache_ttl_seconds=60,
    )
    toolset._mcp_session_manager = _LegacyDelegatingManager()

    async def key_on_running_loop() -> tuple[int, str | None]:
      return id(asyncio.get_running_loop()), toolset._tool_list_cache_key({})

    loop_a, key_a = await key_on_running_loop()
    loop_b, key_b = await asyncio.to_thread(asyncio.run, key_on_running_loop())

    assert loop_a != loop_b
    assert f"@loop{loop_a}" in real_manager._session_key_for(None)
    assert key_a == key_b
    assert isinstance(key_a, str)
    assert "@loop" not in key_a
    assert key_a == real_manager._session_identity_key(None)

  @pytest.mark.asyncio
  async def test_tool_filter_still_runs_on_a_cache_hit(self):
    """Caching skips the round trip, not the context-dependent filtering."""
    allowed = {"tool1"}
    toolset = self._toolset(
        tool_list_cache_ttl_seconds=60,
        tool_filter=lambda tool, _context: tool.name in allowed,
    )

    first = await toolset.get_tools()
    allowed.clear()
    allowed.add("tool2")
    second = await toolset.get_tools()

    assert self.mock_session.list_tools.await_count == 1
    assert [tool.name for tool in first] == ["tool1"]
    assert [tool.name for tool in second] == ["tool2"]

  @pytest.mark.asyncio
  async def test_close_clears_the_cache(self):
    """Closing the toolset drops tool lists along with the sessions."""
    toolset = self._toolset(tool_list_cache_ttl_seconds=60)
    await toolset.get_tools()
    assert toolset._tool_list_cache

    await toolset.close()

    assert not toolset._tool_list_cache

  @pytest.mark.asyncio
  async def test_pickled_state_drops_the_cache(self):
    """Cache keys name sessions that do not survive pickling."""
    toolset = self._toolset(tool_list_cache_ttl_seconds=60)
    await toolset.get_tools()
    assert toolset._tool_list_cache

    assert not toolset.__getstate__()["_tool_list_cache"]

  @pytest.mark.parametrize("ttl", [0, -1])
  def test_non_positive_ttl_is_rejected(self, ttl):
    """A zero or negative TTL is a mistake, not a way to disable caching."""
    with pytest.raises(ValueError, match="must be positive"):
      McpToolset(
          connection_params=self.mock_stdio_params,
          tool_list_cache_ttl_seconds=ttl,
      )

  @pytest.mark.asyncio
  async def test_expired_entries_for_other_keys_are_swept(self):
    """A key that never comes back is still reclaimed.

    A read only evicts the key it was asked for, so a `header_provider` that
    mints a fresh value per request would otherwise grow the cache forever.
    """
    counter = itertools.count()
    toolset = self._toolset(
        tool_list_cache_ttl_seconds=60,
        header_provider=lambda _context: {"X-Request-ID": str(next(counter))},
    )
    context = Mock(spec=ReadonlyContext)

    await toolset.get_tools(readonly_context=context)
    for entry in toolset._tool_list_cache.values():
      entry.expires_at = time.monotonic() - 1
    await toolset.get_tools(readonly_context=context)

    # The first key expired and was swept even though it was never read again.
    assert len(toolset._tool_list_cache) == 1

  @pytest.mark.asyncio
  async def test_unexpired_entries_are_capped(self):
    """The cap holds even when every key is still inside its TTL."""
    counter = itertools.count()
    toolset = self._toolset(
        tool_list_cache_ttl_seconds=3600,
        header_provider=lambda _context: {"X-Request-ID": str(next(counter))},
    )
    context = Mock(spec=ReadonlyContext)

    for _ in range(mcp_toolset_module._MAX_TOOL_LIST_CACHE_ENTRIES + 10):
      await toolset.get_tools(readonly_context=context)

    assert (
        len(toolset._tool_list_cache)
        == mcp_toolset_module._MAX_TOOL_LIST_CACHE_ENTRIES
    )

  @pytest.mark.asyncio
  async def test_the_cap_evicts_the_least_recently_used_entry(self):
    """A key that keeps being read survives a flood of one-shot keys."""
    headers = {"X-Tenant-ID": "keeper"}
    toolset = self._toolset(
        tool_list_cache_ttl_seconds=3600,
        header_provider=lambda _context: dict(headers),
    )
    context = Mock(spec=ReadonlyContext)
    await toolset.get_tools(readonly_context=context)
    keeper_key = next(iter(toolset._tool_list_cache))

    for i in range(mcp_toolset_module._MAX_TOOL_LIST_CACHE_ENTRIES - 1):
      headers["X-Tenant-ID"] = f"one-shot-{i}"
      await toolset.get_tools(readonly_context=context)
      # Touch the keeper so it stays the most recently used entry.
      headers["X-Tenant-ID"] = "keeper"
      await toolset.get_tools(readonly_context=context)

    headers["X-Tenant-ID"] = "overflow"
    await toolset.get_tools(readonly_context=context)

    assert keeper_key in toolset._tool_list_cache
    assert (
        len(toolset._tool_list_cache)
        == mcp_toolset_module._MAX_TOOL_LIST_CACHE_ENTRIES
    )


class TestMcpToolsetSessionInUse:
  """Tests that a session in use is held out of the pool's idle sweep."""

  @pytest.mark.asyncio
  async def test_execute_with_session_is_not_swept_mid_call(self):
    """A toolset call in flight must not have its session torn down."""
    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://example.com/mcp"
        )
    )
    manager = toolset._mcp_session_manager
    session_key = manager._session_key_for()

    pooled_session = Mock()
    pooled_session._read_stream = Mock(_closed=False)
    pooled_session._write_stream = Mock(_closed=False)
    exit_stack = AsyncMock()
    manager._sessions[session_key] = (
        pooled_session,
        exit_stack,
        asyncio.get_running_loop(),
    )

    call_started = asyncio.Event()
    finish_call = asyncio.Event()

    async def slow_coro(session):
      call_started.set()
      await finish_call.wait()
      return "done"

    call = asyncio.ensure_future(
        toolset._execute_with_session(slow_coro, "error")
    )
    await asyncio.wait_for(call_started.wait(), timeout=5.0)

    # The call has outlived the idle TTL and an unrelated caller sweeps.
    manager._session_last_used[session_key] = (
        time.monotonic() - 10 * _SESSION_IDLE_TTL_SECONDS
    )
    manager._evict_idle_sessions(keep_key="key_of_another_caller")

    assert session_key in manager._sessions
    exit_stack.aclose.assert_not_called()

    finish_call.set()
    assert await asyncio.wait_for(call, timeout=5.0) == "done"
    assert (
        time.monotonic() - manager._session_last_used[session_key]
        < _SESSION_IDLE_TTL_SECONDS
    )


class _LegacyToolsetSessionManager:
  """Session manager double with pre-session_key hooks and no identity key."""

  def __init__(self, session):
    self._session = session
    self.key_calls = []
    self.begins = []
    self.discards = []
    self.ends = []

  async def create_session(self, headers=None):
    del headers
    return self._session

  def _session_key_for(self, headers=None):
    self.key_calls.append(headers)
    return "legacy-pool-key"

  def _begin_session_use(self, headers=None):
    self.begins.append(headers)
    return "legacy-pool-key"

  def _discard_session(self, headers=None, *, session=None):
    self.discards.append((headers, session))

  def _end_session_use(self, headers=None):
    self.ends.append(headers)


class TestMcpToolsetGracefulErrorHandling:
  """Tests that McpToolset._execute_with_session guards against transport crashes."""

  @pytest.mark.asyncio
  async def test_get_tools_fails_fast_when_session_runner_crashes_mid_call(
      self, monkeypatch
  ):
    """get_tools fails fast on runner crash, retrying once before raising."""
    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
    session_count = 0
    crash_runners: dict[int, asyncio.Event] = {}

    class _FakeSession:

      def __init__(self, session_num: int):
        self._session_num = session_num
        self._list_calls = 0
        self._read_stream = Mock(_closed=False)
        self._write_stream = Mock(_closed=False)

      async def __aenter__(self):
        return self

      async def __aexit__(self, *args):
        pass

      async def initialize(self):
        return None

      async def list_tools(self):
        self._list_calls += 1
        should_crash = (
            (self._session_num == 1 and self._list_calls == 2)
            or (self._session_num == 2 and self._list_calls == 2)
            or (self._session_num == 3 and self._list_calls == 1)
        )
        if should_crash:
          crash_runners[self._session_num].set()
          # Simulate an orphaned wait after the transport task dies.
          await asyncio.Future()
        return MockListToolsResult(
            tools=[
                MockMCPTool(
                    name=f"tool_session_{self._session_num}",
                    description="test tool",
                )
            ]
        )

    @asynccontextmanager
    async def fake_streamable_client(*args, **kwargs):
      del args, kwargs
      nonlocal session_count
      session_count += 1
      current = session_count
      crash_event = asyncio.Event()
      crash_runners[current] = crash_event
      read_stream, write_stream = Mock(), Mock()

      async def post_request():
        await crash_event.wait()
        raise RuntimeError("simulated transport error")

      async with anyio.create_task_group() as tg:
        tg.start_soon(post_request)
        try:
          yield (read_stream, write_stream, lambda: f"sid-{current}")
        finally:
          tg.cancel_scope.cancel()

    monkeypatch.setattr(
        "google.adk.tools.mcp_tool.mcp_session_manager.streamable_http_client",
        fake_streamable_client,
    )
    monkeypatch.setattr(
        "google.adk.tools.mcp_tool.session_context.ClientSession",
        lambda *args, **kwargs: _FakeSession(session_count),
    )

    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://mcp.test/mcp",
            timeout=5.0,
        )
    )

    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
    ):
      try:
        # Warm session 1.
        first_tools = await toolset.get_tools()
        assert [t.name for t in first_tools] == ["tool_session_1"]

        # Second call hits a TaskGroup crash on session 1; must fail fast
        # (well under 5s timeout) and recover on retry via session 2.
        second_tools = await asyncio.wait_for(toolset.get_tools(), timeout=1.0)
        assert [t.name for t in second_tools] == ["tool_session_2"]
        assert session_count == 2

        # Third call crashes on both session 2 and its retry (session 3);
        # must still fail fast and raise ConnectionError.
        with pytest.raises(
            ConnectionError,
            match="MCP session connection lost.*simulated transport error",
        ):
          await asyncio.wait_for(toolset.get_tools(), timeout=1.0)
        assert session_count == 3
      finally:
        await toolset.close()

  @pytest.mark.asyncio
  @pytest.mark.parametrize("session_context_value", [None, Mock()])
  async def test_execute_with_session_falls_back_for_non_session_context(
      self, session_context_value
  ):
    """Non-SessionContext values from _get_session_context fall back to direct await."""
    mock_session_manager = MagicMock(spec=MCPSessionManager)
    mock_session = AsyncMock()
    mock_session_manager.create_session.return_value = mock_session
    mock_session_manager._begin_session_use.return_value = "pool-key-1"
    mock_session_manager._get_session_context.return_value = (
        session_context_value
    )

    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://example.com/mcp", timeout=5.0
        )
    )
    toolset._mcp_session_manager = mock_session_manager

    async def dummy_coro(session):
      del session
      return "ok"

    headers = {"Authorization": "Bearer test-token"}
    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
    ):
      result = await toolset._execute_with_session(
          dummy_coro, "error", headers=headers
      )

    assert result == "ok"
    mock_session_manager._get_session_context.assert_called_once_with(
        headers=headers, session_key="pool-key-1"
    )

  @pytest.mark.asyncio
  async def test_execute_with_session_falls_back_for_non_coroutine_awaitable(
      self,
  ):
    """Non-coroutine awaitables (e.g. Future) skip SessionContext._run_guarded."""
    mock_session_manager = MagicMock(spec=MCPSessionManager)
    mock_session = AsyncMock()
    mock_session_context = MagicMock(spec=SessionContext)
    mock_session_manager.create_session.return_value = mock_session
    mock_session_manager._begin_session_use.return_value = "pool-key-1"
    mock_session_manager._get_session_context.return_value = (
        mock_session_context
    )

    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://example.com/mcp", timeout=5.0
        )
    )
    toolset._mcp_session_manager = mock_session_manager

    def future_call(session):
      del session
      fut = asyncio.get_running_loop().create_future()
      fut.set_result("ok")
      return fut

    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, True
    ):
      result = await toolset._execute_with_session(future_call, "error")

    assert result == "ok"
    mock_session_context._run_guarded.assert_not_called()

  @pytest.mark.asyncio
  async def test_execute_with_session_skips_run_guarded_when_flag_off(self):
    """When _MCP_GRACEFUL_ERROR_HANDLING is off, _get_session_context is not consulted."""
    mock_session_manager = MagicMock(spec=MCPSessionManager)
    mock_session = AsyncMock()
    mock_session_manager.create_session.return_value = mock_session

    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="http://example.com/mcp", timeout=5.0
        )
    )
    toolset._mcp_session_manager = mock_session_manager

    async def dummy_coro(session):
      del session
      return "ok"

    with temporary_feature_override(
        FeatureName._MCP_GRACEFUL_ERROR_HANDLING, False
    ):
      result = await toolset._execute_with_session(dummy_coro, "error")

    assert result == "ok"
    mock_session_manager._get_session_context.assert_not_called()
