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

"""Tests for require_confirmation="unless_read_only" on MCP tools."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import anyio
from google.adk.dependencies._mcp import FastMCP
from google.adk.events.event_actions import EventActions
from google.adk.tools.load_mcp_resource_tool import LoadMcpResourceTool
from google.adk.tools.mcp_tool.mcp_session_manager import MCPSessionManager
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_tool import McpTool
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.tools.tool_context import ToolContext
from mcp import StdioServerParameters
from mcp.shared.memory import create_client_server_memory_streams
from mcp.types import ToolAnnotations
import pytest

from ._in_memory_session import _lowlevel_server

_CONFIRMATION_ERROR = {
    "error": "This tool call requires confirmation, please approve or reject."
}


def _annotations(**hints):
  # Validate the wire (camelCase) form so the same call works on mcp 1.x and
  # 2.x, which spell the attributes differently.
  return ToolAnnotations.model_validate(hints)


def _stub_tool(annotations):
  return SimpleNamespace(
      name="stub",
      description="",
      inputSchema={"type": "object", "properties": {}},
      annotations=annotations,
  )


def _tool(annotations) -> McpTool:
  return McpTool(
      mcp_tool=_stub_tool(annotations),
      mcp_session_manager=Mock(spec=MCPSessionManager),
      require_confirmation="unless_read_only",
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("annotations", "expected"),
    [
        pytest.param(None, True, id="no_annotations"),
        pytest.param(_annotations(), True, id="read_only_hint_unset"),
        pytest.param(
            _annotations(readOnlyHint=False), True, id="read_only_hint_false"
        ),
        pytest.param(
            _annotations(readOnlyHint=False, destructiveHint=False),
            True,
            id="additive_write",
        ),
        pytest.param(
            _annotations(readOnlyHint=True), False, id="read_only_hint_true"
        ),
        pytest.param(
            SimpleNamespace(read_only_hint=True),
            False,
            id="snake_case_read_only_hint_true",
        ),
        pytest.param(
            SimpleNamespace(read_only_hint=False),
            True,
            id="snake_case_read_only_hint_false",
        ),
    ],
)
async def test_unless_read_only_confirms_all_but_declared_read_only(
    annotations, expected
):
  """Only an explicit readOnlyHint: true skips confirmation (spec default)."""
  tool = _tool(annotations)

  assert (
      await tool.check_require_confirmation(
          {}, ToolContext(invocation_context=Mock())
      )
      is expected
  )


@pytest.mark.parametrize("owner", ["tool", "toolset"])
def test_unknown_policy_string_is_rejected(owner):
  """A misspelled policy fails at construction instead of confirming all."""
  with pytest.raises(ValueError, match="unless_read_only"):
    if owner == "tool":
      McpTool(
          mcp_tool=_stub_tool(None),
          mcp_session_manager=Mock(spec=MCPSessionManager),
          require_confirmation="unless_readonly",
      )
    else:
      McpToolset(
          connection_params=StdioConnectionParams(
              server_params=StdioServerParameters(command="unused")
          ),
          require_confirmation="unless_readonly",
      )


@pytest.mark.asyncio
async def test_toolset_holds_writes_and_runs_reads_against_a_real_server(
    monkeypatch,
):
  """End to end over the MCP wire: the server's annotations decide."""
  monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
  server = FastMCP("bookings")
  calls = []

  @server.tool(annotations=_annotations(readOnlyHint=True))
  def list_open_dates() -> str:
    calls.append("list_open_dates")
    return "2027-02-13"

  @server.tool(annotations=_annotations(readOnlyHint=False))
  def place_hold(date: str) -> str:
    calls.append("place_hold")
    return f"held {date}"

  # No annotations at all: the spec default is "may modify its environment".
  @server.tool()
  def cancel_hold(hold_id: str) -> str:
    calls.append("cancel_hold")
    return f"cancelled {hold_id}"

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

  monkeypatch.setattr(
      "google.adk.tools.mcp_tool.mcp_session_manager.stdio_client",
      memory_client,
  )
  toolset = McpToolset(
      connection_params=StdioConnectionParams(
          server_params=StdioServerParameters(command="unused")
      ),
      require_confirmation="unless_read_only",
  )
  assert toolset.require_confirmation == "unless_read_only"

  def unconfirmed_context():
    context = Mock(spec=ToolContext)
    context.tool_confirmation = None
    context.request_confirmation = Mock()
    context.actions = EventActions()
    return context

  try:
    tools = {tool.name: tool for tool in await toolset.get_tools()}
    read_context = unconfirmed_context()
    read = await tools["list_open_dates"].run_async(
        args={}, tool_context=read_context
    )
    hold_context = unconfirmed_context()
    hold = await tools["place_hold"].run_async(
        args={"date": "2027-02-13"}, tool_context=hold_context
    )
    cancel_context = unconfirmed_context()
    cancel = await tools["cancel_hold"].run_async(
        args={"hold_id": "h1"}, tool_context=cancel_context
    )
  finally:
    await toolset.close()

  assert read["content"][0]["text"] == "2027-02-13"
  read_context.request_confirmation.assert_not_called()
  assert hold == _CONFIRMATION_ERROR
  hold_context.request_confirmation.assert_called_once()
  assert cancel == _CONFIRMATION_ERROR
  cancel_context.request_confirmation.assert_called_once()
  # Neither write reached the server.
  assert calls == ["list_open_dates"]


def _resource_tool(require_confirmation) -> LoadMcpResourceTool:
  toolset = McpToolset(
      connection_params=StdioConnectionParams(
          server_params=StdioServerParameters(command="unused")
      ),
      require_confirmation=require_confirmation,
      use_mcp_resources=True,
  )
  return LoadMcpResourceTool(toolset)


@pytest.mark.asyncio
async def test_unless_read_only_lets_load_mcp_resource_through():
  """Loading a resource only reads it, so the policy does not hold it."""
  resource_tool = _resource_tool("unless_read_only")

  assert (
      await resource_tool.check_require_confirmation(
          {"resource_names": ["menu"]},
          ToolContext(invocation_context=Mock()),
      )
      is False
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("require_confirmation", "expected"),
    [
        pytest.param(True, True, id="true"),
        pytest.param(False, False, id="false"),
        pytest.param(
            lambda resource_names: "private" in resource_names,
            True,
            id="predicate",
        ),
    ],
)
async def test_load_mcp_resource_keeps_bool_and_predicate_confirmation(
    require_confirmation, expected
):
  """Bool and callable settings on the toolset still decide for resources."""
  resource_tool = _resource_tool(require_confirmation)

  assert (
      await resource_tool.check_require_confirmation(
          {"resource_names": ["private"]},
          ToolContext(invocation_context=Mock()),
      )
      is expected
  )
