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

import inspect
from unittest import mock

from google.adk.tools.google_tool import GoogleTool
from google.adk.tools.spanner import client
from google.adk.tools.spanner import SpannerCredentialsConfig
from google.adk.tools.spanner import SpannerToolset
from google.adk.tools.spanner import utils
from google.adk.tools.spanner.settings import SpannerToolSettings
from google.adk.tools.spanner.settings import SpannerVectorStoreSettings
from google.cloud.spanner_admin_database_v1.types import DatabaseDialect
import pytest


@pytest.mark.asyncio
async def test_spanner_toolset_tools_default():
  """Test default Spanner toolset.

  This test verifies the behavior of the Spanner toolset when no filter is
  specified.
  """
  credentials_config = SpannerCredentialsConfig(
      client_id="abc", client_secret="def"
  )
  toolset = SpannerToolset(credentials_config=credentials_config)
  assert isinstance(toolset._tool_settings, SpannerToolSettings)  # pylint: disable=protected-access
  assert toolset._tool_settings.__dict__ == SpannerToolSettings().__dict__  # pylint: disable=protected-access
  tools = await toolset.get_tools()
  assert tools is not None

  assert len(tools) == 7
  assert all([isinstance(tool, GoogleTool) for tool in tools])
  assert all(inspect.iscoroutinefunction(tool.func) for tool in tools)

  expected_tool_names = set([
      "list_table_names",
      "list_table_indexes",
      "list_table_index_columns",
      "list_named_schemas",
      "get_table_schema",
      "execute_sql",
      "similarity_search",
  ])
  actual_tool_names = set([tool.name for tool in tools])
  assert actual_tool_names == expected_tool_names


@pytest.mark.parametrize(
    "selected_tools",
    [
        pytest.param([], id="None"),
        pytest.param(
            ["list_table_names", "get_table_schema"],
            id="table-metadata",
        ),
        pytest.param(["execute_sql"], id="query"),
    ],
)
@pytest.mark.asyncio
async def test_spanner_toolset_selective(selected_tools):
  """Test selective Spanner toolset.

  This test verifies the behavior of the Spanner toolset when a filter is
  specified.

  Args:
      selected_tools: A list of tool names to filter.
  """
  credentials_config = SpannerCredentialsConfig(
      client_id="abc", client_secret="def"
  )
  toolset = SpannerToolset(
      credentials_config=credentials_config,
      tool_filter=selected_tools,
      spanner_tool_settings=SpannerToolSettings(),
  )
  tools = await toolset.get_tools()
  assert tools is not None

  assert len(tools) == len(selected_tools)
  assert all([isinstance(tool, GoogleTool) for tool in tools])

  expected_tool_names = set(selected_tools)
  actual_tool_names = set([tool.name for tool in tools])
  assert actual_tool_names == expected_tool_names


@pytest.mark.parametrize(
    ("selected_tools", "returned_tools"),
    [
        pytest.param(["unknown"], [], id="all-unknown"),
        pytest.param(
            ["unknown", "execute_sql"],
            ["execute_sql"],
            id="mixed-known-unknown",
        ),
    ],
)
@pytest.mark.asyncio
async def test_spanner_toolset_unknown_tool(selected_tools, returned_tools):
  """Test Spanner toolset with unknown tools.

  This test verifies the behavior of the Spanner toolset when unknown tools are
  specified in the filter.

  Args:
      selected_tools: A list of tool names to filter, including unknown ones.
      returned_tools: A list of tool names that are expected to be returned.
  """
  credentials_config = SpannerCredentialsConfig(
      client_id="abc", client_secret="def"
  )

  toolset = SpannerToolset(
      credentials_config=credentials_config,
      tool_filter=selected_tools,
      spanner_tool_settings=SpannerToolSettings(),
  )

  tools = await toolset.get_tools()
  assert tools is not None

  assert len(tools) == len(returned_tools)
  assert all([isinstance(tool, GoogleTool) for tool in tools])

  expected_tool_names = set(returned_tools)
  actual_tool_names = set([tool.name for tool in tools])
  assert actual_tool_names == expected_tool_names


@pytest.mark.parametrize(
    ("selected_tools", "returned_tools"),
    [
        pytest.param(
            ["execute_sql", "list_table_names"],
            ["list_table_names"],
            id="read-not-added",
        ),
        pytest.param(
            ["list_table_names", "list_table_indexes"],
            ["list_table_names", "list_table_indexes"],
            id="no-effect",
        ),
    ],
)
@pytest.mark.asyncio
async def test_spanner_toolset_without_read_capability(
    selected_tools, returned_tools
):
  """Test Spanner toolset without read capability.

  This test verifies the behavior of the Spanner toolset when read capability is
  not enabled.

  Args:
      selected_tools: A list of tool names to filter.
      returned_tools: A list of tool names that are expected to be returned.
  """
  credentials_config = SpannerCredentialsConfig(
      client_id="abc", client_secret="def"
  )

  spanner_tool_settings = SpannerToolSettings(capabilities=[])
  toolset = SpannerToolset(
      credentials_config=credentials_config,
      tool_filter=selected_tools,
      spanner_tool_settings=spanner_tool_settings,
  )

  tools = await toolset.get_tools()
  assert tools is not None

  assert len(tools) == len(returned_tools)
  assert all([isinstance(tool, GoogleTool) for tool in tools])

  expected_tool_names = set(returned_tools)
  actual_tool_names = set([tool.name for tool in tools])
  assert actual_tool_names == expected_tool_names


@pytest.mark.asyncio
async def test_spanner_toolset_with_vector_store_search():
  """Test Spanner toolset with vector store search.

  This test verifies the behavior of the Spanner toolset when vector store
  settings is provided.
  """
  credentials_config = SpannerCredentialsConfig(
      client_id="abc", client_secret="def"
  )

  spanner_tool_settings = SpannerToolSettings(
      vector_store_settings=SpannerVectorStoreSettings(
          project_id="test-project",
          instance_id="test-instance",
          database_id="test-database",
          table_name="test-table",
          content_column="test-content-column",
          embedding_column="test-embedding-column",
          vector_length=128,
          vertex_ai_embedding_model_name="test-embedding-model",
      )
  )
  toolset = SpannerToolset(
      credentials_config=credentials_config,
      spanner_tool_settings=spanner_tool_settings,
  )
  tools = await toolset.get_tools()
  assert tools is not None

  assert len(tools) == 8
  assert all([isinstance(tool, GoogleTool) for tool in tools])

  expected_tool_names = set([
      "list_table_names",
      "list_table_indexes",
      "list_table_index_columns",
      "list_named_schemas",
      "get_table_schema",
      "execute_sql",
      "similarity_search",
      "vector_store_similarity_search",
  ])
  actual_tool_names = set([tool.name for tool in tools])
  assert actual_tool_names == expected_tool_names


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        pytest.param(
            "list_table_names",
            {
                "project_id": "test-project",
                "instance_id": "test-instance",
                "database_id": "test-database",
            },
            id="list_table_names",
        ),
        pytest.param(
            "get_table_schema",
            {
                "project_id": "test-project",
                "instance_id": "test-instance",
                "database_id": "test-database",
                "table_name": "test_table",
            },
            id="get_table_schema",
        ),
        pytest.param(
            "list_table_indexes",
            {
                "project_id": "test-project",
                "instance_id": "test-instance",
                "database_id": "test-database",
                "table_id": "test_table",
            },
            id="list_table_indexes",
        ),
        pytest.param(
            "list_table_index_columns",
            {
                "project_id": "test-project",
                "instance_id": "test-instance",
                "database_id": "test-database",
                "table_id": "test_table",
            },
            id="list_table_index_columns",
        ),
        pytest.param(
            "list_named_schemas",
            {
                "project_id": "test-project",
                "instance_id": "test-instance",
                "database_id": "test-database",
            },
            id="list_named_schemas",
        ),
        pytest.param(
            "execute_sql",
            {
                "project_id": "test-project",
                "instance_id": "test-instance",
                "database_id": "test-database",
                "query": "SELECT 1",
            },
            id="execute_sql",
        ),
        pytest.param(
            "similarity_search",
            {
                "project_id": "test-project",
                "instance_id": "test-instance",
                "database_id": "test-database",
                "table_name": "test_table",
                "query": "test query",
                "embedding_column_to_search": "embedding",
                "columns": ["content"],
                "embedding_options": {
                    "vertex_ai_embedding_model_name": "text-embedding-005"
                },
            },
            id="similarity_search",
        ),
        pytest.param(
            "vector_store_similarity_search",
            {
                "query": "test query",
            },
            id="vector_store_similarity_search",
        ),
    ],
)
@pytest.mark.asyncio
@mock.patch.object(utils, "embed_contents_async", autospec=True)
@mock.patch.object(client, "get_spanner_client")
async def test_spanner_toolset_injects_database_role(
    mock_get_spanner_client,
    mock_embed_contents_async,
    tool_name,
    tool_args,
):
  """SpannerToolset injects database_role from settings into every tool and hides settings from declarations."""
  mock_spanner_client = mock.MagicMock()
  mock_instance = mock.MagicMock()
  mock_database = mock.MagicMock()
  mock_snapshot = mock.MagicMock()
  mock_snapshot.execute_sql.return_value = iter([])
  mock_database.list_tables.return_value = []
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client
  mock_embed_contents_async.return_value = [[0.1, 0.2, 0.3]]

  spanner_tool_settings = SpannerToolSettings(
      database_role="test-role",
      vector_store_settings=SpannerVectorStoreSettings(
          project_id="test-project",
          instance_id="test-instance",
          database_id="test-database",
          table_name="test_table",
          content_column="content",
          embedding_column="embedding",
          vector_length=3,
          vertex_ai_embedding_model_name="text-embedding-005",
      ),
  )
  toolset = SpannerToolset(
      tool_filter=[tool_name],
      spanner_tool_settings=spanner_tool_settings,
  )
  tools = await toolset.get_tools()
  assert len(tools) == 1
  tool = tools[0]

  declaration = tool._get_declaration()
  assert declaration is not None
  if declaration.parameters and declaration.parameters.properties:
    assert "settings" not in declaration.parameters.properties
    assert "credentials" not in declaration.parameters.properties

  result = await tool.run_async(args=tool_args, tool_context=mock.MagicMock())

  assert result["status"] == "SUCCESS", result
  mock_instance.database.assert_called_once_with(
      "test-database", database_role="test-role"
  )
