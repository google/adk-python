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
from unittest import mock
from unittest.mock import MagicMock

from google.adk.tools.spanner import client
from google.adk.tools.spanner import search_tool
from google.adk.tools.spanner import utils
from google.cloud.spanner_admin_database_v1.types import DatabaseDialect
import pytest


@pytest.fixture
def mock_credentials():
  return MagicMock()


@pytest.fixture
def mock_spanner_ids():
  return {
      "project_id": "test-project",
      "instance_id": "test-instance",
      "database_id": "test-database",
      "table_name": "test_table",
  }


@pytest.mark.parametrize(
    ("embedding_option_key", "embedding_option_value", "expected_embedding"),
    [
        pytest.param(
            "spanner_googlesql_embedding_model_name",
            "EmbeddingsModel",
            [0.1, 0.2, 0.3],
            id="spanner_googlesql_embedding_model",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "text-embedding-005",
            [0.4, 0.5, 0.6],
            id="vertex_ai_embedding_model",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "textembedding-gecko@003",
            [0.4, 0.5, 0.6],
            id="vertex_ai_embedding_model_with_version",
        ),
    ],
)
@pytest.mark.asyncio
@mock.patch.object(utils, "embed_contents_async", autospec=True)
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_knn_success(
    mock_get_spanner_client,
    mock_embed_contents_async,
    mock_spanner_ids,
    mock_credentials,
    embedding_option_key,
    embedding_option_value,
    expected_embedding,
):
  """Test similarity_search function with kNN success."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  if embedding_option_key == "vertex_ai_embedding_model_name":
    mock_embed_contents_async.return_value = [expected_embedding]
    # execute_sql is called once for the kNN search
    mock_snapshot.execute_sql.return_value = iter([("result1",), ("result2",)])
  else:
    mock_embedding_result = MagicMock()
    mock_embedding_result.one.return_value = (expected_embedding,)
    # First call to execute_sql is for getting the embedding,
    # second call is for the kNN search
    mock_snapshot.execute_sql.side_effect = [
        mock_embedding_result,
        iter([("result1",), ("result2",)]),
    ]

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={embedding_option_key: embedding_option_value},
      credentials=mock_credentials,
  )
  assert result["status"] == "SUCCESS", result
  assert result["rows"] == [("result1",), ("result2",)]
  mock_database.close.assert_called_once()
  mock_spanner_client.close.assert_called_once()

  # Check the generated SQL for kNN search
  call_args = mock_snapshot.execute_sql.call_args
  sql = call_args.args[0]
  assert "COSINE_DISTANCE" in sql
  assert "@embedding" in sql
  assert call_args.kwargs == {"params": {"embedding": expected_embedding}}
  if embedding_option_key == "vertex_ai_embedding_model_name":
    mock_embed_contents_async.assert_called_once_with(
        embedding_option_value, ["test query"], None
    )


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_ann_success(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search function with ANN success."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  mock_embedding_result = MagicMock()
  mock_embedding_result.one.return_value = ([0.1, 0.2, 0.3],)
  # First call to execute_sql is for getting the embedding
  # Second call is for the ANN search
  mock_snapshot.execute_sql.side_effect = [
      mock_embedding_result,
      iter([("ann_result1",), ("ann_result2",)]),
  ]
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "spanner_googlesql_embedding_model_name": "test_model"
      },
      credentials=mock_credentials,
      search_options={
          "nearest_neighbors_algorithm": "APPROXIMATE_NEAREST_NEIGHBORS"
      },
  )
  assert result["status"] == "SUCCESS", result
  assert result["rows"] == [("ann_result1",), ("ann_result2",)]
  call_args = mock_snapshot.execute_sql.call_args
  sql = call_args.args[0]
  assert "APPROX_COSINE_DISTANCE" in sql
  assert "@embedding" in sql
  assert call_args.kwargs == {"params": {"embedding": [0.1, 0.2, 0.3]}}


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_error(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search function with a generic error."""
  mock_get_spanner_client.side_effect = Exception("Test Exception")
  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      embedding_options={
          "spanner_googlesql_embedding_model_name": "test_model"
      },
      columns=["col1"],
      credentials=mock_credentials,
  )
  assert result["status"] == "ERROR"
  assert "Test Exception" in result["error_details"]


@pytest.mark.asyncio
@mock.patch.object(utils, "embed_contents_async")
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_closes_client_on_base_exception(
    mock_get_spanner_client,
    mock_embed_contents_async,
    mock_spanner_ids,
    mock_credentials,
):
  """A BaseException escapes the except clause but must still release the client."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client
  mock_embed_contents_async.side_effect = asyncio.CancelledError

  with pytest.raises(asyncio.CancelledError):
    await search_tool.similarity_search(
        project_id=mock_spanner_ids["project_id"],
        instance_id=mock_spanner_ids["instance_id"],
        database_id=mock_spanner_ids["database_id"],
        table_name=mock_spanner_ids["table_name"],
        query="test query",
        embedding_column_to_search="embedding_col",
        columns=["col1"],
        embedding_options={
            "vertex_ai_embedding_model_name": "text-embedding-005"
        },
        credentials=mock_credentials,
    )

  mock_spanner_client.close.assert_called_once()


@pytest.mark.asyncio
@mock.patch.object(utils, "embed_contents_async")
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_circular_row_fallback_to_string(
    mock_get_spanner_client,
    mock_embed_contents_async,
    mock_spanner_ids,
    mock_credentials,
):
  """Test similarity_search stringifies rows with circular references."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  circular_row = []
  circular_row.append(circular_row)
  mock_embed_contents_async.return_value = [[0.1, 0.2, 0.3]]
  mock_snapshot.execute_sql.return_value = iter([circular_row])
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "vertex_ai_embedding_model_name": "text-embedding-005"
      },
      credentials=mock_credentials,
  )

  assert result["status"] == "SUCCESS", result
  assert result["rows"] == [str(circular_row)]


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_postgresql_knn_success(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search with PostgreSQL dialect for kNN."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  mock_embedding_result = MagicMock()
  mock_embedding_result.one.return_value = ([0.1, 0.2, 0.3],)
  mock_snapshot.execute_sql.side_effect = [
      mock_embedding_result,
      iter([("pg_result",)]),
  ]
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = DatabaseDialect.POSTGRESQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
              "projects/test-project/locations/us-central1/publishers/google/models/text-embedding-005"
          )
      },
      credentials=mock_credentials,
  )
  assert result["status"] == "SUCCESS", result
  assert result["rows"] == [("pg_result",)]
  call_args = mock_snapshot.execute_sql.call_args
  sql = call_args.args[0]
  assert "spanner.cosine_distance" in sql
  assert "$1" in sql
  assert call_args.kwargs == {"params": {"p1": [0.1, 0.2, 0.3]}}


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_postgresql_ann_unsupported(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search with unsupported ANN for PostgreSQL dialect."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.POSTGRESQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
              "projects/test-project/locations/us-central1/publishers/google/models/text-embedding-005"
          )
      },
      credentials=mock_credentials,
      search_options={
          "nearest_neighbors_algorithm": "APPROXIMATE_NEAREST_NEIGHBORS"
      },
  )
  assert result["status"] == "ERROR"
  assert (
      "APPROXIMATE_NEAREST_NEIGHBORS is not supported for PostgreSQL dialect."
      in result["error_details"]
  )


@pytest.mark.parametrize(
    ("dialect", "search_options", "expected_function", "expected_order_by"),
    [
        pytest.param(
            DatabaseDialect.GOOGLE_STANDARD_SQL,
            {"distance_type": "DOT_PRODUCT"},
            "DOT_PRODUCT(",
            "ORDER BY distance DESC LIMIT 4",
            id="googlesql_knn_dot_product",
        ),
        pytest.param(
            DatabaseDialect.GOOGLE_STANDARD_SQL,
            {
                "distance_type": "DOT_PRODUCT",
                "nearest_neighbors_algorithm": "APPROXIMATE_NEAREST_NEIGHBORS",
            },
            "APPROX_DOT_PRODUCT(",
            "ORDER BY distance DESC LIMIT 4",
            id="googlesql_ann_dot_product",
        ),
        pytest.param(
            DatabaseDialect.POSTGRESQL,
            {"distance_type": "DOT_PRODUCT"},
            "spanner.dot_product(",
            "ORDER BY distance DESC LIMIT 4",
            id="postgresql_knn_dot_product",
        ),
        pytest.param(
            DatabaseDialect.GOOGLE_STANDARD_SQL,
            {"distance_type": "COSINE"},
            "COSINE_DISTANCE(",
            "ORDER BY distance LIMIT 4",
            id="googlesql_knn_cosine",
        ),
        pytest.param(
            DatabaseDialect.GOOGLE_STANDARD_SQL,
            {
                "distance_type": "EUCLIDEAN",
                "nearest_neighbors_algorithm": "APPROXIMATE_NEAREST_NEIGHBORS",
            },
            "APPROX_EUCLIDEAN_DISTANCE(",
            "ORDER BY distance LIMIT 4",
            id="googlesql_ann_euclidean",
        ),
        pytest.param(
            DatabaseDialect.POSTGRESQL,
            {"distance_type": "COSINE"},
            "spanner.cosine_distance(",
            "ORDER BY distance LIMIT 4",
            id="postgresql_knn_cosine",
        ),
    ],
)
@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_orders_nearest_rows_first(
    mock_get_spanner_client,
    mock_spanner_ids,
    mock_credentials,
    dialect,
    search_options,
    expected_function,
    expected_order_by,
):
  """The nearest rows come first: DOT_PRODUCT is sorted descending."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  mock_embedding_result = MagicMock()
  mock_embedding_result.one.return_value = ([0.1, 0.2, 0.3],)
  mock_snapshot.execute_sql.side_effect = [
      mock_embedding_result,
      iter([("result",)]),
  ]
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = dialect
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client
  if dialect == DatabaseDialect.POSTGRESQL:
    embedding_options = {
        "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
            "projects/test-project/locations/us-central1/publishers/google/models/text-embedding-005"
        )
    }
  else:
    embedding_options = {"spanner_googlesql_embedding_model_name": "test_model"}

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options=embedding_options,
      credentials=mock_credentials,
      search_options={**search_options, "top_k": 4},
  )

  assert result["status"] == "SUCCESS", result
  sql = " ".join(mock_snapshot.execute_sql.call_args.args[0].split())
  assert expected_function in sql
  assert expected_order_by in sql


@pytest.mark.parametrize(
    ("dialect", "search_options"),
    [
        pytest.param(
            DatabaseDialect.GOOGLE_STANDARD_SQL,
            {"distance_type": "COSINE"},
            id="googlesql_knn",
        ),
        pytest.param(
            DatabaseDialect.GOOGLE_STANDARD_SQL,
            {
                "distance_type": "DOT_PRODUCT",
                "nearest_neighbors_algorithm": "APPROXIMATE_NEAREST_NEIGHBORS",
            },
            id="googlesql_ann",
        ),
        pytest.param(
            DatabaseDialect.POSTGRESQL,
            {"distance_type": "DOT_PRODUCT"},
            id="postgresql_knn",
        ),
    ],
)
@pytest.mark.parametrize(
    ("additional_filter", "expected_where"),
    [
        pytest.param(
            None,
            "WHERE embedding_col IS NOT NULL ORDER BY",
            id="no_filter",
        ),
        pytest.param(
            "price < 100 OR category = 'books'",
            "WHERE embedding_col IS NOT NULL AND (price < 100 OR category ="
            " 'books') ORDER BY",
            id="filter_with_or",
        ),
    ],
)
@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_skips_rows_without_embedding(
    mock_get_spanner_client,
    mock_spanner_ids,
    mock_credentials,
    dialect,
    search_options,
    additional_filter,
    expected_where,
):
  """Rows with a NULL embedding are filtered out, whatever the filter says.

  Their distance is NULL, which sorts first in GoogleSQL ascending order and
  in PostgreSQL descending order, so they would come before the nearest rows.
  """
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  mock_embedding_result = MagicMock()
  mock_embedding_result.one.return_value = ([0.1, 0.2, 0.3],)
  mock_snapshot.execute_sql.side_effect = [
      mock_embedding_result,
      iter([("result",)]),
  ]
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = dialect
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client
  if dialect == DatabaseDialect.POSTGRESQL:
    embedding_options = {
        "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
            "projects/test-project/locations/us-central1/publishers/google/models/text-embedding-005"
        )
    }
  else:
    embedding_options = {"spanner_googlesql_embedding_model_name": "test_model"}

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options=embedding_options,
      credentials=mock_credentials,
      additional_filter=additional_filter,
      search_options={**search_options, "top_k": 4},
  )

  assert result["status"] == "SUCCESS", result
  sql = " ".join(mock_snapshot.execute_sql.call_args.args[0].split())
  assert expected_where in sql


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_gsql_missing_embedding_model_error(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search with missing embedding_options for GoogleSQL dialect."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
              "projects/p/locations/l/publishers/google/models/m"
          )
      },
      credentials=mock_credentials,
  )
  assert result["status"] == "ERROR"
  assert (
      "embedding_options['vertex_ai_embedding_model_name'] or"
      " embedding_options['spanner_googlesql_embedding_model_name'] must be"
      " specified for GoogleSQL dialect Spanner database."
      in result["error_details"]
  )


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_pg_missing_embedding_model_error(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search with missing embedding_options for PostgreSQL dialect."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.POSTGRESQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "spanner_googlesql_embedding_model_name": "EmbeddingsModel"
      },
      credentials=mock_credentials,
  )
  assert result["status"] == "ERROR"
  assert (
      "embedding_options['vertex_ai_embedding_model_name'] or"
      " embedding_options['spanner_postgresql_vertex_ai_embedding_model_endpoint']"
      " must be specified for PostgreSQL dialect Spanner database."
      in result["error_details"]
  )


@pytest.mark.parametrize(
    "embedding_options",
    [
        pytest.param(
            {
                "vertex_ai_embedding_model_name": "test_model",
                "spanner_googlesql_embedding_model_name": "test_model_2",
            },
            id="vertex_ai_and_googlesql",
        ),
        pytest.param(
            {
                "vertex_ai_embedding_model_name": "test_model",
                "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
                    "projects/p/locations/l/publishers/google/models/m"
                ),
            },
            id="vertex_ai_and_postgresql",
        ),
        pytest.param(
            {
                "spanner_googlesql_embedding_model_name": "test_model",
                "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
                    "projects/p/locations/l/publishers/google/models/m"
                ),
            },
            id="googlesql_and_postgresql",
        ),
        pytest.param(
            {
                "vertex_ai_embedding_model_name": "test_model",
                "spanner_googlesql_embedding_model_name": "test_model_2",
                "spanner_postgresql_vertex_ai_embedding_model_endpoint": (
                    "projects/p/locations/l/publishers/google/models/m"
                ),
            },
            id="all_three_models",
        ),
        pytest.param(
            {},
            id="no_models",
        ),
    ],
)
@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_multiple_embedding_options_error(
    mock_get_spanner_client,
    mock_spanner_ids,
    mock_credentials,
    embedding_options,
):
  """Test similarity_search with multiple embedding models."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options=embedding_options,
      credentials=mock_credentials,
  )
  assert result["status"] == "ERROR"
  assert (
      "Exactly one embedding model option must be specified."
      in result["error_details"]
  )


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_output_dimensionality_gsql_error(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search with output_dimensionality and spanner_googlesql_embedding_model_name."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "spanner_googlesql_embedding_model_name": "EmbeddingsModel",
          "output_dimensionality": 128,
      },
      credentials=mock_credentials,
  )
  assert result["status"] == "ERROR"
  assert "is not supported when" in result["error_details"]


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_unsupported_algorithm_error(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search with an unsupported nearest neighbors algorithm."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={"vertex_ai_embedding_model_name": "test-model"},
      credentials=mock_credentials,
      search_options={"nearest_neighbors_algorithm": "INVALID_ALGORITHM"},
  )
  assert result["status"] == "ERROR"
  assert "Unsupported search_options" in result["error_details"]


@pytest.mark.asyncio
@mock.patch.object(utils, "embed_contents_async", autospec=True)
@mock.patch.object(client, "get_spanner_client")
async def test_vector_store_similarity_search_bypass_validation(
    mock_get_spanner_client,
    mock_embed_contents_async,
    mock_credentials,
):
  """Test vector_store_similarity_search trusts developer-configured settings."""
  from google.adk.tools.spanner.settings import SpannerToolSettings
  from google.adk.tools.spanner.settings import SpannerVectorStoreSettings

  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  mock_embed_contents_async.return_value = [[0.1, 0.2, 0.3]]
  mock_snapshot.execute_sql.return_value = iter([("result1",), ("result2",)])

  # similarity_search rejects this filter and this model name, but should pass
  # here.
  model_name = (
      "projects/test-project/locations/us-central1/publishers/google/models"
      "/text-embedding-005"
  )
  vector_store_settings = SpannerVectorStoreSettings(
      project_id="test-project",
      instance_id="test-instance",
      database_id="test-database",
      table_name="test_table",
      content_column="content",
      embedding_column="embedding",
      vector_length=3,
      vertex_ai_embedding_model_name=model_name,
      selected_columns=["col1"],
      additional_filter="col1 = col2",
  )
  tool_settings = SpannerToolSettings(
      vector_store_settings=vector_store_settings,
  )

  result = await search_tool.vector_store_similarity_search(
      query="test query",
      credentials=mock_credentials,
      settings=tool_settings,
  )
  assert result["status"] == "SUCCESS", result
  assert result["rows"] == [("result1",), ("result2",)]
  assert mock_embed_contents_async.call_args.args[0] == model_name


@pytest.mark.parametrize(
    ("embedding_options", "search_options", "expected_error"),
    [
        pytest.param(
            {
                "vertex_ai_embedding_model_name": "test-model",
                "output_dimensionality": "many",
            },
            None,
            "Option 'output_dimensionality' must be an integer, got 'many'.",
            id="output_dimensionality_not_a_number",
        ),
        pytest.param(
            {"vertex_ai_embedding_model_name": "test-model"},
            {"top_k": "10; DROP TABLE t"},
            "Option 'top_k' must be an integer, got '10; DROP TABLE t'.",
            id="top_k_carrying_sql",
        ),
        pytest.param(
            {"vertex_ai_embedding_model_name": "test-model"},
            {"top_k": 3.5},
            "Option 'top_k' must be an integer, got 3.5.",
            id="top_k_not_a_whole_number",
        ),
        pytest.param(
            {"vertex_ai_embedding_model_name": 123},
            None,
            "Option 'vertex_ai_embedding_model_name' must be a string, got"
            " 123.",
            id="embedding_model_name_as_int",
        ),
    ],
)
@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_wrongly_typed_option_error(
    mock_get_spanner_client,
    mock_spanner_ids,
    mock_credentials,
    embedding_options,
    search_options,
    expected_error,
):
  """Test similarity_search rejects an option whose value has the wrong type."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options=embedding_options,
      credentials=mock_credentials,
      search_options=search_options,
  )
  assert result["status"] == "ERROR"
  assert expected_error in result["error_details"]


@pytest.mark.asyncio
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_numeric_string_options(
    mock_get_spanner_client, mock_spanner_ids, mock_credentials
):
  """Test similarity_search accepts numeric options given as strings."""
  mock_spanner_client = MagicMock()
  mock_instance = MagicMock()
  mock_database = MagicMock()
  mock_snapshot = MagicMock()
  mock_embedding_result = MagicMock()
  mock_embedding_result.one.return_value = ([0.1, 0.2, 0.3],)
  mock_snapshot.execute_sql.side_effect = [
      mock_embedding_result,
      iter([("ann_result1",)]),
  ]
  mock_database.snapshot.return_value.__enter__.return_value = mock_snapshot
  mock_database.database_dialect = DatabaseDialect.GOOGLE_STANDARD_SQL
  mock_instance.database.return_value = mock_database
  mock_spanner_client.instance.return_value = mock_instance
  mock_get_spanner_client.return_value = mock_spanner_client

  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={
          "spanner_googlesql_embedding_model_name": "test_model"
      },
      credentials=mock_credentials,
      search_options={
          "nearest_neighbors_algorithm": "APPROXIMATE_NEAREST_NEIGHBORS",
          "top_k": "10",
          "num_leaves_to_search": "500",
      },
  )
  assert result["status"] == "SUCCESS", result
  sql = mock_snapshot.execute_sql.call_args.args[0]
  assert "LIMIT 10" in sql
  assert '"num_leaves_to_search": 500' in sql


@pytest.mark.parametrize(
    ("option_key", "option_value", "expected_error"),
    [
        pytest.param(
            "spanner_googlesql_embedding_model_name",
            "",
            "Invalid SQL identifier",
            id="gsql_model_empty",
        ),
        pytest.param(
            "spanner_postgresql_vertex_ai_embedding_model_endpoint",
            "",
            "Invalid Vertex AI endpoint format",
            id="pg_endpoint_empty",
        ),
        pytest.param(
            "spanner_postgresql_vertex_ai_embedding_model_endpoint",
            "projects/test-project/locations/us-central1/publishers/other"
            "/models/text-embedding-005",
            "Invalid Vertex AI endpoint format",
            id="pg_endpoint_other_publisher",
        ),
        pytest.param(
            "spanner_postgresql_vertex_ai_embedding_model_endpoint",
            "projects/test-project/locations/us-central1/publishers/google"
            "/models/text-embedding-005\n",
            "Invalid Vertex AI endpoint format",
            id="pg_endpoint_trailing_newline",
        ),
        pytest.param(
            "spanner_postgresql_vertex_ai_embedding_model_endpoint",
            "projects/pr\u00f6ject/locations/us-central1/publishers/google"
            "/models/text-embedding-005",
            "Invalid Vertex AI endpoint format",
            id="pg_endpoint_non_ascii",
        ),
        pytest.param(
            "spanner_postgresql_vertex_ai_embedding_model_endpoint",
            "projects/test-project/locations/us-central1/publishers/google"
            "/models/..",
            "Invalid Vertex AI endpoint format",
            id="pg_endpoint_dot_dot_model",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "",
            "Invalid vertex_ai_embedding_model_name",
            id="vertex_model_empty",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "projects/other-project/locations/us-central1/publishers/google"
            "/models/text-embedding-005",
            "Invalid vertex_ai_embedding_model_name",
            id="vertex_model_resource_path",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "projects/other-project/locations/us-central1/endpoints/123",
            "Invalid vertex_ai_embedding_model_name",
            id="vertex_model_endpoint_path",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "other-publisher/text-embedding-005",
            "Invalid vertex_ai_embedding_model_name",
            id="vertex_model_other_publisher",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "text-embedding-005?alt=json",
            "Invalid vertex_ai_embedding_model_name",
            id="vertex_model_query_string",
        ),
        pytest.param(
            "vertex_ai_embedding_model_name",
            "text-embedding-005\n",
            "Invalid vertex_ai_embedding_model_name",
            id="vertex_model_trailing_newline",
        ),
    ],
)
@pytest.mark.asyncio
@mock.patch.object(utils, "embed_contents_async", autospec=True)
@mock.patch.object(client, "get_spanner_client")
async def test_similarity_search_rejects_unsafe_embedding_option(
    mock_get_spanner_client,
    mock_embed_contents_async,
    mock_spanner_ids,
    mock_credentials,
    option_key,
    option_value,
    expected_error,
):
  """Test similarity_search rejects an unsafe embedding option before any call."""
  result = await search_tool.similarity_search(
      project_id=mock_spanner_ids["project_id"],
      instance_id=mock_spanner_ids["instance_id"],
      database_id=mock_spanner_ids["database_id"],
      table_name=mock_spanner_ids["table_name"],
      query="test query",
      embedding_column_to_search="embedding_col",
      columns=["col1"],
      embedding_options={option_key: option_value},
      credentials=mock_credentials,
  )

  assert result["status"] == "ERROR"
  assert expected_error in result["error_details"]
  mock_get_spanner_client.assert_not_called()
  mock_embed_contents_async.assert_not_called()
