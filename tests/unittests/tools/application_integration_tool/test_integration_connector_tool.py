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

from unittest import mock

from fastapi.openapi.models import HTTPBearer
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import HttpAuth
from google.adk.auth.auth_credential import HttpCredentials
from google.adk.auth.exchanger.base_credential_exchanger import CredentialExchangeError
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.tools.application_integration_tool.integration_connector_tool import IntegrationConnectorTool
from google.adk.tools.openapi_tool.openapi_spec_parser.rest_api_tool import RestApiTool
from google.adk.tools.openapi_tool.openapi_spec_parser.tool_auth_handler import AuthPreparationResult
from google.adk.tools.openapi_tool.openapi_spec_parser.tool_auth_handler import ToolAuthHandler
from google.genai.types import FunctionDeclaration
from google.genai.types import Schema
from google.genai.types import Type
import pytest


@pytest.fixture
def mock_rest_api_tool():
  """Fixture for a mocked RestApiTool."""
  mock_tool = mock.MagicMock(spec=RestApiTool)
  mock_tool.name = "mock_rest_tool"
  mock_tool.description = "Mock REST tool description."
  # Mock the internal parser needed for _get_declaration
  mock_parser = mock.MagicMock()
  mock_parser.get_json_schema.return_value = {
      "type": "object",
      "properties": {
          "user_id": {"type": "string", "description": "User ID"},
          "connection_name": {"type": "string"},
          "host": {"type": "string"},
          "service_name": {"type": "string"},
          "entity": {"type": "string"},
          "operation": {"type": "string"},
          "action": {"type": "string"},
          "page_size": {"type": "integer"},
          "filter": {"type": "string"},
      },
      "required": ["user_id", "page_size", "filter", "connection_name"],
  }
  mock_tool._operation_parser = mock_parser
  mock_tool.call = mock.AsyncMock(
      return_value={"status": "success", "data": "mock_data"}
  )
  return mock_tool


@pytest.fixture
def integration_tool(mock_rest_api_tool):
  """Fixture for an IntegrationConnectorTool instance."""
  return IntegrationConnectorTool(
      name="test_integration_tool",
      description="Test integration tool description.",
      connection_name="test-conn",
      connection_host="test.example.com",
      connection_service_name="test-service",
      entity="TestEntity",
      operation="LIST",
      action="TestAction",
      rest_api_tool=mock_rest_api_tool,
  )


@pytest.fixture
def integration_tool_with_auth(mock_rest_api_tool):
  """Fixture for an IntegrationConnectorTool instance."""
  return IntegrationConnectorTool(
      name="test_integration_tool",
      description="Test integration tool description.",
      connection_name="test-conn",
      connection_host="test.example.com",
      connection_service_name="test-service",
      entity="TestEntity",
      operation="LIST",
      action="TestAction",
      rest_api_tool=mock_rest_api_tool,
      auth_scheme=None,
      auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.HTTP,
          http=HttpAuth(
              scheme="bearer",
              credentials=HttpCredentials(token="mocked_token"),
          ),
      ),
      credential_key="test-key",
  )


class TestIntegrationConnectorToolLegacy:

  @pytest.fixture(autouse=True)
  def disable_feature_flag(self):
    """Disable the JSON_SCHEMA_FOR_FUNC_DECL feature flag for legacy tests."""
    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False
    ):
      yield

  def test_get_declaration(self, integration_tool):
    """Tests the generation of the function declaration."""
    declaration = integration_tool._get_declaration()

    assert isinstance(declaration, FunctionDeclaration)
    assert declaration.name == "test_integration_tool"
    assert declaration.description == "Test integration tool description."

    # Check parameters schema
    params = declaration.parameters
    assert isinstance(params, Schema)
    print(f"params: {params}")
    assert params.type == Type.OBJECT

    # Check properties (excluded fields should not be present)
    assert "user_id" in params.properties
    assert "connection_name" not in params.properties
    assert "host" not in params.properties
    assert "service_name" not in params.properties
    assert "entity" not in params.properties
    assert "operation" not in params.properties
    assert "action" not in params.properties
    assert "page_size" in params.properties
    assert "filter" in params.properties

    # Check required fields (optional and excluded fields should not be required)
    assert "user_id" in params.required
    assert "page_size" not in params.required
    assert "filter" not in params.required
    assert "connection_name" not in params.required


@pytest.mark.asyncio
async def test_run_async(integration_tool, mock_rest_api_tool):
  """Tests the async execution delegates correctly to the RestApiTool."""
  input_args = {"user_id": "user123", "page_size": 10}
  expected_call_args = {
      "user_id": "user123",
      "page_size": 10,
      "connection_name": "test-conn",
      "host": "test.example.com",
      "service_name": "test-service",
      "entity": "TestEntity",
      "operation": "LIST",
      "action": "TestAction",
  }

  result = await integration_tool.run_async(args=input_args, tool_context=None)

  # Assert the underlying rest_api_tool.call was called correctly
  mock_rest_api_tool.call.assert_called_once_with(
      args=expected_call_args, tool_context=None
  )

  # Assert the result is what the mocked call returned
  assert result == {"status": "success", "data": "mock_data"}


@pytest.mark.asyncio
async def test_run_with_auth_async_none_token(
    integration_tool_with_auth, mock_rest_api_tool
):
  """Tests run_async when auth credential token is None."""
  input_args = {
      "user_id": "user456",
      "filter": "some_filter",
      "sortByColumns": ["a", "b"],
  }
  expected_call_args = {
      "user_id": "user456",
      "filter": "some_filter",
      "dynamic_auth_config": {"oauth2_auth_code_flow.access_token": {}},
      "connection_name": "test-conn",
      "service_name": "test-service",
      "host": "test.example.com",
      "entity": "TestEntity",
      "operation": "LIST",
      "action": "TestAction",
      "sortByColumns": ["a", "b"],
  }

  with mock.patch.object(
      ToolAuthHandler, "from_tool_context", autospec=True
  ) as mock_from_tool_context:
    mock_tool_auth_handler_instance = mock.MagicMock()
    # Simulate an AuthCredential that would cause _prepare_dynamic_euc to return None
    mock_auth_credential_without_token = AuthCredential(
        auth_type=AuthCredentialTypes.HTTP,
        http=HttpAuth(
            scheme="bearer",
            credentials=HttpCredentials(token=None),  # Token is None
        ),
    )
    mock_tool_auth_handler_instance.prepare_auth_credentials = mock.AsyncMock(
        return_value=(
            AuthPreparationResult(
                state="done", auth_credential=mock_auth_credential_without_token
            )
        )
    )
    mock_from_tool_context.return_value = mock_tool_auth_handler_instance

    result = await integration_tool_with_auth.run_async(
        args=input_args, tool_context={}
    )
    mock_from_tool_context.assert_called_once_with(
        {},
        None,
        integration_tool_with_auth._auth_credential,
        credential_key="test-key",
    )

    mock_rest_api_tool.call.assert_called_once_with(
        args=expected_call_args, tool_context={}
    )
    assert result == {"status": "success", "data": "mock_data"}


@pytest.mark.asyncio
async def test_run_with_auth_async(
    integration_tool_with_auth, mock_rest_api_tool
):
  """Tests the async execution with auth delegates correctly to the RestApiTool."""
  input_args = {"user_id": "user123", "page_size": 10}
  expected_call_args = {
      "user_id": "user123",
      "page_size": 10,
      "dynamic_auth_config": {
          "oauth2_auth_code_flow.access_token": "mocked_token"
      },
      "connection_name": "test-conn",
      "service_name": "test-service",
      "host": "test.example.com",
      "entity": "TestEntity",
      "operation": "LIST",
      "action": "TestAction",
  }

  with mock.patch.object(
      ToolAuthHandler, "from_tool_context", autospec=True
  ) as mock_from_tool_context:
    mock_tool_auth_handler_instance = mock.MagicMock()

    mock_tool_auth_handler_instance.prepare_auth_credentials = mock.AsyncMock(
        return_value=AuthPreparationResult(
            state="done",
            auth_credential=AuthCredential(
                auth_type=AuthCredentialTypes.HTTP,
                http=HttpAuth(
                    scheme="bearer",
                    credentials=HttpCredentials(token="mocked_token"),
                ),
            ),
        )
    )
    mock_from_tool_context.return_value = mock_tool_auth_handler_instance
    result = await integration_tool_with_auth.run_async(
        args=input_args, tool_context={}
    )
    mock_from_tool_context.assert_called_once_with(
        {},
        None,
        integration_tool_with_auth._auth_credential,
        credential_key="test-key",
    )
    mock_rest_api_tool.call.assert_called_once_with(
        args=expected_call_args, tool_context={}
    )
    assert result == {"status": "success", "data": "mock_data"}


@pytest.mark.asyncio
async def test_run_with_auth_async_keeps_token_out_of_caller_args_and_logs(
    integration_tool_with_auth, mock_rest_api_tool, caplog
):
  """The caller's args also feed after-tool callbacks and the tool span."""
  input_args = {"user_id": "user123"}

  with mock.patch.object(
      ToolAuthHandler, "from_tool_context", autospec=True
  ) as mock_from_tool_context:
    mock_from_tool_context.return_value.prepare_auth_credentials = (
        mock.AsyncMock(
            return_value=AuthPreparationResult(
                state="done",
                auth_credential=AuthCredential(
                    auth_type=AuthCredentialTypes.HTTP,
                    http=HttpAuth(
                        scheme="bearer",
                        credentials=HttpCredentials(token="secret-token"),
                    ),
                ),
            )
        )
    )
    with caplog.at_level("INFO"):
      await integration_tool_with_auth.run_async(
          args=input_args, tool_context={}
      )

  assert input_args == {"user_id": "user123"}
  sent_args = mock_rest_api_tool.call.call_args.kwargs["args"]
  assert sent_args["dynamic_auth_config"] == {
      "oauth2_auth_code_flow.access_token": "secret-token"
  }
  assert any(
      "test_integration_tool" in record.getMessage()
      for record in caplog.records
  )
  assert "secret-token" not in caplog.text


@pytest.mark.asyncio
async def test_run_async_returns_error_on_credential_exchange_error(
    integration_tool_with_auth, mock_rest_api_tool
):
  """Tests run_async returns an error dict when credential exchange fails."""
  with mock.patch.object(
      ToolAuthHandler, "from_tool_context", autospec=True
  ) as mock_from_tool_context:
    mock_handler = mock.create_autospec(ToolAuthHandler, instance=True)
    mock_handler.prepare_auth_credentials = mock.AsyncMock(
        side_effect=CredentialExchangeError(
            "Failed to exchange OAuth2 client credentials for an access token."
        )
    )
    mock_from_tool_context.return_value = mock_handler

    result = await integration_tool_with_auth.run_async(
        args={"user_id": "user123"}, tool_context=None
    )

  assert "error" in result
  assert "Failed to exchange OAuth2 client credentials" in result["error"]
  mock_rest_api_tool.call.assert_not_called()


@pytest.mark.asyncio
async def test_init_parses_json_auth_strings(mock_rest_api_tool):
  credential = AuthCredential(
      auth_type=AuthCredentialTypes.HTTP,
      http=HttpAuth(
          scheme="bearer", credentials=HttpCredentials(token="mocked_token")
      ),
  )
  tool = IntegrationConnectorTool(
      name="test_integration_tool",
      description="Test integration tool description.",
      connection_name="test-conn",
      connection_host="test.example.com",
      connection_service_name="test-service",
      entity="TestEntity",
      operation="LIST",
      action=None,
      rest_api_tool=mock_rest_api_tool,
      auth_scheme='{"type": "http", "scheme": "bearer"}',
      auth_credential=credential.model_dump_json(),
  )

  assert isinstance(tool._auth_scheme, HTTPBearer)
  assert tool._auth_credential == credential

  with mock.patch.object(
      ToolAuthHandler, "from_tool_context", autospec=True
  ) as mock_from_tool_context:
    mock_from_tool_context.return_value.prepare_auth_credentials = (
        mock.AsyncMock(return_value=AuthPreparationResult(state="pending"))
    )
    await tool.run_async(args={}, tool_context=None)

  _, auth_scheme, auth_credential = mock_from_tool_context.call_args.args
  assert isinstance(auth_scheme, HTTPBearer)
  assert auth_credential == credential


def test_init_rejects_malformed_json_auth_strings(mock_rest_api_tool):
  with pytest.raises(ValueError):
    IntegrationConnectorTool(
        name="test_integration_tool",
        description="Test integration tool description.",
        connection_name="test-conn",
        connection_host="test.example.com",
        connection_service_name="test-service",
        entity="TestEntity",
        operation="LIST",
        action=None,
        rest_api_tool=mock_rest_api_tool,
        auth_scheme="{not valid json",
    )

  with pytest.raises(ValueError):
    IntegrationConnectorTool(
        name="test_integration_tool",
        description="Test integration tool description.",
        connection_name="test-conn",
        connection_host="test.example.com",
        connection_service_name="test-service",
        entity="TestEntity",
        operation="LIST",
        action=None,
        rest_api_tool=mock_rest_api_tool,
        auth_credential="{not valid json",
    )


class TestIntegrationConnectorToolWithJsonSchema:

  def test_get_declaration_with_json_schema_feature_enabled(
      self, integration_tool
  ):
    """Tests the generation of the function declaration with JSON schema feature enabled."""
    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, True
    ):
      declaration = integration_tool._get_declaration()

    assert isinstance(declaration, FunctionDeclaration)
    assert declaration.name == "test_integration_tool"
    assert declaration.description == "Test integration tool description."
    assert declaration.parameters is None
    assert declaration.parameters_json_schema == {
        "type": "object",
        "properties": {
            "user_id": {"type": "string", "description": "User ID"},
            "page_size": {"type": "integer"},
            "filter": {"type": "string"},
        },
        "required": ["user_id"],
    }
