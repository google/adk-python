# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import json
import os
import pickle
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.invocation_context import InvocationContext
from google.adk.code_executors.agent_engine_sandbox_code_executor import AgentEngineSandboxCodeExecutor
from google.adk.code_executors.code_execution_utils import CodeExecutionInput
from google.adk.code_executors.code_execution_utils import File
from google.adk.sessions.session import Session
import pytest


@pytest.fixture
def mock_invocation_context() -> InvocationContext:
  """Fixture for a mock InvocationContext."""
  mock = MagicMock(spec=InvocationContext)
  mock.invocation_id = "test-invocation-123"
  session = MagicMock(spec=Session)
  mock.session = session
  session.state = {}

  return mock


class TestAgentEngineSandboxCodeExecutor:
  """Unit tests for the AgentEngineSandboxCodeExecutor."""

  def test_init_with_sandbox_overrides(self):
    """Tests that class attributes can be overridden at instantiation."""
    with pytest.warns(
        UserWarning, match="Using a static sandbox_resource_name"
    ):
      executor = AgentEngineSandboxCodeExecutor(
          sandbox_resource_name="projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789",
      )
    assert executor.sandbox_resource_name == (
        "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    )

  def test_init_with_sandbox_overrides_throws_error(self):
    """Tests that class attributes can be overridden at instantiation."""
    with pytest.raises(ValueError):
      AgentEngineSandboxCodeExecutor(
          sandbox_resource_name="projects/123/locations/us-central1/reasoningEngines/456/sandboxes/789",
      )

  def test_init_with_agent_engine_overrides_throws_error(self):
    """Tests that class attributes can be overridden at instantiation."""
    with pytest.raises(ValueError):
      AgentEngineSandboxCodeExecutor(
          agent_engine_resource_name=(
              "projects/123/locations/us-central1/reason/456"
          ),
      )

  @patch("agentplatform.Client")
  def test_execute_code_success(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    # Setup Mocks
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    mock_response = MagicMock()
    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps(
        {"msg_out": "hello world", "msg_err": ""}
    ).encode("utf-8")
    mock_json_output.metadata = None

    mock_file_output = MagicMock()
    mock_file_output.mime_type = "text/plain"
    mock_file_output.data = b"file content"
    mock_file_output.metadata = MagicMock()
    mock_file_output.metadata.attributes = {"file_name": b"file.txt"}

    mock_png_file_output = MagicMock()
    mock_png_file_output.mime_type = "image/png"
    sample_png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
    mock_png_file_output.data = sample_png_bytes
    mock_png_file_output.metadata = MagicMock()
    mock_png_file_output.metadata.attributes = {"file_name": b"file.png"}

    mock_response.outputs = [
        mock_json_output,
        mock_file_output,
        mock_png_file_output,
    ]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    # Execute
    executor = AgentEngineSandboxCodeExecutor(
        sandbox_resource_name="projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    )
    code_input = CodeExecutionInput(code='print("hello world")')
    result = executor.execute_code(mock_invocation_context, code_input)

    # Assert
    assert result.stdout == "hello world"
    assert not result.stderr
    assert result.output_files[0].mime_type == "text/plain"
    assert result.output_files[0].content == b"file content"

    assert result.output_files[0].name == "file.txt"
    assert result.output_files[1].mime_type == "image/png"
    assert result.output_files[1].name == "file.png"
    assert result.output_files[1].content == sample_png_bytes
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name="projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789",
        input_data={"code": 'print("hello world")'},
    )

  @patch("agentplatform.Client")
  def test_execute_code_sends_input_files_with_content_key(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    """Input files must be sent under the 'content' key the SDK expects."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    mock_response = MagicMock()
    mock_response.outputs = []
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    executor = AgentEngineSandboxCodeExecutor(
        sandbox_resource_name="projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    )
    code_input = CodeExecutionInput(
        code='print("hi")',
        input_files=[
            File(name="data.csv", content="a,b,c", mime_type="text/csv")
        ],
    )
    executor.execute_code(mock_invocation_context, code_input)

    _, call_kwargs = mock_api_client.sandboxes.execute_code.call_args
    sent_files = call_kwargs["input_data"]["files"]
    assert sent_files == [
        {"name": "data.csv", "content": "a,b,c", "mime_type": "text/csv"}
    ]

  @patch("agentplatform.Client")
  def test_execute_code_rejects_agentplatform_before_2_2(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    """Test execute_code raises ImportError on a pre-2.2 agentplatform."""
    mock_agentplatform_client.return_value = MagicMock(spec=["agent_engines"])
    executor = AgentEngineSandboxCodeExecutor(
        sandbox_resource_name="projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    )

    with pytest.raises(ImportError, match="has no runtimes, sandboxes"):
      executor.execute_code(
          mock_invocation_context, CodeExecutionInput(code='print("hi")')
      )

  @patch("agentplatform.Client")
  def test_execute_code_recreates_sandbox_when_get_returns_none(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    # Setup Mocks
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    # Existing sandbox name stored in session, but get() will return None
    existing_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/old"
    mock_invocation_context.session.state = {
        "sandbox_name": existing_sandbox_name
    }

    # Mock get to return None (simulating missing/expired sandbox)
    mock_api_client.sandboxes.get.return_value = None

    # Mock create operation to return a new sandbox resource name
    operation_mock = MagicMock()
    created_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    operation_mock.response.name = created_sandbox_name
    mock_api_client.sandboxes.create.return_value = operation_mock

    # Mock execute_code response
    mock_response = MagicMock()
    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps(
        {"msg_out": "recreated sandbox run", "msg_err": ""}
    ).encode("utf-8")
    mock_json_output.metadata = None
    mock_response.outputs = [mock_json_output]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    # Execute using agent_engine_resource_name so a sandbox can be created
    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/123/locations/us-central1/reasoningEngines/456"
        )
    )
    code_input = CodeExecutionInput(code='print("hello world")')
    result = executor.execute_code(mock_invocation_context, code_input)

    # Assert get was called for the existing sandbox
    mock_api_client.sandboxes.get.assert_called_once_with(
        name=existing_sandbox_name
    )

    # Assert create was called and session updated with new sandbox
    mock_api_client.sandboxes.create.assert_called_once()
    assert (
        mock_invocation_context.session.state["sandbox_name"]
        == created_sandbox_name
    )

    # Assert execute_code used the created sandbox name
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=created_sandbox_name,
        input_data={"code": 'print("hello world")'},
    )

  @patch("agentplatform.Client")
  def test_execute_code_recreates_sandbox_when_get_raises_client_error(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    # Setup Mocks
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    # Existing sandbox name stored in session
    existing_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/old"
    mock_invocation_context.session.state = {
        "sandbox_name": existing_sandbox_name
    }

    # Mock get to raise ClientError with code 404
    from google.genai.errors import ClientError

    mock_api_client.sandboxes.get.side_effect = ClientError(
        code=404, response_json={"message": "Not Found"}
    )

    # Mock create operation to return a new sandbox resource name
    operation_mock = MagicMock()
    created_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    operation_mock.response.name = created_sandbox_name
    mock_api_client.sandboxes.create.return_value = operation_mock

    # Mock execute_code response
    mock_response = MagicMock()
    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps(
        {"msg_out": "recreated sandbox run", "msg_err": ""}
    ).encode("utf-8")
    mock_json_output.metadata = None
    mock_response.outputs = [mock_json_output]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    # Execute using agent_engine_resource_name so a sandbox can be created
    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/123/locations/us-central1/reasoningEngines/456"
        )
    )
    code_input = CodeExecutionInput(code='print("hello world")')
    result = executor.execute_code(mock_invocation_context, code_input)

    # Assert get was called for the existing sandbox
    mock_api_client.sandboxes.get.assert_called_once_with(
        name=existing_sandbox_name
    )

    # Assert create was called and session updated with new sandbox
    mock_api_client.sandboxes.create.assert_called_once()
    assert (
        mock_invocation_context.session.state["sandbox_name"]
        == created_sandbox_name
    )

    # Assert execute_code used the created sandbox name
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=created_sandbox_name,
        input_data={"code": 'print("hello world")'},
    )

  @patch("agentplatform.Client")
  def test_execute_code_creates_sandbox_if_missing(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    # Setup Mocks
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    # Mock create operation to return a sandbox resource name
    operation_mock = MagicMock()
    created_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    operation_mock.response.name = created_sandbox_name
    mock_api_client.sandboxes.create.return_value = operation_mock

    # Mock execute_code response
    mock_response = MagicMock()
    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps(
        {"stdout": "created sandbox run", "stderr": ""}
    ).encode("utf-8")
    mock_json_output.metadata = None
    mock_response.outputs = [mock_json_output]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    # Ensure session.state behaves like a dict for storing sandbox_name
    mock_invocation_context.session.state = {}

    # Execute using agent_engine_resource_name so a sandbox will be created
    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/123/locations/us-central1/reasoningEngines/456"
        ),
        sandbox_resource_name=None,
    )
    code_input = CodeExecutionInput(code='print("hello world")')
    result = executor.execute_code(mock_invocation_context, code_input)

    # Assert sandbox creation was called and session state updated
    mock_api_client.sandboxes.create.assert_called_once()
    create_call_kwargs = mock_api_client.sandboxes.create.call_args.kwargs
    assert create_call_kwargs["name"] == (
        "projects/123/locations/us-central1/reasoningEngines/456"
    )
    assert (
        mock_invocation_context.session.state["sandbox_name"]
        == created_sandbox_name
    )
    assert (
        mock_invocation_context.session.state["_code_execution_context"][
            "sandbox_name"
        ]
        == created_sandbox_name
    )

    # Assert execute_code used the created sandbox name
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=created_sandbox_name,
        input_data={"code": 'print("hello world")'},
    )

  @patch("agentplatform.Client")
  def test_execute_code_sends_correct_field_names_for_input_files(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    """Input files are sent with 'content' and 'mime_type' keys (not 'contents'/'mimeType')."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    mock_response = MagicMock()
    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps({"msg_out": "", "msg_err": ""}).encode(
        "utf-8"
    )
    mock_json_output.metadata = None
    mock_response.outputs = [mock_json_output]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    executor = AgentEngineSandboxCodeExecutor(
        sandbox_resource_name="projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    )
    code_input = CodeExecutionInput(
        code="import pandas as pd; df = pd.read_csv('data.csv')",
        input_files=[
            File(
                name="data.csv", content=b"col1,col2\n1,2", mime_type="text/csv"
            )
        ],
    )

    executor.execute_code(mock_invocation_context, code_input)

    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name="projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789",
        input_data={
            "code": "import pandas as pd; df = pd.read_csv('data.csv')",
            "files": [{
                "name": "data.csv",
                "content": b"col1,col2\n1,2",
                "mime_type": "text/csv",
            }],
        },
    )

  def test_init_with_agent_engine_resource_name(self):
    """Tests init when only agent_engine_resource_name is provided."""
    agent_engine_name = (
        "projects/123/locations/us-central1/reasoningEngines/456"
    )

    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=agent_engine_name
    )

    # Verify the engine name is set, and sandbox remains None.
    assert executor.agent_engine_resource_name == agent_engine_name
    assert executor.sandbox_resource_name is None
    assert executor._project_id == "123"
    assert executor._location == "us-central1"

  @patch("agentplatform.Client")
  @patch.dict(
      os.environ,
      {
          "GOOGLE_CLOUD_PROJECT": "test-project-456",
          "GOOGLE_CLOUD_LOCATION": "us-central1",
      },
  )
  def test_execute_code_with_auto_create_agent_engine(
      self, mock_agentplatform_client, mock_invocation_context
  ):
    """Tests that Agent Engine is created lazily in execute_code."""
    # Setup Mocks
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    # Mock Engine Creation
    mock_created_engine = MagicMock()
    mock_created_engine.api_resource.name = "projects/test-project-456/locations/us-central1/reasoningEngines/auto-created-ae-1"
    mock_api_client.runtimes.create.return_value = mock_created_engine

    # Mock create operation to return a sandbox resource name
    operation_mock = MagicMock()
    created_sandbox_name = "projects/test-project-456/locations/us-central1/reasoningEngines/auto-created-ae-1/sandboxEnvironments/789"
    operation_mock.response.name = created_sandbox_name
    mock_api_client.sandboxes.create.return_value = operation_mock

    # Mock execute_code response
    mock_response = MagicMock()
    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps(
        {"stdout": "created sandbox run", "stderr": ""}
    ).encode("utf-8")
    mock_json_output.metadata = None
    mock_response.outputs = [mock_json_output]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    # Execute
    executor = AgentEngineSandboxCodeExecutor()
    code_input = CodeExecutionInput(code='print("hello world")')
    executor.execute_code(mock_invocation_context, code_input)

    # Assert
    mock_api_client.runtimes.create.assert_called_once()
    assert (
        executor.agent_engine_resource_name
        == "projects/test-project-456/locations/us-central1/reasoningEngines/auto-created-ae-1"
    )
    assert executor.sandbox_resource_name is None
    mock_api_client.sandboxes.create.assert_called_once()
    assert (
        mock_invocation_context.session.state["sandbox_name"]
        == created_sandbox_name
    )

  @patch("agentplatform.Client")
  @patch.dict(
      os.environ,
      {
          "GOOGLE_CLOUD_PROJECT": "test-project-456",
          "GOOGLE_CLOUD_LOCATION": "us-central1",
      },
  )
  def test_execute_code_auto_create_agent_engine_fails(
      self, mock_agentplatform_client, mock_invocation_context
  ):
    """Tests error handling when auto-creating Agent Engine fails."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    mock_api_client.runtimes.create.side_effect = Exception(
        "Failed to auto-create Agent Engine"
    )

    executor = AgentEngineSandboxCodeExecutor()
    code_input = CodeExecutionInput(code='print("hello world")')

    with pytest.raises(Exception, match="Failed to auto-create Agent Engine"):
      executor.execute_code(mock_invocation_context, code_input)

  @patch("agentplatform.Client")
  def test_execute_code_persists_sandbox_name_in_code_execution_context(
      self, mock_agentplatform_client, mock_invocation_context
  ):
    """Tests that execute_code persists sandbox_name into _code_execution_context for state_delta propagation."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    existing_sandbox_name = "projects/test-proj/locations/us-central1/reasoningEngines/123/sandboxEnvironments/sb-789"
    mock_sandbox = MagicMock()
    mock_sandbox.state = "STATE_RUNNING"
    mock_api_client.sandboxes.get.return_value = mock_sandbox

    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps({"stdout": "ok", "stderr": ""}).encode(
        "utf-8"
    )
    mock_json_output.metadata = None
    mock_response = MagicMock()
    mock_response.outputs = [mock_json_output]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

    mock_invocation_context.session.state = {
        "_code_execution_context": {"sandbox_name": existing_sandbox_name}
    }

    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/test-proj/locations/us-central1/reasoningEngines/123"
        )
    )
    code_input = CodeExecutionInput(code='print("hello")')
    executor.execute_code(mock_invocation_context, code_input)

    assert (
        mock_invocation_context.session.state["sandbox_name"]
        == existing_sandbox_name
    )
    assert (
        mock_invocation_context.session.state["_code_execution_context"][
            "sandbox_name"
        ]
        == existing_sandbox_name
    )
    mock_api_client.sandboxes.create.assert_not_called()

  def test_deepcopy(self):
    """Deepcopy gives the clone its own lock and preserves memo identity."""
    sandbox_res = "projects/test-proj/locations/us-central1/reasoningEngines/123/sandboxEnvironments/789"
    with pytest.warns(UserWarning):
      executor = AgentEngineSandboxCodeExecutor(
          sandbox_resource_name=sandbox_res
      )

    container = [executor, executor]
    cloned_container = copy.deepcopy(container)
    cloned = cloned_container[0]
    assert cloned is cloned_container[1]
    assert cloned.model_dump() == executor.model_dump()
    assert cloned._project_id == executor._project_id
    assert cloned._location == executor._location
    assert cloned._agent_engine_creation_lock is not None
    assert (
        cloned._agent_engine_creation_lock
        is not executor._agent_engine_creation_lock
    )

  def test_pickle_roundtrip(self):
    """Pickle roundtrip gives the unpickled instance its own lock."""
    sandbox_res = "projects/test-proj/locations/us-central1/reasoningEngines/123/sandboxEnvironments/789"
    with pytest.warns(UserWarning):
      executor = AgentEngineSandboxCodeExecutor(
          sandbox_resource_name=sandbox_res
      )

    pickled = pickle.dumps(executor)
    unpickled = pickle.loads(pickled)
    assert unpickled.model_dump() == executor.model_dump()
    assert unpickled._project_id == executor._project_id
    assert unpickled._location == executor._location
    assert unpickled._agent_engine_creation_lock is not None
    assert (
        unpickled._agent_engine_creation_lock
        is not executor._agent_engine_creation_lock
    )

  # --- Tests for session-supplied sandbox_name scope/owner binding. ---

  def _mock_context_with_real_session(
      self, app_name: str, user_id: str, state: dict
  ) -> InvocationContext:
    """Builds a context whose session is a real Session.

    A real Session is required so the executor can read string app_name/user_id
    for owner binding; the MagicMock(spec=Session) fixture would not.
    """
    context = MagicMock(spec=InvocationContext)
    context.invocation_id = "test-invocation-123"
    context.session = Session(
        app_name=app_name, user_id=user_id, id="session-1", state=state
    )
    return context

  def _mock_execute_code_response(self, mock_api_client) -> None:
    mock_json_output = MagicMock()
    mock_json_output.mime_type = "application/json"
    mock_json_output.data = json.dumps({"stdout": "ok", "stderr": ""}).encode(
        "utf-8"
    )
    mock_json_output.metadata = None
    mock_response = MagicMock()
    mock_response.outputs = [mock_json_output]
    mock_api_client.sandboxes.execute_code.return_value = mock_response

  @patch("agentplatform.Client")
  def test_reuses_session_sandbox_of_same_engine_and_owner(
      self, mock_agentplatform_client
  ):
    """A sandbox this executor created for this session is reused unchanged."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    engine = "projects/test-proj/locations/us-central1/reasoningEngines/123"
    own_sandbox = f"{engine}/sandboxEnvironments/789"
    context = self._mock_context_with_real_session(
        "acme-app", "alice", {"sandbox_name": own_sandbox}
    )

    mock_sandbox = MagicMock()
    mock_sandbox.state = "STATE_RUNNING"
    mock_sandbox.owner = "adk-app:acme-app;user:alice"
    mock_api_client.sandboxes.get.return_value = mock_sandbox
    self._mock_execute_code_response(mock_api_client)

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    executor.execute_code(context, CodeExecutionInput(code='print("hi")'))

    mock_api_client.sandboxes.get.assert_called_once_with(name=own_sandbox)
    mock_api_client.sandboxes.create.assert_not_called()
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=own_sandbox,
        input_data={"code": 'print("hi")'},
    )

  @patch("agentplatform.Client")
  def test_rejects_session_sandbox_of_a_different_engine(
      self, mock_agentplatform_client
  ):
    """A name pointing at another engine is dropped and a fresh sandbox made."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    engine = "projects/test-proj/locations/us-central1/reasoningEngines/123"
    foreign_sandbox = (
        "projects/victim-proj/locations/us-central1/"
        "reasoningEngines/456/sandboxEnvironments/789"
    )
    context = self._mock_context_with_real_session(
        "acme-app", "alice", {"sandbox_name": foreign_sandbox}
    )

    created = MagicMock()
    created.response.name = f"{engine}/sandboxEnvironments/999"
    mock_api_client.sandboxes.create.return_value = created
    self._mock_execute_code_response(mock_api_client)

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    executor.execute_code(context, CodeExecutionInput(code='print("hi")'))

    # The foreign name was never used to look up or execute a sandbox.
    mock_api_client.sandboxes.get.assert_not_called()
    mock_api_client.sandboxes.create.assert_called_once()
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=f"{engine}/sandboxEnvironments/999",
        input_data={"code": 'print("hi")'},
    )
    assert context.session.state["sandbox_name"] != foreign_sandbox

  @patch("agentplatform.Client")
  def test_rejects_sibling_sandbox_owned_by_another_user(
      self, mock_agentplatform_client
  ):
    """Same engine, different owner: the sibling sandbox is not reused."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    engine = "projects/test-proj/locations/us-central1/reasoningEngines/123"
    bob_sandbox = f"{engine}/sandboxEnvironments/555"
    context = self._mock_context_with_real_session(
        "acme-app", "alice", {"sandbox_name": bob_sandbox}
    )

    mock_sandbox = MagicMock()
    mock_sandbox.state = "STATE_RUNNING"
    mock_sandbox.owner = "adk-app:acme-app;user:bob"  # a different tenant
    mock_api_client.sandboxes.get.return_value = mock_sandbox

    created = MagicMock()
    created.response.name = f"{engine}/sandboxEnvironments/999"
    mock_api_client.sandboxes.create.return_value = created
    self._mock_execute_code_response(mock_api_client)

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    executor.execute_code(context, CodeExecutionInput(code='print("hi")'))

    mock_api_client.sandboxes.get.assert_called_once_with(name=bob_sandbox)
    mock_api_client.sandboxes.create.assert_called_once()
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=f"{engine}/sandboxEnvironments/999",
        input_data={"code": 'print("hi")'},
    )
    assert context.session.state["sandbox_name"] != bob_sandbox

  @patch("agentplatform.Client")
  def test_new_sandbox_is_created_with_session_owner(
      self, mock_agentplatform_client
  ):
    """A freshly created sandbox carries the session's app/user as owner."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    engine = "projects/test-proj/locations/us-central1/reasoningEngines/123"
    context = self._mock_context_with_real_session("acme-app", "alice", {})

    created = MagicMock()
    created.response.name = f"{engine}/sandboxEnvironments/999"
    mock_api_client.sandboxes.create.return_value = created
    self._mock_execute_code_response(mock_api_client)

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    executor.execute_code(context, CodeExecutionInput(code='print("hi")'))

    create_kwargs = mock_api_client.sandboxes.create.call_args.kwargs
    assert create_kwargs["name"] == engine
    assert create_kwargs["config"].owner == "adk-app:acme-app;user:alice"

  @patch("agentplatform.Client")
  def test_legacy_sandbox_without_owner_is_still_reusable(
      self, mock_agentplatform_client
  ):
    """A same-engine sandbox created before owner binding still reuses."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    engine = "projects/test-proj/locations/us-central1/reasoningEngines/123"
    legacy_sandbox = f"{engine}/sandboxEnvironments/42"
    context = self._mock_context_with_real_session(
        "acme-app", "alice", {"sandbox_name": legacy_sandbox}
    )

    mock_sandbox = MagicMock()
    mock_sandbox.state = "STATE_RUNNING"
    mock_sandbox.owner = None  # provisioned before owner binding existed
    mock_api_client.sandboxes.get.return_value = mock_sandbox
    self._mock_execute_code_response(mock_api_client)

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    executor.execute_code(context, CodeExecutionInput(code='print("hi")'))

    mock_api_client.sandboxes.create.assert_not_called()
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=legacy_sandbox,
        input_data={"code": 'print("hi")'},
    )
