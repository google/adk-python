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

import asyncio
from collections.abc import Iterator
import copy
import json
import os
import pickle
import threading
import time
import types
from typing import Any
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.invocation_context import InvocationContext
from google.adk.artifacts import InMemoryArtifactService
from google.adk.code_executors import agent_engine_sandbox_code_executor
from google.adk.code_executors.agent_engine_sandbox_code_executor import AgentEngineSandboxCodeExecutor
from google.adk.code_executors.code_execution_utils import CodeExecutionInput
from google.adk.code_executors.code_execution_utils import File
from google.adk.platform.thread import create_thread
from google.adk.sessions import InMemorySessionService
from google.adk.sessions.session import Session
from google.genai.types import Part
import pytest


def _make_invocation_context(
    app_name: str = "test-app",
    user_id: str = "test-user",
    session_id: str = "test-session",
    state: dict[str, Any] | None = None,
) -> InvocationContext:
  """Builds a mock InvocationContext with a real Session."""
  mock = MagicMock(spec=InvocationContext)
  mock.invocation_id = "test-invocation-123"
  mock.session = Session(
      id=session_id,
      app_name=app_name,
      user_id=user_id,
      state={} if state is None else state,
  )
  return mock


def _make_execute_response(stdout: str = "ok") -> types.SimpleNamespace:
  """Builds a fake execute_code response with JSON stdout."""
  json_output = types.SimpleNamespace(
      mime_type="application/json",
      data=json.dumps({"msg_out": stdout, "msg_err": ""}).encode("utf-8"),
      metadata=None,
  )
  return types.SimpleNamespace(outputs=[json_output])


def _make_create_operation(sandbox_name: str) -> types.SimpleNamespace:
  """Builds a fake sandboxes.create() operation response."""
  return types.SimpleNamespace(
      response=types.SimpleNamespace(name=sandbox_name)
  )


@pytest.fixture
def mock_invocation_context() -> InvocationContext:
  """Fixture for a mock InvocationContext."""
  return _make_invocation_context()


_ENGINE = "projects/123/locations/us-central1/reasoningEngines/456"


@pytest.fixture
def sandbox_api() -> Iterator[MagicMock]:
  with patch("agentplatform.Client") as client:
    api = client.return_value.sandboxes
    api.create.side_effect = [
        _make_create_operation(f"{_ENGINE}/sandboxEnvironments/{i}")
        for i in range(1, 5)
    ]
    api.get.return_value = types.SimpleNamespace(state="STATE_RUNNING")
    api.execute_code.return_value = _make_execute_response()
    yield api


@pytest.fixture
def context() -> InvocationContext:
  return InvocationContext(
      invocation_id="test",
      session=Session(app_name="app", user_id="alice", id="one"),
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
  )


def _save(context: InvocationContext, name: str, part: Part) -> None:
  assert context.artifact_service is not None
  asyncio.run(
      context.artifact_service.save_artifact(
          app_name=context.session.app_name,
          user_id=context.session.user_id,
          session_id=context.session.id,
          filename=name,
          artifact=part,
      )
  )


def test_loads_latest_artifacts_once_per_sandbox(
    context: InvocationContext, sandbox_api: MagicMock
) -> None:
  """A replacement sees new bytes and a second session gets its own files."""
  executor = AgentEngineSandboxCodeExecutor(
      agent_engine_resource_name=_ENGINE,
      artifact_refs=["sales.csv", "user:lookup.bin"],
  )
  request = CodeExecutionInput(
      code="read_files()", input_files=[File(name="extra.txt", content=b"x")]
  )
  _save(context, "sales.csv", Part.from_bytes(data=b"v1", mime_type="text/csv"))
  _save(
      context,
      "user:lookup.bin",
      Part.from_bytes(data=b"\xff\x00", mime_type="application/octet-stream"),
  )
  executor.execute_code(context, request)
  _save(context, "sales.csv", Part.from_bytes(data=b"v2", mime_type="text/csv"))
  executor.execute_code(context, request)
  sandbox_api.get.return_value = None
  executor.execute_code(context, request)
  other = context.model_copy(
      update={"session": Session(app_name="app", user_id="alice", id="two")}
  )
  _save(other, "sales.csv", Part.from_bytes(data=b"v3", mime_type="text/csv"))
  executor.execute_code(other, request)

  first, reused, replaced, second = [
      call.kwargs["input_data"]["files"]
      for call in sandbox_api.execute_code.call_args_list
  ]
  assert first == [
      {"name": "extra.txt", "content": b"x", "mime_type": "text/plain"},
      {"name": "sales.csv", "content": b"v1", "mimeType": "text/csv"},
      {
          "name": "lookup.bin",
          "content": b"\xff\x00",
          "mimeType": "application/octet-stream",
      },
  ]
  assert reused == first[:1]
  assert replaced[1]["content"] == b"v2"
  assert second[1]["content"] == b"v3"
  assert second[2] == first[2]
  assert len(request.input_files) == 1


def test_artifact_errors_prevent_sandbox_creation(
    context: InvocationContext, sandbox_api: MagicMock
) -> None:
  executor = AgentEngineSandboxCodeExecutor(
      agent_engine_resource_name=_ENGINE, artifact_refs=["data.csv"]
  )
  request = CodeExecutionInput(code="1")
  with pytest.raises(ValueError, match="artifact service"):
    executor.execute_code(
        context.model_copy(update={"artifact_service": None}), request
    )
  with pytest.raises(FileNotFoundError, match="data.csv"):
    executor.execute_code(context, request)
  _save(context, "data.csv", Part.from_text(text="text"))
  with pytest.raises(ValueError, match="inline bytes"):
    executor.execute_code(context, request)
  request.input_files.append(File(name="data.csv", content=b"other"))
  with pytest.raises(ValueError, match="overwrite"):
    executor.execute_code(context, request)
  sandbox_api.create.assert_not_called()
  sandbox_api.execute_code.assert_not_called()


@pytest.mark.parametrize(
    "refs",
    [["../file"], ["user:"], ["a/b"], ["gs://bucket/key"], ["a", "user:a"]],
)
def test_rejects_invalid_artifact_names(refs: list[str]) -> None:
  with pytest.raises(ValueError):
    AgentEngineSandboxCodeExecutor(artifact_refs=refs)


def test_static_sandbox_cannot_receive_session_artifacts() -> None:
  with pytest.raises(ValueError, match="per-session"):
    AgentEngineSandboxCodeExecutor(
        sandbox_resource_name=f"{_ENGINE}/sandboxEnvironments/1",
        artifact_refs=["data.csv"],
    )


def test_failed_upload_is_retried(
    context: InvocationContext, sandbox_api: MagicMock
) -> None:
  executor = AgentEngineSandboxCodeExecutor(
      agent_engine_resource_name=_ENGINE, artifact_refs=["empty.csv"]
  )
  _save(context, "empty.csv", Part.from_bytes(data=b"", mime_type="text/csv"))
  request = CodeExecutionInput(code="1")
  sandbox_api.execute_code.side_effect = [
      RuntimeError("upload"),
      _make_execute_response(),
  ]
  with pytest.raises(RuntimeError, match="upload"):
    executor.execute_code(context, request)
  assert executor.execute_code(context, request).stdout == "ok"
  assert (
      sandbox_api.execute_code.call_args.kwargs["input_data"]["files"][0][
          "content"
      ]
      == b""
  )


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
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    existing_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/111"
    created_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    mock_api_client.sandboxes.create.side_effect = [
        _make_create_operation(existing_sandbox_name),
        _make_create_operation(created_sandbox_name),
    ]
    mock_api_client.sandboxes.get.return_value = None
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response("recreated sandbox run")
    )

    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/123/locations/us-central1/reasoningEngines/456"
        )
    )
    code_input = CodeExecutionInput(code='print("hello world")')
    executor.execute_code(mock_invocation_context, code_input)
    result = executor.execute_code(mock_invocation_context, code_input)

    assert result.stdout == "recreated sandbox run"
    mock_api_client.sandboxes.get.assert_called_once_with(
        name=existing_sandbox_name
    )
    assert mock_api_client.sandboxes.create.call_count == 2
    assert "sandbox_name" not in mock_invocation_context.session.state
    assert mock_api_client.sandboxes.execute_code.call_args.kwargs == {
        "name": created_sandbox_name,
        "input_data": {"code": 'print("hello world")'},
    }

  @patch("agentplatform.Client")
  def test_execute_code_recreates_sandbox_when_get_raises_client_error(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    existing_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/111"
    created_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    mock_api_client.sandboxes.create.side_effect = [
        _make_create_operation(existing_sandbox_name),
        _make_create_operation(created_sandbox_name),
    ]

    from google.genai.errors import ClientError

    mock_api_client.sandboxes.get.side_effect = ClientError(
        code=404, response_json={"message": "Not Found"}
    )
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response("recreated sandbox run")
    )

    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/123/locations/us-central1/reasoningEngines/456"
        )
    )
    code_input = CodeExecutionInput(code='print("hello world")')
    executor.execute_code(mock_invocation_context, code_input)
    result = executor.execute_code(mock_invocation_context, code_input)

    assert result.stdout == "recreated sandbox run"
    mock_api_client.sandboxes.get.assert_called_once_with(
        name=existing_sandbox_name
    )
    assert mock_api_client.sandboxes.create.call_count == 2
    assert "sandbox_name" not in mock_invocation_context.session.state
    assert mock_api_client.sandboxes.execute_code.call_args.kwargs == {
        "name": created_sandbox_name,
        "input_data": {"code": 'print("hello world")'},
    }

  @patch("agentplatform.Client")
  def test_execute_code_creates_sandbox_if_missing(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
  ):
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    created_sandbox_name = "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    mock_api_client.sandboxes.create.return_value = _make_create_operation(
        created_sandbox_name
    )
    mock_api_client.sandboxes.get.return_value = types.SimpleNamespace(
        state="STATE_RUNNING"
    )
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response("created sandbox run")
    )

    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/123/locations/us-central1/reasoningEngines/456"
        ),
        sandbox_resource_name=None,
    )
    code_input = CodeExecutionInput(code='print("hello world")')
    executor.execute_code(mock_invocation_context, code_input)
    executor.execute_code(mock_invocation_context, code_input)

    mock_api_client.sandboxes.create.assert_called_once()
    create_call_kwargs = mock_api_client.sandboxes.create.call_args.kwargs
    assert create_call_kwargs["name"] == (
        "projects/123/locations/us-central1/reasoningEngines/456"
    )
    mock_api_client.sandboxes.get.assert_called_once_with(
        name=created_sandbox_name
    )
    assert not mock_invocation_context.session.state
    assert mock_api_client.sandboxes.execute_code.call_count == 2
    assert mock_api_client.sandboxes.execute_code.call_args.kwargs == {
        "name": created_sandbox_name,
        "input_data": {"code": 'print("hello world")'},
    }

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
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client

    mock_created_engine = MagicMock()
    mock_created_engine.api_resource.name = "projects/test-project-456/locations/us-central1/reasoningEngines/auto-created-ae-1"
    mock_api_client.runtimes.create.return_value = mock_created_engine

    operation_mock = MagicMock()
    created_sandbox_name = "projects/test-project-456/locations/us-central1/reasoningEngines/auto-created-ae-1/sandboxEnvironments/789"
    operation_mock.response.name = created_sandbox_name
    mock_api_client.sandboxes.create.return_value = operation_mock
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response("created sandbox run")
    )

    executor = AgentEngineSandboxCodeExecutor()
    code_input = CodeExecutionInput(code='print("hello world")')
    executor.execute_code(mock_invocation_context, code_input)

    mock_api_client.runtimes.create.assert_called_once()
    assert (
        executor.agent_engine_resource_name
        == "projects/test-project-456/locations/us-central1/reasoningEngines/auto-created-ae-1"
    )
    assert executor.sandbox_resource_name is None
    mock_api_client.sandboxes.create.assert_called_once()
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=created_sandbox_name,
        input_data={"code": 'print("hello world")'},
    )
    assert "sandbox_name" not in mock_invocation_context.session.state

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

  @pytest.mark.parametrize(
      "state",
      [
          {
              "sandbox_name": (
                  "projects/test-proj/locations/us-central1/"
                  "reasoningEngines/123/sandboxEnvironments/111"
              )
          },
          {
              "_code_execution_context": {
                  "sandbox_name": (
                      "projects/test-proj/locations/us-central1/"
                      "reasoningEngines/123/sandboxEnvironments/111"
                  )
              }
          },
      ],
  )
  @patch("agentplatform.Client")
  def test_execute_code_ignores_sandbox_name_in_session_state(
      self, mock_agentplatform_client, state
  ):
    """execute_code does not attach to a sandbox named in session state."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    created_sandbox_name = (
        "projects/test-proj/locations/us-central1/"
        "reasoningEngines/123/sandboxEnvironments/789"
    )
    mock_api_client.sandboxes.create.return_value = _make_create_operation(
        created_sandbox_name
    )
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response()
    )

    context = _make_invocation_context(state=copy.deepcopy(state))
    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=(
            "projects/test-proj/locations/us-central1/reasoningEngines/123"
        )
    )

    executor.execute_code(context, CodeExecutionInput(code='print("hello")'))

    mock_api_client.sandboxes.get.assert_not_called()
    mock_api_client.sandboxes.create.assert_called_once()
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=created_sandbox_name,
        input_data={"code": 'print("hello")'},
    )
    assert context.session.state == state

  @patch("agentplatform.Client")
  def test_execute_code_isolates_sandboxes_across_sessions(
      self, mock_agentplatform_client
  ):
    """Sessions differing in app_name, user_id, or session_id get distinct sandboxes."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    engine = "projects/123/locations/us-central1/reasoningEngines/456"
    sb_1 = f"{engine}/sandboxEnvironments/1"
    sb_2 = f"{engine}/sandboxEnvironments/2"
    sb_3 = f"{engine}/sandboxEnvironments/3"
    sb_4 = f"{engine}/sandboxEnvironments/4"
    mock_api_client.sandboxes.create.side_effect = [
        _make_create_operation(sb_1),
        _make_create_operation(sb_2),
        _make_create_operation(sb_3),
        _make_create_operation(sb_4),
    ]
    mock_api_client.sandboxes.get.return_value = types.SimpleNamespace(
        state="STATE_RUNNING"
    )
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response()
    )

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    code_input = CodeExecutionInput(code="1 + 1")
    ctx_a = _make_invocation_context(
        app_name="app-1", user_id="user-1", session_id="sess-1"
    )
    ctx_diff_user = _make_invocation_context(
        app_name="app-1", user_id="user-2", session_id="sess-1"
    )
    ctx_diff_app = _make_invocation_context(
        app_name="app-2", user_id="user-1", session_id="sess-1"
    )
    ctx_diff_sess = _make_invocation_context(
        app_name="app-1", user_id="user-1", session_id="sess-2"
    )

    executor.execute_code(ctx_a, code_input)
    executor.execute_code(ctx_diff_user, code_input)
    executor.execute_code(ctx_diff_app, code_input)
    executor.execute_code(ctx_diff_sess, code_input)
    executor.execute_code(ctx_a, code_input)

    assert mock_api_client.sandboxes.create.call_count == 4
    executed_names = [
        call.kwargs["name"]
        for call in mock_api_client.sandboxes.execute_code.call_args_list
    ]
    assert executed_names == [sb_1, sb_2, sb_3, sb_4, sb_1]

  @pytest.mark.parametrize(
      ("engine", "foreign_sandbox"),
      [
          (
              "projects/123/locations/us-central1/reasoningEngines/456",
              "projects/123/locations/us-central1/reasoningEngines/999/sandboxEnvironments/1",
          ),
          (
              "projects/123/locations/us-central1/reasoningEngines/456",
              "projects/999/locations/us-central1/reasoningEngines/456/sandboxEnvironments/1",
          ),
          (
              "projects/my-project-id/locations/us-central1/reasoningEngines/456",
              "projects/999999/locations/us-central1/reasoningEngines/456/sandboxEnvironments/1",
          ),
          (
              "projects/123/locations/us-central1/reasoningEngines/456",
              "projects/123/locations/europe-west1/reasoningEngines/456/sandboxEnvironments/1",
          ),
          (
              "projects/123/locations/us-central1/reasoningEngines/456",
              "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/1/../../999/sandboxEnvironments/2",
          ),
          (
              "projects/123/locations/us-central1/reasoningEngines/456",
              "projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/non-numeric",
          ),
      ],
  )
  @patch("agentplatform.Client")
  def test_execute_code_rejects_binding_outside_agent_engine(
      self,
      mock_agentplatform_client,
      mock_invocation_context,
      engine,
      foreign_sandbox,
  ):
    """A remembered sandbox outside self.agent_engine_resource_name is not reused."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    created_sandbox_name = f"{engine}/sandboxEnvironments/789"
    mock_api_client.sandboxes.create.return_value = _make_create_operation(
        created_sandbox_name
    )
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response()
    )

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    session = mock_invocation_context.session
    session_key = (session.app_name, session.user_id, session.id)
    executor._sandboxes_by_session[session_key] = foreign_sandbox

    executor.execute_code(mock_invocation_context, CodeExecutionInput(code="1"))

    mock_api_client.sandboxes.get.assert_not_called()
    mock_api_client.sandboxes.create.assert_called_once()
    mock_api_client.sandboxes.execute_code.assert_called_once_with(
        name=created_sandbox_name,
        input_data={"code": "1"},
    )
    assert executor._sandboxes_by_session[session_key] == created_sandbox_name

  @patch("agentplatform.Client")
  def test_execute_code_reuses_sandbox_with_canonical_project_number(
      self, mock_agentplatform_client, mock_invocation_context
  ):
    """A project-ID engine normalizes and reuses a numeric-project create response."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    engine = "projects/my-project-id/locations/us-central1/reasoningEngines/456"
    canonical_sandbox = "projects/987654321/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789"
    expected_sandbox = f"{engine}/sandboxEnvironments/789"
    mock_api_client.sandboxes.create.return_value = _make_create_operation(
        canonical_sandbox
    )
    mock_api_client.sandboxes.get.return_value = types.SimpleNamespace(
        state="STATE_RUNNING"
    )
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response()
    )

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    code_input = CodeExecutionInput(code="1")
    executor.execute_code(mock_invocation_context, code_input)
    executor.execute_code(mock_invocation_context, code_input)

    mock_api_client.sandboxes.create.assert_called_once()
    mock_api_client.sandboxes.get.assert_called_once_with(name=expected_sandbox)
    executed_names = [
        call.kwargs["name"]
        for call in mock_api_client.sandboxes.execute_code.call_args_list
    ]
    assert executed_names == [expected_sandbox, expected_sandbox]

  @pytest.mark.parametrize("with_artifacts", [False, True])
  @patch("agentplatform.Client")
  def test_execute_code_serializes_concurrent_sandbox_creation_for_same_session(
      self,
      mock_agentplatform_client: MagicMock,
      with_artifacts: bool,
      context: InvocationContext,
  ) -> None:
    """Concurrent execute_code calls for one session create only one sandbox."""
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    engine = "projects/123/locations/us-central1/reasoningEngines/456"
    sb_1 = f"{engine}/sandboxEnvironments/1"
    entered_create = threading.Event()
    release_create = threading.Event()
    create_count = 0

    def slow_create(**kwargs: Any) -> types.SimpleNamespace:
      del kwargs
      nonlocal create_count
      create_count += 1
      if not with_artifacts:
        entered_create.set()
        assert release_create.wait(timeout=5)
      return _make_create_operation(sb_1)

    def execute(**kwargs: Any) -> types.SimpleNamespace:
      if kwargs["input_data"].get("files"):
        entered_create.set()
        assert release_create.wait(timeout=5)
      return _make_execute_response()

    mock_api_client.sandboxes.create.side_effect = slow_create
    mock_api_client.sandboxes.get.return_value = types.SimpleNamespace(
        state="STATE_RUNNING"
    )
    mock_api_client.sandboxes.execute_code.side_effect = execute
    if with_artifacts:
      _save(
          context,
          "file.txt",
          Part.from_bytes(data=b"x", mime_type="text/plain"),
      )
    executor = AgentEngineSandboxCodeExecutor(
        agent_engine_resource_name=engine,
        artifact_refs=["file.txt"] if with_artifacts else [],
    )
    ctx_1 = context
    ctx_2 = context.model_copy()
    errors: list[BaseException] = []

    def run(ctx: InvocationContext) -> None:
      try:
        executor.execute_code(ctx, CodeExecutionInput(code="1"))
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    t1 = create_thread(run, ctx_1)
    t2 = create_thread(run, ctx_2)
    t1.start()
    try:
      assert entered_create.wait(timeout=5)
      t2.start()
      deadline = time.monotonic() + 5
      while time.monotonic() < deadline:
        with executor._sandbox_lock:
          if any(
              waiters >= 2 for _, waiters in executor._session_locks.values()
          ):
            break
        time.sleep(0.005)
      else:
        pytest.fail("second thread did not queue on session lock")
    finally:
      release_create.set()
      t1.join(timeout=5)
      if t2.is_alive():
        t2.join(timeout=5)

    assert not errors
    assert create_count == 1
    assert not executor._session_locks
    executed_names = [
        call.kwargs["name"]
        for call in mock_api_client.sandboxes.execute_code.call_args_list
    ]
    assert executed_names == [sb_1, sb_1]
    first, second = mock_api_client.sandboxes.execute_code.call_args_list
    assert ("files" in first.kwargs["input_data"]) == with_artifacts
    assert "files" not in second.kwargs["input_data"]

  @patch("agentplatform.Client")
  def test_execute_code_evicts_least_recently_used_session_binding(
      self, mock_agentplatform_client, monkeypatch
  ):
    """Remembered session bindings stay bounded and evict the oldest unused session."""
    monkeypatch.setattr(
        agent_engine_sandbox_code_executor, "_MAX_REMEMBERED_SESSIONS", 2
    )
    mock_api_client = MagicMock()
    mock_agentplatform_client.return_value = mock_api_client
    engine = "projects/123/locations/us-central1/reasoningEngines/456"
    sb_1 = f"{engine}/sandboxEnvironments/1"
    sb_2 = f"{engine}/sandboxEnvironments/2"
    sb_3 = f"{engine}/sandboxEnvironments/3"
    mock_api_client.sandboxes.create.side_effect = [
        _make_create_operation(sb_1),
        _make_create_operation(sb_2),
        _make_create_operation(sb_3),
    ]
    mock_api_client.sandboxes.get.return_value = types.SimpleNamespace(
        state="STATE_RUNNING"
    )
    mock_api_client.sandboxes.execute_code.return_value = (
        _make_execute_response()
    )

    executor = AgentEngineSandboxCodeExecutor(agent_engine_resource_name=engine)
    code_input = CodeExecutionInput(code="1")
    ctx_1 = _make_invocation_context(session_id="s1")
    ctx_2 = _make_invocation_context(session_id="s2")
    ctx_3 = _make_invocation_context(session_id="s3")

    executor.execute_code(ctx_1, code_input)
    executor.execute_code(ctx_2, code_input)
    executor.execute_code(ctx_1, code_input)
    executor.execute_code(ctx_3, code_input)

    assert list(executor._sandboxes_by_session.keys()) == [
        ("test-app", "test-user", "s1"),
        ("test-app", "test-user", "s3"),
    ]

  def test_deepcopy(self):
    """Deepcopy gives the clone fresh locks, empty session bindings, and memo identity."""
    sandbox_res = "projects/test-proj/locations/us-central1/reasoningEngines/123/sandboxEnvironments/789"
    with pytest.warns(UserWarning):
      executor = AgentEngineSandboxCodeExecutor(
          sandbox_resource_name=sandbox_res
      )
    executor._sandboxes_by_session[("app", "user", "sess")] = sandbox_res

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
    assert cloned._sandbox_lock is not executor._sandbox_lock
    assert cloned._session_locks is not executor._session_locks
    assert not cloned._session_locks
    assert not cloned._sandboxes_by_session
    assert executor._sandboxes_by_session == {
        ("app", "user", "sess"): sandbox_res
    }

  def test_pickle_roundtrip(self):
    """Pickle roundtrip gives the unpickled instance fresh locks and empty bindings."""
    sandbox_res = "projects/test-proj/locations/us-central1/reasoningEngines/123/sandboxEnvironments/789"
    with pytest.warns(UserWarning):
      executor = AgentEngineSandboxCodeExecutor(
          sandbox_resource_name=sandbox_res
      )
    executor._sandboxes_by_session[("app", "user", "sess")] = sandbox_res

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
    assert unpickled._sandbox_lock is not executor._sandbox_lock
    assert unpickled._session_locks is not executor._session_locks
    assert not unpickled._session_locks
    assert not unpickled._sandboxes_by_session
