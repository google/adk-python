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
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.context import Context
from google.adk.auth import auth_handler
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_tool import AuthConfig
from google.adk.events.ui_widget import UiWidget
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types
from google.genai.types import Part
import pytest


@pytest.fixture
def mock_invocation_context():
  """Create a mock invocation context for testing."""
  mock_context = MagicMock()
  mock_context.invocation_id = "test-invocation-id"
  mock_context.agent.name = "test-agent-name"
  mock_context.session.state = {"key1": "value1", "key2": "value2"}
  mock_context.session.id = "test-session-id"
  mock_context.app_name = "test-app"
  mock_context.user_id = "test-user"
  mock_context.branch = "test-branch"
  mock_context.artifact_service = None
  mock_context.credential_service = None
  mock_context.memory_service = None
  mock_context.is_aborted = False
  return mock_context


def test_context_branch_returns_invocation_branch(mock_invocation_context):
  """Context.branch returns the branch from the underlying invocation context."""
  mock_invocation_context.branch = "test-branch"
  context = Context(invocation_context=mock_invocation_context)

  assert context.branch == "test-branch"


def test_context_is_aborted(mock_invocation_context):
  """Context.is_aborted delegates to invocation context."""
  mock_invocation_context.is_aborted = False
  context = Context(invocation_context=mock_invocation_context)
  assert context.is_aborted is False

  mock_invocation_context.is_aborted = True
  assert context.is_aborted is True


@pytest.mark.asyncio
async def test_context_is_aborted_with_real_invocation_context():
  """Context reflects underlying InvocationContext cancellation."""
  from google.adk.agents.base_agent import BaseAgent
  from google.adk.agents.invocation_context import InvocationContext
  from google.adk.sessions.base_session_service import BaseSessionService
  from google.adk.sessions.session import Session

  abort_signal = asyncio.Event()
  inv_ctx = InvocationContext(
      session_service=MagicMock(spec=BaseSessionService),
      agent=MagicMock(spec=BaseAgent),
      invocation_id="inv_1",
      session=Session(id="s1", app_name="test_app", user_id="test_user"),
  )
  inv_ctx._attach_abort_signal(abort_signal)
  context = Context(invocation_context=inv_ctx)
  assert context.is_aborted is False
  assert inv_ctx.is_aborted is False

  inv_ctx.abort()

  assert context.is_aborted is True
  assert inv_ctx.is_aborted is True
  assert abort_signal.is_set() is True


@pytest.fixture
def mock_artifact_service():
  """Create a mock artifact service for testing."""
  mock_service = AsyncMock()
  mock_service.list_artifact_keys.return_value = [
      "file1.txt",
      "file2.txt",
      "file3.txt",
  ]
  return mock_service


@pytest.fixture
def mock_auth_config(mocker):
  """Create a mock auth config for testing."""
  return mocker.create_autospec(AuthConfig, instance=True)


@pytest.fixture
def mock_auth_credential(mocker):
  """Create a mock auth credential for testing."""
  mock_credential = mocker.create_autospec(AuthCredential, instance=True)
  mock_credential.auth_type = AuthCredentialTypes.OAUTH2
  return mock_credential


class TestContextInitialization:
  """Test Context initialization."""

  def test_initialization_without_function_call_id(
      self, mock_invocation_context
  ):
    """Test Context initialization without function_call_id."""
    context = Context(mock_invocation_context)

    assert context._invocation_context == mock_invocation_context
    assert context._event_actions is not None
    assert context._state is not None
    assert context.function_call_id is None
    assert context.tool_confirmation is None

  def test_initialization_with_function_call_id(self, mock_invocation_context):
    """Test Context initialization with function_call_id."""
    context = Context(
        mock_invocation_context,
        function_call_id="test-function-call-id",
    )

    assert context.function_call_id == "test-function-call-id"
    assert context.tool_confirmation is None

  def test_initialization_with_tool_confirmation(self, mock_invocation_context):
    """Test Context initialization with tool_confirmation."""
    tool_confirmation = ToolConfirmation(
        hint="test hint", payload={"key": "value"}
    )
    context = Context(
        mock_invocation_context,
        function_call_id="test-function-call-id",
        tool_confirmation=tool_confirmation,
    )

    assert context.function_call_id == "test-function-call-id"
    assert context.tool_confirmation == tool_confirmation
    assert context.tool_confirmation.hint == "test hint"
    assert context.tool_confirmation.payload == {"key": "value"}

  def test_state_property(self, mock_invocation_context):
    """Test that state property returns mutable state."""
    context = Context(mock_invocation_context)

    assert context.state["key1"] == "value1"
    assert context.state["key2"] == "value2"

  def test_actions_property(self, mock_invocation_context):
    """Test that actions property returns event_actions."""
    context = Context(mock_invocation_context)

    assert context.actions is context._event_actions

  def test_actions_include_a_write_into_a_nested_state_dict(
      self, mock_invocation_context
  ):
    """The event built from actions carries the write to storage."""
    mock_invocation_context.session.state = {"cfg": {"a": 1}}
    context = Context(mock_invocation_context)

    context.state["cfg"]["b"] = 2

    assert context.actions.state_delta == {"cfg": {"a": 1, "b": 2}}

  def test_custom_metadata_property(self, mock_invocation_context):
    """Test that custom_metadata property delegates to invocation context."""
    mock_invocation_context._custom_metadata = {"key": "value"}
    context = Context(mock_invocation_context)
    assert context.custom_metadata == {"key": "value"}


class TestContextListArtifacts:
  """Test the list_artifacts method in Context."""

  async def test_list_artifacts_returns_artifact_keys(
      self, mock_invocation_context, mock_artifact_service
  ):
    """Test that list_artifacts returns the artifact keys from the service."""
    mock_invocation_context.artifact_service = mock_artifact_service
    context = Context(mock_invocation_context)

    result = await context.list_artifacts()

    assert result == ["file1.txt", "file2.txt", "file3.txt"]
    mock_artifact_service.list_artifact_keys.assert_called_once_with(
        app_name="test-app",
        user_id="test-user",
        session_id="test-session-id",
    )

  async def test_list_artifacts_raises_value_error_when_service_is_none(
      self, mock_invocation_context
  ):
    """Test that list_artifacts raises ValueError when no artifact service."""
    mock_invocation_context.artifact_service = None
    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError, match="Artifact service is not initialized."
    ):
      await context.list_artifacts()


class TestContextSaveLoadArtifact:
  """Test save_artifact and load_artifact methods in Context."""

  async def test_save_artifact(self, mock_invocation_context):
    """Test save_artifact method."""
    artifact_service = AsyncMock()
    artifact_service.save_artifact.return_value = 1
    mock_invocation_context.artifact_service = artifact_service

    context = Context(mock_invocation_context)
    test_artifact = Part.from_text(text="test content")

    version = await context.save_artifact("test_file.txt", test_artifact)

    artifact_service.save_artifact.assert_called_once_with(
        app_name="test-app",
        user_id="test-user",
        session_id="test-session-id",
        filename="test_file.txt",
        artifact=test_artifact,
        custom_metadata=None,
    )
    assert version == 1
    assert context.actions.artifact_delta["test_file.txt"] == 1

  async def test_load_artifact(self, mock_invocation_context):
    """Test load_artifact method."""
    artifact_service = AsyncMock()
    test_artifact = Part.from_text(text="test content")
    artifact_service.load_artifact.return_value = test_artifact
    mock_invocation_context.artifact_service = artifact_service

    context = Context(mock_invocation_context)

    result = await context.load_artifact("test_file.txt")

    artifact_service.load_artifact.assert_called_once_with(
        app_name="test-app",
        user_id="test-user",
        session_id="test-session-id",
        filename="test_file.txt",
        version=None,
    )
    assert result == test_artifact

  async def test_load_artifact_with_version(self, mock_invocation_context):
    """Test load_artifact method with specific version."""
    artifact_service = AsyncMock()
    test_artifact = Part.from_text(text="test content")
    artifact_service.load_artifact.return_value = test_artifact
    mock_invocation_context.artifact_service = artifact_service

    context = Context(mock_invocation_context)

    result = await context.load_artifact("test_file.txt", version=2)

    artifact_service.load_artifact.assert_called_once_with(
        app_name="test-app",
        user_id="test-user",
        session_id="test-session-id",
        filename="test_file.txt",
        version=2,
    )
    assert result == test_artifact


class TestContextCredentialMethods:
  """Test credential methods in Context."""

  async def test_save_credential_with_service(
      self, mock_invocation_context, mock_auth_config
  ):
    """Test save_credential when credential service is available."""
    credential_service = AsyncMock()
    mock_invocation_context.credential_service = credential_service

    context = Context(mock_invocation_context)
    await context.save_credential(mock_auth_config)

    credential_service.save_credential.assert_called_once_with(
        mock_auth_config, context
    )

  async def test_save_credential_no_service(
      self, mock_invocation_context, mock_auth_config
  ):
    """Test save_credential when credential service is not available."""
    mock_invocation_context.credential_service = None

    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError, match="Credential service is not initialized"
    ):
      await context.save_credential(mock_auth_config)

  async def test_load_credential_with_service(
      self, mock_invocation_context, mock_auth_config, mock_auth_credential
  ):
    """Test load_credential when credential service is available."""
    credential_service = AsyncMock()
    credential_service.load_credential.return_value = mock_auth_credential
    mock_invocation_context.credential_service = credential_service

    context = Context(mock_invocation_context)
    result = await context.load_credential(mock_auth_config)

    credential_service.load_credential.assert_called_once_with(
        mock_auth_config, context
    )
    assert result == mock_auth_credential

  async def test_load_credential_no_service(
      self, mock_invocation_context, mock_auth_config
  ):
    """Test load_credential when credential service is not available."""
    mock_invocation_context.credential_service = None

    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError, match="Credential service is not initialized"
    ):
      await context.load_credential(mock_auth_config)


class TestContextGetAuthResponse:
  """Test get_auth_response method in Context."""

  def test_get_auth_response(self, mock_invocation_context, mock_auth_config):
    """Test get_auth_response method."""
    context = Context(mock_invocation_context)

    with patch.object(
        auth_handler, "AuthHandler", autospec=True
    ) as mock_auth_handler:
      mock_handler_instance = mock_auth_handler.return_value
      mock_handler_instance.get_auth_response.return_value = "auth-response"

      result = context.get_auth_response(mock_auth_config)

      mock_auth_handler.assert_called_once_with(mock_auth_config)
      mock_handler_instance.get_auth_response.assert_called_once_with(
          context.state
      )
      assert result == "auth-response"


class TestContextRequestCredential:
  """Test request_credential method in Context."""

  def test_request_credential_with_function_call_id(
      self, mock_invocation_context, mock_auth_config
  ):
    """Test request_credential when function_call_id is set."""
    context = Context(
        mock_invocation_context,
        function_call_id="test-function-call-id",
    )

    with patch.object(
        auth_handler, "AuthHandler", autospec=True
    ) as mock_auth_handler:
      mock_handler_instance = mock_auth_handler.return_value
      mock_handler_instance.generate_auth_request.return_value = "auth-request"

      context.request_credential(mock_auth_config)

      mock_auth_handler.assert_called_once_with(mock_auth_config)
      mock_handler_instance.generate_auth_request.assert_called_once()
      assert (
          context.actions.requested_auth_configs["test-function-call-id"]
          == "auth-request"
      )

  def test_request_credential_without_function_call_id_raises(
      self, mock_invocation_context, mock_auth_config
  ):
    """Test request_credential raises ValueError when no function_call_id."""
    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError,
        match="request_credential requires function_call_id",
    ):
      context.request_credential(mock_auth_config)


class TestContextRequestConfirmation:
  """Test request_confirmation method in Context."""

  def test_request_confirmation_with_function_call_id(
      self, mock_invocation_context
  ):
    """Test request_confirmation when function_call_id is set."""
    context = Context(
        mock_invocation_context,
        function_call_id="test-function-call-id",
    )

    context.request_confirmation(
        hint="Please confirm", payload={"action": "delete"}
    )

    confirmation = context.actions.requested_tool_confirmations[
        "test-function-call-id"
    ]
    assert confirmation.hint == "Please confirm"
    assert confirmation.payload == {"action": "delete"}

  def test_request_confirmation_with_only_hint(self, mock_invocation_context):
    """Test request_confirmation with only hint provided."""
    context = Context(
        mock_invocation_context,
        function_call_id="test-function-call-id",
    )

    context.request_confirmation(hint="Confirm this action")

    confirmation = context.actions.requested_tool_confirmations[
        "test-function-call-id"
    ]
    assert confirmation.hint == "Confirm this action"
    assert confirmation.payload is None

  def test_request_confirmation_with_no_arguments(
      self, mock_invocation_context
  ):
    """Test request_confirmation when called with its default hint."""
    context = Context(
        mock_invocation_context,
        function_call_id="test-function-call-id",
    )

    context.request_confirmation()

    confirmation = context.actions.requested_tool_confirmations[
        "test-function-call-id"
    ]
    assert confirmation.hint == ""
    assert confirmation.payload is None

  def test_request_confirmation_without_function_call_id_raises(
      self, mock_invocation_context
  ):
    """Test request_confirmation raises ValueError when no function_call_id."""
    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError,
        match="request_confirmation requires function_call_id",
    ):
      context.request_confirmation()


class TestContextMemoryMethods:
  """Test memory methods in Context."""

  async def test_add_session_to_memory_success(self, mock_invocation_context):
    """Test that add_session_to_memory calls the memory service correctly."""
    memory_service = AsyncMock()
    mock_invocation_context.memory_service = memory_service

    context = Context(mock_invocation_context)
    await context.add_session_to_memory()

    memory_service.add_session_to_memory.assert_called_once_with(
        mock_invocation_context.session
    )

  async def test_add_session_to_memory_no_service_raises(
      self, mock_invocation_context
  ):
    """Test that add_session_to_memory raises ValueError when memory service is None."""
    mock_invocation_context.memory_service = None

    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError,
        match=(
            r"Cannot add session to memory: memory service is not available\."
        ),
    ):
      await context.add_session_to_memory()

  async def test_search_memory_success(self, mock_invocation_context, mocker):
    """Test that search_memory calls the memory service correctly."""
    memory_service = AsyncMock()
    mock_search_response = mocker.create_autospec(
        SearchMemoryResponse, instance=True
    )
    memory_service.search_memory.return_value = mock_search_response
    mock_invocation_context.memory_service = memory_service

    context = Context(mock_invocation_context)
    result = await context.search_memory("test query")

    memory_service.search_memory.assert_called_once_with(
        app_name="test-app",
        user_id="test-user",
        query="test query",
    )
    assert result == mock_search_response

  async def test_search_memory_no_service_raises(self, mock_invocation_context):
    """Test that search_memory raises ValueError when memory service is None."""
    mock_invocation_context.memory_service = None

    context = Context(mock_invocation_context)

    with pytest.raises(ValueError, match="Memory service is not available."):
      await context.search_memory("test query")

  async def test_add_events_to_memory_success(self, mock_invocation_context):
    """Test that add_events_to_memory calls the memory service correctly."""
    memory_service = AsyncMock()
    mock_invocation_context.memory_service = memory_service
    test_event = MagicMock()

    context = Context(mock_invocation_context)
    await context.add_events_to_memory(
        events=[test_event],
        custom_metadata={"ttl": "6000s"},
    )

    memory_service.add_events_to_memory.assert_called_once_with(
        app_name=mock_invocation_context.session.app_name,
        user_id=mock_invocation_context.session.user_id,
        session_id=mock_invocation_context.session.id,
        events=[test_event],
        custom_metadata={"ttl": "6000s"},
    )

  async def test_add_events_to_memory_no_service_raises(
      self, mock_invocation_context
  ):
    """Test that add_events_to_memory raises ValueError when no service."""
    mock_invocation_context.memory_service = None

    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError,
        match=r"Cannot add events to memory: memory service is not available\.",
    ):
      await context.add_events_to_memory(events=[MagicMock()])

  @pytest.mark.asyncio
  async def test_add_memory_forwards_metadata(self, mock_invocation_context):
    """Tests that add_memory forwards memories and metadata."""
    memory_service = AsyncMock()
    mock_invocation_context.memory_service = memory_service
    memories = [
        MemoryEntry(content=types.Content(parts=[types.Part(text="fact one")]))
    ]
    metadata = {"ttl": "6000s"}

    context = Context(mock_invocation_context)
    await context.add_memory(memories=memories, custom_metadata=metadata)

    memory_service.add_memory.assert_called_once_with(
        app_name=mock_invocation_context.session.app_name,
        user_id=mock_invocation_context.session.user_id,
        memories=memories,
        custom_metadata=metadata,
    )

  @pytest.mark.asyncio
  async def test_add_memory_accepts_memory_entries(
      self, mock_invocation_context
  ):
    """Tests that add_memory forwards MemoryEntry inputs unchanged."""
    memory_service = AsyncMock()
    mock_invocation_context.memory_service = memory_service
    memory_entry = MemoryEntry(
        content=types.Content(parts=[types.Part(text="fact one")])
    )

    context = Context(mock_invocation_context)
    await context.add_memory(memories=[memory_entry])

    memory_service.add_memory.assert_called_once_with(
        app_name=mock_invocation_context.session.app_name,
        user_id=mock_invocation_context.session.user_id,
        memories=[memory_entry],
        custom_metadata=None,
    )

  async def test_add_memory_no_service_raises(self, mock_invocation_context):
    """Test that add_memory raises ValueError when no service."""
    mock_invocation_context.memory_service = None

    context = Context(mock_invocation_context)

    with pytest.raises(
        ValueError,
        match=r"Cannot add memory: memory service is not available\.",
    ):
      await context.add_memory(
          memories=[
              MemoryEntry(
                  content=types.Content(parts=[types.Part(text="fact one")])
              )
          ]
      )

  async def test_delete_memory_success(self, mock_invocation_context):
    """Tests that delete_memory forwards the memory ID to the service."""
    memory_service = AsyncMock()
    mock_invocation_context.memory_service = memory_service

    context = Context(mock_invocation_context)
    await context.delete_memory(memory_id="mem-123")

    memory_service.delete_memory.assert_called_once_with(
        app_name=mock_invocation_context.app_name,
        user_id=mock_invocation_context.user_id,
        memory_id="mem-123",
    )

  async def test_delete_memory_no_service_raises(self, mock_invocation_context):
    """Tests that delete_memory raises ValueError when no service."""
    mock_invocation_context.memory_service = None

    context = Context(mock_invocation_context)
    with pytest.raises(
        ValueError,
        match=r"Cannot delete memory: memory service is not available\.",
    ):
      await context.delete_memory(memory_id="mem-123")

  async def test_delete_memory_accepts_none_default(
      self, mock_invocation_context
  ):
    """Tests that delete_memory defaults memory_id to None when omitted."""
    memory_service = AsyncMock()
    mock_invocation_context.memory_service = memory_service

    context = Context(mock_invocation_context)
    await context.delete_memory()

    memory_service.delete_memory.assert_called_once_with(
        app_name=mock_invocation_context.app_name,
        user_id=mock_invocation_context.user_id,
        memory_id=None,
    )


class TestContextAddUiWidget:
  """Test render_ui_widget method in Context."""

  def test_render_ui_widget(self, mock_invocation_context):
    """Test that render_ui_widget appends a widget to actions."""

    context = Context(mock_invocation_context)
    widget = UiWidget(
        id="w1",
        provider="mcp",
        payload={"resource_uri": "ui://test-app"},
    )

    context.render_ui_widget(widget)

    assert context.actions.render_ui_widgets is not None
    assert len(context.actions.render_ui_widgets) == 1
    assert context.actions.render_ui_widgets[0] is widget

  def test_render_ui_widget_multiple(self, mock_invocation_context):
    """Test that calling render_ui_widget twice yields two widgets."""

    context = Context(mock_invocation_context)
    w1 = UiWidget(
        id="w1",
        provider="mcp",
        payload={"resource_uri": "ui://app-1"},
    )
    w2 = UiWidget(
        id="w2",
        provider="mcp",
        payload={"resource_uri": "ui://app-2"},
    )

    context.render_ui_widget(w1)
    context.render_ui_widget(w2)

    assert len(context.actions.render_ui_widgets) == 2
    assert context.actions.render_ui_widgets[0] is w1
    assert context.actions.render_ui_widgets[1] is w2

  def test_render_ui_widget_duplicate(self, mock_invocation_context):
    """Test that duplicate widgets by id are not added."""

    context = Context(mock_invocation_context)
    w1 = UiWidget(
        id="w1",
        provider="mcp",
        payload={"resource_uri": "ui://app-1"},
    )
    w2 = UiWidget(
        id="w1",
        provider="mcp",
        payload={"resource_uri": "ui://app-1-mod"},
    )

    context.render_ui_widget(w1)

    with pytest.raises(
        ValueError,
        match=(
            f"UI widget with ID '{w1.id}' already exists in the current event"
            " actions."
        ),
    ):
      context.render_ui_widget(w2)

    assert len(context.actions.render_ui_widgets) == 1
    assert context.actions.render_ui_widgets[0] is w1


class TestDeriveScheduler:
  """Tests for _derive_scheduler helper."""

  def test_derive_scheduler_no_parent(self):
    from google.adk.agents.context import _derive_scheduler

    assert _derive_scheduler(None) is None

  def test_derive_scheduler_with_parent_having_scheduler(self):
    from google.adk.agents.context import _derive_scheduler

    mock_parent = MagicMock()
    mock_scheduler = MagicMock()
    mock_parent._workflow_scheduler = mock_scheduler

    assert _derive_scheduler(mock_parent) is mock_scheduler

  def test_derive_scheduler_with_parent_no_scheduler(self):
    from google.adk.agents.context import _derive_scheduler

    mock_parent = MagicMock()
    mock_parent._workflow_scheduler = None

    scheduler = _derive_scheduler(mock_parent)
    assert scheduler is None


class TestContextGetInvocationContext:
  """Test get_invocation_context method in Context."""

  def test_get_invocation_context_propagates_isolation_scope(
      self, mock_invocation_context
  ):
    """Test that get_invocation_context propagates isolation_scope to the copy."""
    context = Context(mock_invocation_context)
    context.isolation_scope = "test-isolation-scope"

    # Mock model_copy to return a mock copy
    mock_copy = MagicMock()
    mock_invocation_context.model_copy.return_value = mock_copy

    result = context.get_invocation_context()

    # Verify model_copy was called with correct update dict
    mock_invocation_context.model_copy.assert_called_once_with(
        update={
            "session": context.session,
            "isolation_scope": "test-isolation-scope",
        }
    )
    assert result is mock_copy

  def test_get_invocation_context_propagates_node_path_and_round_trips(
      self, mock_invocation_context
  ):
    """Test that get_invocation_context propagates node_path and Context inherits both from InvocationContext."""
    context = Context(mock_invocation_context, node_path="wf.step1")
    context.isolation_scope = "task:fc-1"

    mock_copy = MagicMock()
    mock_copy.isolation_scope = "task:fc-1"
    mock_copy.node_path = "wf.step1"
    mock_invocation_context.model_copy.return_value = mock_copy

    result = context.get_invocation_context()

    mock_invocation_context.model_copy.assert_called_once_with(
        update={
            "session": context.session,
            "isolation_scope": "task:fc-1",
            "node_path": "wf.step1",
        }
    )
    rehydrated = Context(result)
    assert rehydrated.isolation_scope == "task:fc-1"
    assert rehydrated.node_path == "wf.step1"

  @pytest.mark.asyncio
  async def test_tool_context_from_node_ic_nests_agent_tool_and_node_tool_children(
      self, mock_invocation_context
  ):
    """ToolContext built from a node's InvocationContext nests _SingleTurnAgentTool and NodeTool run_node children under the caller's node_path."""
    from google.adk.agents.llm_agent import LlmAgent
    from google.adk.tools._node_tool import NodeTool
    from google.adk.tools.agent_tool import _SingleTurnAgentTool
    from google.adk.tools.tool_context import ToolContext
    from google.adk.workflow._base_node import BaseNode
    from pydantic import BaseModel

    caller_ctx = Context(mock_invocation_context, node_path="wf@1/caller@1")
    mock_copy = MagicMock()
    mock_copy.node_path = "wf@1/caller@1"
    mock_copy.isolation_scope = None
    mock_copy.branch = None
    mock_copy.invocation_id = "inv-1"
    mock_copy.session = mock_invocation_context.session
    mock_copy._enqueue_event = AsyncMock()
    mock_copy.model_copy.return_value = mock_copy
    mock_invocation_context.model_copy.return_value = mock_copy

    node_ic = caller_ctx.get_invocation_context()
    tool_ctx = ToolContext(
        invocation_context=node_ic,
        function_call_id="fc-tool-1",
    )
    assert tool_ctx.node_path == "wf@1/caller@1"

    captured_paths: list[str] = []

    class ChildNode(BaseNode):

      async def _run_impl(self, *, ctx: Context, node_input: object):
        captured_paths.append(ctx.node_path)
        yield "node_out"

    class ChildInput(BaseModel):
      request: str

    child_node = ChildNode(name="tool_node", input_schema=ChildInput)
    node_tool = NodeTool(node=child_node, name="tool_node")
    await node_tool.run_async(
        args={"request": "hello"},
        tool_context=tool_ctx,
    )

    sub_agent = LlmAgent(name="sub_agent", model="gemini-2.5-flash")

    async def fake_agent_run_impl(*, ctx: Context, node_input: object):
      captured_paths.append(ctx.node_path)
      yield "agent_out"

    object.__setattr__(sub_agent, "_run_impl", fake_agent_run_impl)
    agent_tool = _SingleTurnAgentTool(sub_agent)
    await agent_tool.run_async(
        args={"request": "hello"},
        tool_context=tool_ctx,
    )

    # NodeTool keys its child run by function_call_id so repeated calls of the
    # same tool get distinct node paths.
    assert captured_paths == [
        "wf@1/caller@1/tool_node@fc-tool-1",
        "wf@1/caller@1/sub_agent@1",
    ]


@pytest.mark.asyncio
async def test_context_run_node_delegates_to_dynamic_node_executor(
    mock_invocation_context, mocker
):
  """Context.run_node delegates execution to _dynamic_node_scheduler.run_node_internal."""
  from google.adk.workflow import _dynamic_node_scheduler

  mock_run_internal = mocker.patch.object(
      _dynamic_node_scheduler,
      "run_node_internal",
      return_value="executor_output",
  )
  mock_node = MagicMock()
  ctx = Context(mock_invocation_context)

  result = await ctx.run_node(mock_node, node_input="test_input")

  assert result == "executor_output"
  mock_run_internal.assert_called_once()
  args, kwargs = mock_run_internal.call_args
  assert args[0] is ctx
  assert args[1] is mock_node
  assert kwargs.get("node_input") == "test_input"


class TestContextOutput:
  """Test Context.output property validation."""

  def test_set_output_without_interrupts(self, mock_invocation_context):
    """Setting output succeeds when no interrupts are pending."""
    ctx = Context(mock_invocation_context)

    ctx.output = {"status": "done"}

    assert ctx.output == {"status": "done"}

  def test_set_output_twice_raises_value_error(self, mock_invocation_context):
    """Setting output a second time raises ValueError and keeps original."""
    ctx = Context(mock_invocation_context)
    ctx.output = "first"

    with pytest.raises(ValueError, match="already set"):
      ctx.output = "second"

    assert ctx.output == "first"

  def test_set_output_with_interrupt_ids_raises_value_error(
      self, mock_invocation_context
  ):
    """Setting output while interrupt_ids is non-empty raises ValueError."""
    ctx = Context(mock_invocation_context)
    ctx._interrupt_ids.add("human_review")

    with pytest.raises(ValueError, match="mutually exclusive"):
      ctx.output = {"status": "done"}

    assert ctx.output is None
