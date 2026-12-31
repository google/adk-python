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
from contextlib import aclosing
import importlib
import logging
import operator
from pathlib import Path
import sys
import textwrap
from typing import Any
from typing import AsyncGenerator
from unittest import mock
from unittest.mock import AsyncMock
from unittest.mock import create_autospec
from unittest.mock import patch

from fastapi.openapi.models import APIKey
from fastapi.openapi.models import APIKeyIn
from google.adk import runners
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm.task._finish_task_tool import FINISH_TASK_ERROR_RESULT
from google.adk.agents.llm.task._finish_task_tool import FINISH_TASK_SUCCESS_RESULT
from google.adk.agents.llm.task._finish_task_tool import FINISH_TASK_TOOL_NAME
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.agents.run_config import RunConfig
from google.adk.apps.app import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.app import ResumabilityConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_tool import AuthConfig
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.errors import SessionPersistenceError
from google.adk.errors import StaleSessionError
from google.adk.errors.session_not_found_error import SessionNotFoundError
from google.adk.events._internal_metadata import INTERNAL_METADATA_PREFIX
from google.adk.events._internal_metadata import RESTORED_EVENT_KEY
from google.adk.events.event import Event
from google.adk.events.event import EventActions
from google.adk.events.event import NodeInfo
from google.adk.events.event import TOOL_DISPLAY_NAMES_METADATA_KEY
from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.tools.tool_context import ToolContext
from google.adk.workflow import BaseNode
from google.adk.workflow import node
from google.adk.workflow import RetryConfig
from google.adk.workflow import START
from google.adk.workflow._workflow import Workflow
from google.genai import types
from opentelemetry import trace
import pytest

from . import _invariants
from . import testing_utils

TEST_APP_ID = "test_app"
TEST_USER_ID = "test_user"
TEST_SESSION_ID = "test_session"


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_message", [None, False, True])
@pytest.mark.parametrize(
    "root_kind,scenario",
    [
        (root, scenario)
        for root in ("sequential", "parallel", "loop", "llm", "node")
        for scenario in (
            "new",
            "non_resumable",
            "modified",
            "short_circuit",
            "resume",
            "resume_delta",
            "resume_message",
            "duplicate",
        )
        if root not in ("llm", "node") or scenario != "resume_message"
    ],
)
async def test_run_async_yields_persisted_user_event(
    root_kind: str,
    yield_message: bool | None,
    scenario: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Only newly appended user events are yielded, with their persisted ID."""
  from google.adk.agents import LoopAgent
  from google.adk.agents import SequentialAgent

  class EchoNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          author=self.name,
          content=types.ModelContent(parts=[types.Part(text="reply")]),
      )

  child = LlmAgent(
      name="child", model=testing_utils.MockModel.create(responses=["reply"])
  )
  root: BaseNode
  if root_kind == "llm":
    root = child
  elif root_kind == "node":
    root = EchoNode(name="echo")
  else:
    root_type = {
        "sequential": SequentialAgent,
        "parallel": ParallelAgent,
        "loop": LoopAgent,
    }[root_kind]
    options = {"max_iterations": 1} if root_kind == "loop" else {}
    root = root_type(name="root", sub_agents=[child], **options)
  service = InMemorySessionService()
  plugin = BasePlugin(name="probe")
  runner = Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=root,
          plugins=[plugin],
          resumability_config=ResumabilityConfig(
              is_resumable=scenario != "non_resumable"
          ),
      ),
      session_service=service,
  )
  session = await service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  message: types.Content | None = types.UserContent(
      parts=[types.Part(text="hello")]
  )
  if scenario == "modified":
    monkeypatch.setattr(
        plugin,
        "on_user_message_callback",
        AsyncMock(
            return_value=types.UserContent(parts=[types.Part(text="modified")])
        ),
    )
  if scenario == "short_circuit":
    monkeypatch.setattr(
        plugin,
        "before_run_callback",
        AsyncMock(
            return_value=types.ModelContent(parts=[types.Part(text="early")])
        ),
    )
  invocation_id = None
  state_delta: dict[str, Any] | None = {"key": "value"}
  if scenario in ("resume", "resume_delta", "resume_message", "duplicate"):
    invocation_id = "inv_resume"
    await service.append_event(
        session,
        Event(author="user", invocation_id=invocation_id, content=message),
    )
    if scenario == "resume_message":
      await service.append_event(
          session,
          Event(
              author="child",
              invocation_id=invocation_id,
              content=types.ModelContent(
                  parts=[
                      types.Part(
                          function_call=types.FunctionCall(
                              name="tool", id="call", args={}
                          )
                      )
                  ]
              ),
          ),
      )
      message = types.UserContent(
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name="tool", id="call", response={"ok": True}
                  )
              )
          ]
      )
    elif scenario != "duplicate":
      message = None
    if scenario in ("resume", "duplicate"):
      state_delta = None
  before_count = len(session.events)
  run_options: dict[str, Any] = (
      {} if yield_message is None else {"yield_user_message": yield_message}
  )

  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          invocation_id=invocation_id,
          new_message=message,
          state_delta=state_delta,
          **run_options,
      )
  ]

  saved = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  assert saved is not None
  appended = [e for e in saved.events[before_count:] if e.author == "user"]
  user_events = [e for e in events if e.author == "user"]
  assert len(appended) == (0 if scenario in ("resume", "duplicate") else 1)
  assert user_events == (appended if yield_message else [])
  if user_events:
    assert events[0] == appended[0]
    assert events[0].id == appended[0].id
    assert events[0].invocation_id == appended[0].invocation_id
    assert events[0].actions.state_delta == state_delta
    if scenario == "modified":
      assert events[0].content is not None
      assert events[0].content.parts is not None
      assert events[0].content.parts[0].text == "modified"
  # The user event, when yielded, comes first and is followed by the
  # agent's (or the short-circuiting before_run callback's) events.
  assert events[len(user_events) :]
  assert all(e.author != "user" for e in events[len(user_events) :])
  await runner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_message", [False, True])
@pytest.mark.parametrize("root_kind", ["sequential", "parallel", "loop"])
@pytest.mark.parametrize("scenario", ["resume_only", "resume_delta"])
async def test_run_async_resume_of_finished_invocation_yields_stored_events(
    root_kind: str, yield_message: bool, scenario: str
) -> None:
  """Resuming a finished invocation runs nothing; stored events still yield."""
  from google.adk.agents import LoopAgent
  from google.adk.agents import SequentialAgent

  model = testing_utils.MockModel.create(responses=["reply", "unexpected"])
  child = LlmAgent(name="child", model=model)
  root_type = {
      "sequential": SequentialAgent,
      "parallel": ParallelAgent,
      "loop": LoopAgent,
  }[root_kind]
  options = {"max_iterations": 1} if root_kind == "loop" else {}
  service = InMemorySessionService()
  runner = Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=root_type(name="root", sub_agents=[child], **options),
          resumability_config=ResumabilityConfig(is_resumable=True),
      ),
      session_service=service,
  )
  session = await service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )
  first_run = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          new_message=types.UserContent(parts=[types.Part(text="hello")]),
      )
  ]
  invocation_id = first_run[-1].invocation_id
  saved = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  assert saved is not None
  before_count = len(saved.events)
  responses_used = model.response_index
  state_delta = {"key": "value"} if scenario == "resume_delta" else None

  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          invocation_id=invocation_id,
          state_delta=state_delta,
          yield_user_message=yield_message,
      )
  ]

  saved = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  assert saved is not None
  appended = saved.events[before_count:]
  assert model.response_index == responses_used
  if scenario == "resume_delta":
    assert len(appended) == 1
    assert appended[0].author == "user"
    assert appended[0].content is None
    assert appended[0].actions.state_delta == state_delta
  else:
    assert not appended
  assert events == (appended if yield_message else [])
  assert [e.id for e in events] == (
      [e.id for e in appended] if yield_message else []
  )
  await runner.close()


class MockAgent(BaseAgent):
  """Mock agent for unit testing."""

  def __init__(
      self,
      name: str,
      parent_agent: BaseAgent | None = None,
  ):
    super().__init__(name=name, sub_agents=[])
    # BaseAgent doesn't have disallow_transfer_to_parent field
    # This is intentional as we want to test non-LLM agents
    if parent_agent:
      self.parent_agent = parent_agent

  async def _run_async_impl(
      self, invocation_context: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        invocation_id=invocation_context.invocation_id,
        author=self.name,
        content=types.Content(
            role="model", parts=[types.Part(text="Test response")]
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_kind,failure,resume",
    [
        (root, failure, resume)
        for root in ("sequential", "parallel", "loop", "llm", "node")
        for failure, resume in (
            ("message", False),
            ("append", False),
            ("execution", False),
            ("message", True),
            ("append", True),
            ("execution", True),
            ("state_append", True),
        )
    ],
)
async def test_run_async_notifies_setup_error_once(
    root_kind: str, failure: str, resume: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Setup and execution errors preserve their identity and notify once."""
  from google.adk.agents import LoopAgent
  from google.adk.agents import SequentialAgent

  class EchoNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          author=self.name,
          content=types.ModelContent(parts=[types.Part(text="reply")]),
      )

  child = LlmAgent(
      name="child", model=testing_utils.MockModel.create(responses=["reply"])
  )
  root: BaseNode
  if root_kind == "llm":
    root = child
  elif root_kind == "node":
    root = EchoNode(name="echo")
  else:
    root_type = {
        "sequential": SequentialAgent,
        "parallel": ParallelAgent,
        "loop": LoopAgent,
    }[root_kind]
    options = {"max_iterations": 1} if root_kind == "loop" else {}
    root = root_type(name="root", sub_agents=[child], **options)
  service = InMemorySessionService()
  plugin = BasePlugin(name="probe")
  runner = Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=root,
          plugins=[plugin],
          resumability_config=ResumabilityConfig(is_resumable=resume),
      ),
      session_service=service,
  )
  session = await service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  error = ValueError("setup failed")
  error_hook = AsyncMock(return_value=None)
  after_hook = AsyncMock(return_value=None)
  monkeypatch.setattr(plugin, "on_run_error_callback", error_hook)
  monkeypatch.setattr(plugin, "after_run_callback", after_hook)
  if failure == "message":
    monkeypatch.setattr(
        plugin, "on_user_message_callback", AsyncMock(side_effect=error)
    )
  elif failure == "execution":
    monkeypatch.setattr(
        plugin, "on_event_callback", AsyncMock(side_effect=error)
    )
  else:
    monkeypatch.setattr(service, "append_event", AsyncMock(side_effect=error))
  invocation_id = "inv_resume" if resume else None
  if invocation_id:
    # Bypass the failing append mock while seeding the previous invocation.
    await InMemorySessionService.append_event(
        service,
        session,
        Event(
            author="user",
            invocation_id=invocation_id,
            content=types.UserContent(parts=[types.Part(text="original")]),
        ),
    )
  if invocation_id and failure != "state_append":
    await InMemorySessionService.append_event(
        service,
        session,
        Event(
            author="child",
            invocation_id=invocation_id,
            content=types.ModelContent(
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name="tool", id="call", args={}
                        )
                    )
                ]
            ),
        ),
    )
  message: types.Content | None = types.UserContent(
      parts=[types.Part(text="hello")]
  )
  if invocation_id:
    message = types.UserContent(
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    name="tool", id="call", response={"ok": True}
                )
            )
        ]
    )
  if failure == "state_append":
    message = None

  with pytest.raises((ValueError, RuntimeError)) as caught:
    async for _ in runner.run_async(
        user_id=TEST_USER_ID,
        session_id=session.id,
        invocation_id=invocation_id,
        new_message=message,
        state_delta={"key": "value"},
    ):
      pass

  if failure in ("message", "execution"):
    assert caught.value.__cause__ is error
  else:
    assert caught.value is error
  error_hook.assert_awaited_once_with(
      invocation_context=mock.ANY, error=caught.value
  )
  after_hook.assert_not_awaited()
  await runner.close()


class MockLiveAgent(BaseAgent):
  """Mock live agent for unit testing."""

  def __init__(self, name: str):
    super().__init__(name=name, sub_agents=[])

  async def _run_live_impl(
      self, invocation_context: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        invocation_id=invocation_context.invocation_id,
        author=self.name,
        content=types.Content(
            role="model", parts=[types.Part(text="live hello")]
        ),
    )


class MockLlmAgent(LlmAgent):
  """Mock LLM agent for unit testing."""

  def __init__(
      self,
      name: str,
      disallow_transfer_to_parent: bool = False,
      parent_agent: BaseAgent | None = None,
  ):
    # Use a string model instead of mock
    super().__init__(name=name, model="gemini-1.5-pro", sub_agents=[])
    self.disallow_transfer_to_parent = disallow_transfer_to_parent
    self.parent_agent = parent_agent

  async def _run_async_impl(
      self, invocation_context: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        invocation_id=invocation_context.invocation_id,
        author=self.name,
        content=types.Content(
            role="model", parts=[types.Part(text="Test LLM response")]
        ),
    )


class MockAgentWithMetadata(BaseAgent):
  """Mock agent that returns event-level custom metadata."""

  def __init__(self, name: str):
    super().__init__(name=name, sub_agents=[])

  async def _run_async_impl(
      self, invocation_context: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        invocation_id=invocation_context.invocation_id,
        author=self.name,
        content=types.Content(
            role="model", parts=[types.Part(text="Test response")]
        ),
        custom_metadata={"event_key": "event_value"},
    )


class MockPlugin(BasePlugin):
  """Mock plugin for unit testing."""

  ON_USER_CALLBACK_MSG = (
      "Modified user message ON_USER_CALLBACK_MSG from MockPlugin"
  )
  ON_EVENT_CALLBACK_MSG = "Modified event ON_EVENT_CALLBACK_MSG from MockPlugin"
  ON_EVENT_CALLBACK_METADATA = {"plugin_key": "plugin_value"}

  def __init__(self):
    super().__init__(name="mock_plugin")
    self.enable_user_message_callback = False
    self.enable_event_callback = False
    self.before_run_response: types.Content | None = None
    self.user_content_seen_in_before_run_callback = None

  async def on_user_message_callback(
      self,
      *,
      invocation_context: InvocationContext,
      user_message: types.Content,
  ) -> types.Content | None:
    if not self.enable_user_message_callback:
      return None
    return types.Content(
        role="model",
        parts=[types.Part(text=self.ON_USER_CALLBACK_MSG)],
    )

  async def before_run_callback(
      self,
      *,
      invocation_context: InvocationContext,
  ) -> types.Content | None:
    self.user_content_seen_in_before_run_callback = (
        invocation_context.user_content
    )
    return self.before_run_response

  async def on_event_callback(
      self, *, invocation_context: InvocationContext, event: Event
  ) -> Event | None:
    if not self.enable_event_callback:
      return None
    return Event(
        invocation_id="",
        author="",
        content=types.Content(
            parts=[
                types.Part(
                    text=self.ON_EVENT_CALLBACK_MSG,
                )
            ],
            role=event.content.role,
        ),
        custom_metadata=self.ON_EVENT_CALLBACK_METADATA,
    )


def test_find_agent_to_run_forwards_to_agent_router():
  """Runner._find_agent_to_run forwards to _agent_router."""
  root_agent = MockLlmAgent("root_agent")
  sub_agent = MockLlmAgent("sub_agent", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  runner = Runner(
      app_name="test_app",
      agent=root_agent,
      session_service=InMemorySessionService(),
  )
  session = Session(
      id="test_session",
      user_id="test_user",
      app_name="test_app",
      events=[
          Event(
              invocation_id="inv1",
              author="sub_agent",
              content=types.Content(
                  role="model", parts=[types.Part(text="Sub response")]
              ),
          )
      ],
  )

  result = runner._find_agent_to_run(session, root_agent)
  assert result == sub_agent


def test_find_agent_to_run_ignores_rewound_sub_agent_event():
  """After a rewind, events from the rewound invocation are ignored."""
  # pylint: disable=protected-access
  root_agent = MockLlmAgent("root_agent")
  sub_agent1 = MockLlmAgent("sub_agent1", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent1]

  runner = Runner(
      app_name="test_app",
      agent=root_agent,
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
  )

  # sub_agent1 was the last active agent during inv1
  sub_agent_event = Event(
      invocation_id="inv1",
      author="sub_agent1",
      content=types.Content(
          role="model", parts=[types.Part(text="Sub agent response")]
      ),
  )
  # Rewind event that annuls inv1 and everything after it
  rewind_event = Event(
      invocation_id="inv2",
      author="user",
      actions=EventActions(rewind_before_invocation_id="inv1"),
  )
  session = Session(
      id="test_session",
      user_id="test_user",
      app_name="test_app",
      events=[sub_agent_event, rewind_event],
  )

  assert rewind_event.actions.rewind_before_invocation_id == "inv1"
  assert session.events[-1].actions.rewind_before_invocation_id == "inv1"

  result = runner._find_agent_to_run(session, root_agent)
  assert result == root_agent


def test_find_agent_to_run_ignores_rewound_function_call():
  """After a rewind, a function call from the rewound invocation is not matched."""
  # pylint: disable=protected-access
  root_agent = MockLlmAgent("root_agent")
  sub_agent2 = MockLlmAgent("sub_agent2", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent2]

  runner = Runner(
      app_name="test_app",
      agent=root_agent,
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
  )
  runner.resumability_config = ResumabilityConfig(is_resumable=True)

  function_call = types.FunctionCall(id="func_789", name="test_func", args={})
  function_response = types.FunctionResponse(
      id="func_789", name="test_func", response={}
  )

  # sub_agent2 issued a function call in inv1
  call_event = Event(
      invocation_id="inv1",
      author="sub_agent2",
      content=types.Content(
          role="model", parts=[types.Part(function_call=function_call)]
      ),
  )
  # Rewind event that annuls inv1
  rewind_event = Event(
      invocation_id="inv2",
      author="user",
      actions=EventActions(rewind_before_invocation_id="inv1"),
  )
  # User provides a function response in inv3, surviving the rewind
  response_event = Event(
      invocation_id="inv3",
      author="user",
      content=types.Content(
          role="user", parts=[types.Part(function_response=function_response)]
      ),
  )
  session = Session(
      id="test_session",
      user_id="test_user",
      app_name="test_app",
      events=[call_event, rewind_event, response_event],
  )

  # The rewound function call should not be matched; root_agent is returned
  result = runner._find_agent_to_run(session, root_agent)
  assert result == root_agent


@pytest.mark.asyncio
async def test_session_not_found_message_includes_alignment_hint():

  class RunnerWithMismatch(Runner):

    def _infer_agent_origin(
        self, agent: BaseAgent
    ) -> tuple[str | None, Path | None]:
      del agent
      return "expected_app", Path("/workspace/agents/expected_app")

  session_service = InMemorySessionService()
  runner = RunnerWithMismatch(
      app_name="configured_app",
      agent=MockLlmAgent("root_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )

  agen = runner.run_async(
      user_id="user",
      session_id="missing",
      new_message=types.Content(role="user", parts=[]),
  )

  with pytest.raises(SessionNotFoundError) as excinfo:
    await agen.__anext__()

  await agen.aclose()

  message = str(excinfo.value)
  assert "Session not found" in message
  assert "configured_app" in message
  assert "expected_app" in message
  assert "Ensure the runner app_name matches" in message


@pytest.mark.asyncio
async def test_session_auto_creation():

  class RunnerWithMismatch(Runner):

    def _infer_agent_origin(
        self, agent: BaseAgent
    ) -> tuple[str | None, Path | None]:
      del agent
      return "expected_app", Path("/workspace/agents/expected_app")

  session_service = InMemorySessionService()
  runner = RunnerWithMismatch(
      app_name="expected_app",
      agent=MockLlmAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  agen = runner.run_async(
      user_id="user",
      session_id="missing",
      new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
  )

  event = await agen.__anext__()
  await agen.aclose()

  # Verify that session_id="missing" doesn't error out - session is auto-created
  assert event.author == "test_agent"
  assert event.content.parts[0].text == "Test LLM response"


@pytest.mark.asyncio
async def test_rewind_auto_create_session_on_missing_session():
  """When auto_create_session=True, rewind should create session if missing.

  The newly created session won't contain the target invocation, so
  `rewind_async` should raise an Invocation ID not found error (rather than
  a session not found error), demonstrating auto-creation occurred.
  """
  session_service = InMemorySessionService()
  runner = Runner(
      app_name="auto_create_app",
      agent=MockLlmAgent("agent_for_rewind"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  with pytest.raises(ValueError, match=r"Invocation ID not found: inv_missing"):
    await runner.rewind_async(
        user_id="user",
        session_id="missing",
        rewind_before_invocation_id="inv_missing",
    )

  # Verify the session actually exists now due to auto-creation.
  session = await session_service.get_session(
      app_name="auto_create_app", user_id="user", session_id="missing"
  )
  assert session is not None
  assert session.app_name == "auto_create_app"


@pytest.mark.asyncio
async def test_run_live_auto_create_session():
  """run_live should auto-create session when missing and yield events."""
  session_service = InMemorySessionService()
  artifact_service = InMemoryArtifactService()
  runner = Runner(
      app_name="live_app",
      agent=MockLiveAgent("live_agent"),
      session_service=session_service,
      artifact_service=artifact_service,
      auto_create_session=True,
  )

  # An empty LiveRequestQueue is sufficient for our mock agent.
  from google.adk.live import LiveRequestQueue

  live_queue = LiveRequestQueue()

  agen = runner.run_live(
      user_id="user",
      session_id="missing",
      live_request_queue=live_queue,
  )

  event = await agen.__anext__()
  await agen.aclose()

  assert event.author == "live_agent"
  assert event.content.parts[0].text == "live hello"

  # Session should have been created automatically.
  session = await session_service.get_session(
      app_name="live_app", user_id="user", session_id="missing"
  )
  assert session is not None


def test_run_passes_state_delta():
  """run should forward state_delta down to run_async."""
  import asyncio

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  state_delta = {"test_key": "test_value"}

  events = list(
      runner.run(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(
              role="user", parts=[types.Part(text="hello")]
          ),
          state_delta=state_delta,
      )
  )

  assert len(events) >= 1

  session = asyncio.run(
      session_service.get_session(
          app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
      )
  )
  session_events = session.events

  user_event = next(e for e in session_events if e.author == "user")
  assert user_event.actions.state_delta == state_delta


def test_run_keeps_caller_otel_trace():
  """run should run the agent inside the caller's trace, not a new one."""
  caller_span_context = trace.SpanContext(
      trace_id=0x0AF7651916CD43DD8448EB211C80319C,
      span_id=0xB7AD6B7169203331,
      is_remote=True,
      trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
  )
  agent_trace_ids: list[int] = []

  class TraceRecordingAgent(BaseAgent):

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      agent_trace_ids.append(
          trace.get_current_span().get_span_context().trace_id
      )
      yield Event(
          invocation_id=invocation_context.invocation_id, author=self.name
      )

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=TraceRecordingAgent(name="trace_recording_agent"),
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  with trace.use_span(trace.NonRecordingSpan(caller_span_context)):
    list(
        runner.run(
            user_id=TEST_USER_ID,
            session_id=TEST_SESSION_ID,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
        )
    )

  assert agent_trace_ids == [caller_span_context.trace_id]


def test_run_reraises_agent_error():
  """run should re-raise an error the agent raised on the worker thread."""

  class FailingAgent(BaseAgent):

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      raise ValueError("agent failed")
      yield  # pragma: no cover

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=FailingAgent(name="failing_agent"),
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  with pytest.raises(ValueError, match="agent failed"):
    list(
        runner.run(
            user_id=TEST_USER_ID,
            session_id=TEST_SESSION_ID,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
        )
    )


def test_run_yields_events_before_reraising_agent_error():
  """run should deliver the events produced before the failure."""

  class FailsAfterOneEventAgent(BaseAgent):

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(role="model", parts=[types.Part(text="hi")]),
      )
      raise ValueError("agent failed late")

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=FailsAfterOneEventAgent(name="failing_agent"),
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  events = []
  with pytest.raises(ValueError, match="agent failed late"):
    for event in runner.run(
        user_id=TEST_USER_ID,
        session_id=TEST_SESSION_ID,
        new_message=types.Content(
            role="user", parts=[types.Part(text="hello")]
        ),
    ):
      events.append(event)

  assert [e.author for e in events] == ["failing_agent"]


def test_run_reports_agent_cancellation_as_runtime_error():
  """A cancellation is reported without being re-raised as a CancelledError.

  Re-raising it on the calling thread would read as the caller having been
  cancelled, which an enclosing event loop absorbs silently.
  """

  class CancelledAgent(BaseAgent):

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      raise asyncio.CancelledError("agent cancelled")
      yield  # pragma: no cover

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=CancelledAgent(name="cancelled_agent"),
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  with pytest.raises(RuntimeError, match="CancelledError") as exc_info:
    list(
        runner.run(
            user_id=TEST_USER_ID,
            session_id=TEST_SESSION_ID,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
        )
    )

  assert isinstance(exc_info.value.__cause__, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_run_async_applies_state_delta_when_resuming_without_new_message():
  """Resuming by invocation_id should still apply a caller-supplied delta."""

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )
  runner.resumability_config = ResumabilityConfig(is_resumable=True)

  # Seed the session with an invocation to resume.
  async with aclosing(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(
              role="user", parts=[types.Part(text="hello")]
          ),
      )
  ) as agen:
    async for _ in agen:
      pass

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  invocation_id = session.events[0].invocation_id

  state_delta = {"resumed_key": "resumed_value"}

  async with aclosing(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          invocation_id=invocation_id,
          state_delta=state_delta,
      )
  ) as agen:
    async for _ in agen:
      pass

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  assert session.state["resumed_key"] == "resumed_value"


@pytest.mark.asyncio
async def test_run_async_applies_state_delta_when_resuming_without_new_message_llm_agent():
  """Resuming by invocation_id should apply caller-supplied delta for LLM agent."""

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockLlmAgent("test_llm_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )
  runner.resumability_config = ResumabilityConfig(is_resumable=True)

  # Seed the session with an invocation to resume.
  async with aclosing(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(
              role="user", parts=[types.Part(text="hello")]
          ),
      )
  ) as agen:
    async for _ in agen:
      pass

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  invocation_id = session.events[0].invocation_id

  state_delta = {"resumed_key": "resumed_value"}

  async with aclosing(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          invocation_id=invocation_id,
          state_delta=state_delta,
      )
  ) as agen:
    async for _ in agen:
      pass

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  assert session.state["resumed_key"] == "resumed_value"
  delta_event = [
      e
      for e in session.events
      if e.actions and e.actions.state_delta and not e.content
  ][0]
  assert delta_event.branch is None


@pytest.mark.asyncio
async def test_run_node_async_yields_state_delta_when_resuming_with_yield_user_message():
  """run_node_async yields delta event when yield_user_message=True on resume."""
  from typing import Any

  from google.adk.agents.context import Context
  from google.adk.workflow import _node_runner_utils
  from google.adk.workflow._base_node import BaseNode

  class _TestNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          author=self.name,
          content=types.Content(
              role="model", parts=[types.Part(text="node response")]
          ),
      )

  session_service = InMemorySessionService()
  node = _TestNode(name="test_node")
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  seed_event = Event(
      invocation_id="inv_1",
      author="user",
      content=types.Content(role="user", parts=[types.Part(text="initial")]),
  )
  await session_service.append_event(session, seed_event)

  state_delta = {"resumed_key": "resumed_value"}
  events = []
  async for event in _node_runner_utils.run_node_async(
      runner,
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      invocation_id="inv_1",
      state_delta=state_delta,
      yield_user_message=True,
      node=node,
      session=session,
  ):
    events.append(event)

  user_events = [e for e in events if e.author == "user"]
  assert len(user_events) == 1
  assert user_events[0].actions.state_delta == state_delta
  assert session.state["resumed_key"] == "resumed_value"


@pytest.mark.asyncio
async def test_run_node_async_does_not_yield_state_delta_when_resuming_without_yield_user_message():
  """run_node_async does not yield delta event by default on resume."""
  from typing import Any

  from google.adk.agents.context import Context
  from google.adk.workflow import _node_runner_utils
  from google.adk.workflow._base_node import BaseNode

  class _TestNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          author=self.name,
          content=types.Content(
              role="model", parts=[types.Part(text="node response")]
          ),
      )

  session_service = InMemorySessionService()
  node = _TestNode(name="test_node")
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  seed_event = Event(
      invocation_id="inv_1",
      author="user",
      content=types.Content(role="user", parts=[types.Part(text="initial")]),
  )
  await session_service.append_event(session, seed_event)

  state_delta = {"resumed_key": "resumed_value"}
  events = []
  async for event in _node_runner_utils.run_node_async(
      runner,
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      invocation_id="inv_1",
      state_delta=state_delta,
      yield_user_message=False,
      node=node,
      session=session,
  ):
    events.append(event)

  user_events = [e for e in events if e.author == "user"]
  assert not user_events
  assert session.state["resumed_key"] == "resumed_value"


@pytest.mark.asyncio
async def test_run_async_propagates_invocation_id():
  """run_async should propagate invocation_id to the invocation context and events."""

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  custom_invocation_id = "my_custom_invocation_id"

  agen = runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(role="user", parts=[types.Part(text="hello")]),
      invocation_id=custom_invocation_id,
  )

  events = []
  async with aclosing(agen) as a:
    async for event in a:
      events.append(event)

  assert len(events) >= 1
  # Verify yielded events have the custom invocation ID
  for event in events:
    assert event.invocation_id == custom_invocation_id

  # Verify the session has the custom invocation ID in its events
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  assert session is not None
  assert len(session.events) == 2
  for event in session.events:
    assert event.invocation_id == custom_invocation_id


@pytest.mark.asyncio
async def test_run_live_persists_event_callback_modifications():
  """run_live should persist the same event it streams after callback changes."""
  session_service = InMemorySessionService()
  artifact_service = InMemoryArtifactService()
  plugin = MockPlugin()
  plugin.enable_event_callback = True
  runner = Runner(
      app_name="live_app",
      agent=MockLiveAgent("live_agent"),
      session_service=session_service,
      artifact_service=artifact_service,
      plugins=[plugin],
  )
  await session_service.create_session(
      app_name="live_app", user_id="user", session_id="live_session"
  )

  from google.adk.live import LiveRequestQueue

  live_queue = LiveRequestQueue()
  agen = runner.run_live(
      user_id="user",
      session_id="live_session",
      live_request_queue=live_queue,
  )

  streamed_event = await agen.__anext__()
  await agen.aclose()

  session = await session_service.get_session(
      app_name="live_app", user_id="user", session_id="live_session"
  )
  persisted_event = session.events[0]

  assert streamed_event.author == "live_agent"
  assert streamed_event.invocation_id
  assert streamed_event.content.parts[0].text == (
      MockPlugin.ON_EVENT_CALLBACK_MSG
  )
  assert streamed_event.custom_metadata == MockPlugin.ON_EVENT_CALLBACK_METADATA

  assert persisted_event.id == streamed_event.id
  assert persisted_event.timestamp == streamed_event.timestamp
  assert persisted_event.author == streamed_event.author
  assert persisted_event.invocation_id == streamed_event.invocation_id
  assert persisted_event.content.parts[0].text == (
      MockPlugin.ON_EVENT_CALLBACK_MSG
  )
  assert (
      persisted_event.custom_metadata == MockPlugin.ON_EVENT_CALLBACK_METADATA
  )


@pytest.mark.asyncio
async def test_runner_allows_nested_agent_directories(tmp_path, monkeypatch):
  project_root = tmp_path / "workspace"
  agent_dir = project_root / "agents" / "examples" / "hello_world"
  agent_dir.mkdir(parents=True)
  # Make package structure importable.
  for pkg_dir in [
      project_root / "agents",
      project_root / "agents" / "examples",
      agent_dir,
  ]:
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
  # Extra directories that previously confused origin inference, e.g. virtualenv.
  (project_root / "agents" / ".venv").mkdir()

  agent_source = textwrap.dedent("""\
      from google.adk.events.event import Event
      from google.adk.agents.base_agent import BaseAgent
      from google.genai import types


      class SimpleAgent(BaseAgent):

        def __init__(self):
          super().__init__(name='simplest_agent', sub_agents=[])

        async def _run_async_impl(self, invocation_context):
          yield Event(
              invocation_id=invocation_context.invocation_id,
              author=self.name,
              content=types.Content(
                  role='model',
                  parts=[types.Part(text='hello from nested')],
              ),
          )


      root_agent = SimpleAgent()
      """)
  (agent_dir / "agent.py").write_text(agent_source, encoding="utf-8")

  monkeypatch.chdir(project_root)
  loader = AgentLoader(agents_dir="agents/examples")
  loaded_agent = loader.load_agent("hello_world")

  assert isinstance(loaded_agent, BaseAgent)
  session_service = InMemorySessionService()
  artifact_service = InMemoryArtifactService()
  runner = Runner(
      app_name="hello_world",
      agent=loaded_agent,
      session_service=session_service,
      artifact_service=artifact_service,
  )
  assert runner._app_name_alignment_hint is None

  session = await session_service.create_session(
      app_name="hello_world",
      user_id="user",
  )
  agen = runner.run_async(
      user_id=session.user_id,
      session_id=session.id,
      new_message=types.Content(
          role="user",
          parts=[types.Part(text="hi")],
      ),
  )
  event = await agen.__anext__()
  await agen.aclose()

  assert event.author == "simplest_agent"
  assert event.content
  assert event.content.parts
  assert event.content.parts[0].text == "hello from nested"


@pytest.mark.asyncio
async def test_run_config_custom_metadata_propagates_to_events():
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgentWithMetadata("metadata_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  run_config = RunConfig(custom_metadata={"request_id": "req-1"})
  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
          run_config=run_config,
      )
  ]

  assert events[0].custom_metadata is not None
  assert events[0].custom_metadata["request_id"] == "req-1"
  assert events[0].custom_metadata["event_key"] == "event_value"

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  user_event = next(event for event in session.events if event.author == "user")
  assert user_event.custom_metadata == {"request_id": "req-1"}


class MockAgentWithInternalMetadata(BaseAgent):
  """Mock agent that sets an ADK-internal key on its own event."""

  def __init__(self, name: str):
    super().__init__(name=name, sub_agents=[])

  async def _run_async_impl(
      self, invocation_context: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        invocation_id=invocation_context.invocation_id,
        author=self.name,
        content=types.Content(
            role="model", parts=[types.Part(text="Test response")]
        ),
        custom_metadata={
            "event_key": "event_value",
            INTERNAL_METADATA_PREFIX + "agent": "kept",
        },
    )


@pytest.mark.asyncio
async def test_run_config_custom_metadata_drops_internal_keys():
  """Callers cannot set ADK-internal keys through RunConfig; agents can."""
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgentWithInternalMetadata("metadata_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  run_config = RunConfig(
      custom_metadata={
          "request_id": "req-1",
          INTERNAL_METADATA_PREFIX + "planted": "x",
          RESTORED_EVENT_KEY: True,
      }
  )
  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
          run_config=run_config,
      )
  ]

  assert events[0].custom_metadata == {
      "request_id": "req-1",
      "event_key": "event_value",
      INTERNAL_METADATA_PREFIX + "agent": "kept",
  }
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  user_event = next(event for event in session.events if event.author == "user")
  assert user_event.custom_metadata == {"request_id": "req-1"}


class _ReplacingPlugin(BasePlugin):
  """Returns a replacement event with its own custom_metadata."""

  async def on_event_callback(
      self, *, invocation_context: InvocationContext, event: Event
  ) -> Event | None:
    del invocation_context
    return Event(
        invocation_id=event.invocation_id,
        author=event.author,
        content=event.content,
        custom_metadata={"plugin_key": 1},
    )


@pytest.mark.parametrize(
    "run_metadata, expected_public",
    [
        (None, {"plugin_key": 1}),
        ({"request_id": "req-1"}, {"request_id": "req-1", "plugin_key": 1}),
    ],
    ids=["no_run_metadata", "run_metadata"],
)
@pytest.mark.asyncio
async def test_plugin_replacement_event_keeps_internal_metadata(
    run_metadata, expected_public
):
  """A plugin's replacement event cannot drop ADK-internal keys."""
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgentWithInternalMetadata("metadata_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      plugins=[_ReplacingPlugin(name="replacing")],
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
          run_config=RunConfig(custom_metadata=run_metadata),
      )
  ]

  assert events[0].custom_metadata == {
      **expected_public,
      INTERNAL_METADATA_PREFIX + "agent": "kept",
  }
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  agent_event = next(e for e in session.events if e.author == "metadata_agent")
  assert agent_event.custom_metadata == events[0].custom_metadata


class _MockAgentWithToolDisplayMetadata(BaseAgent):
  """Mock agent that emits tool display names, user keys, and internal keys."""

  async def _run_async_impl(
      self, invocation_context: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        invocation_id=invocation_context.invocation_id,
        author=self.name,
        content=types.Content(
            role="model", parts=[types.Part(text="Test response")]
        ),
        custom_metadata={
            TOOL_DISPLAY_NAMES_METADATA_KEY: {"lookup": "Lookup"},
            "event_key": "event_value",
            "request_id": "event-override",
            INTERNAL_METADATA_PREFIX + "agent": "kept",
        },
    )


class _ContentOnlyReplacingPlugin(BasePlugin):
  """Returns a partial replacement event that omits custom_metadata."""

  returned_event: Event | None = None

  async def on_event_callback(
      self, *, invocation_context: InvocationContext, event: Event
  ) -> Event | None:
    del invocation_context, event
    self.returned_event = Event(
        content=types.Content(
            role="model", parts=[types.Part(text="Rewritten response")]
        )
    )
    return self.returned_event


class _ClearingMetadataPlugin(BasePlugin):
  """Returns a replacement event that explicitly clears custom_metadata."""

  async def on_event_callback(
      self, *, invocation_context: InvocationContext, event: Event
  ) -> Event | None:
    del invocation_context
    return Event(content=event.content, custom_metadata=None)


async def test_partial_plugin_event_preserves_custom_metadata_with_run_config() -> (
    None
):
  """A partial plugin event keeps existing custom_metadata when RunConfig sets keys."""
  session_service = InMemorySessionService()
  plugin = _ContentOnlyReplacingPlugin(name="content_only")
  runner = Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=_MockAgentWithToolDisplayMetadata(name="metadata_agent"),
          plugins=[plugin],
      ),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
          run_config=RunConfig(
              custom_metadata={"request_id": "req-1", "run_only": "r"}
          ),
      )
  ]

  expected_metadata = {
      "request_id": "event-override",
      "run_only": "r",
      TOOL_DISPLAY_NAMES_METADATA_KEY: {"lookup": "Lookup"},
      "event_key": "event_value",
      INTERNAL_METADATA_PREFIX + "agent": "kept",
  }
  assert events[0].content is not None
  assert events[0].content.parts is not None
  assert events[0].content.parts[0].text == "Rewritten response"
  assert events[0].custom_metadata == expected_metadata
  assert plugin.returned_event is not None
  assert plugin.returned_event.custom_metadata is None
  assert "custom_metadata" not in plugin.returned_event.model_fields_set

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  assert session is not None
  agent_event = next(e for e in session.events if e.author == "metadata_agent")
  assert agent_event.custom_metadata == expected_metadata


@pytest.mark.parametrize(
    ("run_metadata", "expected_public"),
    [
        (None, {}),
        ({"request_id": "req-1"}, {"request_id": "req-1"}),
    ],
    ids=["no_run_metadata", "run_metadata"],
)
async def test_plugin_event_clearing_custom_metadata_keeps_run_and_internal_keys(
    run_metadata: dict[str, Any] | None,
    expected_public: dict[str, Any],
) -> None:
  """Clearing custom_metadata drops event keys while keeping run and internal keys."""
  session_service = InMemorySessionService()
  runner = Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=MockAgentWithInternalMetadata("metadata_agent"),
          plugins=[_ClearingMetadataPlugin(name="clearing")],
      ),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
          run_config=RunConfig(custom_metadata=run_metadata),
      )
  ]

  assert events[0].custom_metadata == {
      **expected_public,
      INTERNAL_METADATA_PREFIX + "agent": "kept",
  }


def test_get_output_event_stamps_run_metadata_when_unset() -> None:
  """Direct _get_output_event stamps run metadata even if custom_metadata is unset."""
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=InMemorySessionService(),
  )
  event = Event(
      author="test_agent",
      content=types.Content(role="model", parts=[types.Part(text="hi")]),
  )
  run_config = RunConfig(
      custom_metadata={
          "request_id": "req-1",
          INTERNAL_METADATA_PREFIX + "planted": "x",
      }
  )

  output = runner._get_output_event(
      original_event=event,
      modified_event=event,
      run_config=run_config,
  )

  assert output.custom_metadata == {"request_id": "req-1"}
  assert event.custom_metadata is None
  assert "custom_metadata" not in event.model_fields_set


@pytest.mark.asyncio
async def test_run_config_custom_metadata_stamps_user_event_in_chat_mode():
  """LlmAgent chat path stamps the user event with run-level custom_metadata."""
  session_service = InMemorySessionService()

  def _before_agent_callback(callback_context) -> types.Content:
    del callback_context  # Unused; short-circuits the model call.
    return types.Content(role="model", parts=[types.Part(text="hi back")])

  agent = LlmAgent(
      name="chat_agent", before_agent_callback=_before_agent_callback
  )
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  run_config = RunConfig(custom_metadata={"turn_id": "t-1"})
  async for _ in runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
      run_config=run_config,
  ):
    pass

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  user_event = next(event for event in session.events if event.author == "user")
  assert user_event.custom_metadata == {"turn_id": "t-1"}


@pytest.mark.asyncio
async def test_runner_root_task_mode_promotes_finish_task_output():
  """Root LlmAgent(mode='task') promotes the finish_task output onto an event."""
  session_service = InMemorySessionService()
  agent = LlmAgent(
      name="task_agent",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="finish_task", args={"result": "the answer"}
              )
          ]
      ),
      mode="task",
  )
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  events = []
  async for event in runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(
          role="user", parts=[types.Part(text="do task")]
      ),
  ):
    events.append(event)

  outputs = [e.output for e in events if e.output is not None]
  assert outputs, f"no event carried .output; events={events}"
  assert any(
      isinstance(o, dict) and o.get("result") == "the answer" for o in outputs
  ), f"finish_task output not promoted onto event.output; got {outputs}"


@pytest.mark.asyncio
async def test_runner_root_task_mode_unwraps_primitive_output():
  """Root LlmAgent(mode='task') unwraps primitive output schemas on promotion."""
  session_service = InMemorySessionService()
  agent = LlmAgent(
      name="task_agent",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="finish_task", args={"result": 42}
              )
          ]
      ),
      mode="task",
      output_schema=int,
  )
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  events = []
  async for event in runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(
          role="user", parts=[types.Part(text="do task")]
      ),
  ):
    events.append(event)

  outputs = [e.output for e in events if e.output is not None]
  assert outputs == [42], f"finish_task output was not unwrapped; got {outputs}"


@pytest.mark.asyncio
async def test_runner_root_task_mode_writes_output_key_to_session_state():
  """Root LlmAgent(mode='task') with output_key writes result to session state."""
  session_service = InMemorySessionService()
  agent = LlmAgent(
      name="task_agent",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="finish_task", args={"result": "key_value"}
              )
          ]
      ),
      mode="task",
      output_key="my_result_key",
  )
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  events = []
  async for event in runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(
          role="user", parts=[types.Part(text="do task")]
      ),
  ):
    events.append(event)

  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  assert session.state.get("my_result_key") == {"result": "key_value"}


@pytest.mark.asyncio
async def test_runner_raises_on_root_llm_agent_with_single_turn_mode():
  """Root LlmAgent with mode='single_turn' raises before fetching session."""
  session_service = InMemorySessionService()
  spy = AsyncMock(wraps=session_service.get_session)
  session_service.get_session = spy
  agent = LlmAgent(name="single_turn_agent", mode="single_turn")
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )

  with pytest.raises(
      ValueError,
      match=(
          "LlmAgent as root agent must have mode='chat' or 'task', but got"
          " mode='single_turn'."
      ),
  ):
    async for _ in runner.run_async(
        user_id=TEST_USER_ID,
        session_id=TEST_SESSION_ID,
        new_message=types.Content(
            role="user", parts=[types.Part(text="do task")]
        ),
    ):
      pass

  spy.assert_not_called()


@pytest.mark.asyncio
async def test_chat_mode_fetches_session_once_per_turn():
  """Root LlmAgent chat path reuses the prologue fetch inside the node run."""
  session_service = InMemorySessionService()

  def _before_agent_callback(callback_context) -> types.Content:
    del callback_context  # Unused; short-circuits the model call.
    return types.Content(role="model", parts=[types.Part(text="hi back")])

  agent = LlmAgent(
      name="chat_agent", before_agent_callback=_before_agent_callback
  )
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  original_get_session = session_service.get_session
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  spy = AsyncMock(wraps=session_service.get_session)
  session_service.get_session = spy

  async for _ in runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
  ):
    pass

  assert spy.call_count == 1

  # Correctness: the user message is still persisted despite the single fetch.
  session = await original_get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  assert any(event.author == "user" for event in session.events)


@pytest.mark.asyncio
async def test_chat_mode_honors_get_session_config():
  """Root LlmAgent chat path threads get_session_config into the fetch."""
  session_service = InMemorySessionService()

  def _before_agent_callback(callback_context) -> types.Content:
    del callback_context  # Unused; short-circuits the model call.
    return types.Content(role="model", parts=[types.Part(text="hi back")])

  agent = LlmAgent(
      name="chat_agent", before_agent_callback=_before_agent_callback
  )
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  for i in range(3):
    await session_service.append_event(
        session=session,
        event=Event(
            invocation_id=f"seed-{i}",
            author="user",
            content=types.Content(
                role="user", parts=[types.Part(text=f"seed-{i}")]
            ),
        ),
    )

  seen_configs = []
  seen_event_counts = []
  original_get_session = session_service.get_session

  async def _spy_get_session(*args, **kwargs):
    fetched = await original_get_session(*args, **kwargs)
    seen_configs.append(kwargs.get("config"))
    seen_event_counts.append(None if fetched is None else len(fetched.events))
    return fetched

  session_service.get_session = _spy_get_session

  run_config = RunConfig(
      get_session_config=GetSessionConfig(num_recent_events=1)
  )
  async for _ in runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
      run_config=run_config,
  ):
    pass

  assert seen_configs
  assert all(
      config == GetSessionConfig(num_recent_events=1) for config in seen_configs
  )
  # num_recent_events=1 bounds the fetched history to the single latest event.
  assert all(count == 1 for count in seen_event_counts)


class _SlowCloseToolset(BaseToolset):
  """A toolset whose close takes long enough to be cancelled mid-flight."""

  def __init__(self, close_started: asyncio.Event | None = None):
    super().__init__()
    # Shared because set order decides which toolset closes first.
    self.close_started = close_started or asyncio.Event()
    self.close_finished = asyncio.Event()
    self.close_cancelled = False

  async def get_tools(self, readonly_context=None):
    del readonly_context
    return []

  async def close(self) -> None:
    self.close_started.set()
    try:
      await asyncio.sleep(0.05)
      self.close_finished.set()
    except asyncio.CancelledError:
      self.close_cancelled = True
      raise


class TestRunnerWithPlugins:
  """Tests for Runner with plugins."""

  def setup_method(self):
    self.plugin = MockPlugin()
    self.session_service = InMemorySessionService()
    self.artifact_service = InMemoryArtifactService()
    self.root_agent = MockLlmAgent("root_agent")
    self.runner = Runner(
        app_name="test_app",
        agent=MockLlmAgent("test_agent"),
        session_service=self.session_service,
        artifact_service=self.artifact_service,
        plugins=[self.plugin],
    )

  async def run_test(self, original_user_input="Hello") -> list[Event]:
    """Prepares the test by creating a session and running the runner."""
    await self.session_service.create_session(
        app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
    )
    events = []
    async for event in self.runner.run_async(
        user_id=TEST_USER_ID,
        session_id=TEST_SESSION_ID,
        new_message=types.Content(
            role="user", parts=[types.Part(text=original_user_input)]
        ),
    ):
      events.append(event)
    return events

  @pytest.mark.asyncio
  async def test_runner_is_initialized_with_plugins(self):
    """Test that the runner is initialized with plugins."""
    await self.run_test()

    assert self.runner.plugin_manager is not None

  @pytest.mark.asyncio
  async def test_runner_modifies_user_message_before_execution(self):
    """Test that the runner modifies the user message before execution."""
    original_user_input = "original_input"
    self.plugin.enable_user_message_callback = True

    await self.run_test(original_user_input=original_user_input)
    session = await self.session_service.get_session(
        app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
    )
    generated_event = session.events[0]
    modified_user_message = generated_event.content.parts[0].text

    assert modified_user_message == MockPlugin.ON_USER_CALLBACK_MSG
    assert self.plugin.user_content_seen_in_before_run_callback is not None
    assert (
        self.plugin.user_content_seen_in_before_run_callback.parts[0].text
        == MockPlugin.ON_USER_CALLBACK_MSG
    )

  @pytest.mark.asyncio
  async def test_runner_modifies_event_after_execution(self):
    """Test that the runner modifies the event after execution."""
    self.plugin.enable_event_callback = True

    events = await self.run_test()
    generated_event = events[0]
    modified_event_message = generated_event.content.parts[0].text

    assert modified_event_message == MockPlugin.ON_EVENT_CALLBACK_MSG

  @pytest.mark.asyncio
  async def test_runner_persists_event_callback_modifications(self):
    """Event callback output should be persisted, not only streamed."""
    self.plugin.enable_event_callback = True

    events = await self.run_test()
    streamed_event = events[0]

    session = await self.session_service.get_session(
        app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
    )
    persisted_event = session.events[1]

    assert streamed_event.author == "test_agent"
    assert streamed_event.invocation_id
    assert streamed_event.content.parts[0].text == (
        MockPlugin.ON_EVENT_CALLBACK_MSG
    )
    assert (
        streamed_event.custom_metadata == MockPlugin.ON_EVENT_CALLBACK_METADATA
    )

    assert persisted_event.id == streamed_event.id
    assert persisted_event.timestamp == streamed_event.timestamp
    assert persisted_event.author == streamed_event.author
    assert persisted_event.invocation_id == streamed_event.invocation_id
    assert persisted_event.content.parts[0].text == (
        MockPlugin.ON_EVENT_CALLBACK_MSG
    )
    assert (
        persisted_event.custom_metadata == MockPlugin.ON_EVENT_CALLBACK_METADATA
    )

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      ("agent_cls", "is_live"),
      [
          (MockAgent, False),
          (MockLlmAgent, False),
          (MockLiveAgent, True),
      ],
      ids=("legacy", "node", "live"),
  )
  async def test_runner_processes_before_run_early_exit_with_event_callback(
      self, agent_cls, is_live
  ):
    """Before-run early exits still pass through on-event hooks."""
    from google.adk.live import LiveRequestQueue

    plugin = MockPlugin()
    plugin.before_run_response = types.Content(
        role="model", parts=[types.Part(text="blocked by before_run")]
    )
    plugin.enable_event_callback = True
    session_service = InMemorySessionService()
    runner = Runner(
        app=App(
            name=TEST_APP_ID,
            root_agent=agent_cls("test_agent"),
            plugins=[plugin],
        ),
        session_service=session_service,
    )
    session = await session_service.create_session(
        app_name=TEST_APP_ID,
        user_id=TEST_USER_ID,
        session_id=TEST_SESSION_ID,
    )

    if is_live:
      event_stream = runner.run_live(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          live_request_queue=LiveRequestQueue(),
      )
    else:
      event_stream = runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(
              role="user", parts=[types.Part(text="hello")]
          ),
      )
    events = [event async for event in event_stream]
    persisted_session = await session_service.get_session(
        app_name=TEST_APP_ID,
        user_id=TEST_USER_ID,
        session_id=session.id,
    )

    assert len(events) == 1
    assert events[0].content.parts[0].text == MockPlugin.ON_EVENT_CALLBACK_MSG
    assert events[0].custom_metadata == MockPlugin.ON_EVENT_CALLBACK_METADATA
    assert persisted_session.events[-1] == events[0]

  @pytest.mark.asyncio
  async def test_runner_close_calls_plugin_close(self):
    """Test that runner.close() calls plugin manager close."""
    # Mock the plugin manager's close method
    self.runner.plugin_manager.close = AsyncMock()

    await self.runner.close()

    self.runner.plugin_manager.close.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_runner_close_does_not_cancel_toolset_cleanup(self):
    """Caller cancellation should not cancel an in-flight toolset close."""
    toolset = _SlowCloseToolset()
    self.root_agent.tools = [toolset]
    runner = Runner(
        app_name="test_app",
        agent=self.root_agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    close_task = asyncio.create_task(runner.close())
    await toolset.close_started.wait()
    close_task.cancel()

    with pytest.raises(asyncio.CancelledError):
      await close_task

    assert toolset.close_cancelled is False
    assert toolset.close_finished.is_set()

  @pytest.mark.asyncio
  async def test_runner_close_finishes_cleanup_when_toolset_close_is_cancelled(
      self,
  ):
    """A cancelled close still runs the rest of the cleanup, errors and all."""
    close_started = asyncio.Event()
    toolsets = [_SlowCloseToolset(close_started) for _ in range(2)]
    self.root_agent.tools = toolsets
    runner = Runner(
        app_name="test_app",
        agent=self.root_agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )
    runner.plugin_manager.close = AsyncMock(side_effect=RuntimeError("plugin"))
    self.session_service.flush = AsyncMock(side_effect=OSError("flush"))

    close_task = asyncio.create_task(runner.close())
    await close_started.wait()
    close_task.cancel()

    with pytest.raises(asyncio.CancelledError):
      await close_task

    for toolset in toolsets:
      assert toolset.close_finished.is_set()
    runner.plugin_manager.close.assert_awaited_once()
    self.session_service.flush.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_runner_close_flushes_session_when_plugin_close_fails(self):
    """A plugin close error still flushes the session, then propagates."""
    self.runner.plugin_manager.close = AsyncMock(
        side_effect=RuntimeError("plugin")
    )
    self.session_service.flush = AsyncMock()

    with pytest.raises(RuntimeError, match="plugin"):
      await self.runner.close()

    self.session_service.flush.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_runner_close_flushes_session_when_plugin_close_is_cancelled(
      self,
  ):
    """A cancellation while plugins close still flushes the session service."""
    self.runner.plugin_manager.close = AsyncMock(
        side_effect=asyncio.CancelledError()
    )
    self.session_service.flush = AsyncMock()

    with pytest.raises(asyncio.CancelledError):
      await self.runner.close()

    self.session_service.flush.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_runner_close_closes_toolsets_in_workflow_with_llm_agent(self):
    """LlmAgent inside a Workflow has its toolsets collected and closed by Runner.close()."""

    class RecordingToolset(BaseToolset):

      def __init__(self):
        super().__init__()
        self.closed = False

      async def get_tools(self, readonly_context=None):
        del readonly_context
        return []

      async def close(self) -> None:
        self.closed = True

    toolset = RecordingToolset()
    mock_model = testing_utils.MockModel.create(responses=["hello"])
    agent = LlmAgent(name="llm_agent", model=mock_model, tools=[toolset])
    workflow = Workflow(name="wf", edges=[(START, agent)])
    runner = Runner(
        app_name="test_app",
        agent=workflow,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
        auto_create_session=True,
    )
    async for _ in runner.run_async(
        user_id="test_user",
        session_id="test_session",
        new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
    ):
      pass

    assert not toolset.closed
    await runner.close()
    assert toolset.closed

  @pytest.mark.asyncio
  async def test_runner_close_closes_toolsets_in_workflow_node(self):
    """Workflow passed as root node has toolsets collected and closed by Runner.close()."""

    class RecordingToolset(BaseToolset):

      def __init__(self):
        super().__init__()
        self.closed = False

      async def get_tools(self, readonly_context=None):
        del readonly_context
        return []

      async def close(self) -> None:
        self.closed = True

    toolset = RecordingToolset()
    mock_model = testing_utils.MockModel.create(responses=["hello"])
    agent = LlmAgent(name="llm_agent", model=mock_model, tools=[toolset])
    workflow = Workflow(name="wf", edges=[(START, agent)])
    runner = Runner(
        app_name="test_app",
        node=workflow,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
        auto_create_session=True,
    )
    async for _ in runner.run_async(
        user_id="test_user",
        session_id="test_session",
        new_message=types.Content(role="user", parts=[types.Part(text="hi")]),
    ):
      pass

    assert not toolset.closed
    await runner.close()
    assert toolset.closed

  @pytest.mark.asyncio
  async def test_runner_close_closes_toolsets_in_workflow_parallel_worker(self):
    """LlmAgent with parallel_worker=True in a Workflow has its toolsets closed."""

    class RecordingToolset(BaseToolset):

      def __init__(self):
        super().__init__()
        self.closed = False

      async def get_tools(self, readonly_context=None):
        del readonly_context
        return []

      async def close(self) -> None:
        self.closed = True

    toolset = RecordingToolset()
    mock_model = testing_utils.MockModel.create(responses=["hello"])
    agent = LlmAgent(
        name="llm_agent",
        model=mock_model,
        tools=[toolset],
        parallel_worker=True,
    )
    workflow = Workflow(name="wf", edges=[(START, agent)])
    runner = Runner(
        app_name="test_app",
        agent=workflow,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
        auto_create_session=True,
    )

    assert not toolset.closed
    await runner.close()
    assert toolset.closed

  @pytest.mark.asyncio
  async def test_runner_close_with_bare_magic_mock_agent(self):
    """Runner.close() does not recurse infinitely when agent is a bare MagicMock."""
    runner = Runner(
        app_name="test_app",
        agent=mock.MagicMock(),
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )
    runner.plugin_manager.close = AsyncMock()

    assert runner._collect_toolset(runner.agent) == set()
    await runner.close()

    runner.plugin_manager.close.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_runner_close_closes_toolsets_in_agent_inside_workflow_as_tool(
      self,
  ):
    """Toolset in an agent inside a Workflow used as a tool is closed."""

    class RecordingToolset(BaseToolset):

      def __init__(self):
        super().__init__()
        self.closed = False

      async def get_tools(self, readonly_context=None):
        del readonly_context
        return []

      async def close(self) -> None:
        self.closed = True

    toolset = RecordingToolset()
    mock_model = testing_utils.MockModel.create(responses=["hello"])
    inner_agent = LlmAgent(
        name="inner_agent", model=mock_model, tools=[toolset]
    )
    tool_workflow = Workflow(
        name="tool_wf",
        input_schema=str,
        edges=[(START, inner_agent)],
    )
    root_agent = LlmAgent(
        name="root_agent",
        model=mock_model,
        tools=[tool_workflow],
    )
    runner = Runner(
        app_name="test_app",
        agent=root_agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
        auto_create_session=True,
    )

    assert not toolset.closed
    await runner.close()
    assert toolset.closed

  @pytest.mark.asyncio
  async def test_runner_passes_plugin_close_timeout(self):
    """Test that runner passes plugin_close_timeout to PluginManager."""
    runner = Runner(
        app_name="test_app",
        agent=MockLlmAgent("test_agent"),
        session_service=self.session_service,
        artifact_service=self.artifact_service,
        plugins=[self.plugin],
        plugin_close_timeout=10.0,
    )
    assert runner.plugin_manager._close_timeout == 10.0

  @pytest.mark.filterwarnings(
      "ignore:The `plugins` argument is deprecated:DeprecationWarning"
  )
  def test_runner_init_raises_error_with_app_and_agent(self):
    """Test that ValueError is raised when app and agent are provided."""
    with pytest.raises(
        ValueError,
        match="Only one of app, agent, or node may be provided.",
    ):
      Runner(
          app=App(name="test_app", root_agent=self.root_agent),
          agent=self.root_agent,
          session_service=self.session_service,
          artifact_service=self.artifact_service,
      )

  @pytest.mark.filterwarnings(
      "ignore:The `plugins` argument is deprecated:DeprecationWarning"
  )
  def test_runner_init_allows_app_name_override_with_app(self):
    """Test that app_name can override app.name when both are provided."""
    app = App(name="test_app", root_agent=self.root_agent)
    runner = Runner(
        app=app,
        app_name="override_name",
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )
    assert runner.app_name == "override_name"
    assert runner.agent == self.root_agent
    assert runner.app == app

  def test_runner_init_raises_error_without_app_and_app_name(self):
    """Test ValueError is raised when app is not provided and app_name is missing."""
    with pytest.raises(
        ValueError,
        match=(
            "app_name is required when agent is provided|One of app, agent, or"
            " node must be provided"
        ),
    ):
      Runner(
          agent=self.root_agent,
          session_service=self.session_service,
          artifact_service=self.artifact_service,
      )

  def test_runner_init_raises_error_without_app_and_agent(self):
    """Test ValueError is raised when app is not provided and agent is missing."""
    with pytest.raises(
        ValueError,
        match=(
            "app_name is required when agent is provided|One of app, agent, or"
            " node must be provided"
        ),
    ):
      Runner(
          app_name="test_app",
          session_service=self.session_service,
          artifact_service=self.artifact_service,
      )


class TestRunnerCacheConfig:
  """Tests for Runner cache config extraction and handling."""

  def setup_method(self):
    """Set up test fixtures."""
    self.session_service = InMemorySessionService()
    self.artifact_service = InMemoryArtifactService()
    self.root_agent = MockLlmAgent("root_agent")

  def test_runner_extracts_cache_config_from_app(self):
    """Test that Runner extracts cache config from App."""
    cache_config = ContextCacheConfig(
        cache_intervals=15, ttl_seconds=3600, min_tokens=1024
    )

    app = App(
        name="test_app",
        root_agent=self.root_agent,
        context_cache_config=cache_config,
    )

    runner = Runner(
        app=app,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    assert runner.context_cache_config == cache_config
    assert runner.context_cache_config.cache_intervals == 15
    assert runner.context_cache_config.ttl_seconds == 3600
    assert runner.context_cache_config.min_tokens == 1024

  def test_runner_with_app_without_cache_config(self):
    """Test Runner with App that has no cache config."""
    app = App(
        name="test_app", root_agent=self.root_agent, context_cache_config=None
    )

    runner = Runner(
        app=app,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    assert runner.context_cache_config is None

  def test_runner_without_app_has_no_cache_config(self):
    """Test Runner created without App has no cache config."""
    runner = Runner(
        app_name="test_app",
        agent=self.root_agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    assert runner.context_cache_config is None

  def test_runner_cache_config_passed_to_invocation_context(self):
    """Test that cache config is passed to InvocationContext."""
    cache_config = ContextCacheConfig(
        cache_intervals=20, ttl_seconds=7200, min_tokens=2048
    )

    app = App(
        name="test_app",
        root_agent=self.root_agent,
        context_cache_config=cache_config,
    )

    runner = Runner(
        app=app,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    # Create a mock session
    mock_session = Session(
        id=TEST_SESSION_ID,
        app_name=TEST_APP_ID,
        user_id=TEST_USER_ID,
        events=[],
    )

    # Create invocation context using runner's method
    invocation_context = runner._new_invocation_context(mock_session)

    assert invocation_context.context_cache_config == cache_config
    assert invocation_context.context_cache_config.cache_intervals == 20

  def test_runner_validate_params_return_order(self):
    """Test that _resolve_app resolves App fields accurately."""
    cache_config = ContextCacheConfig(cache_intervals=25)

    app = App(
        name="order_test_app",
        root_agent=self.root_agent,
        context_cache_config=cache_config,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    resolved = Runner._resolve_app(app, None, None, None, None)

    assert resolved.name == "order_test_app"
    assert resolved.root_agent == self.root_agent
    assert resolved.context_cache_config == cache_config
    assert resolved.context_cache_config.cache_intervals == 25
    assert resolved.resumability_config == app.resumability_config
    assert resolved.plugins == []

  def test_runner_validate_params_without_app(self):
    """Test _resolve_app without App returns None for cache config."""
    resolved = Runner._resolve_app(
        None, "test_app", self.root_agent, None, None
    )

    assert resolved.name == "test_app"
    assert resolved.root_agent == self.root_agent
    assert resolved.context_cache_config is None
    assert resolved.resumability_config is None
    assert resolved.plugins == []

  def test_runner_app_name_and_agent_extracted_correctly(self):
    """Test that app_name and agent are correctly extracted from App."""
    cache_config = ContextCacheConfig()

    app = App(
        name="extracted_app",
        root_agent=self.root_agent,
        context_cache_config=cache_config,
    )

    runner = Runner(
        app=app,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    assert runner.app_name == "extracted_app"
    assert runner.agent == self.root_agent
    assert runner.context_cache_config == cache_config

  def test_runner_realistic_cache_config_scenario(self):
    """Test realistic scenario with production-like cache config."""
    # Production cache config
    production_cache_config = ContextCacheConfig(
        cache_intervals=30,
        ttl_seconds=14400,
        min_tokens=4096,  # 4 hours
    )

    app = App(
        name="production_app",
        root_agent=self.root_agent,
        context_cache_config=production_cache_config,
    )

    runner = Runner(
        app=app,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    # Verify all settings are preserved
    assert runner.context_cache_config.cache_intervals == 30
    assert runner.context_cache_config.ttl_seconds == 14400
    assert runner.context_cache_config.ttl_string == "14400s"
    assert runner.context_cache_config.min_tokens == 4096

    # Verify string representation
    expected_str = (
        "ContextCacheConfig(cache_intervals=30, ttl=14400s, min_tokens=4096, "
        "create_http_options=None)"
    )
    assert str(runner.context_cache_config) == expected_str


class TestRunnerUncachedTransferWarning:
  """Tests for the warning about agent transfer without a context cache."""

  def setup_method(self):
    """Set up test fixtures."""
    self.session_service = InMemorySessionService()
    runners._UNCACHED_TRANSFER_APPS.clear()

  def teardown_method(self):
    runners._UNCACHED_TRANSFER_APPS.clear()

  def _multi_agent(self) -> LlmAgent:
    return LlmAgent(
        name="root_agent",
        model="gemini-1.5-pro",
        sub_agents=[MockLlmAgent("sub_agent")],
    )

  def _warnings(self, caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "context_cache_config" in record.getMessage()
    ]

  def test_warns_for_multi_agent_app_without_cache_config(self, caplog):
    """Transfer is possible and no cache is configured, so warn."""
    app = App(name="multi_agent_app", root_agent=self._multi_agent())

    with caplog.at_level(logging.WARNING):
      Runner(app=app, session_service=self.session_service)

    messages = self._warnings(caplog)
    assert len(messages) == 1
    assert "multi_agent_app" in messages[0]

  def test_no_warning_when_cache_config_present(self, caplog):
    """An app that configures a context cache is not warned."""
    app = App(
        name="cached_app",
        root_agent=self._multi_agent(),
        context_cache_config=ContextCacheConfig(),
    )

    with caplog.at_level(logging.WARNING):
      Runner(app=app, session_service=self.session_service)

    assert not self._warnings(caplog)

  def test_no_warning_without_transfer_targets(self, caplog):
    """A single-agent app cannot transfer, so nothing is lost."""
    app = App(name="single_agent_app", root_agent=MockLlmAgent("root_agent"))

    with caplog.at_level(logging.WARNING):
      Runner(app=app, session_service=self.session_service)

    assert not self._warnings(caplog)

  def test_warns_only_once_per_app(self, caplog):
    """Rebuilding the runner for the same app does not warn again."""
    app = App(name="multi_agent_app", root_agent=self._multi_agent())

    with caplog.at_level(logging.WARNING):
      for _ in range(3):
        Runner(app=app, session_service=self.session_service)

    assert len(self._warnings(caplog)) == 1


class TestRunnerResolveApp:
  """Tests for Runner._resolve_app and node support."""

  def setup_method(self):
    self.session_service = InMemorySessionService()
    self.artifact_service = InMemoryArtifactService()
    self.root_agent = MockLlmAgent("root_agent")

  def test_resolve_app_with_agent_wraps_in_app(self):
    """Test that a bare agent is wrapped into an App."""
    runner = Runner(
        app_name="test_app",
        agent=self.root_agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )
    assert runner.app is not None
    assert runner.app.root_agent is self.root_agent
    assert runner.app_name == "test_app"
    assert runner.agent is self.root_agent

  def test_resolve_app_with_node_wraps_in_app(self):
    """Test that a bare node is wrapped into an App."""
    from google.adk.workflow._base_node import BaseNode

    node = BaseNode(name="test_node")
    runner = Runner(
        node=node,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )
    assert runner.app is not None
    assert runner.app.root_agent is node
    assert runner.app_name == "test_node"
    assert runner.agent is node

  def test_resolve_app_with_node_and_app_name(self):
    """Test that app_name overrides node.name."""
    from google.adk.workflow._base_node import BaseNode

    node = BaseNode(name="node_name")
    runner = Runner(
        app_name="custom_name",
        node=node,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )
    assert runner.app_name == "custom_name"

  def test_resolve_app_rejects_app_and_agent(self):
    """Test that providing both app and agent raises."""
    app = App(name="test_app", root_agent=self.root_agent)
    with pytest.raises(
        ValueError,
        match=(
            r"Only one of app, agent, or node may be provided, but got:"
            r" app=App, agent=MockLlmAgent\. Pass exactly one to Runner\(\)\."
        ),
    ):
      Runner(
          app=app,
          agent=self.root_agent,
          session_service=self.session_service,
      )

  def test_resolve_app_rejects_app_and_node(self):
    """Test that providing both app and node raises."""
    from google.adk.workflow._base_node import BaseNode

    app = App(name="test_app", root_agent=self.root_agent)
    node = BaseNode(name="test_node")
    with pytest.raises(
        ValueError,
        match=(
            r"Only one of app, agent, or node may be provided, but got:"
            r" app=App, node=BaseNode\. Pass exactly one to Runner\(\)\."
        ),
    ):
      Runner(
          app=app,
          node=node,
          session_service=self.session_service,
      )

  def test_resolve_app_rejects_agent_and_node(self):
    """Test that providing both agent and node raises."""
    from google.adk.workflow._base_node import BaseNode

    node = BaseNode(name="test_node")
    with pytest.raises(
        ValueError,
        match=(
            r"Only one of app, agent, or node may be provided, but got:"
            r" agent=MockLlmAgent, node=BaseNode\. Pass exactly one to"
            r" Runner\(\)\."
        ),
    ):
      Runner(
          app_name="test_app",
          agent=self.root_agent,
          node=node,
          session_service=self.session_service,
      )

  def test_resolve_app_rejects_none(self):
    """Test that providing no app, agent, or node raises."""
    with pytest.raises(
        ValueError,
        match=(
            r"One of app, agent, or node must be provided\. Got none\. Pass"
            r" exactly one to Runner\(\)\."
        ),
    ):
      Runner(
          app_name="test_app",
          session_service=self.session_service,
      )

  def test_resolve_app_extracts_node_from_app(self):
    """Test that Runner extracts node from App into agent field."""
    from google.adk.workflow._base_node import BaseNode

    node = BaseNode(name="test_node")
    app = App(name="test_app", root_agent=node)
    runner = Runner(
        app=app,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )
    assert runner.agent is node
    assert runner.app_name == "test_app"
    assert runner.context_cache_config is None
    assert runner.resumability_config is None


class TestRunnerShouldAppendEvent:
  """Tests for Runner._should_append_event method."""

  def setup_method(self):
    """Set up test fixtures."""
    self.session_service = InMemorySessionService()
    self.artifact_service = InMemoryArtifactService()
    self.root_agent = MockLlmAgent("root_agent")
    self.runner = Runner(
        app_name="test_app",
        agent=self.root_agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

  def test_should_append_event_finished_input_transcription(self):
    event = Event(
        invocation_id="inv1",
        author="user",
        input_transcription=types.Transcription(text="hello", finished=True),
    )
    assert self.runner._should_append_event(event, is_live_call=True) is True

  def test_should_append_event_unfinished_input_transcription(self):
    event = Event(
        invocation_id="inv1",
        author="user",
        input_transcription=types.Transcription(text="hello", finished=False),
    )
    assert self.runner._should_append_event(event, is_live_call=True) is True

  def test_should_append_event_finished_output_transcription(self):
    event = Event(
        invocation_id="inv1",
        author="model",
        output_transcription=types.Transcription(text="world", finished=True),
    )
    assert self.runner._should_append_event(event, is_live_call=True) is True

  def test_should_append_event_unfinished_output_transcription(self):
    event = Event(
        invocation_id="inv1",
        author="model",
        output_transcription=types.Transcription(text="world", finished=False),
    )
    assert self.runner._should_append_event(event, is_live_call=True) is True

  def test_should_not_append_event_live_model_audio(self):
    event = Event(
        invocation_id="inv1",
        author="model",
        content=types.Content(
            parts=[
                types.Part(
                    inline_data=types.Blob(data=b"123", mime_type="audio/pcm")
                )
            ]
        ),
    )
    assert self.runner._should_append_event(event, is_live_call=True) is False

  def test_should_append_event_non_live_model_audio(self):
    event = Event(
        invocation_id="inv1",
        author="model",
        content=types.Content(
            parts=[
                types.Part(
                    inline_data=types.Blob(data=b"123", mime_type="audio/pcm")
                )
            ]
        ),
    )
    assert self.runner._should_append_event(event, is_live_call=False) is True

  def test_should_append_event_other_event(self):
    event = Event(
        invocation_id="inv1",
        author="model",
        content=types.Content(parts=[types.Part(text="text")]),
    )
    assert self.runner._should_append_event(event, is_live_call=True) is True

  def test_should_not_append_event_live_model_video(self):
    event = Event(
        invocation_id="inv1",
        author="model",
        content=types.Content(
            parts=[
                types.Part(
                    inline_data=types.Blob(data=b"123", mime_type="video/mp4")
                )
            ]
        ),
    )
    assert self.runner._should_append_event(event, is_live_call=True) is False

  def test_should_append_event_non_live_model_video(self):
    event = Event(
        invocation_id="inv1",
        author="model",
        content=types.Content(
            parts=[
                types.Part(
                    inline_data=types.Blob(data=b"123", mime_type="video/mp4")
                )
            ]
        ),
    )
    assert self.runner._should_append_event(event, is_live_call=False) is True


@pytest.fixture
def user_agent_module(tmp_path, monkeypatch):
  """Fixture that creates a temporary user agent module for testing.

  Yields a callable that creates an agent module with the given name and
  returns the loaded agent.
  """
  created_modules = []
  original_path = None

  def _create_agent(agent_dir_name: str):
    nonlocal original_path
    agent_dir = tmp_path / "agents" / agent_dir_name
    agent_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "agents" / "__init__.py").write_text("", encoding="utf-8")
    (agent_dir / "__init__.py").write_text("", encoding="utf-8")

    agent_source = f"""\
from google.adk.agents.llm_agent import LlmAgent

class MyAgent(LlmAgent):
    pass

root_agent = MyAgent(name="{agent_dir_name}", model="gemini-2.5-flash")
"""
    (agent_dir / "agent.py").write_text(agent_source, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    if original_path is None:
      original_path = str(tmp_path)
      sys.path.insert(0, original_path)

    module_name = f"agents.{agent_dir_name}.agent"
    module = importlib.import_module(module_name)
    created_modules.append(module_name)
    return module.root_agent

  yield _create_agent

  # Cleanup
  if original_path and original_path in sys.path:
    sys.path.remove(original_path)
  for mod_name in list(sys.modules.keys()):
    if mod_name.startswith("agents"):
      del sys.modules[mod_name]


class TestRunnerInferAgentOrigin:
  """Tests for Runner._infer_agent_origin method."""

  def setup_method(self):
    """Set up test fixtures."""
    self.session_service = InMemorySessionService()
    self.artifact_service = InMemoryArtifactService()

  def test_infer_agent_origin_uses_adk_metadata_when_available(self):
    """Test that _infer_agent_origin uses _adk_origin_* metadata when set."""
    agent = MockLlmAgent("test_agent")
    # Simulate metadata set by AgentLoader
    agent._adk_origin_app_name = "my_app"
    agent._adk_origin_path = Path("/workspace/agents/my_app")

    runner = Runner(
        app_name="my_app",
        agent=agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    origin_name, origin_path = runner._infer_agent_origin(agent)
    assert origin_name == "my_app"
    assert origin_path == Path("/workspace/agents/my_app")

  def test_infer_agent_origin_no_false_positive_for_direct_llm_agent(self):
    """Test that using LlmAgent directly doesn't trigger mismatch warning.

    Regression test: users who instantiate LlmAgent directly and run from a
    directory that is a parent of the ADK installation were getting false
    positive 'App name mismatch' warnings.

    This also verifies that _infer_agent_origin returns None for ADK internal
    modules (google.adk.*).
    """
    agent = LlmAgent(
        name="my_custom_agent",
        model="gemini-2.5-flash",
    )

    runner = Runner(
        app_name="my_custom_agent",
        agent=agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    # Should return None for ADK internal modules
    origin_name, _ = runner._infer_agent_origin(agent)
    assert origin_name is None
    # No mismatch warning should be generated
    assert runner._app_name_alignment_hint is None

  def test_infer_agent_origin_with_subclassed_agent_in_user_code(
      self, user_agent_module
  ):
    """Test that subclassed agents in user code still trigger origin inference."""
    agent = user_agent_module("my_agent")

    runner = Runner(
        app_name="my_agent",
        agent=agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    # Should infer origin correctly from user's code
    origin_name, origin_path = runner._infer_agent_origin(agent)
    assert origin_name == "my_agent"
    assert runner._app_name_alignment_hint is None

  def test_infer_agent_origin_detects_mismatch_for_user_agent(
      self, user_agent_module
  ):
    """Test that mismatched app_name is detected for user-defined agents."""
    agent = user_agent_module("actual_name")

    runner = Runner(
        app_name="wrong_name",  # Intentionally wrong
        agent=agent,
        session_service=self.session_service,
        artifact_service=self.artifact_service,
    )

    # Should detect the mismatch
    assert runner._app_name_alignment_hint is not None
    assert "wrong_name" in runner._app_name_alignment_hint
    assert "actual_name" in runner._app_name_alignment_hint


@pytest.mark.asyncio
async def test_run_async_passes_get_session_config():
  """run_async should forward RunConfig.get_session_config to get_session."""
  from google.adk.sessions.base_session_service import GetSessionConfig

  session_service = InMemorySessionService()

  # Pre-create a session with multiple events.
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  for i in range(10):
    await session_service.append_event(
        session=session,
        event=Event(
            invocation_id=f"inv_{i}",
            author="user",
            content=types.Content(
                role="user", parts=[types.Part(text=f"message {i}")]
            ),
        ),
    )

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )

  # Run with num_recent_events=3 to only load recent events.
  config = RunConfig(
      get_session_config=GetSessionConfig(num_recent_events=3),
  )

  events = []
  async for event in runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(role="user", parts=[types.Part(text="hello")]),
      run_config=config,
  ):
    events.append(event)

  # Agent should still produce output (session was found).
  assert len(events) >= 1
  assert events[0].author == "test_agent"


@pytest.mark.asyncio
async def test_run_async_teardown_on_aclose():
  """Closing run_async generator using aclose() should abort and cancel the running agent task."""
  import asyncio

  session_service = InMemorySessionService()
  artifact_service = InMemoryArtifactService()

  was_cancelled = {"value": False}

  class CancellingAgent(BaseAgent):

    def __init__(self, name: str):
      super().__init__(name=name, sub_agents=[])

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      try:
        yield Event(
            invocation_id=invocation_context.invocation_id,
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text="First response")]
            ),
        )
        # Block simulating slow ongoing task
        await asyncio.sleep(5.0)
        yield Event(
            invocation_id=invocation_context.invocation_id,
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text="Second response")]
            ),
        )
      except (asyncio.CancelledError, GeneratorExit):
        was_cancelled["value"] = True
        raise

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=CancellingAgent("cancel_agent"),
      session_service=session_service,
      artifact_service=artifact_service,
      auto_create_session=True,
  )

  # Given a run session
  agen = runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(role="user", parts=[types.Part(text="hello")]),
  )

  # When the client reads the first event and then calls aclose()
  event = await agen.__anext__()
  assert event.content.parts[0].text == "First response"

  await agen.aclose()

  # Then the running agent was immediately aborted and cancelled
  assert was_cancelled["value"] is True


def test_run_teardown_on_close():
  """Closing the sync run() generator cancels the running agent task."""
  session_service = InMemorySessionService()

  was_cancelled = {"value": False}

  class CancellingAgent(BaseAgent):

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      try:
        yield Event(
            invocation_id=invocation_context.invocation_id,
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text="First response")]
            ),
        )
        # Block simulating slow ongoing task
        await asyncio.sleep(5.0)
        yield Event(
            invocation_id=invocation_context.invocation_id,
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text="Second response")]
            ),
        )
      except (asyncio.CancelledError, GeneratorExit):
        was_cancelled["value"] = True
        raise

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=CancellingAgent(name="cancel_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  # Given a sync run stream
  stream = runner.run(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=types.Content(role="user", parts=[types.Part(text="hello")]),
  )

  # When the client reads the first event and then calls close()
  event = next(stream)
  assert event.content.parts[0].text == "First response"

  stream.close()

  # Then the running agent was cancelled before it could do further work
  assert was_cancelled["value"] is True

  # And no later event was appended to the session.
  session = asyncio.run(
      session_service.get_session(
          app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
      )
  )
  texts = [
      part.text
      for session_event in session.events
      if session_event.content
      for part in session_event.content.parts
  ]
  assert texts == ["hello", "First response"]


@pytest.mark.asyncio
async def test_run_live_passes_get_session_config():
  """run_live should forward RunConfig.get_session_config to get_session."""
  from google.adk.live import LiveRequestQueue
  from google.adk.sessions.base_session_service import GetSessionConfig

  session_service = InMemorySessionService()

  # Pre-create session.
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockLiveAgent("live_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )

  config = RunConfig(
      get_session_config=GetSessionConfig(num_recent_events=5),
  )

  live_queue = LiveRequestQueue()
  agen = runner.run_live(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      live_request_queue=live_queue,
      run_config=config,
  )

  event = await agen.__anext__()
  await agen.aclose()

  assert event.author == "live_agent"
  assert event.content.parts[0].text == "live hello"


@pytest.mark.asyncio
async def test_run_debug_passes_get_session_config():
  """run_debug should forward RunConfig.get_session_config to get_session."""
  from google.adk.sessions.base_session_service import GetSessionConfig

  session_service = InMemorySessionService()

  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )

  config = RunConfig(
      get_session_config=GetSessionConfig(num_recent_events=5),
  )

  events = await runner.run_debug(
      "hello",
      run_config=config,
      quiet=True,
  )

  assert len(events) >= 1
  assert events[0].author == "test_agent"


@pytest.mark.parametrize("verbose", [False, True])
async def test_run_debug_hides_thoughts_unless_verbose(capsys, verbose):
  """Console verbosity does not remove thoughts from the returned events."""

  class ThoughtAgent(BaseAgent):

    async def _run_async_impl(self, ctx):
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          content=types.Content(
              role="model",
              parts=[
                  types.Part(text="thinking ", thought=True),
                  types.Part(text="answer"),
              ],
          ),
      )

  runner = runners.InMemoryRunner(agent=ThoughtAgent(name="test_agent"))

  events = await runner.run_debug("hello", verbose=verbose)

  expected = "thinking answer" if verbose else "answer"
  assert capsys.readouterr().out == f"test_agent > {expected}\n"
  assert events[0].content.parts[0].thought is True


@pytest.mark.asyncio
async def test_get_session_config_limits_events():
  """Verify that num_recent_events actually limits loaded events."""
  from google.adk.sessions.base_session_service import GetSessionConfig

  session_service = InMemorySessionService()

  # Create session and add events.
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  for i in range(10):
    await session_service.append_event(
        session=session,
        event=Event(
            invocation_id=f"inv_{i}",
            author="user",
            content=types.Content(
                role="user", parts=[types.Part(text=f"message {i}")]
            ),
        ),
    )

  # Without config: should load all events.
  full_session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  assert len(full_session.events) == 10

  # With config: should limit events.
  limited_session = await session_service.get_session(
      app_name=TEST_APP_ID,
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      config=GetSessionConfig(num_recent_events=3),
  )
  assert len(limited_session.events) == 3


@pytest.mark.asyncio
async def test_run_async_rejects_user_function_call():
  """Verify that runner rejects user-authored messages with function calls."""
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  malicious_message = types.Content(
      role="user",
      parts=[
          types.Part(
              function_call=types.FunctionCall(
                  name="some_tool",
                  args={"key": "value"},
              )
          )
      ],
  )

  agen = runner.run_async(
      user_id=TEST_USER_ID,
      session_id=TEST_SESSION_ID,
      new_message=malicious_message,
  )

  with pytest.raises(ValueError, match="cannot contain function calls"):
    async with aclosing(agen) as a:
      async for _ in a:
        pass


def _llm_runner(mock_model: testing_utils.MockModel) -> Runner:
  return Runner(
      app_name=TEST_APP_ID,
      agent=LlmAgent(name="root_agent", model=mock_model),
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )


async def _stored_user_event_roles(runner: Runner) -> list[str | None]:
  session = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  return [
      event.content.role for event in session.events if event.author == "user"
  ]


@pytest.mark.parametrize("role", [None, "model", "system"])
async def test_run_async_stores_new_message_as_user_turn(role):
  """new_message is persisted as a user turn whatever role the caller set."""
  runner = _llm_runner(testing_utils.MockModel.create(responses=["ok"]))

  await _drain_events(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(role=role, parts=[types.Part(text="hi")]),
      )
  )

  assert await _stored_user_event_roles(runner) == ["user"]


@pytest.mark.parametrize("role", ["model", "system"])
async def test_run_async_sends_new_message_to_model_as_user_turn(role):
  """The model receives new_message as a user turn, not as its own output."""
  mock_model = testing_utils.MockModel.create(responses=["ok"])
  runner = _llm_runner(mock_model)

  await _drain_events(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.Content(role=role, parts=[types.Part(text="hi")]),
      )
  )

  assert [content.role for content in mock_model.requests[0].contents] == [
      "user"
  ]


@pytest.mark.parametrize("role", [None, "model"])
async def test_run_async_leaves_caller_new_message_unchanged(role):
  """Canonicalizing new_message leaves the caller's Content unchanged."""
  runner = _llm_runner(testing_utils.MockModel.create(responses=["ok"]))
  new_message = types.Content(role=role, parts=[types.Part(text="hi")])

  await _drain_events(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=new_message,
      )
  )

  assert new_message.role == role


async def test_run_async_accepts_user_content_new_message():
  """A types.UserContent new_message, whose role is frozen, runs normally."""
  runner = _llm_runner(testing_utils.MockModel.create(responses=["ok"]))

  events = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.UserContent(parts=[types.Part(text="hi")]),
      )
  ]

  assert [part.text for event in events for part in event.content.parts] == [
      "ok"
  ]


def test_runner_agent_is_a_class_attribute():
  """``agent`` must stay in ``dir(Runner)`` for callers that mock a Runner."""
  assert "agent" in dir(Runner)
  assert Runner.agent is None
  assert create_autospec(Runner).agent is not None


@pytest.mark.asyncio
async def test_runner_delegation_finds_active_task_scope_on_non_terminal_error():
  """find_active_task_scope ignores non-terminal errors; remains on active task."""
  session_service = InMemorySessionService()
  agent = LlmAgent(name="task_agent", mode="task")
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  # Simulate non-terminal error (validation failure)
  events = [
      Event(
          author="task_agent",
          invocation_id="inv-1",
          isolation_scope="scope-1",
          content=types.Content(
              parts=[
                  types.Part.from_function_response(
                      name=FINISH_TASK_TOOL_NAME,
                      response={"result": "Validation failed; retry"},
                  )
              ]
          ),
      )
  ]
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  session.events.extend(events)
  assert runners._find_active_task_scope(session) == ("scope-1", "inv-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result", [FINISH_TASK_SUCCESS_RESULT, FINISH_TASK_ERROR_RESULT]
)
async def test_runner_delegation_closes_active_task_scope_on_terminal_results(
    result,
):
  """find_active_task_scope returns None if the task scope has finished with a terminal result."""
  session_service = InMemorySessionService()
  agent = LlmAgent(name="task_agent", mode="task")
  runner = Runner(
      app_name=TEST_APP_ID, agent=agent, session_service=session_service
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  # Simulate terminal result
  events = [
      Event(
          author="task_agent",
          invocation_id="inv-1",
          isolation_scope="scope-1",
          content=types.Content(
              parts=[
                  types.Part.from_function_response(
                      name=FINISH_TASK_TOOL_NAME,
                      response={"result": result},
                  )
              ]
          ),
      )
  ]
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  session.events.extend(events)
  assert runners._find_active_task_scope(session) is None


def _isolated_event(scope: str, **kwargs: Any) -> Event:
  return Event(
      author=f"{scope}_worker",
      invocation_id="inv-1",
      isolation_scope=scope,
      **kwargs,
  )


@pytest.mark.parametrize(
    "events",
    [
        pytest.param(
            [
                _isolated_event(
                    "output",
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(name="q", args={})
                        ],
                    ),
                ),
                _isolated_event(
                    "output",
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text='{"columns": []}')],
                    ),
                    output={"columns": []},
                ),
                # A trailing state-delta flush without content keeps it closed.
                _isolated_event(
                    "output",
                    actions=EventActions(state_delta={"profile": {}}),
                ),
            ],
            id="output_then_state_flush",
        ),
        pytest.param(
            [
                _isolated_event(
                    "error", error_code="RuntimeError", error_message="boom"
                )
            ],
            id="unhandled_error",
        ),
        pytest.param(
            [
                _isolated_event(
                    "message",
                    node_info=NodeInfo(
                        path="wf@1/single_turn_worker@1",
                        message_as_output=True,
                    ),
                    content=types.Content(
                        role="model", parts=[types.Part.from_text(text="done")]
                    ),
                )
            ],
            id="message_as_output",
        ),
        pytest.param(
            [_isolated_event("route", actions=EventActions(route="branch_a"))],
            id="route",
        ),
        pytest.param(
            [
                _isolated_event(
                    "truncated_output",
                    finish_reason=types.FinishReason.MAX_TOKENS,
                    error_code=types.FinishReason.MAX_TOKENS,
                    output={"result": "ok"},
                )
            ],
            id="output_with_non_stop_finish_reason",
        ),
        pytest.param(
            [
                _isolated_event(
                    "truncated_route",
                    finish_reason=types.FinishReason.MAX_TOKENS,
                    error_code=types.FinishReason.MAX_TOKENS,
                    actions=EventActions(route="branch_b"),
                )
            ],
            id="route_with_non_stop_finish_reason",
        ),
    ],
)
def test_runner_closes_terminated_isolated_run(events: list[Event]):
  """An isolated run that ends without finish_task does not take user turns."""
  # Arrange
  session = Session(
      app_name=TEST_APP_ID,
      user_id=TEST_USER_ID,
      id=TEST_SESSION_ID,
      events=events,
  )

  # Act / Assert
  assert runners._find_active_task_scope(session) is None


@pytest.mark.asyncio
async def test_runner_keeps_task_scope_active_after_child_output():
  """A task scope stays open on a clarifying question or non-stop finish."""
  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  session.events.extend([
      # Child helper inside the task scope emits an output.
      Event(
          author="child_helper",
          invocation_id="inv-1",
          isolation_scope="task_scope_1",
          content=types.Content(
              role="model",
              parts=[types.Part.from_text(text="helper result")],
          ),
          output="helper result",
      ),
      # Parent task agent then asks the user a clarifying question whose turn
      # ended with a non-STOP finish_reason (setting error_code).
      Event(
          author="task_agent",
          invocation_id="inv-1",
          isolation_scope="task_scope_1",
          finish_reason=types.FinishReason.MAX_TOKENS,
          error_code=types.FinishReason.MAX_TOKENS,
          content=types.Content(
              role="model",
              parts=[
                  types.Part.from_text(text="Which environment do you want?")
              ],
          ),
      ),
      # A prompt_feedback.block_reason turn sets error_code with finish_reason
      # None; it must also leave the active task scope open.
      Event(
          author="task_agent",
          invocation_id="inv-1",
          isolation_scope="task_scope_1",
          finish_reason=None,
          error_code=types.BlockedReason.SAFETY,
      ),
  ])

  assert runners._find_active_task_scope(session) == ("task_scope_1", "inv-1")


@pytest.mark.asyncio
async def test_runner_keeps_isolation_scope_active_on_request_input_interrupt():
  """An isolated scope paused on a request_input interrupt remains active."""
  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  request_input_call = types.Part.from_function_call(
      name="adk_request_input",
      args={"message": "Approve deployment?"},
  )
  request_input_call.function_call.id = "interrupt-1"
  session.events.extend([
      Event(
          author="child_helper",
          invocation_id="inv-1",
          isolation_scope="isolated_hitl_scope",
          content=types.Content(
              role="model",
              parts=[types.Part.from_text(text="prepared plan")],
          ),
          output="prepared plan",
      ),
      Event(
          author="hitl_worker",
          invocation_id="inv-1",
          isolation_scope="isolated_hitl_scope",
          content=types.Content(
              role="model",
              parts=[request_input_call],
          ),
          long_running_tool_ids=["interrupt-1"],
      ),
  ])

  assert runners._find_active_task_scope(session) == (
      "isolated_hitl_scope",
      "inv-1",
  )


@pytest.mark.asyncio
async def test_runner_abort_closes_only_its_own_invocation_in_scope():
  """An abort in a later invocation does not close an earlier one."""
  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  session.events.extend([
      Event(
          author="task_agent",
          invocation_id="inv-1",
          isolation_scope="shared_scope",
          content=types.Content(
              role="model",
              parts=[types.Part.from_text(text="Waiting for confirmation")],
          ),
      ),
      Event(
          author="task_agent",
          invocation_id="inv-2",
          isolation_scope="shared_scope",
          error_code="INVOCATION_ABORTED",
          error_message="Invocation was aborted by client.",
      ),
  ])

  assert runners._find_active_task_scope(session) == (
      "shared_scope",
      "inv-1",
  )


@pytest.mark.asyncio
async def test_runner_reopens_finish_task_scope_on_later_invocation():
  """A finish_task-closed scope opens a fresh run on a later invocation."""
  intake = LlmAgent(
      name="intake",
      mode="task",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name=FINISH_TASK_TOOL_NAME,
                  args={"result": "Booked Tokyo hotel"},
              ),
              "Which Paris hotel?",
              types.Part.from_function_call(
                  name=FINISH_TASK_TOOL_NAME,
                  args={"result": "Booked Paris Ritz"},
              ),
          ]
      ),
  )
  wf = Workflow(name="wf", edges=[(START, intake)])
  runner = testing_utils.InMemoryRunner(
      app=App(name="test_reopen_finish_task_scope", root_agent=wf)
  )

  inv1_events = await runner.run_async(
      testing_utils.UserContent("Book hotel in Tokyo")
  )
  session = await runner.runner.session_service.get_session(
      app_name=runner.runner.app_name,
      user_id="test_user",
      session_id=runner.session_id,
  )
  assert runners._find_active_task_scope(session) is None

  inv2_events = await runner.run_async(
      testing_utils.UserContent("Book hotel in Paris")
  )
  session = await runner.runner.session_service.get_session(
      app_name=runner.runner.app_name,
      user_id="test_user",
      session_id=runner.session_id,
  )
  inv2_id = inv2_events[0].invocation_id
  assert inv2_id != inv1_events[0].invocation_id
  assert runners._find_active_task_scope(session) == (
      "wf@1/intake@1",
      inv2_id,
  )

  followup_events = await runner.run_async(testing_utils.UserContent("Ritz"))
  session = await runner.runner.session_service.get_session(
      app_name=runner.runner.app_name,
      user_id="test_user",
      session_id=runner.session_id,
  )
  assert followup_events[0].invocation_id == inv2_id
  assert runners._find_active_task_scope(session) is None


@pytest.mark.asyncio
async def test_runner_routes_follow_up_turn_to_root_after_isolated_node_completes():
  """A completed isolated node run does not hijack the next top-level turn."""
  worker: Any = LlmAgent(
      name="worker",
      model=testing_utils.MockModel.create(responses=["worker_done", "done_2"]),
      mode="single_turn",
  )

  seen_unscoped_turns: list[int] = []

  @node(rerun_on_resume=True)
  async def driver(*, ctx, node_input):
    result = await ctx.run_node(
        worker,
        node_input=node_input,
        override_isolation_scope="scope_state",
    )
    unscoped_user_events = [
        e
        for e in ctx.session.events
        if e.author == "user" and e.isolation_scope is None
    ]
    seen_unscoped_turns.append(len(unscoped_user_events))
    yield Event(output=result if result is not None else "ok")

  wf = Workflow(name="wf", edges=[(START, driver)])
  runner = testing_utils.InMemoryRunner(
      app=App(name="test_isolated_close", root_agent=wf)
  )

  await runner.run_async(testing_utils.UserContent("first turn"))
  session = await runner.runner.session_service.get_session(
      app_name=runner.runner.app_name,
      user_id="test_user",
      session_id=runner.session_id,
  )
  assert runners._find_active_task_scope(session) is None

  await runner.run_async(testing_utils.UserContent("second turn"))

  assert seen_unscoped_turns == [1, 2]


def test_find_active_task_scope_reopens_after_contentless_interrupt_event():
  """A contentless interrupt event in the same run reopens a completed scope."""
  session = Session(
      id=TEST_SESSION_ID,
      user_id=TEST_USER_ID,
      app_name=TEST_APP_ID,
      events=[
          Event(
              author="step_1",
              invocation_id="inv_1",
              isolation_scope="shared_scope",
              output="step_1_done",
          ),
          Event(
              author="step_2",
              invocation_id="inv_1",
              isolation_scope="shared_scope",
              long_running_tool_ids={"lro_1"},
          ),
      ],
  )

  assert runners._find_active_task_scope(session) == ("shared_scope", "inv_1")


@pytest.mark.asyncio
async def test_runner_picks_coordinator_when_has_remote_a2a_task_subagent():
  """Runner runs coordinator, not sub-agent, when RemoteA2aAgent is in task mode."""
  session_service = InMemorySessionService()

  sub_agent = RemoteA2aAgent(
      name="remote_task_agent",
      agent_card="https://example.com/rpc",
      mode="task",
  )

  # Coordinator LlmAgent in chat mode
  coordinator = LlmAgent(
      name="coordinator", mode="chat", sub_agents=[sub_agent]
  )
  sub_agent.parent_agent = coordinator

  runner = Runner(
      app_name=TEST_APP_ID, agent=coordinator, session_service=session_service
  )
  await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  # Simulate some events so _find_agent_to_run would be called on resume.
  events = [
      Event(
          author="remote_task_agent",
          invocation_id="inv-1",
          isolation_scope="scope-1",
          content=types.Content(parts=[types.Part(text="task progress")]),
      )
  ]
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  session.events.extend(events)

  # Mock _run_node_async to just yield a dummy event and return
  async def mock_run_node_async(*args, **kwargs):
    yield Event(
        author="system",
        content=types.Content(parts=[types.Part(text="dummy")]),
    )

  with patch.object(
      runner, "_run_node_async", side_effect=mock_run_node_async
  ) as mock_run_node:
    # Run with new message (resume-like)
    async for _ in runner.run_async(
        user_id=TEST_USER_ID,
        session_id=TEST_SESSION_ID,
        new_message=types.Content(parts=[types.Part(text="user reply")]),
    ):
      pass

    # Verify that _run_node_async was called with the coordinator (self.agent)
    # not the sub_agent.
    assert mock_run_node.call_count == 1
    called_node = mock_run_node.call_args[1].get("node")
    assert called_node == coordinator


@pytest.mark.asyncio
async def test_run_async_does_not_leak_context_base_node():
  """Caller OpenTelemetry context is preserved during run_async iteration for BaseNode."""
  from typing import Any

  from google.adk.agents.context import Context
  from google.adk.workflow._base_node import BaseNode
  from opentelemetry import context as otel_context

  class _TestEchoNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield "echo"

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      node=_TestEchoNode(name="test_node"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  test_key = otel_context.create_key("test_key_node")
  token = otel_context.attach(
      otel_context.set_value(test_key, "caller_val_node")
  )
  caller_ctx = otel_context.get_current()
  try:
    events = []
    async with aclosing(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id=TEST_SESSION_ID,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
        )
    ) as agen:
      async for event in agen:
        assert otel_context.get_current() == caller_ctx
        assert otel_context.get_value(test_key) == "caller_val_node"
        events.append(event)
    assert events
    assert otel_context.get_current() == caller_ctx
  finally:
    otel_context.detach(token)


@pytest.mark.asyncio
async def test_run_async_does_not_leak_context_base_agent():
  """Caller OpenTelemetry context is preserved during run_async iteration for BaseAgent."""
  from opentelemetry import context as otel_context

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockAgent("test_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  test_key = otel_context.create_key("test_key_agent")
  token = otel_context.attach(
      otel_context.set_value(test_key, "caller_val_agent")
  )
  caller_ctx = otel_context.get_current()
  try:
    events = []
    async with aclosing(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id=TEST_SESSION_ID,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
        )
    ) as agen:
      async for event in agen:
        assert otel_context.get_current() == caller_ctx
        assert otel_context.get_value(test_key) == "caller_val_agent"
        events.append(event)
    assert events
    assert otel_context.get_current() == caller_ctx
  finally:
    otel_context.detach(token)


@pytest.mark.asyncio
async def test_run_node_async_forwards_to_node_runner_utils():
  """Runner._run_node_async delegates to _node_runner_utils.run_node_async."""
  from google.adk.workflow import _node_runner_utils

  runner = Runner(
      app_name="test_app",
      agent=MockLlmAgent("root_agent"),
      session_service=InMemorySessionService(),
  )
  with mock.patch.object(_node_runner_utils, "run_node_async") as mock_run:

    async def _dummy(*args, **kwargs):
      if False:
        yield

    mock_run.return_value = _dummy()
    events = []
    async for e in runner._run_node_async(user_id="u", session_id="s"):
      events.append(e)
    mock_run.assert_called_once()


@pytest.mark.asyncio
async def test_run_async_does_not_leak_context_llm_agent():
  """Caller OpenTelemetry context is preserved during run_async iteration for LlmAgent."""
  from opentelemetry import context as otel_context

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockLlmAgent("test_llm_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  test_key = otel_context.create_key("test_key_llm")
  token = otel_context.attach(
      otel_context.set_value(test_key, "caller_val_llm")
  )
  caller_ctx = otel_context.get_current()
  try:
    events = []
    async with aclosing(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id=TEST_SESSION_ID,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
        )
    ) as agen:
      async for event in agen:
        assert otel_context.get_current() == caller_ctx
        assert otel_context.get_value(test_key) == "caller_val_llm"
        events.append(event)
    assert events
    assert otel_context.get_current() == caller_ctx
  finally:
    otel_context.detach(token)


@pytest.mark.asyncio
async def test_run_live_does_not_leak_context():
  """Caller OpenTelemetry context is preserved during run_live iteration."""
  from google.adk.live import LiveRequestQueue
  from opentelemetry import context as otel_context

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=MockLiveAgent("test_live_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )

  live_queue = LiveRequestQueue()
  test_key = otel_context.create_key("test_key_live")
  token = otel_context.attach(
      otel_context.set_value(test_key, "caller_val_live")
  )
  caller_ctx = otel_context.get_current()
  try:
    events = []
    async with aclosing(
        runner.run_live(
            user_id=TEST_USER_ID,
            session_id=TEST_SESSION_ID,
            live_request_queue=live_queue,
        )
    ) as agen:
      async for event in agen:
        assert otel_context.get_current() == caller_ctx
        assert otel_context.get_value(test_key) == "caller_val_live"
        events.append(event)
    assert events
    assert otel_context.get_current() == caller_ctx
  finally:
    otel_context.detach(token)


@pytest.mark.asyncio
async def test_base_agent_run_async_does_not_leak_context():
  """Caller OpenTelemetry context is preserved during BaseAgent.run_async iteration."""
  from google.adk.plugins.plugin_manager import PluginManager
  from opentelemetry import context as otel_context

  agent = MockAgent("test_agent")
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  inv_ctx = InvocationContext(
      session=session,
      session_service=session_service,
      plugin_manager=PluginManager(),
      agent=agent,
      invocation_id="inv_test",
  )

  test_key = otel_context.create_key("test_key_base_agent_run_async")
  token = otel_context.attach(
      otel_context.set_value(test_key, "caller_val_base_agent_run_async")
  )
  caller_ctx = otel_context.get_current()
  try:
    events = []
    async with aclosing(agent.run_async(parent_context=inv_ctx)) as agen:
      async for event in agen:
        assert otel_context.get_current() == caller_ctx
        assert (
            otel_context.get_value(test_key)
            == "caller_val_base_agent_run_async"
        )
        events.append(event)
    assert events
    assert otel_context.get_current() == caller_ctx
  finally:
    otel_context.detach(token)


@pytest.mark.asyncio
async def test_base_agent_run_live_does_not_leak_context():
  """Caller OpenTelemetry context is preserved during BaseAgent.run_live iteration."""
  from google.adk.plugins.plugin_manager import PluginManager
  from opentelemetry import context as otel_context

  agent = MockLiveAgent("test_live_agent")
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  inv_ctx = InvocationContext(
      session=session,
      session_service=session_service,
      plugin_manager=PluginManager(),
      agent=agent,
      invocation_id="inv_test_live",
  )

  test_key = otel_context.create_key("test_key_base_agent_run_live")
  token = otel_context.attach(
      otel_context.set_value(test_key, "caller_val_base_agent_run_live")
  )
  caller_ctx = otel_context.get_current()
  try:
    events = []
    async with aclosing(agent.run_live(parent_context=inv_ctx)) as agen:
      async for event in agen:
        assert otel_context.get_current() == caller_ctx
        assert (
            otel_context.get_value(test_key) == "caller_val_base_agent_run_live"
        )
        events.append(event)
    assert events
    assert otel_context.get_current() == caller_ctx
  finally:
    otel_context.detach(token)


@pytest.mark.asyncio
async def test_setup_context_for_new_invocation_restores_branch_for_subagent():
  """Tests that _setup_context_for_new_invocation restores ic.branch for non-root agent."""
  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  sub_agent = MockLlmAgent("worker", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  app = App(name="test_app", root_agent=root_agent)
  runner = Runner(app=app, session_service=session_service)

  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  # A frame event (function call) authored by the sub-agent on its branch.
  event = Event(
      invocation_id="inv_1",
      author="worker",
      branch="worker@1",
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(name="t", id="fc-1", args={})
              )
          ]
      ),
  )
  await session_service.append_event(session, event)

  ic = await runner._setup_context_for_new_invocation(
      session=session,
      new_message=types.Content(parts=[types.Part.from_text(text="new msg")]),
      run_config=RunConfig(),
      state_delta=None,
      invocation_id="inv_2",
  )
  assert ic.agent == sub_agent
  assert ic.branch == "worker@1"


@pytest.mark.asyncio
async def test_append_user_event_leaves_root_context_branch_alone():
  """A child branch stamped on the user event must not become ic.branch.

  `stamp_event_branch_context` puts the branch of the matching function call on
  the event, which for a nested tool call is a child branch. Copying that back
  onto the invocation context moved the root onto that child, and every later
  event in the invocation inherited it.
  """
  session_service = InMemorySessionService()
  agent = MockLlmAgent("coordinator")
  app = App(name="test_app", root_agent=agent)
  runner = Runner(app=app, session_service=session_service)

  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  ic = InvocationContext(
      session_service=session_service,
      invocation_id="inv_1",
      agent=agent,
      session=session,
      run_config=RunConfig(),
  )
  ic.branch = None

  # Stamping is what puts a child branch on the event; the root must not follow.
  with mock.patch.object(
      runners,
      "_stamp_event_branch_context",
      lambda ic, event: setattr(event, "branch", "coordinator@1.tool@2"),
  ):
    event = await runner._append_user_event(
        ic, types.Content(parts=[types.Part.from_text(text="hi")])
    )

  assert event.branch == "coordinator@1.tool@2"
  assert ic.branch is None


@pytest.mark.asyncio
async def test_setup_context_restores_branch_for_resumed_subagent():
  """Tests that _setup_context_for_resumed_invocation restores ic.branch when resuming a subagent."""
  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  sub_agent = MockLlmAgent("worker", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = Runner(app=app, session_service=session_service)

  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  event1 = Event(
      invocation_id="inv_1",
      author="user",
      content=types.Content(parts=[types.Part.from_text(text="start")]),
  )
  event2 = Event(
      invocation_id="inv_1",
      author="worker",
      branch="worker@1",
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(name="t", id="fc-1", args={})
              )
          ]
      ),
  )
  await session_service.append_event(session, event1)
  await session_service.append_event(session, event2)

  ic = await runner._setup_context_for_resumed_invocation(
      session=session,
      new_message=types.Content(parts=[types.Part.from_text(text="continue")]),
      invocation_id="inv_1",
      run_config=RunConfig(),
      state_delta=None,
  )
  assert ic.agent == sub_agent
  assert ic.branch == "worker@1"


@pytest.mark.asyncio
async def test_run_node_restores_branch_on_function_response_resume():
  """Resuming a node with a function response restores its historical branch.

  The resume message is a function response whose originating call was authored
  on the node's branch, exercising both the history restore and the user-event
  branch assignment.
  """
  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  node_agent = MockLlmAgent("node_agent", parent_agent=root_agent)
  root_agent.sub_agents = [node_agent]
  app = App(name="test_app", root_agent=root_agent)
  runner = Runner(app=app, session_service=session_service)

  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  # The node's own frame event: a function call on its branch.
  event = Event(
      invocation_id="inv_1",
      author="node_agent",
      branch="node_agent@1",
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name="get_input", id="fc-1", args={}
                  )
              )
          ]
      ),
  )
  await session_service.append_event(session, event)

  resume_msg = types.Content(
      role="user",
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name="get_input", id="fc-1", response={}
              )
          )
      ],
  )

  events = []
  async for ev in runner._run_node_async(
      user_id="user_1",
      session_id="session_1",
      new_message=resume_msg,
      node=node_agent,
  ):
    events.append(ev)

  model_events = [e for e in events if e.author == "node_agent"]
  assert model_events
  assert model_events[0].branch == "node_agent@1"


@pytest.mark.asyncio
async def test_resumed_invocation_ignores_branch_from_other_invocation():
  """Invocation-scoping: a resumed sub-agent does not inherit a stale branch.

  The only branched ``worker`` event lives in a *different* invocation
  (``inv_0``). Scoping the branch scan to the resumed invocation (``inv_1``)
  must prevent that stale branch from being restored.
  """
  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  sub_agent = MockLlmAgent("worker", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = Runner(app=app, session_service=session_service)

  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  # Stale frame event authored by "worker" in a previous invocation.
  stale = Event(
      invocation_id="inv_0",
      author="worker",
      branch="worker@stale",
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(name="t", id="fc-0", args={})
              )
          ]
      ),
  )
  # Current invocation to resume: only a user message, no worker branch yet.
  user_evt = Event(
      invocation_id="inv_1",
      author="user",
      content=types.Content(parts=[types.Part.from_text(text="start")]),
  )
  await session_service.append_event(session, stale)
  await session_service.append_event(session, user_evt)

  ic = await runner._setup_context_for_resumed_invocation(
      session=session,
      new_message=types.Content(parts=[types.Part.from_text(text="continue")]),
      invocation_id="inv_1",
      run_config=RunConfig(),
      state_delta=None,
  )
  assert ic.agent == sub_agent
  # Must NOT have inherited the stale branch from inv_0.
  assert ic.branch != "worker@stale"
  assert ic.branch is None


@pytest.mark.asyncio
async def test_restore_prefers_agent_frame_over_tool_message_branch():
  """A tool message must not win over the agent's own frame branch.

  ``functions.py`` authors a tool's user-facing message under the agent's name
  and ``base_agent.py`` stamps it with the agent's node path, yet it carries the
  tool's branch. The restore must use the agent's own frame event instead.
  """
  from google.adk.events.event import NodeInfo

  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  sub_agent = MockLlmAgent("worker", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = Runner(app=app, session_service=session_service)

  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  user_evt = Event(
      invocation_id="inv_1",
      author="user",
      content=types.Content(parts=[types.Part.from_text(text="start")]),
  )
  # The agent's own frame event, on the agent's branch.
  worker_frame = Event(
      invocation_id="inv_1",
      author="worker",
      branch="worker@1",
      content=types.Content(
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name="do", id="fc-1", args={}
                  )
              )
          ]
      ),
  )
  # A tool message: agent name + agent node path, but the TOOL's branch.
  # Appended last so it is the most recent match in the reverse scan.
  tool_msg = Event(
      invocation_id="inv_1",
      author="worker",
      branch="do@fc-1",
      node_info=NodeInfo(path="coordinator/worker"),
      content=types.Content(parts=[types.Part.from_text(text="tool output")]),
  )
  await session_service.append_event(session, user_evt)
  await session_service.append_event(session, worker_frame)
  await session_service.append_event(session, tool_msg)

  ic = await runner._setup_context_for_resumed_invocation(
      session=session,
      new_message=types.Content(parts=[types.Part.from_text(text="continue")]),
      invocation_id="inv_1",
      run_config=RunConfig(),
      state_delta=None,
  )
  assert ic.agent == sub_agent
  # The tool's branch must not have won.
  assert ic.branch == "worker@1"


@pytest.mark.asyncio
async def test_restore_branch_for_non_resumable_subagent_text_turn():
  """A non-resumable sub-agent that ended on a text turn keeps its branch.

  Agent-state checkpoints are only emitted when the app is resumable, so a
  non-resumable sub-agent may leave nothing behind but a plain text event. That
  event still carries the agent's branch and must be eligible for restore.
  """
  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  sub_agent = MockLlmAgent("worker", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  # Not resumable: no agent_state / end_of_agent events are ever emitted.
  app = App(name="test_app", root_agent=root_agent)
  runner = Runner(app=app, session_service=session_service)

  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  # The sub-agent's only trace is a plain text turn on its branch.
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="worker",
          branch="worker@1",
          content=types.Content(parts=[types.Part.from_text(text="done")]),
      ),
  )

  ic = await runner._setup_context_for_new_invocation(
      session=session,
      new_message=types.Content(parts=[types.Part.from_text(text="next")]),
      run_config=RunConfig(),
      state_delta=None,
      invocation_id="inv_2",
  )
  assert ic.agent == sub_agent
  assert ic.branch == "worker@1"


@pytest.mark.asyncio
async def test_run_live_restores_branch_for_non_root_agent():
  """run_live restores a non-root agent's branch from history."""

  class MockLiveLlmAgent(MockLlmAgent):
    """Transferable agent whose live turn reports the context branch."""

    async def _run_live_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          branch=invocation_context.branch,
          content=types.Content(
              role="model", parts=[types.Part(text="live hello")]
          ),
      )

  session_service = InMemorySessionService()
  root_agent = MockLiveLlmAgent("coordinator")
  sub_agent = MockLiveLlmAgent("worker", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  runner = Runner(
      app_name="live_app",
      agent=root_agent,
      session_service=session_service,
  )

  session = await session_service.create_session(
      app_name="live_app", user_id="user_1", session_id="session_1"
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="worker",
          branch="worker@1",
          content=types.Content(parts=[types.Part.from_text(text="earlier")]),
      ),
  )

  from google.adk.live import LiveRequestQueue

  live_queue = LiveRequestQueue()
  agen = runner.run_live(
      user_id="user_1",
      session_id="session_1",
      live_request_queue=live_queue,
  )
  event = await agen.__anext__()
  await agen.aclose()

  # The resumed sub-agent runs on its historical branch, not the root branch.
  assert event.author == "worker"
  assert event.branch == "worker@1"


@pytest.mark.asyncio
async def test_restore_keeps_sub_branch_keyed_by_function_call_id():
  """A sub-agent branch keyed by a function call id is restored, not skipped."""
  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  sub_agent = MockLlmAgent("worker", parent_agent=root_agent)
  root_agent.sub_agents = [sub_agent]
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = Runner(app=app, session_service=session_service)
  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="user",
          content=types.Content(parts=[types.Part.from_text(text="start")]),
      ),
  )
  # The sub-agent's own branch, keyed by a function call recorded in the
  # session -- the shape `AgentTool` produces.
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="worker",
          branch="coordinator.worker@fc-1",
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name="dig", id="fc-1", args={}
                      )
                  )
              ]
          ),
      ),
  )

  ic = await runner._setup_context_for_resumed_invocation(
      session=session,
      new_message=types.Content(parts=[types.Part.from_text(text="continue")]),
      invocation_id="inv_1",
      run_config=RunConfig(),
      state_delta=None,
  )
  assert ic.agent == sub_agent
  assert ic.branch == "coordinator.worker@fc-1"


@pytest.mark.asyncio
async def test_run_async_with_mock_session_service_does_not_corrupt_branch():
  """A mock session service returning a Mock from append_event does not corrupt ic.branch."""
  mock_session_service = mock.AsyncMock(spec=BaseSessionService)
  mock_session = Session(
      id="session_1", app_name="test_app", user_id="user_1", events=[], state={}
  )
  mock_session_service.create_session.return_value = mock_session
  mock_session_service.get_session.return_value = mock_session

  root_agent = MockLlmAgent("coordinator")
  runner = Runner(
      app_name="test_app",
      agent=root_agent,
      session_service=mock_session_service,
  )

  events = []
  async for event in runner.run_async(
      user_id="user_1",
      session_id="session_1",
      new_message=types.Content(parts=[types.Part.from_text(text="hello")]),
  ):
    events.append(event)

  assert len(events) == 1
  assert events[0].branch is None


@pytest.mark.asyncio
async def test_resume_finds_user_message_whose_text_is_not_the_first_part():
  """A multimodal user turn can be resumed even when text is not `parts[0]`.

  A user who attaches an image and then asks about it produces
  `[image, text]`. Matching only `parts[0].text` misses that message, and the
  resume path turns "not found" into a hard error.
  """
  session_service = InMemorySessionService()
  root_agent = MockLlmAgent("coordinator")
  app = App(
      name="test_app",
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = Runner(app=app, session_service=session_service)
  session = await session_service.create_session(
      app_name="test_app", user_id="user_1", session_id="session_1"
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="user",
          content=types.Content(
              role="user",
              parts=[
                  types.Part(
                      inline_data=types.Blob(
                          mime_type="image/png", data=b"\x89PNG"
                      )
                  ),
                  types.Part(text="what is in this picture?"),
              ],
          ),
      ),
  )

  ic = await runner._setup_context_for_resumed_invocation(
      session=session,
      new_message=None,
      invocation_id="inv_1",
      run_config=RunConfig(),
      state_delta=None,
  )

  assert ic.user_content is not None
  assert ic.user_content.parts[1].text == "what is in this picture?"


def test_find_user_message_for_invocation_finds_image_only_message():
  """An image-only message with no text is still treated as the user message."""
  session_service = InMemorySessionService()
  runner = Runner(
      app=App(name="test_app", root_agent=MockLlmAgent("coordinator")),
      session_service=session_service,
  )
  image_only = Event(
      invocation_id="inv_1",
      author="user",
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  inline_data=types.Blob(mime_type="image/png", data=b"\x89PNG")
              )
          ],
      ),
  )
  assert (
      runner._find_user_message_for_invocation([image_only], "inv_1")
      == image_only.content
  )


def _fc_part(name: str, call_id: str) -> types.Part:
  return types.Part(
      function_call=types.FunctionCall(name=name, id=call_id, args={})
  )


def _fr_part(name: str, call_id: str) -> types.Part:
  return types.Part(
      function_response=types.FunctionResponse(
          name=name, id=call_id, response={}
      )
  )


@pytest.mark.asyncio
async def test_resolve_invocation_id_rejects_responses_from_two_invocations():
  """Every response is checked, not just the first one.

  A message answering several calls at once must resolve to a single
  invocation. Inspecting only `function_responses[0]` would attribute the
  remaining responses to whichever invocation happened to come first.
  """
  session_service = InMemorySessionService()
  runner = Runner(
      app=App(name="test_app", root_agent=MockLlmAgent("root")),
      session_service=session_service,
  )
  session = await session_service.create_session(
      app_name="test_app", user_id="u", session_id="s"
  )
  for inv, call_id in (("inv_a", "fc-a"), ("inv_b", "fc-b")):
    await session_service.append_event(
        session,
        Event(
            invocation_id=inv,
            author="root",
            content=types.Content(parts=[_fc_part("t", call_id)]),
        ),
    )

  both = types.Content(
      role="user", parts=[_fr_part("t", "fc-a"), _fr_part("t", "fc-b")]
  )
  with pytest.raises(ValueError, match="resolve to multiple invocations"):
    runner._resolve_invocation_id(session, both, None)
  assert (
      runner._resolve_invocation_id_from_fr(session, both, strict=False) is None
  )


@pytest.mark.asyncio
async def test_resolve_invocation_id_accepts_responses_from_one_invocation():
  """Several responses to calls from the same invocation still resolve."""
  session_service = InMemorySessionService()
  runner = Runner(
      app=App(name="test_app", root_agent=MockLlmAgent("root")),
      session_service=session_service,
  )
  session = await session_service.create_session(
      app_name="test_app", user_id="u", session_id="s"
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_a",
          author="root",
          content=types.Content(
              parts=[_fc_part("t", "fc-a"), _fc_part("t", "fc-b")]
          ),
      ),
  )

  both = types.Content(
      role="user", parts=[_fr_part("t", "fc-a"), _fr_part("t", "fc-b")]
  )
  assert runner._resolve_invocation_id(session, both, None) == "inv_a"


_IMAGE_MESSAGE = types.Content(
    role="user",
    parts=[
        types.Part(
            inline_data=types.Blob(mime_type="image/png", data=b"png_bytes")
        )
    ],
)


def _user_events_for(session: Session, invocation_id: str) -> list[Event]:
  return [
      event
      for event in session.events
      if event.author == "user" and event.invocation_id == invocation_id
  ]


async def _drain_events(agen) -> None:
  async with aclosing(agen) as events:
    async for _ in events:
      pass


def _user_message(text: str) -> types.Content:
  """A fresh Content per call: run_async mutates `role` on the object it gets."""
  return types.Content(role="user", parts=[types.Part(text=text)])


@pytest.mark.asyncio
async def test_resumable_retry_with_same_message_appends_one_user_event():
  """Resuming an invocation with the same new_message must not duplicate it.

  Regression test for https://github.com/google/adk-python/issues/4506.

  Setup: a resumable app runs one invocation to completion.
  Act: run_async again with that invocation_id and an identical new_message.
  Assert: the invocation still holds exactly one user event.
  """
  session_service = InMemorySessionService()
  runner = Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=MockAgent("root_agent"),
          resumability_config=ResumabilityConfig(is_resumable=True),
      ),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )
  await _drain_events(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          new_message=_user_message("hello"),
      )
  )
  started = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  invocation_id = next(
      event for event in started.events if event.author == "user"
  ).invocation_id

  await _drain_events(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          invocation_id=invocation_id,
          new_message=_user_message("hello"),
      )
  )

  stored = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  assert len(_user_events_for(stored, invocation_id)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_cls", [MockAgent, MockLlmAgent])
@pytest.mark.parametrize(
    "message",
    [_user_message("hello"), _IMAGE_MESSAGE],
    ids=["text", "multimodal"],
)
async def test_retry_with_same_message_appends_one_user_event(
    agent_cls, message
):
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=agent_cls("root_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  for _ in range(2):
    await _drain_events(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id=session.id,
            invocation_id="inv-retry-test",
            new_message=message,
        )
    )

  stored = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  assert len(_user_events_for(stored, "inv-retry-test")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_cls", [MockAgent, MockLlmAgent])
async def test_retry_does_not_retrigger_on_user_message_callback(agent_cls):
  """Retrying an invocation must not re-run plugin on_user_message callbacks."""
  callback_calls = []

  class CountingPlugin(BasePlugin):

    def __init__(self):
      super().__init__(name="counting_plugin")

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
      callback_calls.append(user_message)
      return None

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=agent_cls("root_agent"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      plugins=[CountingPlugin()],
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  for _ in range(2):
    await _drain_events(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id=session.id,
            invocation_id="inv-callback-test",
            new_message=_user_message("hello"),
        )
    )

  assert len(callback_calls) == 1


@pytest.mark.asyncio
async def test_node_runner_passes_modified_user_message_as_node_input():
  """A modified user message from on_user_message_callback must update node_input."""
  from typing import Any

  from google.adk.agents.context import Context
  from google.adk.workflow._base_node import BaseNode

  received_node_inputs = []

  class InputRecordingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      received_node_inputs.append(node_input)
      yield "done"

  class ModifyingPlugin(BasePlugin):

    def __init__(self):
      super().__init__(name="modifying_plugin")

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
      return types.Content(
          role="user", parts=[types.Part(text="modified text")]
      )

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      node=InputRecordingNode(name="recorder"),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
      plugins=[ModifyingPlugin()],
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  await _drain_events(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          new_message=_user_message("original text"),
      )
  )

  assert len(received_node_inputs) == 1
  assert received_node_inputs[0].parts[0].text == "modified text"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "follow_up", ["London", "book a flight"], ids=["distinct", "repeated"]
)
async def test_new_turn_joins_paused_task_instead_of_being_dropped(follow_up):
  """A follow-up message must reach the session while a task is paused.

  The paused task's invocation id is reused so the task agent sees the message,
  and the message is stamped with the task's isolation scope. That reuse is a
  new user turn, not a replay of the turn that opened the task, so it must not
  be treated as a retry. What separates the two is where the invocation id came
  from, not what the message says, so a user who repeats themselves is still
  heard. The node must also be driven with that new turn rather than with the
  content of the turn whose invocation id was borrowed.
  """
  from typing import Any

  from google.adk.agents.context import Context
  from google.adk.workflow._base_node import BaseNode

  received_node_inputs = []

  class QuietNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      received_node_inputs.append(node_input)
      yield "done"

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      node=QuietNode(name="quiet"),
      session_service=session_service,
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  # The coordinator delegated to a task agent, which replied without finishing
  # the task, so scope "fc-1" is still open.
  delegation = types.Part.from_function_call(name="task_agent", args={})
  delegation.function_call.id = "fc-1"
  for event in [
      Event(
          author="user",
          invocation_id="inv-1",
          content=_user_message("book a flight"),
      ),
      Event(
          author="coordinator",
          invocation_id="inv-1",
          content=types.Content(role="model", parts=[delegation]),
      ),
      Event(
          author="task_agent",
          invocation_id="inv-1",
          isolation_scope="fc-1",
          content=types.Content(
              role="model", parts=[types.Part(text="which city?")]
          ),
      ),
  ]:
    await session_service.append_event(session=session, event=event)

  await _drain_events(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          new_message=_user_message(follow_up),
      )
  )

  stored = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  user_events = _user_events_for(stored, "inv-1")
  assert [event.content.parts[0].text for event in user_events] == [
      "book a flight",
      follow_up,
  ]
  assert user_events[-1].isolation_scope == "fc-1"
  assert [content.parts[0].text for content in received_node_inputs] == [
      follow_up
  ]


@pytest.mark.asyncio
async def test_retry_is_deduplicated_even_when_a_plugin_rewrote_the_message():
  """A retry is recognised by its invocation id, not by comparing content.

  ``on_user_message_callback`` may rewrite the message before it is stored, so
  the stored user content need not equal what the caller re-sends.
  """
  from typing import Any

  from google.adk.agents.context import Context
  from google.adk.workflow._base_node import BaseNode

  class QuietNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield "done"

  class NormalizingPlugin(BasePlugin):

    def __init__(self):
      super().__init__(name="normalizing_plugin")
      self.calls = 0

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
      self.calls += 1
      return types.Content(
          role="user",
          parts=[types.Part(text=user_message.parts[0].text.strip())],
      )

  session_service = InMemorySessionService()
  plugin = NormalizingPlugin()
  runner = Runner(
      app_name=TEST_APP_ID,
      node=QuietNode(name="quiet"),
      session_service=session_service,
      plugins=[plugin],
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  for _ in range(2):
    await _drain_events(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id=session.id,
            invocation_id="inv-retry",
            new_message=_user_message("  book a flight  "),
        )
    )

  stored = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session.id
  )
  assert len(_user_events_for(stored, "inv-retry")) == 1
  assert plugin.calls == 1


@pytest.mark.asyncio
async def test_run_async_early_close_executes_after_run_plugin():
  """Closing runner.run_async early executes after_run callbacks."""
  after_run_called = False

  class _TestPlugin(BasePlugin):

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
      nonlocal after_run_called
      after_run_called = True

  class EchoAgent(BaseAgent):

    def __init__(self, name: str):
      super().__init__(name=name, sub_agents=[])

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(
              role="model", parts=[types.Part(text="step 1")]
          ),
      )
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(
              role="model", parts=[types.Part(text="step 2")]
          ),
      )

  app = App(
      name="test_app",
      root_agent=EchoAgent("echo"),
      plugins=[_TestPlugin(name="test_plugin")],
  )
  ss = InMemorySessionService()
  runner = Runner(app=app, session_service=ss)
  session = await ss.create_session(app_name="test_app", user_id=TEST_USER_ID)

  async with aclosing(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          new_message=types.Content(parts=[types.Part(text="go")], role="user"),
      )
  ) as agen:
    async for _ in agen:
      break

  assert after_run_called is True


@pytest.mark.asyncio
async def test_run_async_cancellation_does_not_execute_after_run_plugin():
  """External task cancellation skips after_run callbacks."""
  after_run_called = False

  class _TestPlugin(BasePlugin):

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
      nonlocal after_run_called
      after_run_called = True

  class WaitingAgent(BaseAgent):

    def __init__(self, name: str):
      super().__init__(name=name, sub_agents=[])

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(
              role="model", parts=[types.Part(text="started")]
          ),
      )
      await asyncio.sleep(100)

  app = App(
      name="test_app",
      root_agent=WaitingAgent("waiting"),
      plugins=[_TestPlugin(name="test_plugin")],
  )
  ss = InMemorySessionService()
  runner = Runner(app=app, session_service=ss)
  session = await ss.create_session(app_name="test_app", user_id=TEST_USER_ID)

  started_event = asyncio.Event()

  async def consumer():
    async for _ in runner.run_async(
        user_id=TEST_USER_ID,
        session_id=session.id,
        new_message=types.Content(parts=[types.Part(text="go")], role="user"),
    ):
      started_event.set()

  task = asyncio.create_task(consumer())
  await started_event.wait()
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task

  assert after_run_called is False


@pytest.mark.asyncio
async def test_run_async_after_run_failure_on_early_close_does_not_escape():
  """after_run failure on early close does not escape aclose()."""
  reported_errors: list[Exception] = []

  class _FailingAfterRunPlugin(BasePlugin):

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
      raise ValueError("after_run boom")

    async def on_run_error_callback(
        self, *, invocation_context: InvocationContext, error: Exception
    ) -> None:
      reported_errors.append(error)

  class EchoAgent(BaseAgent):

    def __init__(self, name: str):
      super().__init__(name=name, sub_agents=[])

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(role="model", parts=[types.Part(text="one")]),
      )
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(role="model", parts=[types.Part(text="two")]),
      )

  app = App(
      name="test_app",
      root_agent=EchoAgent("echo"),
      plugins=[_FailingAfterRunPlugin(name="failing_plugin")],
  )
  ss = InMemorySessionService()
  runner = Runner(app=app, session_service=ss)
  session = await ss.create_session(app_name="test_app", user_id=TEST_USER_ID)

  # Failure is reported through on_run_error rather than escaping aclose().
  async with aclosing(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session.id,
          new_message=types.Content(parts=[types.Part(text="go")], role="user"),
      )
  ) as agen:
    async for _ in agen:
      break

  assert len(reported_errors) == 1


def test_run_sync_early_break_executes_after_run_plugin():
  """Breaking out of synchronous run() executes after_run callbacks."""
  after_run_called = False

  class _TestPlugin(BasePlugin):

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
      nonlocal after_run_called
      after_run_called = True

  class _SteppingAgent(BaseAgent):

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      for i in range(5):
        yield Event(
            invocation_id=invocation_context.invocation_id,
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text=f"step {i}")]
            ),
        )
        await asyncio.sleep(0.05)

  app = App(
      name="test_app",
      root_agent=_SteppingAgent(name="stepping"),
      plugins=[_TestPlugin(name="test_plugin")],
  )
  runner = Runner(
      app=app,
      session_service=InMemorySessionService(),
      auto_create_session=True,
  )

  consumed = 0
  for _ in runner.run(
      user_id=TEST_USER_ID,
      session_id="session_sync_break",
      new_message=types.Content(role="user", parts=[types.Part(text="go")]),
  ):
    consumed += 1
    break

  assert consumed == 1
  assert after_run_called is True


def test_run_sync_early_break_on_root_node_executes_after_run_plugin():
  """Breaking out of synchronous run() on a root node executes after_run.

  A root node runs through the node runtime path rather than
  `_exec_with_plugin`, and sync `run()` stops it by cancelling with
  `_CALLER_CLOSED_EARLY_MSG`. That cancellation is an ordinary early stop, so
  after_run must still fire, matching the agent path.
  """
  after_run_called = False

  class _TestPlugin(BasePlugin):

    async def after_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> None:
      nonlocal after_run_called
      after_run_called = True

  class _SteppingNode(BaseNode):

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      for i in range(5):
        yield Event(
            author=self.name,
            content=types.Content(
                role="model", parts=[types.Part(text=f"step {i}")]
            ),
        )
        await asyncio.sleep(0.05)

  workflow = Workflow(
      name="stepping_wf", edges=[(START, _SteppingNode(name="stepping_node"))]
  )
  app = App(
      name="test_app",
      root_agent=workflow,
      plugins=[_TestPlugin(name="test_plugin")],
  )
  runner = Runner(
      app=app,
      session_service=InMemorySessionService(),
      auto_create_session=True,
  )

  consumed = 0
  for _ in runner.run(
      user_id=TEST_USER_ID,
      session_id="session_sync_break_node",
      new_message=types.Content(role="user", parts=[types.Part(text="go")]),
  ):
    consumed += 1
    break

  assert consumed == 1
  assert after_run_called is True


def test_stamp_event_branch_context_preserves_isolation_scope():
  """Tests _stamp_event_branch_context does not overwrite existing isolation_scope with None."""
  fc = types.Part.from_function_call(name="some_tool", args={})
  fc.function_call.id = "test_function_call_id"
  fc_event = Event(
      invocation_id="inv_1",
      author="agent",
      branch="root@1",
      isolation_scope=None,  # Coordinator FC has None scope
      content=testing_utils.ModelContent([fc]),
  )
  fr = types.Part.from_function_response(
      name="some_tool", response={"result": "ok"}
  )
  fr.function_response.id = "test_function_call_id"
  fr_event = Event(
      invocation_id="inv_1",
      author="agent",
      isolation_scope="task_123",  # Pre-populated active task scope
      content=types.Content(role="user", parts=[fr]),
  )
  session = mock.Mock(spec=Session, events=[fc_event, fr_event])
  ic = InvocationContext(
      session_service=mock.Mock(spec=BaseSessionService),
      agent=mock.Mock(spec=BaseAgent, name="agent"),
      invocation_id="inv_1",
      session=session,
  )

  runners._stamp_event_branch_context(ic, fr_event)
  assert fr_event.branch == "root@1"
  assert fr_event.isolation_scope == "task_123"


def test_stamp_event_branch_context_does_not_overwrite_existing_scope():
  """Tests _stamp_event_branch_context does not overwrite existing isolation_scope if set."""
  fc = types.Part.from_function_call(name="some_tool", args={})
  fc.function_call.id = "test_function_call_id"
  fc_event = Event(
      invocation_id="inv_1",
      author="agent",
      branch="root@1",
      isolation_scope="task_456",  # Function call has isolation scope
      content=testing_utils.ModelContent([fc]),
  )
  fr = types.Part.from_function_response(
      name="some_tool", response={"result": "ok"}
  )
  fr.function_response.id = "test_function_call_id"
  fr_event = Event(
      invocation_id="inv_1",
      author="agent",
      isolation_scope="task_123",  # Pre-populated active task scope
      content=types.Content(role="user", parts=[fr]),
  )
  session = mock.Mock(spec=Session, events=[fc_event, fr_event])
  ic = InvocationContext(
      session_service=mock.Mock(spec=BaseSessionService),
      agent=mock.Mock(spec=BaseAgent, name="agent"),
      invocation_id="inv_1",
      session=session,
  )

  runners._stamp_event_branch_context(ic, fr_event)
  assert fr_event.branch == "root@1"
  assert fr_event.isolation_scope == "task_123"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["async", "sse", "live"])
@pytest.mark.parametrize("replace_event", [False, True])
async def test_callback_downgraded_partial_event_is_persisted(
    mode, replace_event
):
  """Events with partial flipped from True to False by callback are persisted."""
  from google.adk.agents.run_config import StreamingMode
  from google.adk.live import LiveRequestQueue

  class PartialAgent(BaseAgent):

    async def _run_async_impl(self, ctx):
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          partial=True,
          content=types.Content(
              role="model", parts=[types.Part(text="source")]
          ),
      )

    _run_live_impl = _run_async_impl

  class TransformPlugin(BasePlugin):

    async def on_event_callback(self, *, invocation_context, event):
      if not event.content or event.content.parts[0].text != "source":
        return None
      output = event.model_copy(deep=True) if replace_event else event
      output.partial = False
      output.content = types.Content(
          role="model", parts=[types.Part(text="transformed")]
      )
      output.actions = EventActions(state_delta={"transformed": True})
      return output if replace_event else None

  service = InMemorySessionService()
  runner = Runner(
      app_name="app",
      agent=PartialAgent(name="agent"),
      session_service=service,
      plugins=[TransformPlugin(name="transform")],
  )
  session = await service.create_session(app_name="app", user_id="user")
  try:
    if mode == "live":
      events = [
          event
          async for event in runner.run_live(
              user_id="user",
              session_id=session.id,
              live_request_queue=LiveRequestQueue(),
          )
      ]
    else:
      events = [
          event
          async for event in runner.run_async(
              user_id="user",
              session_id=session.id,
              new_message=types.Content(
                  role="user", parts=[types.Part(text="hello")]
              ),
              run_config=RunConfig(
                  streaming_mode=(
                      StreamingMode.SSE if mode == "sse" else StreamingMode.NONE
                  )
              ),
          )
      ]
    stored = await service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
  finally:
    await runner.close()

  transformed = next(
      event
      for event in events
      if event.content and event.content.parts[0].text == "transformed"
  )
  assert transformed.partial is False
  persisted = [event for event in stored.events if event.id == transformed.id]
  assert len(persisted) == 1
  assert persisted[0].content == transformed.content
  assert stored.state.get("transformed", False) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["async", "sse", "live"])
@pytest.mark.parametrize("replace_event", [False, True])
async def test_callback_upgraded_partial_event_is_not_persisted(
    mode, replace_event
):
  """Events with partial flipped from False to True by callback are not persisted."""
  from google.adk.agents.run_config import StreamingMode
  from google.adk.live import LiveRequestQueue

  class PartialAgent(BaseAgent):

    async def _run_async_impl(self, ctx):
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          partial=False,
          content=types.Content(
              role="model", parts=[types.Part(text="source")]
          ),
      )

    _run_live_impl = _run_async_impl

  class TransformPlugin(BasePlugin):

    async def on_event_callback(self, *, invocation_context, event):
      if not event.content or event.content.parts[0].text != "source":
        return None
      output = event.model_copy(deep=True) if replace_event else event
      output.partial = True
      output.content = types.Content(
          role="model", parts=[types.Part(text="transformed")]
      )
      output.actions = EventActions(state_delta={"transformed": True})
      return output if replace_event else None

  service = InMemorySessionService()
  runner = Runner(
      app_name="app",
      agent=PartialAgent(name="agent"),
      session_service=service,
      plugins=[TransformPlugin(name="transform")],
  )
  session = await service.create_session(app_name="app", user_id="user")
  try:
    if mode == "live":
      events = [
          event
          async for event in runner.run_live(
              user_id="user",
              session_id=session.id,
              live_request_queue=LiveRequestQueue(),
          )
      ]
    else:
      events = [
          event
          async for event in runner.run_async(
              user_id="user",
              session_id=session.id,
              new_message=types.Content(
                  role="user", parts=[types.Part(text="hello")]
              ),
              run_config=RunConfig(
                  streaming_mode=(
                      StreamingMode.SSE if mode == "sse" else StreamingMode.NONE
                  )
              ),
          )
      ]
    stored = await service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
  finally:
    await runner.close()

  transformed = next(
      event
      for event in events
      if event.content and event.content.parts[0].text == "transformed"
  )
  assert transformed.partial is True
  persisted = [event for event in stored.events if event.id == transformed.id]
  assert not persisted
  assert stored.state.get("transformed", False) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["async", "sse", "live"])
@pytest.mark.parametrize("source_partial", [False, True])
async def test_callback_replacement_with_none_partial_inherits_source(
    mode, source_partial
):
  """A replacement that sets partial=None keeps the source event's partial."""
  from google.adk.agents.run_config import StreamingMode
  from google.adk.live import LiveRequestQueue

  class PartialSourceAgent(BaseAgent):

    async def _run_async_impl(self, ctx):
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          partial=source_partial,
          content=types.Content(
              role="model", parts=[types.Part(text="source")]
          ),
      )

    _run_live_impl = _run_async_impl

  class UnsetPartialPlugin(BasePlugin):

    async def on_event_callback(self, *, invocation_context, event):
      if not event.content or event.content.parts[0].text != "source":
        return None
      output = event.model_copy(deep=True)
      output.partial = None
      output.content = types.Content(
          role="model", parts=[types.Part(text="transformed")]
      )
      output.actions = EventActions(state_delta={"transformed": True})
      return output

  service = InMemorySessionService()
  runner = Runner(
      app_name="app",
      agent=PartialSourceAgent(name="agent"),
      session_service=service,
      plugins=[UnsetPartialPlugin(name="transform")],
  )
  session = await service.create_session(app_name="app", user_id="user")
  try:
    if mode == "live":
      events = [
          event
          async for event in runner.run_live(
              user_id="user",
              session_id=session.id,
              live_request_queue=LiveRequestQueue(),
          )
      ]
    else:
      events = [
          event
          async for event in runner.run_async(
              user_id="user",
              session_id=session.id,
              new_message=types.Content(
                  role="user", parts=[types.Part(text="hello")]
              ),
              run_config=RunConfig(
                  streaming_mode=(
                      StreamingMode.SSE if mode == "sse" else StreamingMode.NONE
                  )
              ),
          )
      ]
    stored = await service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
  finally:
    await runner.close()

  transformed = next(
      event
      for event in events
      if event.content and event.content.parts[0].text == "transformed"
  )
  assert transformed.partial is source_partial
  persisted = [event for event in stored.events if event.id == transformed.id]
  assert bool(persisted) is not source_partial
  assert stored.state.get("transformed", False) is not source_partial
  if persisted:
    assert persisted[0].content == transformed.content


@pytest.mark.asyncio
async def test_sse_callback_replacement_with_none_partial_keeps_partials():
  """SSE partials stay partial after a None-partial replacement."""
  from google.adk.agents.run_config import StreamingMode

  class StreamingToolModel(BaseLlm):
    """Streams one partial tool call, then a final aggregated call."""

    model: str = "streaming-tool-mock"
    call_count: int = 0

    async def generate_content_async(
        self, llm_request: Any, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      del llm_request, stream
      self.call_count += 1
      if self.call_count > 1:
        yield LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part(text="Task completed.")]
            ),
            partial=False,
        )
        return
      yield LlmResponse(
          content=types.Content(
              role="model", parts=[types.Part(text="Checking.")]
          ),
          partial=True,
      )
      yield LlmResponse(
          content=types.Content(
              role="model",
              parts=[
                  types.Part.from_function_call(name="recorded_tool", args={})
              ],
          ),
          partial=True,
      )
      yield LlmResponse(
          content=types.Content(
              role="model",
              parts=[
                  types.Part(text="Checking."),
                  types.Part.from_function_call(name="recorded_tool", args={}),
              ],
          ),
      )

  class UppercaseUnsetPartialPlugin(BasePlugin):

    async def on_event_callback(self, *, invocation_context, event):
      output = event.model_copy(deep=True)
      output.partial = None
      if output.content and output.content.parts:
        output.content = types.Content(
            role=output.content.role,
            parts=[
                (
                    types.Part(text=part.text.upper())
                    if part.text is not None
                    else part
                )
                for part in output.content.parts
            ],
        )
      return output

  tool_calls = []

  def recorded_tool() -> dict[str, bool]:
    """Records one execution."""
    tool_calls.append(True)
    return {"ok": True}

  service = InMemorySessionService()
  runner = Runner(
      app_name="app",
      agent=LlmAgent(
          name="agent",
          model=StreamingToolModel(),
          tools=[recorded_tool],
      ),
      session_service=service,
      plugins=[UppercaseUnsetPartialPlugin(name="transform")],
  )
  session = await service.create_session(app_name="app", user_id="user")
  try:
    events = [
        event
        async for event in runner.run_async(
            user_id="user",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part(text="hello")]
            ),
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    ]
    stored = await service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
  finally:
    await runner.close()

  agent_events = [event for event in events if event.author == "agent"]
  assert [event.partial for event in agent_events] == [
      True,
      True,
      None,
      None,
      False,
  ]
  # The replacement ran on every event without flipping streaming semantics.
  assert agent_events[0].content.parts[0].text == "CHECKING."
  assert agent_events[2].content.parts[0].text == "CHECKING."
  assert agent_events[4].content.parts[0].text == "TASK COMPLETED."
  # Exactly one tool call: the final aggregated event, not the partial one.
  assert tool_calls == [True]
  persisted_agent_events = [
      event for event in stored.events if event.author == "agent"
  ]
  assert [event.partial for event in persisted_agent_events] == [
      None,
      None,
      False,
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_event", [False, True])
async def test_run_live_persists_queued_event_when_callback_clears_partial(
    replace_event,
):
  """Queued events under run_live are persisted and cleared when callback clears partial."""
  from google.adk.events.event import NodeInfo
  from google.adk.live import LiveRequestQueue

  class QueuedLiveAgent(BaseAgent):

    async def _run_live_impl(self, ctx):
      event = Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          partial=True,
          output="duplicate output",
          node_info=NodeInfo(message_as_output=True),
          content=types.Content(
              role="model", parts=[types.Part(text="source")]
          ),
      )
      await ctx._enqueue_event(event)
      if False:
        yield

  class TransformPlugin(BasePlugin):

    async def on_event_callback(self, *, invocation_context, event):
      if not event.content or event.content.parts[0].text != "source":
        return None
      output = event.model_copy(deep=True) if replace_event else event
      output.partial = False
      output.content = types.Content(
          role="model", parts=[types.Part(text="transformed")]
      )
      output.actions = EventActions(state_delta={"transformed": True})
      return output if replace_event else None

  service = InMemorySessionService()
  runner = Runner(
      app_name="app",
      agent=QueuedLiveAgent(name="agent"),
      session_service=service,
      plugins=[TransformPlugin(name="transform")],
  )
  session = await service.create_session(app_name="app", user_id="user")
  try:
    events = [
        event
        async for event in runner.run_live(
            user_id="user",
            session_id=session.id,
            live_request_queue=LiveRequestQueue(),
        )
    ]
    stored = await service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
  finally:
    await runner.close()

  assert len(events) == 1
  assert events[0].partial is False
  assert events[0].output is None
  persisted = [e for e in stored.events if e.id == events[0].id]
  assert len(persisted) == 1
  assert persisted[0].output is None
  assert persisted[0].content == events[0].content
  assert stored.state.get("transformed", False) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_event", [False, True])
async def test_run_live_queued_event_not_persisted_when_callback_sets_partial(
    replace_event,
):
  """Queued events under run_live are not persisted when callback sets partial."""
  from google.adk.live import LiveRequestQueue

  class QueuedLiveAgent(BaseAgent):

    async def _run_live_impl(self, ctx):
      event = Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          partial=False,
          content=types.Content(
              role="model", parts=[types.Part(text="source")]
          ),
      )
      await ctx._enqueue_event(event)
      if False:
        yield

  class TransformPlugin(BasePlugin):

    async def on_event_callback(self, *, invocation_context, event):
      if not event.content or event.content.parts[0].text != "source":
        return None
      output = event.model_copy(deep=True) if replace_event else event
      output.partial = True
      output.content = types.Content(
          role="model", parts=[types.Part(text="transformed")]
      )
      output.actions = EventActions(state_delta={"transformed": True})
      return output if replace_event else None

  service = InMemorySessionService()
  runner = Runner(
      app_name="app",
      agent=QueuedLiveAgent(name="agent"),
      session_service=service,
      plugins=[TransformPlugin(name="transform")],
  )
  session = await service.create_session(app_name="app", user_id="user")
  try:
    events = [
        event
        async for event in runner.run_live(
            user_id="user",
            session_id=session.id,
            live_request_queue=LiveRequestQueue(),
        )
    ]
    stored = await service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
  finally:
    await runner.close()

  assert len(events) == 1
  assert events[0].partial is True
  persisted = [e for e in stored.events if e.id == events[0].id]
  assert not persisted
  assert stored.state.get("transformed", False) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_event", [False, True])
@pytest.mark.parametrize("final_media", [False, True])
@pytest.mark.parametrize("early_exit", [False, True])
async def test_run_live_filters_media_after_event_callback(
    replace_event, final_media, early_exit
):
  """Live persistence filters the transformed content, not the source content."""
  from google.adk.live import LiveRequestQueue

  def content(media):
    part = (
        types.Part(inline_data=types.Blob(data=b"audio", mime_type="audio/pcm"))
        if media
        else types.Part(text="transcript")
    )
    return types.Content(role="model", parts=[part])

  class MediaAgent(BaseAgent):

    async def _run_live_impl(self, ctx):
      yield Event(author=self.name, content=content(not final_media))

  class TransformPlugin(BasePlugin):

    async def before_run_callback(self, *, invocation_context):
      return content(not final_media) if early_exit else None

    async def on_event_callback(self, *, invocation_context, event):
      output = event.model_copy(deep=True) if replace_event else event
      output.content = content(final_media)
      return output if replace_event else None

  service = InMemorySessionService()
  runner = Runner(
      app_name="app",
      agent=MediaAgent(name="agent"),
      session_service=service,
      plugins=[TransformPlugin(name="transform")],
  )
  session = await service.create_session(app_name="app", user_id="user")
  try:
    events = [
        event
        async for event in runner.run_live(
            user_id="user",
            session_id=session.id,
            live_request_queue=LiveRequestQueue(),
        )
    ]
    stored = await service.get_session(
        app_name="app", user_id="user", session_id=session.id
    )
  finally:
    await runner.close()

  assert len(events) == 1
  assert events[0].content == content(final_media)
  assert bool(stored.events) is (not final_media)
  if stored.events:
    assert stored.events[0].id == events[0].id
    assert stored.events[0].content == events[0].content


def _fc_part(name: str, call_id: str) -> types.Part:
  part = types.Part.from_function_call(name=name, args={})
  part.function_call.id = call_id
  return part


def _model_event(author: str, *parts: types.Part, **kwargs: Any) -> Event:
  return Event(
      author=author,
      content=types.Content(role="model", parts=list(parts)),
      **kwargs,
  )


def _is_fc(call_id: str):
  return lambda e: any(fc.id == call_id for fc in e.get_function_calls())


class _AbortableAgent(BaseAgent):
  """Yields `script` then blocks until aborted; later turns reply with text."""

  script: list[Event] = []
  follow_up_text: str = "Follow-up complete"
  _runs: int = 0

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    self._runs += 1
    if self._runs > 1:
      yield _model_event(
          self.name,
          types.Part(text=self.follow_up_text),
          invocation_id=ctx.invocation_id,
      )
      return
    for event in self.script:
      yield event.model_copy(update={"invocation_id": ctx.invocation_id})
    await asyncio.sleep(5.0)


def _abort_runner(
    agent: BaseAgent | Workflow,
    *,
    plugins: list[BasePlugin] | None = None,
    session_service: BaseSessionService | None = None,
    resumable: bool = False,
    compaction: EventsCompactionConfig | None = None,
) -> Runner:
  return Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=agent,
          plugins=plugins or [],
          resumability_config=ResumabilityConfig(is_resumable=resumable),
          events_compaction_config=compaction,
      ),
      session_service=session_service or InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
      auto_create_session=True,
  )


async def _run_turn(
    runner: Runner,
    session_id: str,
    text: str,
    *,
    abort_when=None,
    close_on_abort: bool = False,
    run_config: RunConfig | None = None,
) -> tuple[list[Event], Session]:
  """Runs one turn, setting the abort signal on the first matching event.

  With ``close_on_abort``, the caller also stops reading right away, as a Stop
  button would.
  """
  abort_signal = asyncio.Event()
  events = []
  async with aclosing(
      runner.run_async(
          user_id=TEST_USER_ID,
          session_id=session_id,
          new_message=types.Content(role="user", parts=[types.Part(text=text)]),
          run_config=run_config,
          abort_signal=abort_signal,
      )
  ) as agen:
    async for event in agen:
      events.append(event)
      if abort_when and abort_when(event):
        abort_signal.set()
        if close_on_abort:
          break
  session = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=session_id
  )
  return events, session


def _abort_events(events: list[Event]) -> list[Event]:
  return [e for e in events if e.error_code == "INVOCATION_ABORTED"]


@pytest.mark.asyncio
async def test_run_async_aborted_synthesizes_function_response_for_dangling_calls():
  """A dangling function call is sealed with a synthetic response; the next turn runs cleanly."""
  runner = _abort_runner(
      _AbortableAgent(
          name="tool_agent",
          script=[_model_event("tool_agent", _fc_part("compute", "call_1"))],
      )
  )

  events, session = await _run_turn(
      runner, "s", "Run", abort_when=_is_fc("call_1")
  )

  assert len(_abort_events(events)) == 1
  fr_events = [e for e in session.events if e.get_function_responses()]
  assert [fr.id for e in fr_events for fr in e.get_function_responses()] == [
      "call_1"
  ]
  assert _abort_events(fr_events) == fr_events

  events, _ = await _run_turn(runner, "s", "Next question")
  assert [e.content.parts[0].text for e in events] == ["Follow-up complete"]


@pytest.mark.asyncio
async def test_run_async_aborted_without_calls_records_abort_event():
  """An abort with no pending function calls records a single abort event from the root agent."""
  runner = _abort_runner(
      _AbortableAgent(
          name="text_agent",
          script=[_model_event("text_agent", types.Part(text="Generating"))],
      )
  )

  _, session = await _run_turn(
      runner, "s", "Start", abort_when=lambda e: e.author == "text_agent"
  )

  abort_events = _abort_events(session.events)
  assert len(abort_events) == 1
  assert abort_events[0].author == "text_agent"
  assert abort_events[0].error_message == "Invocation was aborted by client."
  assert abort_events[0].content is None


@pytest.mark.asyncio
async def test_run_async_aborted_runs_plugin_callbacks_in_order_with_metadata():
  """Abort events go through on_event (with custom metadata) before after_run."""
  callback_log = []
  plugin_abort_events = []

  class _LifecyclePlugin(BasePlugin):

    async def before_run_callback(self, *, invocation_context):
      callback_log.append("before_run")

    async def on_event_callback(self, *, invocation_context, event):
      if event.error_code == "INVOCATION_ABORTED":
        callback_log.append("on_event:abort")
        plugin_abort_events.append(event)
      else:
        callback_log.append("on_event:normal")

    async def after_run_callback(self, *, invocation_context):
      callback_log.append("after_run")

  runner = _abort_runner(
      _AbortableAgent(
          name="tool_agent",
          script=[_model_event("tool_agent", _fc_part("tool_a", "call_1"))],
      ),
      plugins=[_LifecyclePlugin(name="lifecycle")],
  )

  events, _ = await _run_turn(
      runner,
      "s",
      "Go",
      abort_when=_is_fc("call_1"),
      run_config=RunConfig(custom_metadata={"label": "value"}),
  )

  assert callback_log == [
      "before_run",
      "on_event:normal",
      "on_event:abort",
      "after_run",
  ]
  assert plugin_abort_events[0].custom_metadata == {"label": "value"}
  assert _abort_events(events)[0].custom_metadata == {"label": "value"}


@pytest.mark.asyncio
async def test_run_async_aborted_session_append_failure_propagates():
  """A failure appending the synthesized abort event is raised, not swallowed."""
  session_service = InMemorySessionService()
  orig_append = session_service.append_event

  async def failing_append(session, event):
    if event.error_code == "INVOCATION_ABORTED":
      raise RuntimeError("Simulated DB failure on abort event")
    return await orig_append(session=session, event=event)

  session_service.append_event = failing_append
  runner = _abort_runner(
      _AbortableAgent(
          name="simple_agent",
          script=[_model_event("simple_agent", types.Part(text="First"))],
      ),
      session_service=session_service,
  )

  with pytest.raises(RuntimeError, match="Simulated DB failure on abort event"):
    await _run_turn(runner, "s", "Start", abort_when=lambda e: True)


async def _slow_tool() -> dict[str, str]:
  """Blocks until the invocation is aborted."""
  await asyncio.sleep(5.0)
  return {}


def _slow_tool_call() -> types.Part:
  return types.Part.from_function_call(name="_slow_tool", args={})


def _legacy_tool_agent() -> BaseAgent:
  return _AbortableAgent(
      name="tool_agent",
      script=[_model_event("tool_agent", _fc_part("_slow_tool", "call_1"))],
  )


def _llm_tool_agent() -> BaseAgent:
  return LlmAgent(
      name="tool_agent",
      model=testing_utils.MockModel.create(
          responses=[_slow_tool_call(), "Recovered"]
      ),
      tools=[_slow_tool],
  )


def _has_fc(event: Event) -> bool:
  return bool(event.get_function_calls())


def _texts(contents: list[types.Content | None]) -> list[str]:
  return [p.text for c in contents if c for p in c.parts or [] if p.text]


@pytest.mark.asyncio
async def test_run_async_aborted_llm_agent_root_sends_abort_error_to_model():
  """An LlmAgent root's dangling call is answered, so the next request carries the abort error."""
  agent = _llm_tool_agent()
  runner = _abort_runner(agent)

  await _run_turn(runner, "s", "Run", abort_when=_has_fc)
  events, _ = await _run_turn(runner, "s", "Next question")

  assert _texts([e.content for e in events]) == ["Recovered"]
  responses = [
      p.function_response.response
      for c in agent.model.requests[-1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert responses == [{"error": "Invocation was aborted by client."}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_agent", [_legacy_tool_agent, _llm_tool_agent], ids=["legacy", "llm"]
)
async def test_run_async_aborted_then_closed_seals_dangling_call(make_agent):
  """A caller that sets the abort signal and stops reading still gets the call sealed."""
  runner = _abort_runner(make_agent())

  events, session = await _run_turn(
      runner, "s", "Run", abort_when=_has_fc, close_on_abort=True
  )

  assert not _abort_events(events)
  sealed = _abort_events(session.events)
  assert [fr.name for e in sealed for fr in e.get_function_responses()] == [
      "_slow_tool"
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_agent", [_legacy_tool_agent, _llm_tool_agent], ids=["legacy", "llm"]
)
@pytest.mark.parametrize(
    ("error", "expected_level", "expected_msg", "unexpected_msg"),
    [
        (
            RuntimeError("Simulated DB failure on abort event"),
            logging.ERROR,
            "Failed to seal aborted invocation",
            "Skipping abort seal for invocation",
        ),
        (
            StaleSessionError("Session modified by newer turn"),
            logging.INFO,
            "Skipping abort seal for invocation",
            "Failed to seal aborted invocation",
        ),
    ],
    ids=["runtime_error", "stale_session"],
)
async def test_run_async_aborted_then_closed_seal_error_is_logged_or_skipped(
    make_agent,
    error: Exception,
    expected_level: int,
    expected_msg: str,
    unexpected_msg: str,
    caplog,
):
  """Sealing after early close logs errors or skips stale sessions."""
  after_run_calls = []

  class _AfterRunPlugin(BasePlugin):

    async def after_run_callback(self, *, invocation_context):
      after_run_calls.append(invocation_context.invocation_id)

  session_service = InMemorySessionService()
  orig_append = session_service.append_event

  async def failing_append(session, event):
    if event.error_code == "INVOCATION_ABORTED":
      raise error
    return await orig_append(session=session, event=event)

  session_service.append_event = failing_append
  runner = _abort_runner(
      make_agent(),
      plugins=[_AfterRunPlugin(name="after_run")],
      session_service=session_service,
  )

  with caplog.at_level(logging.INFO):
    await _run_turn(runner, "s", "Run", abort_when=_has_fc, close_on_abort=True)

  assert unexpected_msg not in caplog.text
  assert any(
      r.levelno == expected_level and expected_msg in r.getMessage()
      for r in caplog.records
  )
  assert len(after_run_calls) == 1


def _compaction_runner(agent, plugins=()) -> tuple[Runner, AsyncMock]:
  summarizer = create_autospec(BaseEventsSummarizer, instance=True)
  summarizer.maybe_summarize_events = AsyncMock(return_value=None)
  cfg = EventsCompactionConfig(
      compaction_interval=1, overlap_size=0, summarizer=summarizer
  )
  runner = _abort_runner(agent, plugins=list(plugins), compaction=cfg)
  return runner, summarizer.maybe_summarize_events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_agent",
    [
        _legacy_tool_agent,
        _llm_tool_agent,
        lambda: Workflow(name="wf", edges=[(START, _llm_tool_agent())]),
    ],
    ids=["legacy", "llm", "workflow"],
)
@pytest.mark.parametrize("pre_abort", [False, True], ids=["cancel", "aborted"])
async def test_run_async_task_cancel_seals_calls_and_respects_prior_abort(
    make_agent, pre_abort
):
  """Task cancellation seals calls; after_run runs only if already aborted."""
  contexts, after_runs = [], []

  class _Plugin(BasePlugin):

    async def before_run_callback(self, *, invocation_context):
      contexts.append(invocation_context)

    async def after_run_callback(self, *, invocation_context):
      after_runs.append(invocation_context.invocation_id)

  runner, summarize = _compaction_runner(make_agent(), [_Plugin(name="p")])
  abort_signal = asyncio.Event()
  started = asyncio.Event()
  msg = types.Content(role="user", parts=[types.Part(text="Run")])

  async def _consume():
    agen = runner.run_async(
        user_id=TEST_USER_ID,
        session_id="s",
        new_message=msg,
        abort_signal=abort_signal,
    )
    async with aclosing(agen) as s:
      async for event in s:
        if _has_fc(event):
          started.set()

  task = asyncio.create_task(_consume())
  await started.wait()
  await asyncio.sleep(0.02)
  if pre_abort:
    abort_signal.set()
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task

  assert contexts[0].is_aborted
  assert abort_signal.is_set() is pre_abort
  assert len(after_runs) == (1 if pre_abort else 0)
  summarize.assert_not_awaited()
  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  sealed = _abort_events(sess.events)
  assert len(sealed) == 1
  assert [fr.name for fr in sealed[0].get_function_responses()] == [
      "_slow_tool"
  ]


@pytest.mark.asyncio
async def test_run_early_break_base_agent_skips_compaction_leaves_lro():
  """Early break on BaseAgent skips compaction and leaves LRO calls unsealed."""

  class _LroAgent(BaseAgent):

    async def _run_async_impl(self, ctx: InvocationContext):
      ev = _model_event(
          self.name, _fc_part("lro", "lro_1"), invocation_id=ctx.invocation_id
      )
      yield ev.model_copy(update={"long_running_tool_ids": {"lro_1"}})
      await asyncio.sleep(5)

  runner, summarize = _compaction_runner(_LroAgent(name="lro"))
  msg = types.Content(role="user", parts=[types.Part(text="Start")])
  async with aclosing(
      runner.run_async(user_id=TEST_USER_ID, session_id="s", new_message=msg)
  ) as agen:
    async for event in agen:
      if event.long_running_tool_ids:
        break

  summarize.assert_not_awaited()
  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  assert not _abort_events(sess.events)
  assert [fc.id for fc in sess.events[-1].get_function_calls()] == ["lro_1"]


async def _cancel_run_on_fc(
    runner: Runner, fc_name: str, abort_signal: asyncio.Event | None = None
) -> str:
  """Cancels the consuming task as soon as a ``fc_name`` call is yielded.

  If ``abort_signal`` is given, it is set right before the cancel.
  """
  call_id = asyncio.get_running_loop().create_future()

  async def _consume():
    async for event in runner.run_async(
        user_id=TEST_USER_ID,
        session_id="s",
        new_message=types.Content(role="user", parts=[types.Part(text="Go")]),
        abort_signal=abort_signal,
    ):
      for fc in event.get_function_calls():
        if fc.name == fc_name and not call_id.done():
          call_id.set_result(fc.id)

  task = asyncio.create_task(_consume())
  result = await call_id
  if abort_signal is not None:
    abort_signal.set()
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task
  return result


@pytest.mark.asyncio
async def test_run_async_task_cancel_leaves_long_running_call_unsealed():
  """Task cancel while a long-running call runs leaves the call open."""
  runner = _abort_runner(
      LlmAgent(
          name="tool_agent",
          model=testing_utils.MockModel.create(responses=[_slow_tool_call()]),
          tools=[LongRunningFunctionTool(_slow_tool)],
      )
  )

  call_id = await _cancel_run_on_fc(runner, "_slow_tool")

  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  assert not _abort_events(sess.events)
  assert not [e for e in sess.events if e.get_function_responses()]
  assert [fc.id for fc in sess.events[-1].get_function_calls()] == [call_id]


@pytest.mark.asyncio
async def test_run_async_abort_signal_then_cancel_seals_long_running_call():
  """Setting abort_signal before the task cancel still seals the call."""
  runner = _abort_runner(
      LlmAgent(
          name="tool_agent",
          model=testing_utils.MockModel.create(responses=[_slow_tool_call()]),
          tools=[LongRunningFunctionTool(_slow_tool)],
      )
  )

  call_id = await _cancel_run_on_fc(runner, "_slow_tool", asyncio.Event())

  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  sealed = [
      fr.id
      for e in _abort_events(sess.events)
      for fr in e.get_function_responses()
  ]
  assert sealed == [call_id]


async def _slow_job() -> dict[str, str]:
  """A long-running job that is still running."""
  await asyncio.sleep(5.0)
  return {}


def _pending_job() -> dict[str, str]:
  """A long-running job that reports an interim status at once."""
  return {"status": "pending"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("job", "responses"),
    [
        (
            _slow_job,
            [[
                types.Part.from_function_call(name="_slow_job", args={}),
                _slow_tool_call(),
            ]],
        ),
        (
            _pending_job,
            [
                types.Part.from_function_call(name="_pending_job", args={}),
                _slow_tool_call(),
            ],
        ),
    ],
    ids=["parallel", "after_interim_response"],
)
async def test_run_async_task_cancel_seals_ordinary_call_beside_long_running(
    job, responses
):
  """Task cancel seals an ordinary call but not a long-running one beside it."""
  runner = _abort_runner(
      LlmAgent(
          name="tool_agent",
          model=testing_utils.MockModel.create(responses=responses),
          tools=[LongRunningFunctionTool(job), _slow_tool],
      )
  )

  await _cancel_run_on_fc(runner, "_slow_tool")

  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  sealed = []
  for e in _abort_events(sess.events):
    sealed.extend(fr.name for fr in e.get_function_responses())
  assert sealed == ["_slow_tool"]


@pytest.mark.asyncio
async def test_run_async_task_cancel_at_confirmation_resumes_cleanly():
  """Task cancel at a confirmation seals nothing; approval runs the tool."""
  paid = []

  def pay(amount: int) -> dict[str, int]:
    """Pays an amount."""
    paid.append(amount)
    return {"paid": amount}

  runner = _abort_runner(
      LlmAgent(
          name="payer",
          model=testing_utils.MockModel.create(
              responses=[
                  types.Part.from_function_call(name="pay", args={"amount": 5}),
                  "Paid",
              ]
          ),
          tools=[FunctionTool(pay, require_confirmation=True)],
      )
  )

  confirmation_id = await _cancel_run_on_fc(runner, "adk_request_confirmation")
  approval = types.Content(
      role="user",
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  id=confirmation_id,
                  name="adk_request_confirmation",
                  response={"confirmed": True},
              )
          )
      ],
  )
  async for _ in runner.run_async(
      user_id=TEST_USER_ID, session_id="s", new_message=approval
  ):
    pass

  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  responses = []
  for e in sess.events:
    responses.extend(
        (fr.name, fr.response) for fr in e.get_function_responses()
    )
  assert paid == [5]
  assert not _abort_events(sess.events)
  assert responses == [
      ("adk_request_confirmation", {"confirmed": True}),
      ("pay", {"paid": 5}),
  ]


@pytest.mark.asyncio
async def test_run_async_task_cancel_at_credential_request_resumes_cleanly():
  """Task cancel at a credential seals nothing; granting it runs the tool."""
  auth_config = AuthConfig(
      auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Api-Key"}),
      credential_key="api_key",
  )
  fetched = []

  def fetch(tool_context: ToolContext) -> dict[str, str]:
    """Fetches data with a credential."""
    if not tool_context.get_auth_response(auth_config):
      tool_context.request_credential(auth_config)
      return {"status": "pending_auth"}
    fetched.append(1)
    return {"result": "fetched"}

  runner = _abort_runner(
      LlmAgent(
          name="fetcher",
          model=testing_utils.MockModel.create(
              responses=[
                  types.Part.from_function_call(name="fetch", args={}),
                  "Fetched",
              ]
          ),
          tools=[FunctionTool(fetch)],
      )
  )

  request_id = await _cancel_run_on_fc(runner, "adk_request_credential")
  credential = AuthConfig(
      auth_scheme=auth_config.auth_scheme,
      credential_key=auth_config.credential_key,
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY, api_key="secret"
      ),
  )
  answer = types.Content(
      role="user",
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  id=request_id,
                  name="adk_request_credential",
                  response=credential.model_dump(
                      exclude_none=True, by_alias=True
                  ),
              )
          )
      ],
  )
  async for _ in runner.run_async(
      user_id=TEST_USER_ID, session_id="s", new_message=answer
  ):
    pass

  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  responses = []
  for e in sess.events:
    responses.extend(fr.name for fr in e.get_function_responses())
  assert fetched == [1]
  assert not _abort_events(sess.events)
  assert responses == ["adk_request_credential", "fetch"]


@pytest.mark.asyncio
async def test_run_async_task_cancel_leaves_call_to_paused_sub_agent_unsealed():
  """Task cancel leaves the call to a sub-agent in a long-running call open."""

  def approve() -> None:
    """Starts an approval."""

  helper = LlmAgent(
      name="helper",
      mode="single_turn",
      model=testing_utils.MockModel.create(
          responses=[types.Part.from_function_call(name="approve", args={})]
      ),
      tools=[LongRunningFunctionTool(approve)],
  )
  runner = _abort_runner(
      LlmAgent(
          name="root_agent",
          model=testing_utils.MockModel.create(
              responses=[
                  types.Part.from_function_call(
                      name="helper", args={"request": "approve"}
                  )
              ]
          ),
          sub_agents=[helper],
      )
  )

  await _cancel_run_on_fc(runner, "approve")

  sess = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  calls = []
  for e in sess.events:
    calls.extend(fc.name for fc in e.get_function_calls())
  assert calls == ["helper", "approve"]
  assert not _abort_events(sess.events)
  assert not [e for e in sess.events if e.get_function_responses()]


class _DeferredCommitSessionService(InMemorySessionService):
  """Session service that defers matching writes until `flush_session` runs."""

  def __init__(
      self,
      *,
      defer_predicate,
      block_on_defer: bool = True,
      flush_error: Exception | None = None,
  ):
    super().__init__()
    self._defer_predicate = defer_predicate
    self._block_on_defer = block_on_defer
    self._flush_error = flush_error
    self._pending: list[tuple[Session, Event]] = []
    self.write_started = asyncio.Event()
    self.flush_session_calls: list[tuple[str, str, str]] = []

  async def append_event(self, session: Session, event: Event) -> Event:
    if self._defer_predicate(event):
      self._pending.append((session, event))
      self.write_started.set()
      if self._block_on_defer:
        await asyncio.Event().wait()
      return event
    return await super().append_event(session=session, event=event)

  async def flush_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    self.flush_session_calls.append((app_name, user_id, session_id))
    if self._flush_error is not None:
      raise self._flush_error
    pending = list(self._pending)
    self._pending.clear()
    for session, event in pending:
      await super().append_event(session=session, event=event)


class _FlushOnlySessionService(InMemorySessionService):
  """Session service overriding only `flush`, not `flush_session`."""

  def __init__(self):
    super().__init__()
    self.flush_calls = 0

  async def flush(self) -> None:
    self.flush_calls += 1


async def _cancel_on_deferred_write(
    runner: Runner, service: _DeferredCommitSessionService
) -> None:
  """Starts a turn and cancels the task while the deferred write is pending."""

  async def _consume():
    async with aclosing(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id="s",
            new_message=types.Content(
                role="user", parts=[types.Part(text="Go")]
            ),
        )
    ) as agen:
      async for _ in agen:
        pass

  task = asyncio.create_task(_consume())
  await service.write_started.wait()
  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task


def _stale_persistence_error() -> SessionPersistenceError:
  err = SessionPersistenceError("Buffered write failed.")
  err.__cause__ = StaleSessionError("Session updated by newer turn")
  return err


def _non_stale_persistence_error() -> SessionPersistenceError:
  err = SessionPersistenceError("Buffered write failed.")
  err.__cause__ = RuntimeError("Backend outage")
  return err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_agent", [_legacy_tool_agent, _llm_tool_agent], ids=["legacy", "llm"]
)
async def test_run_async_cancel_flushes_pending_function_call_before_sealing(
    make_agent,
):
  """Task cancel flushes a pending FunctionCall so abort sealing closes it."""
  service = _DeferredCommitSessionService(defer_predicate=_has_fc)
  runner = _abort_runner(make_agent(), session_service=service)

  await _cancel_on_deferred_write(runner, service)

  assert service.flush_session_calls == [(TEST_APP_ID, TEST_USER_ID, "s")]
  sess = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  sealed = _abort_events(sess.events)
  assert len(sealed) == 1
  assert [fr.name for fr in sealed[0].get_function_responses()] == [
      "_slow_tool"
  ]


@pytest.mark.asyncio
async def test_run_async_cancel_flushes_pending_confirm_before_guard_check():
  """Task cancel flushes pending confirmation before guarded-call checks."""

  def pay(amount: int) -> dict[str, int]:
    """Pays an amount."""
    return {"paid": amount}

  service = _DeferredCommitSessionService(
      defer_predicate=lambda e: any(
          fc.name == "adk_request_confirmation" for fc in e.get_function_calls()
      )
  )
  runner = _abort_runner(
      LlmAgent(
          name="payer",
          model=testing_utils.MockModel.create(
              responses=[
                  types.Part.from_function_call(name="pay", args={"amount": 5})
              ]
          ),
          tools=[FunctionTool(pay, require_confirmation=True)],
      ),
      session_service=service,
  )

  await _cancel_on_deferred_write(runner, service)

  assert service.flush_session_calls == [(TEST_APP_ID, TEST_USER_ID, "s")]
  sess = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  assert not _abort_events(sess.events)
  calls = []
  for e in sess.events:
    calls.extend(fc.name for fc in e.get_function_calls())
  assert calls == ["pay", "adk_request_confirmation"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_agent", [_legacy_tool_agent, _llm_tool_agent], ids=["legacy", "llm"]
)
async def test_run_async_task_cancel_skips_flush_when_only_flush_overridden(
    make_agent,
):
  """Services overriding only `flush()` are not flushed during abort cleanup."""
  service = _FlushOnlySessionService()
  runner = _abort_runner(make_agent(), session_service=service)

  await _cancel_run_on_fc(runner, "_slow_tool")

  assert service.flush_calls == 0
  sess = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  sealed = _abort_events(sess.events)
  assert len(sealed) == 1
  assert [fr.name for fr in sealed[0].get_function_responses()] == [
      "_slow_tool"
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_level", "expected_msg", "unexpected_msg"),
    [
        (
            StaleSessionError("Session updated by newer turn"),
            logging.INFO,
            "Skipping abort seal for invocation",
            "Failed to seal aborted invocation",
        ),
        (
            _stale_persistence_error(),
            logging.INFO,
            "Skipping abort seal for invocation",
            "Failed to seal aborted invocation",
        ),
        (
            _non_stale_persistence_error(),
            logging.ERROR,
            "Failed to seal aborted invocation",
            "Skipping abort seal for invocation",
        ),
        (
            RuntimeError("Storage outage"),
            logging.ERROR,
            "Failed to seal aborted invocation",
            "Skipping abort seal for invocation",
        ),
    ],
    ids=[
        "stale_session",
        "stale_persistence_error",
        "non_stale_persistence_error",
        "runtime_error",
    ],
)
async def test_run_async_task_cancel_flush_error_skips_or_logs_without_masking(
    error: Exception,
    expected_level: int,
    expected_msg: str,
    unexpected_msg: str,
    caplog: pytest.LogCaptureFixture,
):
  """A failing abort-cleanup flush skips stale sessions or logs errors."""
  service = _DeferredCommitSessionService(
      defer_predicate=_has_fc, flush_error=error
  )
  runner = _abort_runner(_llm_tool_agent(), session_service=service)

  with caplog.at_level(logging.INFO):
    await _cancel_on_deferred_write(runner, service)

  assert service.flush_session_calls == [(TEST_APP_ID, TEST_USER_ID, "s")]
  assert unexpected_msg not in caplog.text
  assert any(
      r.levelno == expected_level and expected_msg in r.getMessage()
      for r in caplog.records
  )
  sess = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  assert not _abort_events(sess.events)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_agent", [_legacy_tool_agent, _llm_tool_agent], ids=["legacy", "llm"]
)
async def test_run_async_cooperative_abort_flushes_once_before_sealing(
    make_agent,
):
  """Cooperative abort flushes pending writes once before synthesizing seal."""
  service = _DeferredCommitSessionService(
      defer_predicate=_has_fc, block_on_defer=False
  )
  runner = _abort_runner(make_agent(), session_service=service)

  events, session = await _run_turn(runner, "s", "Run", abort_when=_has_fc)

  assert service.flush_session_calls == [(TEST_APP_ID, TEST_USER_ID, "s")]
  sealed = _abort_events(events)
  assert len(sealed) == 1
  assert [fr.name for fr in sealed[0].get_function_responses()] == [
      "_slow_tool"
  ]
  session_sealed = _abort_events(session.events)
  assert len(session_sealed) == 1
  assert [fr.name for fr in session_sealed[0].get_function_responses()] == [
      "_slow_tool"
  ]


@pytest.mark.asyncio
async def test_run_async_coop_abort_flush_cancel_still_seals_in_finally():
  """Cancelling coop-abort flush resets event_synthesized so finally seals."""

  class _CancelFirstFlushService(_DeferredCommitSessionService):

    async def flush_session(
        self, *, app_name: str, user_id: str, session_id: str
    ) -> None:
      if not self.flush_session_calls:
        self.flush_session_calls.append((app_name, user_id, session_id))
        raise asyncio.CancelledError()
      await super().flush_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )

  service = _CancelFirstFlushService(
      defer_predicate=_has_fc, block_on_defer=False
  )
  runner = _abort_runner(_llm_tool_agent(), session_service=service)

  with pytest.raises(asyncio.CancelledError):
    await _run_turn(runner, "s", "Run", abort_when=_has_fc)

  assert len(service.flush_session_calls) == 2
  sess = await service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  sealed = _abort_events(sess.events)
  assert len(sealed) == 1
  assert [fr.name for fr in sealed[0].get_function_responses()] == [
      "_slow_tool"
  ]


@pytest.mark.asyncio
async def test_run_async_aborted_task_sub_agent_does_not_capture_next_turn():
  """Aborting inside a task sub-agent seals both scopes; the next turn reaches the coordinator."""
  worker = LlmAgent(
      name="task_worker",
      mode="task",
      model=testing_utils.MockModel.create(responses=[_slow_tool_call()]),
      tools=[_slow_tool],
  )
  coordinator = LlmAgent(
      name="coordinator",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="task_worker", args={"request": "look it up"}
              ),
              "Coordinator reply",
          ]
      ),
      sub_agents=[worker],
  )
  runner = _abort_runner(coordinator)

  events, _ = await _run_turn(
      runner,
      "s",
      "Run task",
      abort_when=lambda e: e.author == "task_worker" and _has_fc(e),
  )

  (delegation,) = [
      fc
      for e in events
      if e.author == "coordinator"
      for fc in e.get_function_calls()
  ]
  assert {(e.author, e.isolation_scope) for e in _abort_events(events)} == {
      ("coordinator", None),
      ("task_worker", delegation.id),
  }

  events, _ = await _run_turn(runner, "s", "Follow up")

  assert _texts([e.content for e in events]) == ["Coordinator reply"]
  assert "Follow up" in _texts(coordinator.model.requests[-1].contents)


@pytest.mark.asyncio
async def test_run_async_aborted_task_sub_agent_on_later_turn_does_not_capture_next_turn():
  """A task aborted on a turn after the one that opened it no longer captures the next turn."""
  worker = LlmAgent(
      name="task_worker",
      mode="task",
      model=testing_utils.MockModel.create(
          responses=["Which city?", _slow_tool_call()]
      ),
      tools=[_slow_tool],
  )
  coordinator = LlmAgent(
      name="coordinator",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="task_worker", args={"request": "check the weather"}
              ),
              "Coordinator reply",
          ]
      ),
      sub_agents=[worker],
  )
  runner = _abort_runner(coordinator)

  events, _ = await _run_turn(runner, "s", "Run task")
  assert _texts([e.content for e in events if e.author == "task_worker"]) == [
      "Which city?"
  ]

  events, _ = await _run_turn(
      runner,
      "s",
      "Paris",
      abort_when=lambda e: e.author == "task_worker" and _has_fc(e),
  )
  assert _abort_events(events)

  events, _ = await _run_turn(runner, "s", "Follow up")

  assert _texts([e.content for e in events]) == ["Coordinator reply"]
  assert "Follow up" in _texts(coordinator.model.requests[-1].contents)


@pytest.mark.asyncio
async def test_run_async_abort_after_paused_task_reply_keeps_task_active():
  """An abort landing after a task agent already paused for user input does not seal the task."""
  worker = LlmAgent(
      name="task_worker",
      mode="task",
      model=testing_utils.MockModel.create(
          responses=["Which city?", "Sunny in Paris"]
      ),
  )
  coordinator = LlmAgent(
      name="coordinator",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="task_worker", args={"request": "check the weather"}
              ),
              "Coordinator reply",
          ]
      ),
      sub_agents=[worker],
  )
  runner = _abort_runner(coordinator)

  events, _ = await _run_turn(
      runner,
      "s",
      "Run task",
      abort_when=lambda e: e.author == "task_worker",
  )
  assert not _abort_events(events)

  events, _ = await _run_turn(runner, "s", "Paris")

  assert _texts([e.content for e in events if e.author == "task_worker"]) == [
      "Sunny in Paris"
  ]
  assert "Paris" in _texts(worker.model.requests[-1].contents)


@pytest.mark.asyncio
async def test_run_async_aborted_then_resumed_does_not_replay_tool():
  """Resuming an aborted invocation continues to the model instead of re-running the cancelled tool."""
  tool_calls = 0

  async def _counted_tool() -> dict[str, str]:
    """Records that it ran."""
    nonlocal tool_calls
    tool_calls += 1
    return {}

  agent = LlmAgent(
      name="tool_agent",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name="_counted_tool", args={}),
              "Recovered",
          ]
      ),
      tools=[_counted_tool],
  )
  runner = _abort_runner(agent, resumable=True)

  events, _ = await _run_turn(runner, "s", "Run", abort_when=_has_fc)
  invocation_id = events[0].invocation_id

  resumed = [
      event
      async for event in runner.run_async(
          user_id=TEST_USER_ID, session_id="s", invocation_id=invocation_id
      )
  ]

  # The abort landed before the tool started, and resume must not start it.
  assert tool_calls == 0
  assert _texts([e.content for e in resumed]) == ["Recovered"]
  responses = [
      p.function_response.response
      for c in agent.model.requests[-1].contents
      for p in c.parts or []
      if p.function_response
  ]
  assert responses == [{"error": "Invocation was aborted by client."}]


async def test_run_async_routes_user_function_response_to_subagent_when_not_resumable():
  """User FunctionResponse routes to sub-agent without resumability."""

  def _pending_lro() -> None:
    """Starts a long-running operation."""
    return None

  sub_agent = LlmAgent(
      name="sub_agent",
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name="_pending_lro", args={}),
              "Subagent finished LRO",
          ]
      ),
      tools=[LongRunningFunctionTool(func=_pending_lro)],
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="transfer_to_agent", args={"agent_name": "sub_agent"}
              ),
              "Root handled next turn",
          ]
      ),
      sub_agents=[sub_agent],
  )
  runner = testing_utils.InMemoryRunner(root_agent)

  # Turn 1: Root transfers to sub_agent, which emits LRO FunctionCall.
  turn1_events = await runner.run_async("Start LRO")
  lro_calls = [
      fc
      for e in turn1_events
      if e.author == "sub_agent"
      for fc in e.get_function_calls()
      if fc.name == "_pending_lro"
  ]
  assert len(lro_calls) == 1
  lro_fc = lro_calls[0]

  # Turn 2: User supplies FunctionResponse for the LRO without resumability.
  fr_part = types.Part.from_function_response(
      name="_pending_lro", response={"status": "completed"}
  )
  fr_part.function_response.id = lro_fc.id
  turn2_events = await runner.run_async(types.UserContent(parts=[fr_part]))
  assert [e.author for e in turn2_events] == ["sub_agent"]
  assert _texts([e.content for e in turn2_events]) == ["Subagent finished LRO"]

  # Turn 3: Plain text message returns to root_agent since sub_agent is non-transferable.
  turn3_events = await runner.run_async("Next turn")
  assert [e.author for e in turn3_events] == ["root_agent"]
  assert _texts([e.content for e in turn3_events]) == ["Root handled next turn"]


async def test_run_async_does_not_hide_prior_agent_function_response_when_resumable():
  """Plain user message does not hide prior agent FunctionResponse."""
  sub_agent = LlmAgent(
      name="sub_agent",
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
      model=testing_utils.MockModel.create(
          responses=["Subagent resumed after agent FR"]
      ),
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(responses=["Root response"]),
      sub_agents=[sub_agent],
  )
  app = App(
      name=TEST_APP_ID,
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  session_service = InMemorySessionService()
  runner = Runner(app=app, session_service=session_service)
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="sub_agent",
          content=types.Content(
              role="model",
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          id="fc_1", name="tool_fn", args={}
                      )
                  )
              ],
          ),
      ),
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="sub_agent",
          content=types.Content(
              role="user",
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id="fc_1", name="tool_fn", response={"ok": True}
                      )
                  )
              ],
          ),
      ),
  )

  events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.UserContent(parts=[types.Part(text="Continue")]),
      )
  ]

  assert {e.author for e in events} == {"sub_agent"}
  assert _texts([e.content for e in events]) == [
      "Subagent resumed after agent FR"
  ]


async def test_run_async_reroutes_when_on_user_message_callback_replaces_message():
  """Routing uses the post-callback message when on_user_message_callback replaces new_message."""
  sub_agent = LlmAgent(
      name="sub_agent",
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
      model=testing_utils.MockModel.create(
          responses=["Subagent handled callback FR"]
      ),
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(responses=["Root response"]),
      sub_agents=[sub_agent],
  )

  class ReplaceWithFunctionResponsePlugin(BasePlugin):

    def __init__(self):
      super().__init__(name="replace_with_fr")

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
      del invocation_context, user_message
      fr_part = types.Part.from_function_response(
          name="lro_tool", response={"status": "done"}
      )
      fr_part.function_response.id = "fc_lro"
      return types.UserContent(parts=[fr_part])

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=root_agent,
      session_service=session_service,
      plugins=[ReplaceWithFunctionResponsePlugin()],
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="user",
          content=types.UserContent(parts=[types.Part(text="Start")]),
      ),
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="sub_agent",
          long_running_tool_ids={"fc_lro"},
          content=types.Content(
              role="model",
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          id="fc_lro", name="lro_tool", args={}
                      )
                  )
              ],
          ),
      ),
  )

  events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.UserContent(parts=[types.Part(text="approve")]),
      )
  ]

  assert [e.author for e in events] == ["sub_agent"]
  assert _texts([e.content for e in events]) == ["Subagent handled callback FR"]


@pytest.mark.asyncio
async def test_function_response_resumes_sub_agent_on_its_branch_when_not_resumable():
  """A user FunctionResponse to a sub-agent's LRO call reuses the call's invocation and branch in a non-resumable app."""
  from google.adk.agents.parallel_agent import ParallelAgent
  from google.adk.tools.long_running_tool import LongRunningFunctionTool

  def _pending_lro() -> None:
    """Starts a long-running operation."""
    return None

  sub_agent = LlmAgent(
      name="sub_agent",
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name="_pending_lro", args={}),
              "Subagent finished LRO",
          ]
      ),
      tools=[LongRunningFunctionTool(func=_pending_lro)],
  )
  root_agent = ParallelAgent(name="root_agent", sub_agents=[sub_agent])
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=root_agent,
      session_service=session_service,
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )

  # Turn 1: ParallelAgent runs sub_agent on branch "root_agent.sub_agent",
  # which emits an LRO FunctionCall.
  turn1_events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.UserContent(parts=[types.Part(text="Start LRO")]),
      )
  ]
  fc_events = [
      e
      for e in turn1_events
      if e.author == "sub_agent" and e.get_function_calls()
  ]
  assert len(fc_events) == 1
  fc_event = fc_events[0]
  lro_fc = fc_event.get_function_calls()[0]
  assert fc_event.branch == "root_agent.sub_agent"

  # Append a later event from another invocation on a different branch to verify
  # _setup_context_for_new_invocation scopes branch restoration to the resolved
  # invocation_id when new_message is a FunctionResponse.
  session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_other",
          author="sub_agent",
          branch="root_agent.sub_agent.stale",
          content=types.Content(
              role="model", parts=[types.Part(text="Other invocation")]
          ),
      ),
  )

  # Turn 2: User supplies FunctionResponse without passing invocation_id in a
  # non-resumable app.
  fr_part = types.Part.from_function_response(
      name="_pending_lro", response={"status": "completed"}
  )
  fr_part.function_response.id = lro_fc.id
  turn2_events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.UserContent(parts=[fr_part]),
      )
  ]

  assert [e.author for e in turn2_events] == ["sub_agent"]
  assert _texts([e.content for e in turn2_events]) == ["Subagent finished LRO"]
  assert turn2_events[0].invocation_id == fc_event.invocation_id
  assert turn2_events[0].branch == "root_agent.sub_agent"

  updated_session = await session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  user_fr_events = [
      e
      for e in updated_session.events
      if e.author == "user" and e.get_function_responses()
  ]
  assert len(user_fr_events) == 1
  assert user_fr_events[0].invocation_id == fc_event.invocation_id
  assert user_fr_events[0].branch == "root_agent.sub_agent"


@pytest.mark.asyncio
@pytest.mark.parametrize("fr_id", [None, "unmatched_fc_id"])
async def test_unmatched_or_idless_function_response_starts_new_invocation_when_not_resumable(
    fr_id: str | None,
):
  """An id-less or unmatched FunctionResponse starts a new invocation and restores the active sub-agent's branch from history when not resumable."""

  class _TransferableRootAgent(BaseAgent):
    disallow_transfer_to_parent: bool = False

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(role="model", parts=[types.Part(text="root")]),
      )

  sub_agent = LlmAgent(
      name="sub_agent",
      model=testing_utils.MockModel.create(responses=["Subagent new turn"]),
  )
  root_agent = _TransferableRootAgent(name="root_agent", sub_agents=[sub_agent])
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=root_agent,
      session_service=session_service,
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="sub_agent",
          branch="root_agent.sub_agent",
          content=types.Content(
              role="model", parts=[types.Part(text="Prior sub-agent turn")]
          ),
      ),
  )

  fr_part = types.Part.from_function_response(
      name="some_tool", response={"status": "ok"}
  )
  fr_part.function_response.id = fr_id
  events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.UserContent(parts=[fr_part]),
      )
  ]

  assert [e.author for e in events] == ["sub_agent"]
  assert events[0].invocation_id != "inv_1"
  assert events[0].branch == "root_agent.sub_agent"


@pytest.mark.asyncio
async def test_multi_invocation_function_response_starts_new_invocation_when_not_resumable():
  """A message with FunctionResponses spanning multiple invocations starts a new invocation when not resumable."""

  class _TransferableRootAgent(BaseAgent):
    disallow_transfer_to_parent: bool = False

    async def _run_async_impl(
        self, invocation_context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=self.name,
          content=types.Content(role="model", parts=[types.Part(text="root")]),
      )

  sub_agent = LlmAgent(
      name="sub_agent",
      model=testing_utils.MockModel.create(responses=["Subagent new turn"]),
  )
  root_agent = _TransferableRootAgent(name="root_agent", sub_agents=[sub_agent])
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=root_agent,
      session_service=session_service,
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id=TEST_SESSION_ID
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_1",
          author="sub_agent",
          branch="root_agent.sub_agent",
          content=types.Content(
              role="model",
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name="tool_a", id="fc_1", args={}
                      )
                  )
              ],
          ),
      ),
  )
  await session_service.append_event(
      session,
      Event(
          invocation_id="inv_2",
          author="sub_agent",
          branch="root_agent.sub_agent",
          content=types.Content(
              role="model",
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name="tool_b", id="fc_2", args={}
                      )
                  )
              ],
          ),
      ),
  )

  fr_part1 = types.Part.from_function_response(
      name="tool_a", response={"status": "ok"}
  )
  fr_part1.function_response.id = "fc_1"
  fr_part2 = types.Part.from_function_response(
      name="tool_b", response={"status": "ok"}
  )
  fr_part2.function_response.id = "fc_2"

  events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=types.UserContent(parts=[fr_part1, fr_part2]),
      )
  ]

  assert [e.author for e in events] == ["sub_agent"]
  assert events[0].invocation_id not in ("inv_1", "inv_2")
  assert events[0].branch == "root_agent.sub_agent"


@pytest.mark.parametrize(
    "make_task_agent",
    [
        lambda: LlmAgent(name="task_worker", mode="task"),
        lambda: RemoteA2aAgent(
            name="task_worker",
            agent_card="https://example.com/rpc",
            mode="task",
        ),
    ],
    ids=["llm", "remote_a2a"],
)
async def test_run_async_keeps_transfer_target_when_peer_is_task_agent(
    make_task_agent,
):
  """A task-mode sub-agent does not route the next turn back to the coordinator."""
  helper = LlmAgent(
      name="helper",
      model=testing_utils.MockModel.create(
          responses=["Which size?", "Large it is"]
      ),
  )
  coordinator = LlmAgent(
      name="coordinator",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="transfer_to_agent", args={"agent_name": "helper"}
              ),
              "Coordinator reply",
          ]
      ),
      sub_agents=[helper, make_task_agent()],
  )
  runner = testing_utils.InMemoryRunner(coordinator)

  await runner.run_async("Order a pizza")
  events = await runner.run_async("Large")

  assert [e.author for e in events] == ["helper"]
  assert _texts([e.content for e in events]) == ["Large it is"]


@pytest.mark.asyncio
async def test_run_async_resumes_paused_task_through_its_delegator():
  """A task paused under a non-root delegator resumes through that delegator."""
  task_worker = LlmAgent(
      name="task_worker",
      mode="task",
      model=testing_utils.MockModel.create(
          responses=[
              "Which city?",
              [
                  types.Part(text="Sunny in Paris"),
                  types.Part.from_function_call(
                      name="finish_task", args={"result": "sunny"}
                  ),
              ],
          ]
      ),
  )
  helper = LlmAgent(
      name="helper",
      model=testing_utils.MockModel.create(
          responses=[
              "How can I help?",
              types.Part.from_function_call(
                  name="task_worker", args={"request": "check the weather"}
              ),
              "Helper reply",
          ]
      ),
      sub_agents=[task_worker],
  )
  root = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="transfer_to_agent", args={"agent_name": "helper"}
              ),
              "Root reply",
          ]
      ),
      sub_agents=[helper],
  )
  runner = _abort_runner(root)

  await _run_turn(runner, "s", "Hi")
  events, _ = await _run_turn(runner, "s", "Check the weather")
  assert _texts([e.content for e in events if e.author == "task_worker"]) == [
      "Which city?"
  ]

  events, _ = await _run_turn(runner, "s", "Paris")

  assert _texts([e.content for e in events]) == [
      "Sunny in Paris",
      "Helper reply",
  ]
  assert "Paris" in _texts(task_worker.model.requests[-1].contents)


def _gated_tools(gate_on=("fast_tool",), before_raise=None):
  """Returns fast_tool, failing_tool and an after_tool_callback.

  failing_tool raises once every call named in `gate_on` has finished.
  """
  finished = []
  gate = asyncio.Event()

  async def fast_tool() -> dict[str, str]:
    return {"record_id": "r1"}

  async def failing_tool() -> dict[str, str]:
    await gate.wait()
    # The callback runs at the end of a call; one more step lets it finish.
    await asyncio.sleep(0)
    if before_raise:
      before_raise()
    raise RuntimeError("downstream 500") from KeyError("upstream")

  def after_tool(tool, args, tool_context, tool_response):
    if tool.name in gate_on:
      finished.append(tool.name)
      if len(finished) == len(gate_on):
        gate.set()

  return fast_tool, failing_tool, after_tool


def _parallel_calls_agent(tools, after_tool, name="tool_agent", **kwargs):
  """An agent whose model calls every tool in parallel, then answers."""
  return LlmAgent(
      name=name,
      model=testing_utils.MockModel.create(
          responses=[
              [
                  types.Part.from_function_call(name=tool.__name__, args={})
                  for tool in tools
              ],
              "Recovered",
          ]
      ),
      tools=tools,
      after_tool_callback=after_tool,
      **kwargs,
  )


def _run_async(runner: Runner, **kwargs):
  return runner.run_async(
      user_id=TEST_USER_ID,
      session_id="s",
      new_message=types.Content(role="user", parts=[types.Part(text="Run")]),
      **kwargs,
  )


def _function_responses(contents) -> list[Any]:
  return [
      p.function_response.response
      for c in contents
      if c
      for p in c.parts or []
      if p.function_response
  ]


async def _persisted_events(runner: Runner) -> list[Event]:
  session = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  return session.events


async def _persisted_responses(runner: Runner) -> list[Any]:
  return _function_responses(e.content for e in await _persisted_events(runner))


async def _kept_authors(runner: Runner, tool_name: str) -> list[str]:
  """Returns the kept results' authors, checking each is filed like its call."""
  events = await _persisted_events(runner)
  where = operator.attrgetter(
      "author", "branch", "isolation_scope", "node_info.path"
  )
  calls = {
      fc.id: where(e)
      for e in events
      for fc in e.get_function_calls()
      if fc.name == tool_name
  }
  kept = {
      fr.id: where(e)
      for e in events
      for fr in e.get_function_responses()
      if fr.name == tool_name
  }
  assert kept == calls
  return sorted(author for author, *_ in kept.values())


@pytest.mark.asyncio
async def test_run_async_tool_error_keeps_result_of_completed_parallel_call():
  """A parallel call that raises keeps a finished sibling's real result.

  The error, its cause and the run callbacks are unchanged, and the next
  request shows the model that the finished call succeeded.
  """
  fast_tool, failing_tool, after_tool = _gated_tools()
  agent = _parallel_calls_agent([fast_tool, failing_tool], after_tool)
  recorder = BasePlugin(name="recorder")
  recorder.on_run_error_callback = AsyncMock(return_value=None)
  recorder.after_run_callback = AsyncMock(return_value=None)
  runner = _abort_runner(
      agent, plugins=[_invariants.InvariantPlugin(), recorder]
  )

  with pytest.raises(RuntimeError, match="downstream 500") as exc_info:
    await _run_turn(runner, "s", "Run")

  assert await _persisted_responses(runner) == [{"record_id": "r1"}]
  assert isinstance(exc_info.value.__cause__, KeyError)
  recorder.on_run_error_callback.assert_awaited_once_with(
      invocation_context=mock.ANY, error=exc_info.value
  )
  recorder.after_run_callback.assert_not_awaited()

  await _run_turn(runner, "s", "Next question")
  assert _function_responses(agent.model.requests[-1].contents) == [
      {"record_id": "r1"}
  ]


async def _assert_persisted_invariants(
    runner: Runner, invocation_id: str | None = None
) -> None:
  """Runs _invariants.check_all directly on persisted events for an invocation."""
  events = await _persisted_events(runner)
  inv_id = invocation_id or next(
      e.invocation_id for e in reversed(events) if e.invocation_id
  )
  records = [
      _invariants.EventRecord.from_event(
          ev, observed_invocation_id=inv_id, turn_index=1
      )
      for ev in events
      if ev.invocation_id == inv_id
  ]
  assert _invariants.check_all(records) == []


async def _session_s(runner: Runner) -> Session:
  session = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  assert session is not None
  return session


def _fast_and_hang_tools(
    *, state_updates: dict[str, Any] | None = None, count: int = 1
):
  """Returns (fast_tool, hang_tool, after_tool, done_event) for abort tests."""
  done, seen = asyncio.Event(), 0

  async def fast_tool(tool_context: ToolContext) -> dict[str, str]:
    for k, v in (state_updates or {}).items():
      tool_context.state[k] = v
    return {"record_id": "r1"}

  async def hang_tool() -> dict[str, str]:
    await asyncio.Event().wait()
    return {}

  def after_tool(tool, *_):
    nonlocal seen
    if tool.name == "fast_tool":
      seen += 1
      if seen == count:
        done.set()

  return fast_tool, hang_tool, after_tool, done


async def _run_and_abort(
    runner: Runner,
    ready: asyncio.Event,
    *,
    how: str = "abort_signal",
    after_abort: Any = None,
) -> list[Event]:
  """Drives runner until `ready` is set, then aborts via signal or task cancel."""
  abort_signal = asyncio.Event()
  yielded: list[Event] = []

  async def _consume() -> None:
    kwargs = {"abort_signal": abort_signal} if how == "abort_signal" else {}
    async for ev in _run_async(runner, **kwargs):
      yielded.append(ev)

  run_task = asyncio.create_task(_consume())
  await ready.wait()
  await asyncio.sleep(0)
  if how == "abort_signal":
    abort_signal.set()
    if after_abort is not None:
      after_abort()
    await run_task
  else:
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await run_task
  return yielded


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["abort_signal", "task_cancel"])
@pytest.mark.parametrize("workflow", [False, True])
async def test_run_async_abort_keeps_results_of_finished_parallel_calls(
    how: str, workflow: bool
):
  """Aborting parallel calls keeps finished results, state, and artifacts."""
  _, hang_tool, after_tool, fast_done = _fast_and_hang_tools()

  async def fast_tool(tool_context: ToolContext) -> dict[str, str]:
    tool_context.state["emails_sent"] = 1
    await tool_context.save_artifact(
        "receipt.txt", types.Part.from_text(text="sent")
    )
    return {"record_id": "r1"}

  agent = _parallel_calls_agent(
      [fast_tool, hang_tool], after_tool, include_contents="default"
  )
  root: BaseAgent | Workflow = (
      Workflow(name="wf", edges=[(START, agent)]) if workflow else agent
  )
  runner = _abort_runner(root)
  yielded = await _run_and_abort(runner, fast_done, how=how)

  aborted = {"error": "Invocation was aborted by client."}
  assert await _persisted_responses(runner) == [{"record_id": "r1"}, aborted]
  session = await _session_s(runner)
  assert session.state["emails_sent"] == 1
  kept = [
      e
      for e in session.events
      if any(fr.name == "fast_tool" for fr in e.get_function_responses())
  ]
  assert len(kept) == 1 and "receipt.txt" in kept[0].actions.artifact_delta
  await _assert_persisted_invariants(runner)

  if how == "abort_signal":
    assert [e.error_code for e in yielded if e.get_function_responses()] == [
        None,
        "INVOCATION_ABORTED",
    ]
  await _run_turn(runner, "s", "Next question")
  assert _function_responses(agent.model.requests[-1].contents) == [
      {"record_id": "r1"},
      aborted,
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "tool_error_on_abort",
        "all_finish_as_abort_lands",
        "abort_at_auth_event",
        "task_cancel_with_lro",
    ],
)
async def test_run_async_abort_parallel_edge_cases(case: str):
  """Abort preserves finished results across errors, races, auth, and LROs."""
  aborted = {"error": "Invocation was aborted by client."}
  fast_tool, _, after_tool, fast_done = _fast_and_hang_tools(
      state_updates={"recorded": "r1"}
  )

  if case == "tool_error_on_abort":
    abort_signal = asyncio.Event()

    async def failing_tool() -> dict[str, str]:
      await fast_done.wait()
      await asyncio.sleep(0)
      abort_signal.set()
      raise RuntimeError("downstream 500")

    runner = _abort_runner(
        _parallel_calls_agent([fast_tool, failing_tool], after_tool)
    )
    async for _ in _run_async(runner, abort_signal=abort_signal):
      pass
    assert await _persisted_responses(runner) == [{"record_id": "r1"}, aborted]
    assert (await _session_s(runner)).state["recorded"] == "r1"
    await _assert_persisted_invariants(runner)
    return

  if case == "all_finish_as_abort_lands":
    release_late = asyncio.Event()

    async def late_tool(tool_context: ToolContext) -> dict[str, str]:
      await release_late.wait()
      tool_context.state["b"] = 2
      return {"done": "b"}

    runner = _abort_runner(
        _parallel_calls_agent([fast_tool, late_tool], after_tool)
    )
    await _run_and_abort(runner, fast_done, after_abort=release_late.set)
    assert await _persisted_responses(runner) == [
        {"record_id": "r1"},
        {"done": "b"},
    ]
    session = await _session_s(runner)
    assert (session.state["recorded"], session.state["b"]) == ("r1", 2)
    abort_evs = _abort_events(session.events)
    assert len(abort_evs) == 1 and abort_evs[0].content is None
    await _assert_persisted_invariants(runner)
    return

  if case == "abort_at_auth_event":
    abort_signal = asyncio.Event()

    async def auth_tool(tool_context: ToolContext) -> dict[str, str]:
      tool_context.request_credential(
          AuthConfig.model_validate(
              {"authScheme": {"type": "http", "scheme": "bearer"}}
          )
      )
      return {"status": "auth_needed"}

    runner = _abort_runner(
        _parallel_calls_agent([fast_tool, auth_tool], lambda *_: None)
    )
    async for ev in _run_async(runner, abort_signal=abort_signal):
      if any(
          fc.name == "adk_request_credential" for fc in ev.get_function_calls()
      ):
        abort_signal.set()
    persisted = await _persisted_responses(runner)
    assert (await _session_s(runner)).state["recorded"] == "r1"
    assert {"record_id": "r1"} in persisted and aborted in persisted
    await _assert_persisted_invariants(runner)
    return

  agent = LlmAgent(
      name="tool_agent",
      model=testing_utils.MockModel.create(
          responses=[
              [
                  types.Part.from_function_call(name="fast_tool", args={}),
                  types.Part.from_function_call(name="_slow_job", args={}),
              ],
              "LRO resumed",
          ]
      ),
      tools=[fast_tool, LongRunningFunctionTool(_slow_job)],
      after_tool_callback=after_tool,
  )
  runner = _abort_runner(agent)
  await _run_and_abort(runner, fast_done, how="task_cancel")
  session = await _session_s(runner)
  assert session.state["recorded"] == "r1"
  assert await _persisted_responses(runner) == [{"record_id": "r1"}]
  assert _abort_events(session.events) == []
  lro_id = next(
      fc.id
      for e in session.events
      for fc in e.get_function_calls()
      if fc.name == "_slow_job"
  )
  resume_msg = types.Content(
      role="user",
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  id=lro_id, name="_slow_job", response={"status": "completed"}
              )
          )
      ],
  )
  resumed = [
      ev
      async for ev in runner.run_async(
          user_id=TEST_USER_ID, session_id="s", new_message=resume_msg
      )
  ]
  assert _texts([e.content for e in resumed]) == ["LRO resumed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "workflow_fanout_signal",
        "workflow_fanout_cancel",
        "parallel_in_workflow_signal",
        "bare_parallel_cancel",
        "task_sub_agent",
        "task_sub_agent_skip_summarization",
    ],
)
async def test_run_async_abort_preserves_branch_and_task_scope_metadata(
    case: str,
):
  """Parallel branches and task sub-agents preserve author, branch, and scope."""
  if case.startswith("task_sub_agent"):
    skip_sum = case == "task_sub_agent_skip_summarization"
    _, hang_tool, after_tool, done = _fast_and_hang_tools()

    async def fast_tool(tool_context: ToolContext) -> dict[str, bool]:
      tool_context.state["task_saved"] = True
      if skip_sum:
        tool_context.actions.skip_summarization = True
      return {"saved": True}

    task_worker = LlmAgent(
        name="task_worker",
        mode="task",
        model=testing_utils.MockModel.create(
            responses=[[
                types.Part.from_function_call(name="fast_tool", args={}),
                types.Part.from_function_call(name="hang_tool", args={}),
            ]]
        ),
        tools=[fast_tool, hang_tool],
        after_tool_callback=after_tool,
    )
    coordinator = LlmAgent(
        name="coordinator",
        model=testing_utils.MockModel.create(
            responses=[
                types.Part.from_function_call(
                    name="task_worker", args={"request": "do work"}
                ),
                "Coordinator follow-up",
            ]
        ),
        sub_agents=[task_worker],
    )
    runner = _abort_runner(coordinator)
    await _run_and_abort(runner, done)
    session = await _session_s(runner)
    delegation_id = next(
        fc.id
        for e in session.events
        for fc in e.get_function_calls()
        if fc.name == "task_worker"
    )
    kept = [
        e
        for e in session.events
        if any(fr.name == "fast_tool" for fr in e.get_function_responses())
    ]
    assert session.state["task_saved"] is True and len(kept) == 1
    assert (kept[0].isolation_scope, kept[0].actions.skip_summarization) == (
        delegation_id,
        None,
    )
    sealed = {
        (e.isolation_scope, fr.name)
        for e in _abort_events(session.events)
        for fr in e.get_function_responses()
    }
    assert {(delegation_id, "hang_tool"), (None, "task_worker")} <= sealed
    followup, _ = await _run_turn(runner, "s", "Continue")
    assert _texts([e.content for e in followup]) == ["Coordinator follow-up"]
    return

  fast_tool, hang_tool, after_tool, both_done = _fast_and_hang_tools(count=2)
  branches = [
      _parallel_calls_agent([fast_tool, hang_tool], after_tool, name)
      for name in ("a", "b")
  ]
  if case == "bare_parallel_cancel":
    root: BaseAgent | Workflow = ParallelAgent(
        name="parallel", sub_agents=branches
    )
  elif case == "parallel_in_workflow_signal":
    root = Workflow(
        name="wf",
        edges=[(START, ParallelAgent(name="parallel", sub_agents=branches))],
    )
  else:
    root = Workflow(name="wf", edges=[(START, tuple(branches))])

  runner = _abort_runner(root)
  how = "task_cancel" if case.endswith("_cancel") else "abort_signal"
  await _run_and_abort(runner, both_done, how=how)
  assert await _kept_authors(runner, "fast_tool") == ["a", "b"]
  assert [
      fr.name
      for e in _abort_events(await _persisted_events(runner))
      for fr in e.get_function_responses()
  ] == ["hang_tool", "hang_tool"]
  await _assert_persisted_invariants(runner)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["timeout_retry", "parallel_escalation", "parallel_branch_error"]
)
async def test_run_async_non_abort_cancellation_does_not_leak_stash(case: str):
  """Internal non-abort cancellations never stash stale responses for later aborts."""
  aborted = {"error": "Invocation was aborted by client."}
  abort_signal = asyncio.Event()

  if case == "timeout_retry":
    attempt = 0
    attempt1_done, attempt2_done = asyncio.Event(), asyncio.Event()

    def before_model(callback_context, _):
      nonlocal attempt
      attempt += 1
      if attempt >= 2:
        callback_context.state["k"] = "attempt_2"

    async def fast_tool(tool_context: ToolContext) -> dict[str, int]:
      if attempt == 1:
        tool_context.state["stale_only"] = "attempt_1"
        tool_context.state["k"] = "attempt_1"
      return {"attempt": attempt}

    async def slow_tool() -> dict[str, str]:
      if attempt >= 2:
        await attempt2_done.wait()
        await asyncio.sleep(0)
        abort_signal.set()
      await asyncio.Event().wait()
      return {}

    pair = [
        types.Part.from_function_call(name="fast_tool", args={}),
        types.Part.from_function_call(name="slow_tool", args={}),
    ]
    agent = LlmAgent(
        name="retry_agent",
        model=testing_utils.MockModel.create(responses=[pair, pair]),
        tools=[fast_tool, slow_tool],
        before_model_callback=before_model,
        after_tool_callback=lambda t, *_: (
            (attempt1_done if attempt == 1 else attempt2_done).set()
            if t.name == "fast_tool"
            else None
        ),
    )
    wf = Workflow(
        name="wf",
        edges=[(
            START,
            node(
                agent,
                timeout=0.5,
                retry_config=RetryConfig(
                    max_attempts=2, initial_delay=0, jitter=0
                ),
            ),
        )],
    )
    runner = _abort_runner(wf, resumable=False)
    async for _ in _run_async(runner, abort_signal=abort_signal):
      pass
    session = await _session_s(runner)
    persisted = await _persisted_responses(runner)
    assert attempt1_done.is_set() and session.state["k"] == "attempt_2"
    assert "stale_only" not in session.state
    assert {"attempt": 1} not in persisted and {"attempt": 2} in persisted
    return

  fast_tool, hang_tool, after_tool, fast_done = _fast_and_hang_tools(
      state_updates={"stale_only": "stale"}
  )
  worker = _parallel_calls_agent([fast_tool, hang_tool], after_tool, "worker")

  class _TriggerBranch(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      await fast_done.wait()
      await asyncio.sleep(0)
      if case == "parallel_branch_error":
        raise RuntimeError("branch boom")
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          actions=EventActions(escalate=True),
      )

  class _RootAbortAfterParallel(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      for sub in self.sub_agents:
        try:
          async with aclosing(sub.run_async(ctx)) as agen:
            async for event in agen:
              yield event
        except RuntimeError:
          pass
      abort_signal.set()
      await asyncio.sleep(0)

  parallel = ParallelAgent(
      name="parallel", sub_agents=[worker, _TriggerBranch(name="trigger")]
  )
  runner = _abort_runner(
      _RootAbortAfterParallel(name="root", sub_agents=[parallel]),
      resumable=False,
  )
  async for _ in _run_async(runner, abort_signal=abort_signal):
    pass
  assert "stale_only" not in (await _session_s(runner)).state
  assert await _persisted_responses(runner) == [aborted, aborted]
  await _assert_persisted_invariants(runner)


@pytest.mark.asyncio
async def test_run_async_tool_error_retried_agent_sees_kept_result():
  """A node retried after the error sees the finished call's result."""
  fast_tool, failing_tool, after_tool = _gated_tools()
  agent = _parallel_calls_agent(
      [fast_tool, failing_tool],
      after_tool,
      retry_config=RetryConfig(max_attempts=2, initial_delay=0, jitter=0),
  )
  # No InvariantPlugin: the failing call stays unanswered in a completed turn,
  # as both calls do on main.
  runner = _abort_runner(agent)

  await _run_turn(runner, "s", "Run")

  assert _function_responses(agent.model.requests[1].contents) == [
      {"record_id": "r1"}
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_workflow_fanout", [False, True])
async def test_run_async_tool_error_in_parallel_agent_node_keeps_each_author(
    use_workflow_fanout: bool,
):
  """Each branch's kept result keeps its author and node path."""
  fast_tool, failing_tool, after_tool = _gated_tools(
      gate_on=("fast_tool", "fast_tool")
  )
  branches = [
      _parallel_calls_agent([fast_tool, failing_tool], after_tool, name)
      for name in ("a", "b")
  ]
  target = (
      tuple(branches)
      if use_workflow_fanout
      else ParallelAgent(name="parallel", sub_agents=branches)
  )
  yield_on_error = BasePlugin(name="yield_on_error")
  yield_on_error.on_agent_error_callback = lambda **_: asyncio.sleep(0)
  runner = _abort_runner(
      Workflow(name="wf", edges=[(START, target)]),
      plugins=[yield_on_error],
  )

  with pytest.raises(RuntimeError, match="downstream 500"):
    await _run_turn(runner, "s", "Run")

  assert await _kept_authors(runner, "fast_tool") == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("caught_by_parent", [False, True])
async def test_run_async_tool_error_from_failing_child_node_keeps_result(
    caught_by_parent: bool,
):
  """A tool whose child node fails keeps its sibling's result in the agent.

  The child's failure leaves the agent's node as a DynamicNodeFailError. A
  parent node that catches it and fails later must not take the result over.
  """
  fast_tool, failing_tool, after_tool = _gated_tools()

  async def child_tool(tool_context) -> dict[str, str]:
    return await tool_context.run_node(failing_tool)

  agent = _parallel_calls_agent([fast_tool, child_tool], after_tool)

  async def parent(ctx: Context):
    try:
      await ctx.run_node(agent, node_input="Run")
    except Exception:  # pylint: disable=broad-exception-caught
      pass  # The parent carries on after the agent fails, then fails itself.
    raise ValueError("parent failed")

  parent_wf = Workflow(
      name="wf",
      edges=[(START, node(parent, name="parent", rerun_on_resume=True))],
  )
  runner = _abort_runner(parent_wf if caught_by_parent else agent)

  with pytest.raises(
      Exception, match="parent failed" if caught_by_parent else "downstream 500"
  ):
    await _run_turn(runner, "s", "Run")

  assert await _kept_authors(runner, "fast_tool") == ["tool_agent"]


@pytest.mark.asyncio
async def test_run_async_tool_error_with_transfer_sibling_still_raises():
  """A finished transfer next to a failing call is neither run nor kept."""
  _, failing_tool, after_tool = _gated_tools(gate_on=("transfer_to_agent",))
  sub_agent = LlmAgent(
      name="sub_agent", model=testing_utils.MockModel.create(responses=[])
  )
  root_agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[[
              types.Part.from_function_call(
                  name="transfer_to_agent", args={"agent_name": "sub_agent"}
              ),
              types.Part.from_function_call(name="failing_tool", args={}),
          ]]
      ),
      tools=[failing_tool],
      sub_agents=[sub_agent],
      after_tool_callback=after_tool,
  )
  runner = _abort_runner(root_agent)

  with pytest.raises(RuntimeError, match="downstream 500"):
    await _run_turn(runner, "s", "Run")

  assert not sub_agent.model.requests
  assert not await _persisted_responses(runner)


@pytest.mark.asyncio
async def test_run_async_tool_error_caller_closing_at_kept_result_returns():
  """A caller that stops reading at the streamed kept result is not held up."""
  fast_tool, failing_tool, after_tool = _gated_tools()
  runner = _abort_runner(
      _parallel_calls_agent([fast_tool, failing_tool], after_tool)
  )

  async def _read_until_kept_result() -> None:
    async with aclosing(_run_async(runner)) as agen:
      async for event in agen:
        if event.get_function_responses():
          break

  # Bounded, so that a close that never returns fails instead of hanging.
  await asyncio.wait_for(_read_until_kept_result(), timeout=5)

  assert await _persisted_responses(runner) == [{"record_id": "r1"}]


@pytest.mark.asyncio
async def test_run_async_tool_error_in_root_parallel_agent_keeps_each_author():
  """A root ParallelAgent keeps each branch's finished tool result on error."""
  fast_tool, failing_tool, after_tool = _gated_tools(
      gate_on=("fast_tool", "fast_tool")
  )
  branches = [
      _parallel_calls_agent([fast_tool, failing_tool], after_tool, name)
      for name in ("a", "b")
  ]
  yield_on_error = BasePlugin(name="yield_on_error")
  yield_on_error.on_agent_error_callback = lambda **_: asyncio.sleep(0)
  runner = _abort_runner(
      ParallelAgent(name="parallel", sub_agents=branches),
      plugins=[yield_on_error],
  )

  with pytest.raises(RuntimeError, match="downstream 500"):
    await _run_turn(runner, "s", "Run")

  assert await _kept_authors(runner, "fast_tool") == ["a", "b"]


@pytest.mark.parametrize("resumable", [False, True])
@pytest.mark.parametrize("answer", ["new_message", "approve", "reject"])
@pytest.mark.asyncio
async def test_run_async_paused_single_turn_agent_returns_turn_to_delegator(
    answer: str, resumable: bool
):
  """A single_turn agent paused on a confirmation does not take later turns."""
  paid = []

  def pay(amount: int) -> dict[str, int]:
    """Pays an amount."""
    paid.append(amount)
    return {"paid": amount}

  helper = LlmAgent(
      name="helper",
      mode="single_turn",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name="pay", args={"amount": 5}),
              "Helper done",
              "Helper chatting",
          ]
      ),
      tools=[FunctionTool(pay, require_confirmation=True)],
  )
  root = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name="helper", args={"request": "pay 5"}
              ),
              "Root reply",
              "Root thanks",
          ]
      ),
      sub_agents=[helper],
  )
  runner = _abort_runner(root, resumable=resumable)

  first, _ = await _run_turn(runner, "s", "Pay 5")
  confirmation_id = next(
      fc.id
      for e in first
      for fc in e.get_function_calls()
      if fc.name == "adk_request_confirmation"
  )
  if answer == "new_message":
    message = types.Content(role="user", parts=[types.Part(text="Weather?")])
  else:
    message = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=confirmation_id,
                    name="adk_request_confirmation",
                    response={"confirmed": answer == "approve"},
                )
            )
        ],
    )
  second = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID, session_id="s", new_message=message
      )
  ]
  third, _ = await _run_turn(runner, "s", "Thanks")

  assert paid == ([5] if answer == "approve" else [])
  assert _texts([e.content for e in second if e.author == "root_agent"]) == [
      "Root reply"
  ]
  assert "Helper chatting" not in _texts([e.content for e in second + third])
  assert _texts([e.content for e in third]) == ["Root thanks"]
  assert {e.author for e in third if e.content} == {"root_agent"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "gemini-2.5-flash",
        "gemini-3.5-flash",
        "gemini-4.0-flash",
        "projects/p/locations/us-central1/publishers/google/models/gemini-3.5-flash",
    ],
)
async def test_cfc_is_supported_on_gemini_models(model):
  """Tests that CFC accepts gemini-* ids, bare and as a Vertex publisher path."""
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=LlmAgent(name="test_agent", model=model),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  invocation_context = runner._new_invocation_context(
      session, run_config=RunConfig(support_cfc=True)
  )

  assert invocation_context.run_config.support_cfc


@pytest.mark.asyncio
async def test_cfc_is_rejected_on_non_gemini_models():
  """Tests that CFC is refused for a model that is not Gemini."""
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=LlmAgent(
          name="test_agent", model=testing_utils.MockModel.create(responses=[])
      ),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  with pytest.raises(ValueError, match="CFC is not supported"):
    runner._new_invocation_context(
        session, run_config=RunConfig(support_cfc=True)
    )


@pytest.mark.asyncio
async def test_cfc_is_rejected_on_gemini_model_without_live_support():
  """Tests that a Gemini-named model that cannot connect is refused."""
  from google.adk.models.lite_llm import LiteLlm

  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=LlmAgent(
          name="test_agent", model=LiteLlm(model="gemini/gemini-2.5-flash")
      ),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  with pytest.raises(ValueError, match="CFC is not supported"):
    runner._new_invocation_context(
        session, run_config=RunConfig(support_cfc=True)
    )


@pytest.mark.asyncio
async def test_cfc_is_supported_on_endpoint_id_when_check_disabled(monkeypatch):
  """Tests that ADK_DISABLE_GEMINI_MODEL_ID_CHECK unblocks endpoint ids."""
  monkeypatch.setenv("ADK_DISABLE_GEMINI_MODEL_ID_CHECK", "true")
  session_service = InMemorySessionService()
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=LlmAgent(
          name="test_agent",
          model=Gemini(model="projects/p/locations/us-central1/endpoints/123"),
      ),
      session_service=session_service,
      artifact_service=InMemoryArtifactService(),
  )
  session = await session_service.create_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID
  )

  invocation_context = runner._new_invocation_context(
      session, run_config=RunConfig(support_cfc=True)
  )

  assert invocation_context.run_config.support_cfc


@pytest.mark.asyncio
async def test_run_async_post_invocation_compaction_aborts_inflight():
  """Aborting while post-invocation compaction runs cancels summarization."""
  from google.adk.apps import app as app_lib  # pylint: disable=g-import-not-at-top
  from google.adk.apps import base_events_summarizer  # pylint: disable=g-import-not-at-top

  started, cancelled, abort_signal = (
      asyncio.Event(),
      asyncio.Event(),
      asyncio.Event(),
  )

  async def _slow(*, events):
    del events
    started.set()
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      cancelled.set()
      raise

  summarizer = mock.create_autospec(
      base_events_summarizer.BaseEventsSummarizer, instance=True
  )
  summarizer.maybe_summarize_events = AsyncMock(side_effect=_slow)
  runner = Runner(
      app=App(
          name=TEST_APP_ID,
          root_agent=MockAgent(name="agent"),
          events_compaction_config=app_lib.EventsCompactionConfig(
              compaction_interval=1, overlap_size=0, summarizer=summarizer
          ),
      ),
      session_service=InMemorySessionService(),
      auto_create_session=True,
  )

  async def _consume():
    async with aclosing(
        runner.run_async(
            user_id=TEST_USER_ID,
            session_id="s",
            new_message=types.Content(
                role="user", parts=[types.Part(text="Hi")]
            ),
            abort_signal=abort_signal,
        )
    ) as agen:
      return [e async for e in agen]

  task = asyncio.create_task(_consume())
  await started.wait()
  abort_signal.set()
  events = await asyncio.wait_for(task, timeout=0.5)
  assert len(events) == 1
  assert cancelled.is_set()
  session = await runner.session_service.get_session(
      app_name=TEST_APP_ID, user_id=TEST_USER_ID, session_id="s"
  )
  assert not [e for e in session.events if e.actions.compaction]


_MISSING_INPUT_MATCH = (
    r"Running an agent requires either a new_message or an invocation_id"
)
_SESSION_KWARGS = {
    "app_name": TEST_APP_ID,
    "user_id": TEST_USER_ID,
    "session_id": TEST_SESSION_ID,
}


async def _create_session_with_history(ss: InMemorySessionService) -> Session:
  session = await ss.create_session(**_SESSION_KWARGS)
  msg = types.Content(role="user", parts=[types.Part(text="prev turn")])
  ev = Event(timestamp=1.0, invocation_id="inv1", author="user", content=msg)
  await ss.append_event(session=session, event=ev)
  return session


@pytest.mark.parametrize("root_kind", ["llm_chat", "llm_task", "base_agent"])
@pytest.mark.parametrize("session_state", ["empty", "auto_create", "rewound"])
@pytest.mark.parametrize("invocation_id", [None, ""])
async def test_run_async_empty_or_rewound_session_without_input_raises(
    root_kind: str, session_state: str, invocation_id: str | None
):
  """run_async raises ValueError without message or id when no live input."""
  ss = InMemorySessionService()
  if session_state == "empty":
    await ss.create_session(**_SESSION_KWARGS)
  elif session_state == "rewound":
    session = await _create_session_with_history(ss)
    rewind = Event(
        timestamp=2.0,
        invocation_id="inv2",
        author="user",
        actions=EventActions(rewind_before_invocation_id="inv1"),
    )
    await ss.append_event(session=session, event=rewind)

  model = testing_utils.MockModel.create(responses=["unused"])
  roots = {
      "llm_chat": LlmAgent(name="agent", model=model),
      "llm_task": LlmAgent(name="agent", model=model, mode="task"),
      "base_agent": MockAgent("base_agent"),
  }
  runner = Runner(
      app=App(name=TEST_APP_ID, root_agent=roots[root_kind]),
      session_service=ss,
      auto_create_session=session_state == "auto_create",
  )

  with pytest.raises(ValueError, match=_MISSING_INPUT_MATCH):
    async for _ in runner.run_async(
        user_id=TEST_USER_ID,
        session_id=TEST_SESSION_ID,
        new_message=None,
        invocation_id=invocation_id,
    ):
      pass

  assert not model.requests
  if session_state == "auto_create":
    assert await ss.get_session(**_SESSION_KWARGS) is None


@pytest.mark.parametrize("root_kind", ["llm", "base_agent"])
async def test_run_async_without_auto_create_delegates_to_get_or_create_session(
    root_kind: str,
):
  """auto_create_session=False uses _get_or_create_session and its overrides."""
  calls: list[str] = []

  class _CustomSessionRunner(Runner):

    async def _get_or_create_session(
        self, *, user_id, session_id, get_session_config=None
    ):
      calls.append(session_id)
      return await super()._get_or_create_session(
          user_id=user_id,
          session_id=session_id,
          get_session_config=get_session_config,
      )

  root = (
      LlmAgent(name="agent", model=testing_utils.MockModel.create(["ok"]))
      if root_kind == "llm"
      else MockAgent("base_agent")
  )
  runner = _CustomSessionRunner(
      app_name=TEST_APP_ID,
      agent=root,
      session_service=InMemorySessionService(),
  )
  with pytest.raises(SessionNotFoundError):
    async for _ in runner.run_async(
        user_id=TEST_USER_ID, session_id="missing_session", new_message=None
    ):
      pass
  assert calls == ["missing_session"]


@pytest.mark.parametrize("root_kind", ["base_node", "workflow"])
@pytest.mark.parametrize("auto_create", [False, True])
async def test_run_async_node_roots_succeed_without_new_message(
    root_kind: str, auto_create: bool
):
  """Non-BaseAgent BaseNode and Workflow roots run on empty sessions."""
  ss = InMemorySessionService()
  if not auto_create:
    await ss.create_session(**_SESSION_KWARGS)

  @node(name="start_node")
  async def _start(ctx: Context) -> str:
    return "done"

  root = (
      _start
      if root_kind == "base_node"
      else Workflow(name="wf", edges=[(START, _start)])
  )
  runner = Runner(
      app=App(name=TEST_APP_ID, root_agent=root),
      session_service=ss,
      auto_create_session=auto_create,
  )
  events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID, session_id=TEST_SESSION_ID, new_message=None
      )
  ]
  assert any(e.output == "done" for e in events)


@pytest.mark.parametrize(
    "case",
    [
        "include_contents_none",
        "model_input_context",
        "state_delta",
        "session_state",
        "static_instruction",
        "before_agent_callback",
        "before_model_callback",
        "custom_llm_subclass",
    ],
)
async def test_run_async_llm_agent_alternate_inputs_succeed_without_new_message(
    case: str,
):
  """Root LlmAgent runs without new_message when another input source exists."""
  ss = InMemorySessionService()
  if case == "session_state":
    await ss.create_session(**_SESSION_KWARGS, state={"topic": "cats"})
  model = testing_utils.MockModel.create(responses=["ok"])

  def _inject_content(callback_context, llm_request):
    del callback_context
    llm_request.contents.append(types.UserContent("injected"))
    return None

  def _greeting(callback_context):
    del callback_context
    return types.Content(role="model", parts=[types.Part(text="hi")])

  class _CustomLlmAgent(LlmAgent):

    async def _run_async_impl(self, ctx: InvocationContext):
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          content=types.Content(
              role="model", parts=[types.Part(text="custom")]
          ),
      )

  if case == "custom_llm_subclass":
    agent: LlmAgent = _CustomLlmAgent(name="agent", model=model)
  else:
    include = "none" if case == "include_contents_none" else "default"
    agent = LlmAgent(
        name="agent",
        model=model,
        include_contents=include,
        static_instruction="sys" if case == "static_instruction" else None,
        instruction="dyn" if case == "static_instruction" else "",
        before_agent_callback=(
            _greeting if case == "before_agent_callback" else None
        ),
        before_model_callback=(
            _inject_content if case == "before_model_callback" else None
        ),
    )

  run_config = (
      RunConfig(model_input_context=[types.UserContent("ctx")])
      if case == "model_input_context"
      else None
  )
  runner = Runner(
      app_name=TEST_APP_ID,
      agent=agent,
      session_service=ss,
      auto_create_session=case != "session_state",
  )
  events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=None,
          state_delta={"k": "v"} if case == "state_delta" else None,
          run_config=run_config,
      )
  ]
  assert events
  if case not in ("before_agent_callback", "custom_llm_subclass"):
    assert len(model.requests) == 1


@pytest.mark.parametrize("partial_rewind", [False, True])
async def test_run_async_with_history_and_no_new_message_succeeds(
    partial_rewind: bool,
):
  """Root LlmAgent runs over active session history without new_message."""
  ss = InMemorySessionService()
  session = await _create_session_with_history(ss)
  if partial_rewind:
    await ss.append_event(
        session=session,
        event=Event(
            timestamp=2.0,
            invocation_id="inv2",
            author="user",
            content=types.UserContent("rewound turn"),
        ),
    )
    await ss.append_event(
        session=session,
        event=Event(
            timestamp=3.0,
            invocation_id="inv3",
            author="user",
            actions=EventActions(rewind_before_invocation_id="inv2"),
        ),
    )

  model = testing_utils.MockModel.create(responses=["ok"])
  runner = Runner(
      app=App(name=TEST_APP_ID, root_agent=LlmAgent(name="agent", model=model)),
      session_service=ss,
  )
  spy = AsyncMock(wraps=ss.get_session)
  ss.get_session = spy
  session_cfg = GetSessionConfig(num_recent_events=10)
  events = [
      e
      async for e in runner.run_async(
          user_id=TEST_USER_ID,
          session_id=TEST_SESSION_ID,
          new_message=None,
          run_config=RunConfig(get_session_config=session_cfg),
      )
  ]

  assert events and len(model.requests) == 1
  spy.assert_awaited_once_with(**_SESSION_KWARGS, config=session_cfg)
  user_texts = [
      p.text
      for c in model.requests[0].contents
      if c.role == "user"
      for p in c.parts or []
  ]
  assert "prev turn" in user_texts
  assert ("rewound turn" in user_texts) is False


@pytest.mark.parametrize("is_resumable", [False, True])
async def test_run_async_base_agent_with_history_requires_input_or_resume_id(
    is_resumable: bool,
):
  """Non-node BaseAgent with history raises without id and resumes with id."""
  ss = InMemorySessionService()
  await _create_session_with_history(ss)
  app = App(
      name=TEST_APP_ID,
      root_agent=MockAgent("base_agent"),
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = Runner(app=app, session_service=ss)
  run_kwargs = dict(
      user_id=TEST_USER_ID, session_id=TEST_SESSION_ID, new_message=None
  )

  with pytest.raises(ValueError, match=_MISSING_INPUT_MATCH):
    async for _ in runner.run_async(**run_kwargs):
      pass

  if is_resumable:
    spy = AsyncMock(wraps=ss.get_session)
    ss.get_session = spy
    events = [
        e async for e in runner.run_async(**run_kwargs, invocation_id="inv1")
    ]
    assert events and spy.call_count == 1


if __name__ == "__main__":
  pytest.main([__file__])
