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

from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

pytest.importorskip("langgraph", reason="LangGraph dependencies not available")

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.langgraph_agent import _get_thread_id
from google.adk.agents.langgraph_agent import LangGraphAgent
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.plugins.plugin_manager import PluginManager
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.genai import types
from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from .. import testing_utils


@pytest.mark.parametrize(
    "checkpointer_value, events_list, expected_messages",
    [
        (
            MagicMock(),
            [
                Event(
                    invocation_id="test_invocation_id",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="test prompt")],
                    ),
                ),
                Event(
                    invocation_id="test_invocation_id",
                    author="root_agent",
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text="(some delegation)")],
                    ),
                ),
            ],
            [
                SystemMessage(content="test system prompt"),
                HumanMessage(content="test prompt"),
            ],
        ),
        (
            None,
            [
                Event(
                    invocation_id="test_invocation_id",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="user prompt 1")],
                    ),
                ),
                Event(
                    invocation_id="test_invocation_id",
                    author="root_agent",
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(text="root agent response")
                        ],
                    ),
                ),
                Event(
                    invocation_id="test_invocation_id",
                    author="weather_agent",
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(text="weather agent response")
                        ],
                    ),
                ),
                Event(
                    invocation_id="test_invocation_id",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="user prompt 2")],
                    ),
                ),
            ],
            [
                SystemMessage(content="test system prompt"),
                HumanMessage(content="user prompt 1"),
                AIMessage(content="weather agent response"),
                HumanMessage(content="user prompt 2"),
            ],
        ),
        (
            MagicMock(),
            [
                Event(
                    invocation_id="test_invocation_id",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="user prompt 1")],
                    ),
                ),
                Event(
                    invocation_id="test_invocation_id",
                    author="root_agent",
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(text="root agent response")
                        ],
                    ),
                ),
                Event(
                    invocation_id="test_invocation_id",
                    author="weather_agent",
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(text="weather agent response")
                        ],
                    ),
                ),
                Event(
                    invocation_id="test_invocation_id",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="user prompt 2")],
                    ),
                ),
            ],
            [
                SystemMessage(content="test system prompt"),
                HumanMessage(content="user prompt 2"),
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_langgraph_agent(
    checkpointer_value, events_list, expected_messages
):
  mock_graph = MagicMock(spec=CompiledStateGraph)
  mock_graph_state = MagicMock()
  mock_graph_state.values = {}
  mock_graph.aget_state = AsyncMock(return_value=mock_graph_state)

  mock_graph.checkpointer = checkpointer_value
  mock_graph.ainvoke = AsyncMock(
      return_value={"messages": [AIMessage(content="test response")]}
  )

  mock_parent_context = MagicMock(spec=InvocationContext)
  mock_parent_context._state_schema = None
  mock_session = MagicMock()
  mock_session.app_name = "test_app"
  mock_session.user_id = "test_user"
  mock_session.id = "test_session_id"
  mock_parent_context.session = mock_session
  mock_parent_context.user_content = types.Content(
      role="user", parts=[types.Part.from_text(text="test prompt")]
  )
  mock_parent_context.branch = "parent_agent"
  mock_parent_context.end_invocation = False
  mock_session.events = events_list
  mock_parent_context.invocation_id = "test_invocation_id"
  mock_parent_context.model_copy.return_value = mock_parent_context
  mock_parent_context.plugin_manager = PluginManager(plugins=[])

  weather_agent = LangGraphAgent(
      name="weather_agent",
      description="A agent that answers weather questions",
      instruction="test system prompt",
      graph=mock_graph,
  )

  result_event = None
  async for event in weather_agent.run_async(mock_parent_context):
    result_event = event

  assert result_event.author == "weather_agent"
  assert result_event.content.parts[0].text == "test response"

  expected_thread_id = _get_thread_id(
      mock_session.app_name, mock_session.user_id, mock_session.id
  )
  if checkpointer_value:
    mock_graph.aget_state.assert_awaited_once_with(
        {"configurable": {"thread_id": expected_thread_id}}
    )
  else:
    mock_graph.aget_state.assert_not_awaited()
  mock_graph.ainvoke.assert_awaited_once_with(
      {"messages": expected_messages},
      {"configurable": {"thread_id": expected_thread_id}},
  )


@pytest.mark.asyncio
async def test_langgraph_agent_runs_real_compiled_state_graph():
  """A real compiled state graph runs through the asynchronous adapter."""
  observed_messages = []

  def respond(state: MessagesState) -> dict[str, list[AIMessage]]:
    observed_messages.extend(state["messages"])
    return {"messages": [AIMessage(content="real graph response")]}

  graph_builder = StateGraph(MessagesState)
  graph_builder.add_node("respond", respond)
  graph_builder.set_entry_point("respond")
  graph_builder.set_finish_point("respond")
  graph = graph_builder.compile()

  parent_context = MagicMock(spec=InvocationContext)
  parent_context._state_schema = None
  mock_session = MagicMock()
  mock_session.app_name = "test_app"
  mock_session.user_id = "test_user"
  mock_session.id = "session-id"
  mock_session.events = []
  parent_context.session = mock_session
  parent_context.user_content = types.Content(
      role="user", parts=[types.Part.from_text(text="test prompt")]
  )
  parent_context.branch = "parent_agent"
  parent_context.end_invocation = False
  parent_context.invocation_id = "test_invocation_id"
  parent_context.model_copy.return_value = parent_context
  parent_context.plugin_manager = PluginManager(plugins=[])
  agent = LangGraphAgent(
      name="weather_agent",
      instruction="test system prompt",
      graph=graph,
  )

  events = [event async for event in agent.run_async(parent_context)]

  assert len(events) == 1
  assert events[0].content.parts[0].text == "real graph response"
  assert len(observed_messages) == 1
  assert isinstance(observed_messages[0], SystemMessage)
  assert observed_messages[0].content == "test system prompt"


@pytest.mark.asyncio
async def test_langgraph_agent_skips_rewound_events():
  """Events undone by a session rewind are not sent to the graph."""
  observed_messages = []

  def respond(state: MessagesState) -> dict[str, list[AIMessage]]:
    observed_messages.extend(state["messages"])
    return {"messages": [AIMessage(content="real graph response")]}

  graph_builder = StateGraph(MessagesState)
  graph_builder.add_node("respond", respond)
  graph_builder.set_entry_point("respond")
  graph_builder.set_finish_point("respond")
  graph = graph_builder.compile()

  def content(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part.from_text(text=text)])

  parent_context = _make_parent_context("test_app", "test_user", "session-id")
  parent_context.session.events = [
      Event(
          invocation_id="inv-1",
          author="user",
          content=content("user", "first"),
      ),
      Event(
          invocation_id="inv-1",
          author="weather_agent",
          content=content("model", "first reply"),
      ),
      Event(
          invocation_id="inv-2",
          author="user",
          content=content("user", "discarded"),
      ),
      Event(
          invocation_id="inv-2",
          author="weather_agent",
          content=content("model", "discarded reply"),
      ),
      Event(
          invocation_id="rewind-1",
          author="user",
          actions=EventActions(rewind_before_invocation_id="inv-2"),
      ),
      Event(
          invocation_id="inv-3",
          author="user",
          content=content("user", "third"),
      ),
  ]
  agent = LangGraphAgent(
      name="weather_agent",
      instruction="test system prompt",
      graph=graph,
  )

  _ = [event async for event in agent.run_async(parent_context)]

  assert [type(message).__name__ for message in observed_messages] == [
      "SystemMessage",
      "HumanMessage",
      "AIMessage",
      "HumanMessage",
  ]
  assert [message.content for message in observed_messages] == [
      "test system prompt",
      "first",
      "first reply",
      "third",
  ]


@pytest.mark.asyncio
async def test_langgraph_agent_reads_text_from_content_blocks():
  """A reply whose content is a list of blocks yields its text."""

  def respond(state: MessagesState) -> dict[str, list[AIMessage]]:
    del state
    return {
        "messages": [
            AIMessage(
                content=[
                    {"type": "reasoning", "reasoning": "thinking"},
                    {"type": "text", "text": "Sunny today."},
                ]
            )
        ]
    }

  graph_builder = StateGraph(MessagesState)
  graph_builder.add_node("respond", respond)
  graph_builder.set_entry_point("respond")
  graph_builder.set_finish_point("respond")
  agent = LangGraphAgent(name="weather_agent", graph=graph_builder.compile())

  events = [
      event
      async for event in agent.run_async(
          _make_parent_context("test_app", "test_user", "session-id")
      )
  ]

  assert len(events) == 1
  assert events[0].content.parts[0].text == "Sunny today."


def _recording_agent(
    checkpointer: MemorySaver | None = None,
) -> tuple[LangGraphAgent, list[list[tuple[str, str]]]]:
  """Returns an agent and the messages its graph sees, one list per run."""
  runs = []

  def respond(state: MessagesState) -> dict[str, list[AIMessage]]:
    runs.append([(m.type, m.content) for m in state["messages"]])
    return {"messages": [AIMessage(content="reply")]}

  graph_builder = StateGraph(MessagesState)
  graph_builder.add_node("respond", respond)
  graph_builder.set_entry_point("respond")
  graph_builder.set_finish_point("respond")
  graph = graph_builder.compile(checkpointer=checkpointer)
  return LangGraphAgent(name="graph_agent", graph=graph), runs


_IMAGE_PART = types.Part.from_bytes(data=b"png", mime_type="image/png")


@pytest.mark.parametrize("with_checkpointer", [False, True])
@pytest.mark.parametrize(
    "parts",
    [
        [types.Part(text="Summarize this:"), types.Part(text="Sales fell.")],
        [
            _IMAGE_PART,
            types.Part(text="Summarize this:"),
            types.Part(text="Sales fell."),
        ],
    ],
    ids=["text_parts", "image_first"],
)
async def test_langgraph_agent_sends_text_of_all_parts(
    parts, with_checkpointer
):
  """The graph receives all the text of a message, wherever the text is."""
  agent, runs = _recording_agent(MemorySaver() if with_checkpointer else None)

  await testing_utils.InMemoryRunner(root_agent=agent).run_async(
      types.Content(role="user", parts=parts)
  )

  assert runs == [[("human", "Summarize this: Sales fell.")]]


async def test_langgraph_agent_does_not_repeat_question_for_image_message():
  """With a checkpointer, a message without text is not replaced by an old one."""
  agent, runs = _recording_agent(MemorySaver())
  runner = testing_utils.InMemoryRunner(root_agent=agent)

  await runner.run_async("question")
  await runner.run_async(types.Content(role="user", parts=[_IMAGE_PART]))

  assert runs[1] == [("human", "question"), ("ai", "reply"), ("human", "")]


async def test_langgraph_agent_skips_tool_responses_from_the_user():
  """A user's answer to another agent's tool is not a message for the graph.

  Setup: an agent with a long-running tool runs before the graph agent.
  Act: the user answers the tool call, then sends another message.
  Assert: the graph runs and sees only what the user wrote.
  """

  def ask_approval() -> None:
    """Asks a human for approval."""

  call = types.FunctionCall(id="call_1", name="ask_approval", args={})
  asker = LlmAgent(
      name="asker",
      model=testing_utils.MockModel.create(
          [types.Part(function_call=call), "approved", "done"]
      ),
      tools=[LongRunningFunctionTool(ask_approval)],
  )
  agent, runs = _recording_agent()
  runner = testing_utils.InMemoryRunner(
      root_agent=SequentialAgent(name="root", sub_agents=[asker, agent])
  )

  await runner.run_async("Book the trip")
  await runner.run_async(
      types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id="call_1", name="ask_approval", response={"ok": True}
                  )
              )
          ],
      )
  )
  await runner.run_async("Summarize it")

  assert runs == [[("human", "Book the trip"), ("human", "Summarize it")]]


def test_get_thread_id_is_stable_across_processes():
  """A literal digest also rejects a swap to a per-process-salted hash."""
  assert (
      _get_thread_id("app", "alice", "session-id")
      == "8c95b75b65efd3d1ddd363cfdcb7d1d4bdd9a747aa8f505a887b1dc217fca0e2"
  )


def test_get_thread_id_separates_users_and_apps():
  assert _get_thread_id("app", "alice", "shared-id") != _get_thread_id(
      "app", "bob", "shared-id"
  )
  assert _get_thread_id("app_one", "alice", "shared-id") != _get_thread_id(
      "app_two", "alice", "shared-id"
  )


def test_get_thread_id_cannot_be_forged_with_a_separator():
  assert _get_thread_id("app", "alice", "bob|s1") != _get_thread_id(
      "app", "alice|bob", "s1"
  )
  assert _get_thread_id("app|alice", "bob", "s1") != _get_thread_id(
      "app", "alice|bob", "s1"
  )
  assert _get_thread_id("app", "alice", "1:x") != _get_thread_id(
      "app", "alice|1:x", ""
  )


def _make_parent_context(app_name, user_id, session_id):
  """Builds a mock invocation context for the given session triple."""
  parent_context = MagicMock(spec=InvocationContext)
  parent_context._state_schema = None
  mock_session = MagicMock()
  mock_session.app_name = app_name
  mock_session.user_id = user_id
  mock_session.id = session_id
  mock_session.events = []
  parent_context.session = mock_session
  parent_context.user_content = types.Content(
      role="user", parts=[types.Part.from_text(text="test prompt")]
  )
  parent_context.branch = "parent_agent"
  parent_context.end_invocation = False
  parent_context.invocation_id = "test_invocation_id"
  parent_context.model_copy.return_value = parent_context
  parent_context.plugin_manager = PluginManager(plugins=[])
  return parent_context


async def _run_and_get_thread_id(app_name, user_id, session_id):
  """Runs the agent once and returns the checkpointer thread id it used."""
  mock_graph = MagicMock(spec=CompiledStateGraph)
  mock_graph_state = MagicMock()
  mock_graph_state.values = {}
  mock_graph.aget_state = AsyncMock(return_value=mock_graph_state)
  mock_graph.checkpointer = MagicMock()
  mock_graph.ainvoke = AsyncMock(
      return_value={"messages": [AIMessage(content="test response")]}
  )
  agent = LangGraphAgent(
      name="weather_agent",
      instruction="test system prompt",
      graph=mock_graph,
  )

  async for _ in agent.run_async(
      _make_parent_context(app_name, user_id, session_id)
  ):
    pass

  read_config = mock_graph.aget_state.await_args.args[0]
  write_config = mock_graph.ainvoke.await_args.args[1]
  assert read_config == write_config
  return write_config["configurable"]["thread_id"]


@pytest.mark.asyncio
async def test_same_session_id_across_users_does_not_share_a_thread():
  """Session ids are caller-chosen and only unique within a user."""
  alice_thread_id = await _run_and_get_thread_id("app", "alice", "shared-id")
  bob_thread_id = await _run_and_get_thread_id("app", "bob", "shared-id")

  assert alice_thread_id != bob_thread_id


@pytest.mark.asyncio
async def test_same_session_id_across_apps_does_not_share_a_thread():
  first_thread_id = await _run_and_get_thread_id("app_one", "a", "shared-id")
  second_thread_id = await _run_and_get_thread_id("app_two", "a", "shared-id")

  assert first_thread_id != second_thread_id


@pytest.mark.asyncio
async def test_same_session_resolves_to_the_same_thread():
  first_thread_id = await _run_and_get_thread_id("app", "alice", "session-id")
  second_thread_id = await _run_and_get_thread_id("app", "alice", "session-id")

  assert first_thread_id == second_thread_id
