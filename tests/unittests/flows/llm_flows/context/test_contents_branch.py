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

"""Tests for branch filtering in contents module.

Branch format: agent_1.agent_2.agent_3 (parent.child.grandchild)
Child agents can see parent agents' events, but not sibling agents' events.
"""

import logging

from google.adk.agents.llm_agent import Agent
from google.adk.events.event import Event
from google.adk.flows.llm_flows.context import _contents
from google.adk.flows.llm_flows.context._contents import request_processor
from google.adk.models.llm_request import LlmRequest
from google.genai import types
import pytest

from .... import testing_utils


@pytest.mark.asyncio
async def test_branch_filtering_child_sees_parent():
  """Test that child agents can see parent agents' events."""
  agent = Agent(model="gemini-2.5-flash", name="child_agent")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  # Set current branch as child of "parent_agent"
  invocation_context.branch = "parent_agent.child_agent"

  # Add events from parent and child levels
  events = [
      Event(
          invocation_id="inv1",
          author="user",
          content=types.UserContent("User message"),
      ),
      Event(
          invocation_id="inv2",
          author="parent_agent",
          content=types.ModelContent("Parent agent response"),
          branch="parent_agent",  # Parent branch - should be included
      ),
      Event(
          invocation_id="inv3",
          author="child_agent",
          content=types.ModelContent("Child agent response"),
          branch="parent_agent.child_agent",  # Current branch - should be included
      ),
      Event(
          invocation_id="inv4",
          author="child_agent",
          content=types.ModelContent("Excluded response 1"),
          branch="parent_agent.child_agent000",  # Prefix match BUT not itself/ancestor - should be excluded
      ),
      Event(
          invocation_id="inv5",
          author="child_agent",
          content=types.ModelContent("Excluded response 2"),
          branch="parent_agent.child",  # Prefix match BUT not itself/ancestor - should be excluded
      ),
  ]
  invocation_context.session.events = events

  # Process the request
  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  # Verify child can see user message and parent events, but not sibling events
  assert len(llm_request.contents) == 3
  assert llm_request.contents[0] == types.UserContent("User message")
  assert llm_request.contents[1].role == "user"
  assert llm_request.contents[1].parts == [
      testing_utils.other_agent_preamble_part(),
      testing_utils.other_agent_part(
          "[parent_agent] said:", "Parent agent response"
      ),
  ]
  assert llm_request.contents[2] == types.ModelContent("Child agent response")


@pytest.mark.asyncio
async def test_branch_filtering_excludes_sibling_agents():
  """Test that sibling agents cannot see each other's events."""
  agent = Agent(model="gemini-2.5-flash", name="child_agent1")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  # Set current branch as first child
  invocation_context.branch = "parent_agent.child_agent1"

  # Add events from parent, current child, and sibling child
  events = [
      Event(
          invocation_id="inv1",
          author="user",
          content=types.UserContent("User message"),
      ),
      Event(
          invocation_id="inv2",
          author="parent_agent",
          content=types.ModelContent("Parent response"),
          branch="parent_agent",  # Parent - should be included
      ),
      Event(
          invocation_id="inv3",
          author="child_agent1",
          content=types.ModelContent("Child1 response"),
          branch="parent_agent.child_agent1",  # Current - should be included
      ),
      Event(
          invocation_id="inv4",
          author="child_agent2",
          content=types.ModelContent("Sibling response"),
          branch="parent_agent.child_agent2",  # Sibling - should be excluded
      ),
  ]
  invocation_context.session.events = events

  # Process the request
  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  # Verify sibling events are excluded, but parent and current agent events included
  assert len(llm_request.contents) == 3
  assert llm_request.contents[0] == types.UserContent("User message")
  assert llm_request.contents[1].role == "user"
  assert llm_request.contents[1].parts == [
      testing_utils.other_agent_preamble_part(),
      testing_utils.other_agent_part("[parent_agent] said:", "Parent response"),
  ]
  assert llm_request.contents[2] == types.ModelContent("Child1 response")


@pytest.mark.asyncio
async def test_branch_filtering_no_branch_allows_all():
  """Test that events are included when no branches are set."""
  agent = Agent(model="gemini-2.5-flash", name="current_agent")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  # No current branch set (None)
  invocation_context.branch = None

  # Add events with and without branches
  events = [
      Event(
          invocation_id="inv1",
          author="user",
          content=types.UserContent("No branch message"),
          branch=None,
      ),
      Event(
          invocation_id="inv2",
          author="agent1",
          content=types.ModelContent("Agent with branch"),
          branch="agent1",
      ),
      Event(
          invocation_id="inv3",
          author="user",
          content=types.UserContent("Another no branch"),
          branch=None,
      ),
  ]
  invocation_context.session.events = events

  # Process the request
  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  # Verify all events are included when no current branch
  assert len(llm_request.contents) == 3
  assert llm_request.contents[0] == types.UserContent("No branch message")
  assert llm_request.contents[1].role == "user"
  assert llm_request.contents[1].parts == [
      testing_utils.other_agent_preamble_part(),
      testing_utils.other_agent_part("[agent1] said:", "Agent with branch"),
  ]
  assert llm_request.contents[2] == types.UserContent("Another no branch")


@pytest.mark.asyncio
async def test_branch_filtering_grandchild_sees_grandparent():
  """Test that deeply nested child agents can see all ancestor events."""
  agent = Agent(model="gemini-2.5-flash", name="grandchild_agent")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  # Set deeply nested branch: grandparent.parent.grandchild
  invocation_context.branch = "grandparent_agent.parent_agent.grandchild_agent"

  # Add events from all levels of hierarchy
  events = [
      Event(
          invocation_id="inv1",
          author="grandparent_agent",
          content=types.ModelContent("Grandparent response"),
          branch="grandparent_agent",
      ),
      Event(
          invocation_id="inv2",
          author="parent_agent",
          content=types.ModelContent("Parent response"),
          branch="grandparent_agent.parent_agent",
      ),
      Event(
          invocation_id="inv3",
          author="grandchild_agent",
          content=types.ModelContent("Grandchild response"),
          branch="grandparent_agent.parent_agent.grandchild_agent",
      ),
      Event(
          invocation_id="inv4",
          author="sibling_agent",
          content=types.ModelContent("Sibling response"),
          branch="grandparent_agent.parent_agent.sibling_agent",
      ),
  ]
  invocation_context.session.events = events

  # Process the request
  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  # Verify only ancestors and current level are included
  assert len(llm_request.contents) == 3
  assert llm_request.contents[0].role == "user"
  assert llm_request.contents[0].parts == [
      testing_utils.other_agent_preamble_part(),
      testing_utils.other_agent_part(
          "[grandparent_agent] said:", "Grandparent response"
      ),
  ]
  assert llm_request.contents[1].role == "user"
  assert llm_request.contents[1].parts == [
      testing_utils.other_agent_preamble_part(),
      testing_utils.other_agent_part("[parent_agent] said:", "Parent response"),
  ]
  assert llm_request.contents[2] == types.ModelContent("Grandchild response")


@pytest.mark.asyncio
async def test_branch_filtering_parent_cannot_see_child():
  """Test that parent agents cannot see child agents' events."""
  agent = Agent(model="gemini-2.5-flash", name="parent_agent")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  # Set current branch as parent
  invocation_context.branch = "parent_agent"

  # Add events from parent and its children
  events = [
      Event(
          invocation_id="inv1",
          author="user",
          content=types.UserContent("User message"),
      ),
      Event(
          invocation_id="inv2",
          author="parent_agent",
          content=types.ModelContent("Parent response"),
          branch="parent_agent",
      ),
      Event(
          invocation_id="inv3",
          author="child_agent",
          content=types.ModelContent("Child response"),
          branch="parent_agent.child_agent",
      ),
      Event(
          invocation_id="inv4",
          author="grandchild_agent",
          content=types.ModelContent("Grandchild response"),
          branch="parent_agent.child_agent.grandchild_agent",
      ),
  ]
  invocation_context.session.events = events

  # Process the request
  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  # Verify parent cannot see child or grandchild events
  assert llm_request.contents == [
      types.UserContent("User message"),
      types.ModelContent("Parent response"),
  ]


def _function_call_event(author: str, branch: str | None, name: str) -> Event:
  return Event(
      invocation_id="inv",
      author=author,
      branch=branch,
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="adk-1", name=name, args={}
                  )
              )
          ],
      ),
  )


def _function_response_event(
    author: str, branch: str | None, name: str
) -> Event:
  return Event(
      invocation_id="inv",
      author=author,
      branch=branch,
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id="adk-1", name=name, response={"rows": 42}
                  )
              )
          ],
      ),
  )


@pytest.mark.asyncio
async def test_root_agent_excludes_tool_sub_branch_events():
  """Test that a root agent does not see events on a tool's sub-branch."""
  agent = Agent(model="gemini-2.5-flash", name="root_agent")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.branch = None
  invocation_context.session.events = [
      Event(
          invocation_id="inv",
          author="user",
          content=types.UserContent("run sales"),
      ),
      _function_call_event("root_agent", None, "analyze"),
      Event(
          invocation_id="inv",
          author="analyze",
          content=types.ModelContent("Starting sales..."),
          branch="analyze@adk-1",
      ),
      _function_response_event("root_agent", None, "analyze"),
      Event(
          invocation_id="inv",
          author="root_agent",
          content=types.ModelContent("All done."),
      ),
      Event(
          invocation_id="inv2",
          author="user",
          content=types.UserContent("what happened?"),
      ),
  ]

  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  assert "Starting sales" not in str(llm_request.contents)
  parts = [p for c in llm_request.contents for p in c.parts or []]
  assert any(
      p.function_call and p.function_call.name == "analyze" for p in parts
  )
  assert any(
      p.function_response and p.function_response.response == {"rows": 42}
      for p in parts
  )


@pytest.mark.asyncio
async def test_agent_on_its_own_tool_branch_keeps_its_events():
  """Test that an agent scoped on `<parent>.<agent>@<fc_id>` sees its own events."""
  agent = Agent(model="gemini-2.5-flash", name="worker")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.branch = "parent.worker@adk-1"
  invocation_context.session.events = [
      Event(
          invocation_id="inv",
          author="user",
          content=types.UserContent("delegate"),
      ),
      _function_call_event("parent", "parent", "worker"),
      Event(
          invocation_id="inv",
          author="worker",
          content=types.ModelContent("Worker progress"),
          branch="parent.worker@adk-1",
      ),
  ]

  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  assert types.ModelContent("Worker progress") in llm_request.contents


@pytest.mark.asyncio
async def test_agent_inheriting_tool_branch_keeps_its_events():
  """Test that an agent inside a NodeTool, on the tool's branch, sees its own events."""
  agent = Agent(model="gemini-2.5-flash", name="inner")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.branch = "parent.sub_wf_tool@adk-1"
  invocation_context.session.events = [
      Event(
          invocation_id="inv",
          author="user",
          content=types.UserContent("add 1 and 2"),
      ),
      _function_call_event("parent", "parent", "sub_wf_tool"),
      Event(
          invocation_id="inv",
          author="inner",
          content=types.ModelContent("Inner progress"),
          branch="parent.sub_wf_tool@adk-1",
      ),
  ]

  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  assert types.ModelContent("Inner progress") in llm_request.contents


@pytest.mark.parametrize(
    ("current_branch", "event_branch", "tool_call_ids", "expected"),
    [
        ("root", "root.tool@fc", {"fc"}, True),
        ("root", "root.tool@fc.node@1", {"fc"}, True),
        (None, "tool@fc", {"fc"}, True),
        ("root", "root_1.tool@fc", {"fc"}, False),
        ("root", "root.agent@fc", {"fc"}, False),
        ("root.tool@fc", "root.tool@fc", {"fc"}, False),
        ("root", "root.tool@other", {"fc"}, False),
        ("root", "root.tool@fc", set(), False),
        ("root", None, {"fc"}, False),
    ],
)
def test_tool_sub_branch_event_needs_tool_segment_below_branch(
    current_branch, event_branch, tool_call_ids, expected
):
  """Only a tool-call segment strictly below the current branch matches."""
  event = Event(author="tool", branch=event_branch)

  assert (
      _contents.is_tool_sub_branch_event(
          current_branch, event, "agent", tool_call_ids
      )
      is expected
  )


@pytest.mark.asyncio
async def test_root_agent_still_sees_legacy_child_agent_events():
  """Test that a root agent still sees child-agent events without a function call id leaf."""
  agent = Agent(model="gemini-2.5-flash", name="root_agent")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.branch = None
  invocation_context.session.events = [
      Event(
          invocation_id="inv",
          author="user",
          content=types.UserContent("User message"),
      ),
      Event(
          invocation_id="inv",
          author="child",
          content=types.ModelContent("Child response"),
          branch="parallel.child",
      ),
  ]

  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass

  assert "Child response" in str(llm_request.contents)


def _branch_call_event(call_id: str, agent_name: str, branch: str) -> Event:
  return Event(
      invocation_id="inv1",
      author=agent_name,
      branch=branch,
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id=call_id, name="approve", args={}
                  )
              )
          ],
      ),
  )


def _user_responses_event(*call_ids: str) -> Event:
  return Event(
      invocation_id="inv1",
      author="user",
      content=types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id=call_id, name="approve", response={"result": "ok"}
                  )
              )
              for call_id in call_ids
          ],
      ),
  )


async def _build_branch_a_request(events: list[Event]) -> LlmRequest:
  agent = Agent(model="gemini-2.5-flash", name="a")
  llm_request = LlmRequest(model="gemini-2.5-flash")
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent
  )
  invocation_context.branch = "root.a"
  invocation_context.session.events = events
  async for _ in request_processor.run_async(invocation_context, llm_request):
    pass
  return llm_request


def _response_ids(llm_request: LlmRequest) -> list[str]:
  return [
      part.function_response.id
      for content in llm_request.contents
      for part in content.parts or []
      if part.function_response
  ]


@pytest.mark.asyncio
async def test_sibling_branch_response_is_dropped_without_warning(caplog):
  """A response to a sibling branch's call is dropped silently."""
  events = [
      _branch_call_event("call_a", "a", "root.a"),
      _branch_call_event("call_b", "b", "root.b"),
      # One message answering both branches carries no branch.
      _user_responses_event("call_a", "call_b"),
  ]

  with caplog.at_level(logging.WARNING, logger="google_adk"):
    llm_request = await _build_branch_a_request(events)

  assert _response_ids(llm_request) == ["call_a"]
  assert not [
      r
      for r in caplog.records
      if "Dropping function responses" in r.getMessage()
  ]


@pytest.mark.asyncio
async def test_orphaned_response_still_warns_next_to_sibling_response(caplog):
  """A response with no call anywhere in the session is still reported."""
  events = [
      _branch_call_event("call_a", "a", "root.a"),
      _branch_call_event("call_b", "b", "root.b"),
      _user_responses_event("call_a", "call_b", "ghost"),
  ]

  with caplog.at_level(logging.WARNING, logger="google_adk"):
    llm_request = await _build_branch_a_request(events)

  assert _response_ids(llm_request) == ["call_a"]
  assert [
      r.getMessage()
      for r in caplog.records
      if "Dropping function responses" in r.getMessage()
  ] == ["Dropping function responses with no matching function call: ['ghost']"]
