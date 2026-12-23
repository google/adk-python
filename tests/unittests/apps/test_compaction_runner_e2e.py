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

"""End-to-end test: Runner + event compaction.

Exercises the full ``runner.run_async`` path with a mock model, an in-memory
session service, and token-threshold event compaction.
"""

import asyncio
from contextlib import suppress
from typing import AsyncGenerator

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.llm_agent import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.apps.app import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.event_actions import EventCompaction
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.workflow import START
from google.adk.workflow._workflow import Workflow
from google.genai import types
from google.genai.types import Content
from google.genai.types import Part
import pytest

from .. import testing_utils


def _function_call_event(timestamp, invocation_id, call_id):
  return Event(
      timestamp=timestamp,
      invocation_id=invocation_id,
      author="agent",
      content=Content(
          role="model",
          parts=[
              Part(
                  function_call=types.FunctionCall(
                      id=call_id, name="tool", args={}
                  )
              )
          ],
      ),
  )


def _function_response_event(timestamp, invocation_id, call_id, tokens=None):
  usage = (
      types.GenerateContentResponseUsageMetadata(prompt_token_count=tokens)
      if tokens is not None
      else None
  )
  return Event(
      timestamp=timestamp,
      invocation_id=invocation_id,
      author="user",
      content=Content(
          role="user",
          parts=[
              Part(
                  function_response=types.FunctionResponse(
                      id=call_id, name="tool", response={"result": "ok"}
                  )
              )
          ],
      ),
      usage_metadata=usage,
  )


@pytest.mark.asyncio
async def test_runner_compaction_does_not_break_execution():
  """Compaction must not orphan a function response, or the runner breaks.

  Mocks two tool calls with distinct ids: ``call-1`` is finished (it has a
  function_response) while ``call-2`` is still pending (no response). Because
  ``call-2`` sits between ``call-1``'s call and its response,
  compaction could summarize ``call-1``'s function_call while leaving its
  function_response behind -- an orphan with no matching call.

  Runs the full ``runner.run_async`` path with token-threshold compaction and
  checks that compaction works properly: it must keep every call together
  with its response. Otherwise, the prompt assembly will raise ``ValueError``
  ("No function call event found ...") and ``run_async`` will crash before
  the model is ever reached.
  """
  agent_model = testing_utils.MockModel.create(responses=["final answer"])
  agent = Agent(name="agent", model=agent_model)
  app = App(
      name="test_app",
      root_agent=agent,
      events_compaction_config=EventsCompactionConfig(
          compaction_interval=10_000,
          overlap_size=0,
          token_threshold=1_000,
          event_retention_size=0,
          summarizer=LlmEventSummarizer(
              llm=testing_utils.MockModel.create(responses=["summary"])
          ),
      ),
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  events = [
      Event(
          timestamp=1.0,
          invocation_id="inv1",
          author="user",
          content=Content(role="user", parts=[Part(text="hello")]),
      ),
      _function_call_event(2.0, "inv2", "call-1"),
      _function_call_event(3.0, "inv3", "call-2"),  # stays pending
      # Last event and carries a high token count to trigger token compaction.
      _function_response_event(4.0, "inv3", "call-1", tokens=100_000),
  ]
  for event in events:
    await session_service.append_event(session=session, event=event)

  runner = Runner(app=app, session_service=session_service)

  # No new_message: just (re)process the existing session.
  # If we allow compaction to orphan the function response,
  # this will raise ValueError before the model is reached.
  produced = [
      event
      async for event in runner.run_async(
          user_id="u1", session_id="s1", new_message=None
      )
  ]

  # We got past request assembly and actually called the model.
  assert (
      agent_model.requests
  ), "model was never called; compaction orphaned the response"
  assert produced

  # call-1's function_call survived in the assembled prompt (not compacted).
  prompt_call_ids = []
  for content in agent_model.requests[-1].contents:
    for part in content.parts or []:
      if part.function_call is not None:
        prompt_call_ids.append(part.function_call.id)
  assert "call-1" in prompt_call_ids


@pytest.mark.asyncio
async def test_runner_appends_sliding_window_compaction_event():
  """The runner loop, not compaction, persists the sliding-window event.

  Compaction now yields its event and the runner is the single append site.
  With a sliding-window config (no token threshold), the full ``run_async``
  path must leave a compaction event persisted in the session -- proving the
  runner performed the append the compaction function no longer does.
  """
  agent_model = testing_utils.MockModel.create(responses=["final answer"])
  agent = Agent(name="agent", model=agent_model)
  app = App(
      name="test_app",
      root_agent=agent,
      events_compaction_config=EventsCompactionConfig(
          compaction_interval=2,
          overlap_size=0,
          summarizer=LlmEventSummarizer(
              llm=testing_utils.MockModel.create(responses=["summary"])
          ),
      ),
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  events = [
      Event(
          timestamp=1.0,
          invocation_id="inv1",
          author="user",
          content=Content(role="user", parts=[Part(text="hello")]),
      ),
      Event(
          timestamp=2.0,
          invocation_id="inv2",
          author="user",
          content=Content(role="user", parts=[Part(text="world")]),
      ),
  ]
  for event in events:
    await session_service.append_event(session=session, event=event)

  runner = Runner(app=app, session_service=session_service)
  async for _ in runner.run_async(
      user_id="u1", session_id="s1", new_message=None
  ):
    pass

  refreshed = await session_service.get_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  compaction_events = [
      event for event in refreshed.events if event.actions.compaction
  ]
  assert (
      compaction_events
  ), "runner did not append the sliding-window compaction event"


@pytest.mark.asyncio
async def test_concurrent_turn_drops_stale_post_response_compaction():
  """A newer turn winning storage must not fail an already answered turn."""

  class _BlockingFirstSummarizer(BaseEventsSummarizer):

    def __init__(self):
      self.first_started = asyncio.Event()
      self.release_first = asyncio.Event()
      self.call_count = 0

    async def maybe_summarize_events(self, *, events):
      self.call_count += 1
      if self.call_count == 1:
        self.first_started.set()
        await self.release_first.wait()
      compaction = EventCompaction(
          start_timestamp=events[0].timestamp,
          end_timestamp=events[-1].timestamp,
          compacted_content=types.ModelContent(f"summary {self.call_count}"),
      )
      return Event(
          author="compactor",
          invocation_id=Event.new_id(),
          content=compaction.compacted_content,
          actions=EventActions(compaction=compaction),
      )

  summarizer = _BlockingFirstSummarizer()
  agent = Agent(
      name="agent",
      model=testing_utils.MockModel.create(
          responses=["answer one", "answer two"]
      ),
  )
  app = App(
      name="test_app",
      root_agent=agent,
      events_compaction_config=EventsCompactionConfig(
          compaction_interval=1,
          overlap_size=0,
          summarizer=summarizer,
      ),
  )
  session_service = DatabaseSessionService("sqlite+aiosqlite:///:memory:")
  await session_service.create_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  runner = Runner(app=app, session_service=session_service)

  async def consume(message):
    return [
        event
        async for event in runner.run_async(
            user_id="u1",
            session_id="s1",
            new_message=types.UserContent(message),
        )
    ]

  first_turn = None
  try:
    first_turn = asyncio.create_task(consume("turn one"))
    await asyncio.wait_for(summarizer.first_started.wait(), timeout=5)

    second_events = await asyncio.wait_for(consume("turn two"), timeout=5)
    summarizer.release_first.set()
    first_events = await asyncio.wait_for(first_turn, timeout=5)

    assert first_events
    assert second_events
    assert summarizer.call_count == 2
    refreshed = await session_service.get_session(
        app_name="test_app", user_id="u1", session_id="s1"
    )
    assert refreshed is not None
    compaction_events = [
        event for event in refreshed.events if event.actions.compaction
    ]
    assert len(compaction_events) == 1
    stored_text = [
        part.text
        for event in refreshed.events
        if event.content
        for part in event.content.parts or []
        if part.text
    ]
    assert "turn one" in stored_text
    assert "turn two" in stored_text
  finally:
    summarizer.release_first.set()
    if first_turn is not None:
      if not first_turn.done():
        first_turn.cancel()
      with suppress(asyncio.CancelledError, Exception):
        await first_turn
    await session_service.close()


@pytest.mark.asyncio
async def test_mid_workflow_compaction_does_not_stale_later_node_append():
  """Compacting a non-last Workflow node must not stale-fail later nodes.

  Each single-turn LlmAgent node in a Workflow runs against its own copy of
  the InvocationContext (see ``prepare_llm_agent_context``). Token-threshold
  compaction writes through that per-node context's session, so a
  ``DatabaseSessionService`` (which rejects an ``append_event`` whose
  in-memory revision marker is behind storage) must still accept later
  writes made through the shared session object: they should see the marker
  the compaction write left behind, not a stale copy of it.
  """
  agent1_model = testing_utils.MockModel.create(
      responses=["agent1 turn 1", "agent1 turn 2"]
  )
  agent2_model = testing_utils.MockModel.create(
      responses=["agent2 turn 1", "agent2 turn 2"]
  )
  agent1 = Agent(name="agent1", model=agent1_model, mode="single_turn")
  agent2 = Agent(name="agent2", model=agent2_model, mode="single_turn")
  workflow = Workflow(
      name="wf",
      edges=[(START, agent1), (agent1, agent2)],
  )
  app = App(
      name="test_app",
      root_agent=workflow,
      events_compaction_config=EventsCompactionConfig(
          token_threshold=100,
          event_retention_size=0,
          summarizer=LlmEventSummarizer(
              llm=testing_utils.MockModel.create(responses=["summary"] * 10)
          ),
      ),
  )
  session_service = DatabaseSessionService("sqlite+aiosqlite:///:memory:")
  await session_service.create_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  runner = Runner(app=app, session_service=session_service)

  # Turn 1: short message, well below the token threshold estimate. No
  # compaction triggered.
  async for _ in runner.run_async(
      user_id="u1",
      session_id="s1",
      new_message=Content(role="user", parts=[Part(text="hi")]),
  ):
    pass

  # Turn 2: a long message pushes agent1's estimated prompt token count
  # above the threshold, so its compaction request-processor compacts
  # mid-invocation, before agent2 runs.
  long_message = "lorem ipsum dolor sit amet " * 40
  events = [
      event
      async for event in runner.run_async(
          user_id="u1",
          session_id="s1",
          new_message=Content(role="user", parts=[Part(text=long_message)]),
      )
  ]

  agent2_events = [event for event in events if event.author == "agent2"]
  assert agent2_events, "agent2's response was not produced/persisted"

  refreshed = await session_service.get_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  persisted_agent2_events = [
      event for event in refreshed.events if event.author == "agent2"
  ]
  assert (
      len(persisted_agent2_events) == 2
  ), "agent2's response was not persisted to storage"


@pytest.mark.asyncio
async def test_turn_that_regrows_after_mid_turn_compaction_is_compacted_again():
  """A turn that grows past the threshold again is compacted when it ends."""

  def tool() -> dict[str, str]:
    return {"result": "ok"}

  agent = Agent(
      name="agent",
      model=testing_utils.MockModel.create(
          responses=[
              Part.from_function_call(name="tool", args={}),
              "final answer",
          ],
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=100
          ),
      ),
      tools=[tool],
  )
  app = App(
      name="test_app",
      root_agent=agent,
      events_compaction_config=EventsCompactionConfig(
          token_threshold=50,
          event_retention_size=1,
          summarizer=LlmEventSummarizer(
              llm=testing_utils.MockModel.create(
                  responses=["summary one", "summary two"]
              )
          ),
      ),
  )
  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  runner = Runner(app=app, session_service=session_service)

  async for _ in runner.run_async(
      user_id="u1", session_id="s1", new_message=types.UserContent("hi")
  ):
    pass

  refreshed = await session_service.get_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  compaction_events = [
      event for event in refreshed.events if event.actions.compaction
  ]
  assert len(compaction_events) == 2
  assert refreshed.events[-1].actions.compaction


class _SessionCompactionPlugin(BasePlugin):
  """Sets the invocation's compaction config for the listed sessions."""

  def __init__(
      self, config_by_session: dict[str, EventsCompactionConfig | None]
  ):
    super().__init__(name="session_compaction")
    self._config_by_session = config_by_session

  async def before_run_callback(
      self, *, invocation_context: InvocationContext
  ) -> None:
    session_id = invocation_context.session.id
    if session_id in self._config_by_session:
      invocation_context.events_compaction_config = self._config_by_session[
          session_id
      ]


class _ReplyAgent(BaseAgent):
  """A plain BaseAgent root, which the runner runs without the node runtime."""

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    yield Event(
        invocation_id=ctx.invocation_id,
        author=self.name,
        content=types.ModelContent("reply"),
    )


def _llm_root() -> Agent:
  return Agent(
      name="agent",
      model=testing_utils.MockModel.create(
          responses=["answer"] * 2,
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=100
          ),
      ),
  )


def _summarizer() -> LlmEventSummarizer:
  return LlmEventSummarizer(
      llm=testing_utils.MockModel.create(responses=["summary"] * 2)
  )


def _sliding_window_config() -> EventsCompactionConfig:
  return EventsCompactionConfig(
      compaction_interval=1, overlap_size=0, summarizer=_summarizer()
  )


def _token_threshold_config() -> EventsCompactionConfig:
  return EventsCompactionConfig(
      token_threshold=50, event_retention_size=1, summarizer=_summarizer()
  )


async def _compactions_after_one_turn(app: App) -> dict[str, int]:
  """Runs one turn in sessions "on" and "off" and counts their summaries."""
  session_service = InMemorySessionService()
  runner = Runner(app=app, session_service=session_service)
  counts = {}
  for session_id in ("on", "off"):
    await session_service.create_session(
        app_name="test_app", user_id="u1", session_id=session_id
    )
    async for _ in runner.run_async(
        user_id="u1", session_id=session_id, new_message=types.UserContent("hi")
    ):
      pass
    session = await session_service.get_session(
        app_name="test_app", user_id="u1", session_id=session_id
    )
    counts[session_id] = len(
        [event for event in session.events if event.actions.compaction]
    )
  return counts


@pytest.mark.asyncio
@pytest.mark.parametrize("llm_root", [True, False], ids=["llm", "base_agent"])
async def test_plugin_turns_compaction_off_for_one_session(llm_root):
  """Clearing the invocation's config skips the post-invocation compaction."""
  app = App(
      name="test_app",
      root_agent=_llm_root() if llm_root else _ReplyAgent(name="agent"),
      plugins=[_SessionCompactionPlugin({"off": None})],
      events_compaction_config=_sliding_window_config(),
  )

  assert await _compactions_after_one_turn(app) == {"on": 1, "off": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_config",
    [_sliding_window_config, _token_threshold_config],
    ids=["sliding_window", "token_threshold"],
)
async def test_plugin_turns_compaction_on_for_one_session(make_config):
  """An app without a config compacts the sessions a plugin gives one."""
  app = App(
      name="test_app",
      root_agent=_llm_root(),
      plugins=[_SessionCompactionPlugin({"on": make_config()})],
  )

  assert await _compactions_after_one_turn(app) == {"on": 1, "off": 0}


class _CountingScriptedLlm(BaseLlm):
  """Records every model request and distinguishes agent steps from summaries."""

  requests: list[str] = []
  stop_after_steps: int | None = None
  summary_text: str | None = "a summary"

  async def generate_content_async(self, llm_request, stream=False):
    del stream
    is_summary = not llm_request.config.tools
    if is_summary:
      self.requests.append("summary")
      if self.summary_text is None:
        yield LlmResponse(content=None)
        return
      yield LlmResponse(
          content=Content(role="model", parts=[Part(text=self.summary_text)]),
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=100, total_token_count=101
          ),
      )
      return

    step_num = sum(1 for req in self.requests if req == "step") + 1
    self.requests.append("step")
    if self.stop_after_steps is not None and step_num >= self.stop_after_steps:
      part = Part(text="final answer")
    else:
      part = Part(
          function_call=types.FunctionCall(
              id=f"c{len(self.requests)}", name="_act_tool", args={}
          )
      )
    yield LlmResponse(
        content=Content(role="model", parts=[part]),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, total_token_count=1001
        ),
    )


def _act_tool() -> str:
  """Simple tool used to drive multi-step runs."""
  return "done"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limit", "expected_requests"),
    [
        (1, ["step"]),
        (2, ["step", "step"]),
        (3, ["step", "summary", "step"]),
        (4, ["step", "summary", "step", "step"]),
        (5, ["step", "summary", "step", "summary", "step"]),
    ],
)
async def test_token_threshold_compaction_respects_max_llm_calls(
    limit: int, expected_requests: list[str]
):
  """Compaction counts against max_llm_calls and skips when 1 call remains."""
  llm = _CountingScriptedLlm(model="scripted", requests=[])
  app = App(
      name="test_app",
      root_agent=Agent(name="agent", model=llm, tools=[_act_tool]),
      events_compaction_config=EventsCompactionConfig(
          summarizer=LlmEventSummarizer(llm=llm),
          token_threshold=500,
          event_retention_size=1,
      ),
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="u1"
  )
  runner = Runner(app=app, session_service=session_service)

  with pytest.raises(LlmCallsLimitExceededError):
    async for _ in runner.run_async(
        user_id="u1",
        session_id=session.id,
        run_config=RunConfig(max_llm_calls=limit),
        new_message=types.UserContent("hi"),
    ):
      pass

  assert llm.requests == expected_requests
  assert len(llm.requests) == limit


@pytest.mark.asyncio
async def test_token_threshold_compaction_skips_when_last_call_finishes_turn():
  """With 1 call left, skipping compaction lets the final step complete."""
  llm = _CountingScriptedLlm(model="scripted", requests=[], stop_after_steps=2)
  app = App(
      name="test_app",
      root_agent=Agent(name="agent", model=llm, tools=[_act_tool]),
      events_compaction_config=EventsCompactionConfig(
          summarizer=LlmEventSummarizer(llm=llm),
          token_threshold=500,
          event_retention_size=1,
      ),
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="u1"
  )
  runner = Runner(app=app, session_service=session_service)

  events = [
      event
      async for event in runner.run_async(
          user_id="u1",
          session_id=session.id,
          run_config=RunConfig(max_llm_calls=2),
          new_message=types.UserContent("hi"),
      )
  ]

  assert llm.requests == ["step", "step"]
  assert any(
      e.content
      and e.content.parts
      and e.content.parts[0].text == "final answer"
      for e in events
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "compaction_mode", ["sliding_window", "token_threshold"]
)
async def test_post_invocation_compaction_respects_max_llm_calls(
    compaction_mode: str,
):
  """Post-invocation compaction skips at 0 remaining calls and counts at >=1."""
  for limit, expected_requests in (
      (1, ["step"]),
      (2, ["step", "summary"]),
  ):
    llm = _CountingScriptedLlm(
        model="scripted", requests=[], stop_after_steps=1
    )
    if compaction_mode == "sliding_window":
      config = EventsCompactionConfig(
          summarizer=LlmEventSummarizer(llm=llm),
          compaction_interval=1,
          overlap_size=0,
      )
    else:
      config = EventsCompactionConfig(
          summarizer=LlmEventSummarizer(llm=llm),
          token_threshold=500,
          event_retention_size=0,
      )
    app = App(
        name="test_app",
        root_agent=Agent(name="agent", model=llm, tools=[_act_tool]),
        events_compaction_config=config,
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app", user_id="u1"
    )
    runner = Runner(app=app, session_service=session_service)

    async for _ in runner.run_async(
        user_id="u1",
        session_id=session.id,
        run_config=RunConfig(max_llm_calls=limit),
        new_message=types.UserContent("hi"),
    ):
      pass

    assert llm.requests == expected_requests


@pytest.mark.asyncio
async def test_post_invocation_compaction_fallback_does_not_exceed_limit():
  """If token-threshold summary returns None at 1 call left, sliding-window skips."""
  llm = _CountingScriptedLlm(
      model="scripted",
      requests=[],
      stop_after_steps=1,
      summary_text=None,
  )
  app = App(
      name="test_app",
      root_agent=Agent(name="agent", model=llm, tools=[_act_tool]),
      events_compaction_config=EventsCompactionConfig(
          summarizer=LlmEventSummarizer(llm=llm),
          token_threshold=500,
          event_retention_size=0,
          compaction_interval=1,
          overlap_size=0,
      ),
  )
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="u1"
  )
  runner = Runner(app=app, session_service=session_service)

  async for _ in runner.run_async(
      user_id="u1",
      session_id=session.id,
      run_config=RunConfig(max_llm_calls=2),
      new_message=types.UserContent("hi"),
  ):
    pass

  assert llm.requests == ["step", "summary"]
