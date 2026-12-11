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

"""Tests for PromptQueue and PromptPriority."""

from __future__ import annotations

import asyncio

from google.adk import PromptPriority
from google.adk import PromptQueue
from google.adk.agents.llm_agent import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types
import pytest

from . import testing_utils


def _user_texts(request) -> list[str]:
  return [
      part.text
      for content in request.contents
      if content.role == 'user'
      for part in content.parts or []
      if part.text
  ]


def _text(event) -> str | None:
  if event.content and event.content.parts:
    return event.content.parts[0].text
  return None


class _Fixture:
  """A runner with an agent whose `slow_tool` blocks until released."""

  def __init__(self, responses: list):
    self.model = testing_utils.MockModel.create(responses=responses)
    self.model.requests = []
    self.tool_started = asyncio.Event()
    self.release_tool = asyncio.Event()

    async def slow_tool() -> str:
      """Blocks until the test releases it."""
      self.tool_started.set()
      await self.release_tool.wait()
      return 'tool done'

    agent = LlmAgent(name='agent', model=self.model, tools=[slow_tool])
    self.runner = InMemoryRunner(agent=agent)

  async def new_queue(self) -> PromptQueue:
    session = await self.runner.session_service.create_session(
        app_name=self.runner.app_name, user_id='u'
    )
    return PromptQueue(self.runner, user_id='u', session_id=session.id)


def _call_tool() -> types.Part:
  return types.Part.from_function_call(name='slow_tool', args={})


async def test_later_prompts_run_in_order_after_current_turn():
  fixture = _Fixture(['answer 1', 'answer 2', 'answer 3'])
  queue = await fixture.new_queue()
  queue.submit('first')
  queue.submit('second')
  queue.submit('third', PromptPriority.LATER)
  queue.close()

  events = [event async for event in queue.events()]

  assert [_text(e) for e in events] == ['answer 1', 'answer 2', 'answer 3']
  assert _user_texts(fixture.model.requests[0]) == ['first']
  assert _user_texts(fixture.model.requests[1])[-1] == 'second'
  assert _user_texts(fixture.model.requests[2])[-1] == 'third'


async def test_next_prompt_reaches_model_before_its_next_call_and_is_saved():
  fixture = _Fixture([[_call_tool()], 'final answer'])
  queue = await fixture.new_queue()
  queue.submit('start')

  async def consume():
    return [event async for event in queue.events()]

  task = asyncio.create_task(consume())
  await fixture.tool_started.wait()
  queue.submit('also do this', PromptPriority.NEXT)
  queue.close()
  fixture.release_tool.set()
  events = await task

  assert _text(events[-1]) == 'final answer'
  # Same run: only two model calls, the second one saw the NEXT prompt.
  assert len(fixture.model.requests) == 2
  assert _user_texts(fixture.model.requests[1]) == ['start', 'also do this']
  session = await fixture.runner.session_service.get_session(
      app_name=fixture.runner.app_name,
      user_id='u',
      session_id=queue.session_id,
  )
  saved = [
      e.content.parts[0].text
      for e in session.events
      if e.author == 'user' and e.content
  ]
  assert saved == ['start', 'also do this']


async def test_next_prompt_without_another_model_call_becomes_a_turn():
  fixture = _Fixture(['answer 1', 'answer 2'])
  queue = await fixture.new_queue()
  queue.submit('start')

  texts = []
  async for event in queue.events():
    texts.append(_text(event))
    if len(texts) == 1:
      # The run is over after this event; no model call can deliver it.
      queue.submit('late thought', PromptPriority.NEXT)
      queue.close()

  assert texts == ['answer 1', 'answer 2']
  assert _user_texts(fixture.model.requests[1])[-1] == 'late thought'


async def test_now_prompt_interrupts_the_run_in_flight():
  fixture = _Fixture([[_call_tool()], 'answer to urgent'])
  queue = await fixture.new_queue()
  queue.submit('slow request')

  async def consume():
    return [event async for event in queue.events()]

  task = asyncio.create_task(consume())
  await fixture.tool_started.wait()
  queue.submit('urgent', PromptPriority.NOW)
  queue.close()
  events = await asyncio.wait_for(task, timeout=5)

  # The blocked tool never finished, yet the urgent prompt was answered.
  assert not fixture.release_tool.is_set()
  assert _text(events[-1]) == 'answer to urgent'
  assert _user_texts(fixture.model.requests[-1])[-1] == 'urgent'


async def test_now_prompt_runs_before_queued_later_prompts():
  fixture = _Fixture([[_call_tool()], 'urgent answer', 'later answer'])
  queue = await fixture.new_queue()
  queue.submit('slow request')

  async def consume():
    return [event async for event in queue.events()]

  task = asyncio.create_task(consume())
  await fixture.tool_started.wait()
  queue.submit('later', PromptPriority.LATER)
  queue.submit('urgent', PromptPriority.NOW)
  queue.close()
  events = await asyncio.wait_for(task, timeout=5)

  assert [_text(e) for e in events if _text(e)][-2:] == [
      'urgent answer',
      'later answer',
  ]


async def test_events_waits_for_prompts_until_closed():
  fixture = _Fixture(['answer'])
  queue = await fixture.new_queue()

  async def consume():
    return [event async for event in queue.events()]

  task = asyncio.create_task(consume())
  await asyncio.sleep(0.05)
  assert not task.done()
  queue.submit('hello')
  queue.close()
  events = await asyncio.wait_for(task, timeout=5)

  assert [_text(e) for e in events] == ['answer']


async def test_submit_after_close_raises():
  fixture = _Fixture([])
  queue = await fixture.new_queue()
  queue.close()

  with pytest.raises(RuntimeError):
    queue.submit('too late')
