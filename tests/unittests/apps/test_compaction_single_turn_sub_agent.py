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

"""Token-threshold compaction inside a single-turn sub-agent.

A single-turn sub-agent runs on its own tool branch and only sees that branch,
including the task it was given. When compaction triggers inside the
sub-agent, the summary must cover the sub-agent's own events only. Otherwise
the summary of the parent's conversation replaces the sub-agent's task in its
later requests.
"""

import asyncio

from google.adk.agents.llm_agent import Agent
from google.adk.apps.app import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
import pytest

_PARENT_NOTE = 'PARENT-NOTE'
_TASKS = ('TASK-ALPHA', 'TASK-BETA')
_USAGE = types.GenerateContentResponseUsageMetadata(prompt_token_count=5000)


def _text(request):
  return ' '.join(
      str(part)
      for content in request.contents or []
      for part in content.parts or []
  )


def _reply(*parts):
  return LlmResponse(
      content=types.Content(role='model', parts=list(parts)),
      usage_metadata=_USAGE,
  )


def _call(call_id, name, args):
  return types.Part(
      function_call=types.FunctionCall(id=call_id, name=name, args=args)
  )


class _Summarizer(BaseLlm):

  async def generate_content_async(self, llm_request, stream=False):
    text = _text(llm_request)
    marks = [m for m in (_PARENT_NOTE,) + _TASKS if m in text]
    yield _reply(types.Part(text='SUMMARY mentions: ' + ' '.join(marks)))


class _Helper(BaseLlm):
  requests: list[str] = []

  async def generate_content_async(self, llm_request, stream=False):
    self.requests.append(_text(llm_request))
    await asyncio.sleep(0.01)
    if len(self.requests) % 9:
      yield _reply(_call(f't{len(self.requests)}', 'lookup', {'q': 'x'}))
    else:
      yield _reply(types.Part(text='done'))


class _Root(BaseLlm):
  """Root model that delegates each task to the helper."""

  tasks: list[str] = []

  async def generate_content_async(self, llm_request, stream=False):
    answered = any(
        part.function_response
        for content in llm_request.contents or []
        for part in content.parts or []
    )
    if answered or 'SUMMARY' in _text(llm_request):
      yield _reply(types.Part(text='ok'))
    else:
      yield _reply(*[
          _call(f'd{i}', 'helper', {'request': task})
          for i, task in enumerate(self.tasks)
      ])


def lookup(q: str) -> str:
  """Looks something up."""
  return 'result ' + q


async def _run(tasks):
  helper_model = _Helper(model='helper', requests=[])
  helper = Agent(
      name='helper',
      description='helper',
      model=helper_model,
      tools=[lookup],
      mode='single_turn',
  )
  root = Agent(
      name='root',
      model=_Root(model='root', tasks=list(tasks)),
      sub_agents=[helper],
  )
  app = App(
      name='repro',
      root_agent=root,
      events_compaction_config=EventsCompactionConfig(
          token_threshold=1000,
          event_retention_size=2,
          summarizer=LlmEventSummarizer(llm=_Summarizer(model='s')),
      ),
  )
  service = InMemorySessionService()
  session = await service.create_session(app_name='repro', user_id='u')
  async for _ in Runner(app=app, session_service=service).run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(
          role='user',
          parts=[types.Part(text=f'{_PARENT_NOTE}: please delegate')],
      ),
  ):
    pass
  session = await service.get_session(
      app_name='repro', user_id='u', session_id=session.id
  )
  return helper_model.requests, session.events


@pytest.mark.asyncio
@pytest.mark.parametrize('tasks', [['TASK-ALPHA'], ['TASK-ALPHA', 'TASK-BETA']])
async def test_single_turn_sub_agent_keeps_its_task_after_compaction(tasks):
  requests, events = await _run(tasks)

  summaries = [e for e in events if e.actions and e.actions.compaction]
  assert summaries, 'compaction did not run inside the sub-agent'
  assert len(requests) > len(tasks)

  for request in requests:
    assert _PARENT_NOTE not in request
    assert any(task in request for task in tasks)
