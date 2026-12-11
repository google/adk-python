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

"""Compares a blocking AgentTool with a BackgroundAgentTool.

Runs offline with a scripted model. The Runner is given the task manager, so it wakes the parent by itself. The sub-agent's tool sleeps for 3 seconds.
Each line printed shows the seconds since the run started.

  python contributing/samples/multi_agent/background_sub_agent/demo.py
"""

import asyncio
import time

from google.adk.agents.llm_agent import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.background_agent_tool import BackgroundAgentTool
from google.adk.tools.background_agent_tool import BackgroundTaskManager
from google.genai import types


class ScriptedModel(BaseLlm):
  """Replays a fixed list of responses, one per model call."""

  model: str = 'scripted'
  responses: list[types.Part]
  index: int = 0

  async def generate_content_async(self, llm_request, stream=False):
    part = self.responses[self.index]
    self.index += 1
    yield LlmResponse(content=types.Content(role='model', parts=[part]))


async def research() -> str:
  """Slow work done by the sub-agent."""
  await asyncio.sleep(3)
  return 'found it'


def make_child() -> LlmAgent:
  return LlmAgent(
      name='researcher',
      description='Researches a topic.',
      model=ScriptedModel(
          responses=[
              types.Part.from_function_call(name='research', args={}),
              types.Part(text='research result: 42'),
          ]
      ),
      tools=[research],
  )


def text_of(event) -> str:
  parts = event.content.parts if event.content else []
  return ''.join(p.text or '' for p in parts or [])


async def run(tool_kind: str) -> None:
  start = time.monotonic()

  def log(line: str) -> None:
    print(f'  [{time.monotonic() - start:4.1f}s] {line}')

  manager = BackgroundTaskManager()
  child = make_child()
  tool = (
      BackgroundAgentTool(child, manager=manager)
      if tool_kind == 'background'
      else AgentTool(child)
  )
  parent = LlmAgent(
      name='parent',
      model=ScriptedModel(
          responses=[
              types.Part.from_function_call(
                  name='researcher', args={'request': 'look it up'}
              ),
              types.Part(text='I started the research, doing other work now'),
              types.Part(text='The researcher reported: 42'),
          ]
      ),
      tools=[tool],
  )
  runner = InMemoryRunner(agent=parent, background_task_manager=manager)
  session = await runner.session_service.create_session(
      app_name=runner.app_name, user_id='u'
  )
  message = types.Content(role='user', parts=[types.Part(text='go')])
  log('user message sent')
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=message
  ):
    for part in (event.content.parts if event.content else []) or []:
      if part.function_response:
        log(f'tool returned: {part.function_response.response}')
    if text_of(event) and event.author == 'parent':
      log(f'parent says: {text_of(event)!r}')


async def main() -> None:
  for kind in ('blocking', 'background'):
    name = 'AgentTool' if kind == 'blocking' else 'BackgroundAgentTool'
    print(f'{kind} ({name})')
    await run(kind)


asyncio.run(main())
