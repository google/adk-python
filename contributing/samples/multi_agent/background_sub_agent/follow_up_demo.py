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

"""Asks a finished background task a follow-up question.

Runs offline with scripted models. The parent starts a background task, gets
its result as a notification, then calls the same tool again with the task id
to ask a follow-up. The demo prints what the child agent received each time,
to show that the second run sees the earlier request and answer.

  python contributing/samples/multi_agent/background_sub_agent/follow_up_demo.py
"""

import asyncio

from google.adk.agents.llm_agent import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools.background_agent_tool import BackgroundAgentTool
from google.adk.tools.background_agent_tool import BackgroundTaskManager
from google.adk.tools.background_agent_tool import run_with_background_tasks
from google.genai import types


class ScriptedModel(BaseLlm):
  """Replays a fixed list of responses and records what it was sent."""

  model: str = 'scripted'
  responses: list[types.Part]
  index: int = 0
  received: list[str] = []

  async def generate_content_async(self, llm_request, stream=False):
    self.received.append(
        ' '.join(
            p.text or ''
            for c in llm_request.contents
            for p in c.parts or []
            if p.text
        )
    )
    part = self.responses[self.index]
    self.index += 1
    yield LlmResponse(content=types.Content(role='model', parts=[part]))


def call(**args) -> types.Part:
  return types.Part.from_function_call(name='researcher', args=args)


async def main() -> None:
  child_model = ScriptedModel(
      responses=[
          types.Part(text='The launch code is 7319.'),
          types.Part(text='I told you: 7319.'),
      ],
      received=[],
  )
  child = LlmAgent(
      name='researcher',
      description='Looks things up.',
      model=child_model,
  )
  manager = BackgroundTaskManager()
  parent = LlmAgent(
      name='parent',
      model=ScriptedModel(
          responses=[
              call(request='Find the launch code'),
              types.Part(text='Started the research.'),
              call(request='What was the code again?', task_id='researcher-1'),
              types.Part(text='Asked a follow-up.'),
              types.Part(text='The researcher confirmed: 7319.'),
          ],
          received=[],
      ),
      tools=[BackgroundAgentTool(child, manager=manager)],
  )
  runner = InMemoryRunner(agent=parent)
  session = await runner.session_service.create_session(
      app_name=runner.app_name, user_id='u'
  )
  async for event in run_with_background_tasks(
      runner,
      manager,
      user_id='u',
      session_id=session.id,
      new_message=types.Content(role='user', parts=[types.Part(text='go')]),
  ):
    for part in (event.content.parts if event.content else []) or []:
      if part.function_response:
        print(f'tool returned: {part.function_response.response}')
      elif part.text and event.author == 'parent':
        print(f'parent says: {part.text}')

  for i, received in enumerate(child_model.received, start=1):
    print(f'\nwhat the researcher received on run {i}:')
    print('  ' + received.replace('\n', ' ').replace('  ', ' '))


asyncio.run(main())
