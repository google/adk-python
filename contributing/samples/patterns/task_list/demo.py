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

"""An agent that plans its work with TaskListToolset.

Runs offline with a scripted model and a SQLite session database. The agent
creates two tasks and completes the first. The demo then opens the database
with a second session service, as a resumed or restarted app would, and prints
the persisted list.

  python contributing/samples/patterns/task_list/demo.py
"""

import asyncio
import os
import tempfile

from google.adk.agents.llm_agent import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.adk.tools.task_list_toolset import TaskListToolset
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


def call(name: str, **args) -> types.Part:
  return types.Part.from_function_call(name=name, args=args)


async def main() -> None:
  db_path = os.path.join(tempfile.mkdtemp(), 'sessions.db')
  agent = LlmAgent(
      name='worker',
      model=ScriptedModel(
          responses=[
              call('create_task', title='Write the code', description=''),
              call('create_task', title='Run the tests', description=''),
              call('update_task', task_id='1', status='in_progress'),
              call('update_task', task_id='1', status='completed'),
              types.Part(text='Code written, tests still to run.'),
          ]
      ),
      tools=[TaskListToolset()],
  )
  service = SqliteSessionService(db_path)
  runner = Runner(app_name='demo', agent=agent, session_service=service)
  session = await service.create_session(app_name='demo', user_id='u')

  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(role='user', parts=[types.Part(text='go')]),
  ):
    for part in (event.content.parts if event.content else []) or []:
      if part.function_call:
        print(
            f'agent calls {part.function_call.name}({part.function_call.args})'
        )

  print('\nreopened with a new SqliteSessionService:')
  reopened = await SqliteSessionService(db_path).get_session(
      app_name='demo', user_id='u', session_id=session.id
  )
  for task in reopened.state['tasks']:
    print(f"  [{task['status']:<11}] {task['id']}. {task['title']}")


asyncio.run(main())
