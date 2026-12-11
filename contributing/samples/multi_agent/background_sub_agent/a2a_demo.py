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

"""Runs a remote A2A agent in the background with BackgroundAgentTool.

Starts a real A2A server on localhost (an ADK agent served with ``to_a2a``),
connects a ``RemoteA2aAgent`` to it and wraps that in a
``BackgroundAgentTool``. Runs offline with scripted models. The remote tool
sleeps for 3 seconds, and each line shows the seconds since the run started.

  python contributing/samples/multi_agent/background_sub_agent/a2a_demo.py
"""

import asyncio, socket, threading, time, sys
import uvicorn
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools.background_agent_tool import BackgroundAgentTool
from google.adk.tools.background_agent_tool import BackgroundTaskManager
from google.adk.tools.background_agent_tool import run_with_background_tasks
from google.genai import types


class Scripted(BaseLlm):
  """Replays a fixed list of responses, one per model call."""

  model: str = 's'
  responses: list[types.Part]
  index: int = 0
  last_request_text: str = ''

  async def generate_content_async(self, req, stream=False):
    self.last_request_text = ' '.join(
        p.text or '' for c in req.contents for p in c.parts or []
    )
    p = self.responses[self.index]
    self.index += 1
    yield LlmResponse(content=types.Content(role='model', parts=[p]))


async def slow_lookup() -> str:
  """Slow remote work."""
  await asyncio.sleep(3)
  return 'ok'


s = socket.socket()
s.bind(('127.0.0.1', 0))
port = s.getsockname()[1]
s.close()
remote_impl = LlmAgent(
    name='remote_researcher',
    description='Remote researcher.',
    model=Scripted(
        responses=[
            types.Part.from_function_call(name='slow_lookup', args={}),
            types.Part(text='remote answer: 42'),
        ]
    ),
    tools=[slow_lookup],
)
app = to_a2a(remote_impl, host='127.0.0.1', port=port)
server = uvicorn.Server(
    uvicorn.Config(app, host='127.0.0.1', port=port, log_level='error')
)
threading.Thread(target=server.run, daemon=True).start()
time.sleep(2)


async def main():
  start = time.monotonic()
  log = lambda m: print(f'  [{time.monotonic()-start:4.1f}s] {m}')
  manager = BackgroundTaskManager()
  remote = RemoteA2aAgent(
      name='remote_researcher',
      description='Remote researcher.',
      agent_card=f'http://127.0.0.1:{port}/.well-known/agent-card.json',
  )
  parent_model = Scripted(
      responses=[
          types.Part.from_function_call(
              name='remote_researcher', args={'request': 'look it up'}
          ),
          types.Part(text='started the remote research'),
          types.Part(text='remote said: 42'),
      ]
  )
  parent = LlmAgent(
      name='parent',
      model=parent_model,
      tools=[BackgroundAgentTool(remote, manager=manager)],
  )
  r = InMemoryRunner(agent=parent)
  sess = await r.session_service.create_session(
      app_name=r.app_name, user_id='u'
  )
  log('user message sent')
  async for e in run_with_background_tasks(
      r,
      manager,
      user_id='u',
      session_id=sess.id,
      new_message=types.Content(role='user', parts=[types.Part(text='go')]),
  ):
    for p in (e.content.parts if e.content else []) or []:
      if p.function_response:
        log(f'tool returned: {p.function_response.response}')
      elif p.text and e.author == 'parent':
        log(f'parent says: {p.text!r}')
  log(
      'notification the parent model saw: '
      + parent_model.last_request_text.split('<task-notification')[-1][
          :90
      ].replace(chr(10), ' ')
  )


asyncio.run(main())
